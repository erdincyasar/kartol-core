//! Host tool broker providing perception and motor effectors (`list_dir`,
//! `read_file_slice`, `search_code`, `read_telemetry_summary`, `write_file`,
//! `append_file`, `run_command`, `fetch_url`, `search_knowledge`).
//!
//! Defaults to [`ToolPolicy::Autonomous`] so `kartol-core` operates as a full
//! autonomous agent bounded only by standard Linux OS user permissions.
//! An explicit [`ToolPolicy::ReadOnlyJailed`] mode (`--sandbox-readonly`) is
//! also supported for untrusted/sandboxed runs.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::bridge::policy::PolicyConfig;
use crate::cognition::{HnswInt8Index, HNSW_DIM, HNSW_EF_SEARCH};

/// Cold-path process-wide cache for the pure-Rust 1024D INT8 HNSW index.
/// Loaded once into CPU RAM (0 MB VRAM) when `KARTOL_HNSW_INDEX` is active
/// so every knowledge query runs in < 1 ms instead of deserializing a
/// multi-hundred-MB KHNSW file inside Python per subprocess call.
static HNSW_CACHE: OnceLock<Mutex<Option<(PathBuf, HnswInt8Index)>>> = OnceLock::new();

fn cached_hnsw_search(index_path: &Path, query: &[f32; HNSW_DIM], k: usize) -> Option<Vec<(u64, f32)>> {
    let lock = HNSW_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let need_load = match guard.as_ref() {
        Some((cached_path, _)) => cached_path != index_path,
        None => true,
    };
    if need_load {
        let idx = HnswInt8Index::load_from_file(index_path).ok()?;
        *guard = Some((index_path.to_path_buf(), idx));
    }
    let (_, ref idx) = guard.as_ref()?;
    let hits = idx.search(query, k, HNSW_EF_SEARCH);
    Some(hits.into_iter().map(|h| (h.doc_id, h.score)).collect())
}

/// Extract a 1024-D float vector from `semantic_eye.py embed` JSON output
/// (`{"dim": 1024, "vector": [...]}`) without adding any JSON crate.
fn parse_embed_vector_1024(json_stdout: &str) -> Option<[f32; HNSW_DIM]> {
    let key_pos = json_stdout.find("\"vector\"")?;
    let after_key = &json_stdout[key_pos + "\"vector\"".len()..];
    let open = after_key.find('[')?;
    let body = &after_key[open + 1..];
    let close = body.find(']')?;
    let mut out = [0.0f32; HNSW_DIM];
    let mut count = 0usize;
    for tok in body[..close].split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        if count >= HNSW_DIM {
            return None;
        }
        let v: f32 = trimmed.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        out[count] = v;
        count += 1;
    }
    if count == HNSW_DIM {
        Some(out)
    } else {
        None
    }
}

/// Maximum total evidence bytes handed back to the LLM per session (64 KiB).
pub const MAX_SESSION_EVIDENCE_BYTES: usize = 65_536;
/// Maximum bytes returned by a single tool invocation (8 KiB).
pub const MAX_SINGLE_TOOL_BYTES: usize = 8_192;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ToolPolicy {
    Autonomous,
    ReadOnlyJailed,
}

/// Host tool broker managing filesystem and shell effectors with bounded outputs.
pub struct HostToolBroker {
    cwd: PathBuf,
    policy: ToolPolicy,
    policy_config: PolicyConfig,
    pub used_bytes: usize,
    pub write_or_exec_count: usize,
    telemetry_summary: String,
}

impl HostToolBroker {
    /// Create a broker in [`ToolPolicy::Autonomous`] mode anchored at `cwd`.
    pub fn new(cwd: &Path, telemetry_summary: String) -> io::Result<Self> {
        Self::new_with_policy(cwd, telemetry_summary, ToolPolicy::Autonomous)
    }

    pub fn new_with_policy(
        cwd: &Path,
        telemetry_summary: String,
        policy: ToolPolicy,
    ) -> io::Result<Self> {
        Self::new_with_policy_config(cwd, telemetry_summary, policy, PolicyConfig::default())
    }

    pub fn new_with_policy_config(
        cwd: &Path,
        telemetry_summary: String,
        policy: ToolPolicy,
        policy_config: PolicyConfig,
    ) -> io::Result<Self> {
        let canon_cwd = fs::canonicalize(cwd)?;
        Ok(HostToolBroker {
            cwd: canon_cwd,
            policy,
            policy_config,
            used_bytes: 0,
            write_or_exec_count: 0,
            telemetry_summary,
        })
    }

    #[inline]
    pub fn root(&self) -> &Path {
        &self.cwd
    }

    #[inline]
    pub fn policy(&self) -> ToolPolicy {
        self.policy
    }

    #[inline]
    pub fn policy_config(&self) -> &PolicyConfig {
        &self.policy_config
    }

    /// Resolve a user/tool path under the active `ToolPolicy`.
    pub fn resolve_path(&self, rel: &str, must_exist: bool) -> Result<PathBuf, String> {
        if rel.contains('\0') {
            return Err("error: invalid NUL byte in path".to_string());
        }
        let trimmed = rel.trim();
        let expanded = if self.policy == ToolPolicy::Autonomous
            && (trimmed == "~" || trimmed.starts_with("~/"))
        {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
            if trimmed == "~" {
                PathBuf::from(home)
            } else {
                PathBuf::from(home).join(&trimmed[2..])
            }
        } else if trimmed.is_empty() || trimmed == "." {
            self.cwd.clone()
        } else {
            let p = Path::new(trimmed);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.cwd.join(p)
            }
        };

        match self.policy {
            ToolPolicy::ReadOnlyJailed => {
                let canon = fs::canonicalize(&expanded)
                    .map_err(|e| format!("error: cannot access '{}': {}", trimmed, e))?;
                if !canon.starts_with(&self.cwd) {
                    return Err("error: path escapes root jail".to_string());
                }
                if self.policy_config.is_path_denied(&canon, Some(&self.cwd)) {
                    return Err("error: blocked by policy.conf deny_path".to_string());
                }
                Ok(canon)
            }
            ToolPolicy::Autonomous => {
                if must_exist {
                    let canon = fs::canonicalize(&expanded)
                        .map_err(|e| format!("error: cannot access '{}': {}", trimmed, e))?;
                    if self.policy_config.is_path_denied(&canon, Some(&self.cwd)) {
                        return Err("error: blocked by policy.conf deny_path".to_string());
                    }
                    Ok(canon)
                } else {
                    if self.policy_config.is_path_denied(&expanded, Some(&self.cwd)) {
                        return Err("error: blocked by policy.conf deny_path".to_string());
                    }
                    Ok(expanded)
                }
            }
        }
    }

    /// Keep backward-compatible alias checking strict jail resolution.
    pub fn resolve_jailed(&self, rel: &str) -> Result<PathBuf, String> {
        self.resolve_path(rel, true)
    }

    /// Execute one tool call and return bounded UTF-8 text evidence.
    pub fn execute_tool(&mut self, name: &str, args_json: &str) -> String {
        let remaining = MAX_SESSION_EVIDENCE_BYTES.saturating_sub(self.used_bytes);
        if remaining == 0 {
            return "error: session evidence budget exhausted (64 KiB)".to_string();
        }

        let raw = match name {
            "list_dir" => {
                let rel = extract_json_str(args_json, "path").unwrap_or_else(|| ".".to_string());
                self.tool_list_dir(&rel)
            }
            "read_file_slice" => {
                let Some(rel) = extract_json_str(args_json, "path") else {
                    return "error: missing required 'path'".to_string();
                };
                let start_line = extract_json_u64(args_json, "start_line").unwrap_or(1).max(1) as usize;
                let max_lines = extract_json_u64(args_json, "max_lines")
                    .unwrap_or(40)
                    .clamp(1, 80) as usize;
                self.tool_read_file_slice(&rel, start_line, max_lines)
            }
            "search_code" => {
                let Some(pattern) = extract_json_str(args_json, "pattern") else {
                    return "error: missing required 'pattern'".to_string();
                };
                if pattern.is_empty() {
                    return "error: empty 'pattern'".to_string();
                }
                let rel = extract_json_str(args_json, "path").unwrap_or_else(|| ".".to_string());
                self.tool_search_code(&rel, &pattern)
            }
            "read_telemetry_summary" => self.telemetry_summary.clone(),
            // Strictly read-only knowledge search (Phase 9 Step 1C): allowed
            // under BOTH policies because it only reads the SQLite FTS5 sidecar.
            "search_knowledge" => {
                let Some(query) = extract_json_str(args_json, "query") else {
                    return "error: missing required 'query'".to_string();
                };
                if query.trim().is_empty() {
                    return "error: empty 'query'".to_string();
                }
                // Phase 17 Step 2A — optional retrieval mode: "hybrid"
                // (FTS5 BM25 + 384D cosine RRF, default) or "fts" (pure
                // lexical). Any other value is treated as hybrid.
                let hybrid = extract_json_str(args_json, "mode")
                    .map(|m| !m.eq_ignore_ascii_case("fts"))
                    .unwrap_or(true);
                let limit =
                    extract_json_u64(args_json, "limit").unwrap_or(5).clamp(1, 10);
                // Optional language filter (e.g. "tr"): alphanumerics + '-' only,
                // hard-capped at 8 chars so it can never smuggle CLI surprises.
                let lang = extract_json_str(args_json, "lang")
                    .map(|l| {
                        l.chars()
                            .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                            .take(8)
                            .collect::<String>()
                    })
                    .filter(|l| !l.is_empty());
                self.tool_search_knowledge(&query, limit, lang.as_deref(), hybrid)
            }
            // Phase 17 Step 2B — writable dynamic memory append. Allowed only
            // under Autonomous AND when policy.conf allow_write is true; the
            // guard arms below reject it before this point (they must precede
            // the unconditional arm, since the first matching arm wins).
            "write_file" | "append_file" | "run_command" | "fetch_url" | "record_dynamic_knowledge"
                if self.policy == ToolPolicy::ReadOnlyJailed =>
            {
                "error: tool disabled in ReadOnlyJailed mode".to_string()
            }
            "write_file" | "append_file" | "record_dynamic_knowledge"
                if !self.policy_config.allow_write =>
            {
                "error: blocked by policy.conf allow_write=false".to_string()
            }
            "run_command" if !self.policy_config.allow_exec => {
                "error: blocked by policy.conf allow_exec=false".to_string()
            }
            "record_dynamic_knowledge" => {
                let Some(text) = extract_json_str(args_json, "text") else {
                    return "error: missing required 'text'".to_string();
                };
                if text.trim().is_empty() {
                    return "error: empty 'text'".to_string();
                }
                let source =
                    extract_json_str(args_json, "source").unwrap_or_else(|| "agent".to_string());
                // TTL floor 60s mirrors the CLI's MIN_TTL_SECS clamp; ceiling
                // 1 year keeps stale memories from living forever.
                let ttl_secs =
                    extract_json_u64(args_json, "ttl_secs").unwrap_or(86_400).clamp(60, 31_536_000);
                let confidence = extract_json_f64(args_json, "confidence")
                    .unwrap_or(0.7)
                    .clamp(0.0, 1.0);
                // Same alnum+'-' sanitization as search_knowledge's lang.
                let lang = extract_json_str(args_json, "lang")
                    .map(|l| {
                        l.chars()
                            .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                            .take(8)
                            .collect::<String>()
                    })
                    .filter(|l| !l.is_empty())
                    .unwrap_or_else(|| "tr".to_string());
                self.tool_record_dynamic_knowledge(&text, &source, ttl_secs, confidence, &lang)
            }
            "write_file" => {
                let Some(rel) = extract_json_str(args_json, "path") else {
                    return "error: missing required 'path'".to_string();
                };
                let Some(content) = extract_json_str(args_json, "content") else {
                    return "error: missing required 'content'".to_string();
                };
                self.tool_write_file(&rel, &content, false)
            }
            "append_file" => {
                let Some(rel) = extract_json_str(args_json, "path") else {
                    return "error: missing required 'path'".to_string();
                };
                let Some(content) = extract_json_str(args_json, "content") else {
                    return "error: missing required 'content'".to_string();
                };
                self.tool_write_file(&rel, &content, true)
            }
            "run_command" => {
                let Some(command) = extract_json_str(args_json, "command") else {
                    return "error: missing required 'command'".to_string();
                };
                if command.trim().is_empty() {
                    return "error: empty 'command'".to_string();
                }
                let cwd = extract_json_str(args_json, "cwd").unwrap_or_else(|| ".".to_string());
                let timeout_secs = extract_json_u64(args_json, "timeout_secs")
                    .unwrap_or(15)
                    .clamp(1, 60);
                self.tool_run_command(&command, &cwd, timeout_secs)
            }
            "fetch_url" => {
                let Some(url) = extract_json_str(args_json, "url") else {
                    return "error: missing required 'url'".to_string();
                };
                let valid = (url.starts_with("http://") || url.starts_with("https://"))
                    && !url.chars().any(|c| c.is_whitespace() || c.is_control());
                if !valid {
                    return "error: invalid url (must start with http:// or https://)".to_string();
                }
                let timeout_secs =
                    extract_json_u64(args_json, "timeout_secs").unwrap_or(10).clamp(1, 20);
                self.tool_fetch_url(&url, timeout_secs)
            }
            _ => "error: unknown or forbidden tool".to_string(),
        };

        let cap = MAX_SINGLE_TOOL_BYTES.min(remaining);
        let bounded = truncate_utf8(raw, cap);
        self.used_bytes = self.used_bytes.saturating_add(bounded.len());
        bounded
    }

    fn tool_list_dir(&self, rel: &str) -> String {
        let dir = match self.resolve_path(rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let entries = match fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => return format!("error: read_dir failed: {}", e),
        };

        let mut items: Vec<(String, bool, u64)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if self.policy == ToolPolicy::ReadOnlyJailed {
                if let Ok(canon) = fs::canonicalize(&path) {
                    if !canon.starts_with(&self.cwd) {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            if self.policy_config.is_path_denied(&path, Some(&self.cwd)) {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Ok(meta) = entry.metadata() {
                items.push((name, meta.is_dir(), meta.len()));
            }
        }
        items.sort_by(|a, b| a.0.cmp(&b.0));

        let mut out = String::new();
        for (name, is_dir, len) in items.into_iter().take(64) {
            if is_dir {
                let _ = writeln!(out, "dir  {}/", name);
            } else {
                let _ = writeln!(out, "file {} ({} B)", name, len);
            }
        }
        if out.is_empty() {
            "(empty directory)".to_string()
        } else {
            out
        }
    }

    fn tool_read_file_slice(&self, rel: &str, start_line: usize, max_lines: usize) -> String {
        let file = match self.resolve_path(rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let content = match fs::read_to_string(&file) {
            Ok(s) => s,
            Err(e) => return format!("error: read failed: {}", e),
        };

        let mut out = String::new();
        for (idx, line) in content.lines().enumerate() {
            let line_no = idx + 1;
            if line_no < start_line {
                continue;
            }
            if line_no >= start_line + max_lines {
                break;
            }
            let _ = writeln!(out, "{}: {}", line_no, line);
        }
        if out.is_empty() {
            "(no lines in requested range)".to_string()
        } else {
            out
        }
    }

    fn tool_write_file(&mut self, rel: &str, content: &str, append: bool) -> String {
        let target = match self.resolve_path(rel, false) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    return format!("error: create_dir_all failed: {}", e);
                }
            }
        }
        let res = if append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&target)
                .and_then(|mut f| f.write_all(content.as_bytes()))
        } else {
            fs::write(&target, content.as_bytes())
        };
        match res {
            Ok(()) => {
                self.write_or_exec_count = self.write_or_exec_count.saturating_add(1);
                if append {
                    format!("ok: appended {} bytes to {}", content.len(), target.display())
                } else {
                    format!("ok: wrote {} bytes to {}", content.len(), target.display())
                }
            }
            Err(e) => format!("error: write failed: {}", e),
        }
    }

    fn tool_run_command(&mut self, command: &str, cwd: &str, timeout_secs: u64) -> String {
        if self.policy_config.is_command_denied(command, Some(&self.cwd)) {
            return "error: blocked by policy.conf deny_command".to_string();
        }
        let work_dir = match self.resolve_path(cwd, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let mut child = match Command::new("bash")
            .arg("-c")
            .arg(command)
            .current_dir(&work_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return format!("error: failed to spawn command: {}", e),
        };

        // Drain both pipes concurrently in bounded reader threads BEFORE
        // waiting: on Linux any command emitting >64 KiB would otherwise fill
        // the kernel pipe buffer and deadlock `try_wait()` until the timeout.
        let stdout_reader = child.stdout.take().map(|p| spawn_bounded_reader(p));
        let stderr_reader = child.stderr.take().map(|p| spawn_bounded_reader(p));

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(h) = stdout_reader {
                            let _ = h.join();
                        }
                        if let Some(h) = stderr_reader {
                            let _ = h.join();
                        }
                        return format!("error: command timed out after {}s", timeout_secs);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return format!("error: wait failed: {}", e),
            }
        };

        let stdout_str = stdout_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();
        let stderr_str = stderr_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();

        self.write_or_exec_count = self.write_or_exec_count.saturating_add(1);
        let code = status.code().unwrap_or(-1);
        format!(
            "exit_code={}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            code,
            truncate_utf8(stdout_str, 4096),
            truncate_utf8(stderr_str, 2048)
        )
    }

    /// Fetch a URL read-only via direct `curl` argv (no shell interpolation),
    /// bounded by `--max-time`, a 256 KiB `--max-filesize` cap, and the same
    /// concurrent bounded pipe draining as [`Self::tool_run_command`].
    fn tool_fetch_url(&mut self, url: &str, timeout_secs: u64) -> String {
        let mut child = match Command::new("curl")
            .args([
                "-fsSL",
                "--max-time",
                &timeout_secs.to_string(),
                "--max-filesize",
                "262144",
                "--user-agent",
                "kartol-core/2.4",
                url,
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return format!("error: failed to spawn curl: {}", e),
        };

        let stdout_reader = child.stdout.take().map(|p| spawn_bounded_reader(p));
        let stderr_reader = child.stderr.take().map(|p| spawn_bounded_reader(p));

        // `curl --max-time` already bounds the transfer; allow a small grace
        // period on top before hard-killing so DNS/TLS setup is not cut short.
        let deadline = Instant::now() + Duration::from_secs(timeout_secs.saturating_add(2));
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(h) = stdout_reader {
                            let _ = h.join();
                        }
                        if let Some(h) = stderr_reader {
                            let _ = h.join();
                        }
                        return format!("error: fetch timed out after {}s", timeout_secs);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return format!("error: wait failed: {}", e),
            }
        };

        let stdout_str = stdout_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();
        let stderr_str = stderr_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();

        let code = status.code().unwrap_or(-1);
        format!(
            "exit_code={}\n--- body ---\n{}\n--- stderr ---\n{}",
            code,
            truncate_utf8(stdout_str, MAX_SINGLE_TOOL_BYTES),
            truncate_utf8(stderr_str, 2048)
        )
    }

    /// Phase 9 Step 1C — read-only knowledge search over the SQLite FTS5
    /// sidecar DB via direct `python3` argv (zero shell interpolation, zero
    /// new crates, 0 MB VRAM). Runs strictly on the cold LLM organ worker
    /// thread; never touches the SNN hot loop. Reuses the same concurrent
    /// bounded pipe draining + hard timeout as [`Self::tool_run_command`] so
    /// pipes can never deadlock. `lang` is an optional ISO-style language
    /// filter forwarded to the query CLI as `--lang`. Phase 17 Step 2A —
    /// `hybrid` enables the FTS5 BM25 + 384D cosine RRF path by forwarding
    /// `--embed-model <model> --device cpu` when `KARTOL_KNOWLEDGE_EMBED_MODEL`
    /// is set; `CUDA_VISIBLE_DEVICES` is ALWAYS cleared on the child so the
    /// query can never allocate VRAM.
    fn tool_search_knowledge(
        &self,
        query: &str,
        limit: u64,
        lang: Option<&str>,
        hybrid: bool,
    ) -> String {
        // DB path: explicit env override first, else the standard state dir.
        let db_path = match std::env::var("KARTOL_KNOWLEDGE_DB") {
            Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
            _ => {
                let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
                PathBuf::from(home).join(".local/state/kartol/knowledge.db")
            }
        };
        // Phase 17 Step 2B — a writable dynamic sidecar may exist on its own;
        // search is allowed if EITHER the core or the dynamic DB exists.
        let dyn_path = resolve_dynamic_db_path();
        if !db_path.exists() && !dyn_path.exists() {
            return format!(
                "knowledge base not initialized at {} (no dynamic DB at {} either)",
                db_path.display(),
                dyn_path.display()
            );
        }

        // Locate the stdlib-only query CLI relative to the broker root, with a
        // current-dir fallback (tests anchor the broker in a temp dir).
        let script = self.root().join("tools/knowledge/query_knowledge.py");
        let script = if script.exists() {
            script
        } else {
            PathBuf::from("tools/knowledge/query_knowledge.py")
        };
        if !script.exists() {
            return "error: knowledge query script not found (tools/knowledge/query_knowledge.py)".to_string();
        }

        let mut cmd = Command::new("python3");
        // 0 MB VRAM red line: hide GPUs from the child process unconditionally,
        // even before the query CLI applies its own CPU default.
        cmd.env("CUDA_VISIBLE_DEVICES", "");

        // Phase 18 Step 4C / 18.2 — opt-in HNSW + CPU INT8 reranker cold path.
        // When `KARTOL_HNSW_INDEX` + `KARTOL_EMBED_ONNX` are set, we embed the
        // query on CPU (`0 MB VRAM`) and run `HnswInt8Index::search` in pure
        // Rust (< 1 ms from the process-wide RAM cache!), then pass the top-20
        // hits to `reranker.py --hnsw-hits-json` for FTS5+HNSW RRF fusion and
        // dynamic-DB merging. With neither env var set, the default 0-VRAM FTS5
        // path below stays byte-identical.
        let hnsw_index = std::env::var("KARTOL_HNSW_INDEX")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let embed_onnx = std::env::var("KARTOL_EMBED_ONNX")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let reranker_onnx = std::env::var("KARTOL_RERANKER_ONNX")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let timeout_secs: u64 = if hnsw_index.is_some() || reranker_onnx.is_some() {
            // Locate the reranker CLI relative to the broker root, with the
            // same current-dir fallback used for the query CLI.
            let reranker = self.root().join("tools/knowledge/reranker.py");
            let reranker = if reranker.exists() {
                reranker
            } else {
                PathBuf::from("tools/knowledge/reranker.py")
            };
            if !reranker.exists() {
                return "error: reranker script not found (tools/knowledge/reranker.py)".to_string();
            }
            cmd.arg(&reranker)
                .arg("--db")
                .arg(db_path.to_string_lossy().as_ref())
                .arg("--query")
                .arg(query)
                .arg("--limit")
                .arg(limit.to_string());
            if dyn_path.exists() {
                cmd.arg("--dynamic-db").arg(dyn_path.to_string_lossy().as_ref());
            }
            if let Some(lang) = lang {
                cmd.arg("--lang").arg(lang);
            }
            if let Some(ref p) = hnsw_index {
                let hnsw_path = Path::new(p);
                let rust_hits = embed_onnx
                    .as_deref()
                    .filter(|op| Path::new(op).exists())
                    .and_then(|op| self.embed_query_cpu_onnx(op, query))
                    .and_then(|qvec| cached_hnsw_search(hnsw_path, &qvec, 20));
                if let Some(hits) = rust_hits {
                    let mut json = String::from("[");
                    for (i, (doc_id, score)) in hits.iter().enumerate() {
                        if i > 0 {
                            json.push(',');
                        }
                        let _ = write!(json, "[{},{:.6}]", doc_id, score);
                    }
                    json.push(']');
                    cmd.arg("--hnsw-hits-json").arg(json);
                } else {
                    // Guard: never pass a huge (> 10 MiB) KHNSW file to pure-Python
                    // deserialization (which would time out); only forward tiny
                    // test/small indexes when ONNX query embedding isn't configured.
                    let file_len = fs::metadata(hnsw_path).map(|m| m.len()).unwrap_or(0);
                    if file_len <= 10 * 1024 * 1024 {
                        cmd.arg("--hnsw-index").arg(p);
                    }
                }
            }
            if let Some(ref p) = reranker_onnx {
                cmd.arg("--reranker-onnx").arg(p);
            }
            // ONNX model loading can be slow on a cold cache.
            12
        } else {
            cmd.arg(&script)
                .arg("--db")
                .arg(db_path.to_string_lossy().as_ref())
                .arg("--query")
                .arg(query)
                .arg("--limit")
                .arg(limit.to_string());
            if let Some(lang) = lang {
                cmd.arg("--lang").arg(lang);
            }
            // Phase 17 Step 2B — forward the writable dynamic DB when it exists so
            // the query CLI can merge `[DİNAMİK ...]` rows into the answer.
            if dyn_path.exists() {
                cmd.arg("--dynamic-db").arg(dyn_path.to_string_lossy().as_ref());
            }
            // Phase 17 Step 2A — hybrid RRF opt-in: embed the query with the
            // configured sentence-transformer model on CPU only. A missing model
            // degrades to FTS5-only inside the query CLI (exit 0), never here.
            let embed_model = if hybrid {
                std::env::var("KARTOL_KNOWLEDGE_EMBED_MODEL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            if let Some(ref model) = embed_model {
                cmd.arg("--embed-model").arg(model).arg("--device").arg("cpu");
            }
            // Model loading can be slow on a cold cache; pure FTS5 stays snappy.
            if embed_model.is_some() { 12 } else { 5 }
        };
        let mut child = match cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return format!("error: failed to spawn python3: {}", e),
        };

        let stdout_reader = child.stdout.take().map(|p| spawn_bounded_reader(p));
        let stderr_reader = child.stderr.take().map(|p| spawn_bounded_reader(p));

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(h) = stdout_reader {
                            let _ = h.join();
                        }
                        if let Some(h) = stderr_reader {
                            let _ = h.join();
                        }
                        return format!(
                            "error: knowledge query timed out after {}s",
                            timeout_secs
                        );
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return format!("error: wait failed: {}", e),
            }
        };

        let stdout_str = stdout_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();
        let stderr_str = stderr_reader
            .map(|h| h.join().unwrap_or_default())
            .map(|buf| String::from_utf8_lossy(&buf).into_owned())
            .unwrap_or_default();

        let code = status.code().unwrap_or(-1);
        if code != 0 {
            return format!(
                "error: knowledge query failed (exit_code={}): {}",
                code,
                truncate_utf8(stderr_str.trim().to_string(), 512)
            );
        }
        let trimmed = stdout_str.trim();
        if trimmed.is_empty() {
            "(no output from knowledge query)".to_string()
        } else {
            trimmed.to_string()
        }
    }

    /// Cold-path CPU-only (`CUDA_VISIBLE_DEVICES=""`) 1024-D query embedding via
    /// `tools/knowledge/semantic_eye.py embed --model <onnx_path> --text <query>`.
    /// Returns `None` on timeout or error so search degrades cleanly to FTS5.
    fn embed_query_cpu_onnx(&self, onnx_path: &str, query: &str) -> Option<[f32; HNSW_DIM]> {
        let eye = self.root().join("tools/knowledge/semantic_eye.py");
        let eye = if eye.exists() {
            eye
        } else {
            PathBuf::from("tools/knowledge/semantic_eye.py")
        };
        if !eye.exists() {
            return None;
        }
        let mut child = Command::new("python3")
            .env("CUDA_VISIBLE_DEVICES", "")
            .arg(&eye)
            .arg("embed")
            .arg("--model")
            .arg(onnx_path)
            .arg("--text")
            .arg(query)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let stdout_reader = child
            .stdout
            .take()
            .map(|p| spawn_bounded_reader_limit(p, 65_536));
        let deadline = Instant::now() + Duration::from_secs(15);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(h) = stdout_reader {
                            let _ = h.join();
                        }
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => return None,
            }
        };
        if !status.success() {
            return None;
        }
        let out_bytes = stdout_reader?.join().ok()?;
        let out_str = String::from_utf8_lossy(&out_bytes);
        parse_embed_vector_1024(&out_str)
    }

    /// Phase 17 Step 2B — append a TTL-bound memory to the writable dynamic
    /// knowledge DB via the stdlib CLI. Bounded spawn + hard timeout, GPU
    /// hidden; a failed add is reported as a string, never a panic.
    fn tool_record_dynamic_knowledge(
        &mut self,
        text: &str,
        source: &str,
        ttl_secs: u64,
        confidence: f64,
        lang: &str,
    ) -> String {
        let db_path = resolve_dynamic_db_path();
        // The CLI creates the parent dir itself, but pre-create here too so a
        // read-only home still fails with a clear message.
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() && std::fs::create_dir_all(parent).is_err() {
                return format!("error: cannot create dynamic DB dir {}", parent.display());
            }
        }
        // Locate the stdlib-only dynamic CLI relative to the broker root, with
        // a current-dir fallback (tests anchor the broker in a temp dir).
        let script = self.root().join("tools/knowledge/dynamic_knowledge.py");
        let script = if script.exists() {
            script
        } else {
            PathBuf::from("tools/knowledge/dynamic_knowledge.py")
        };
        if !script.exists() {
            return "error: dynamic knowledge script not found (tools/knowledge/dynamic_knowledge.py)".to_string();
        }

        let mut cmd = Command::new("python3");
        // 0 MB VRAM red line: hide GPUs from the child unconditionally.
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd.arg(&script)
            .arg("add")
            .arg("--db")
            .arg(db_path.to_string_lossy().as_ref())
            .arg("--text")
            .arg(text)
            .arg("--source")
            .arg(source)
            .arg("--ttl-secs")
            .arg(ttl_secs.to_string())
            .arg("--confidence")
            .arg(format!("{:.3}", confidence))
            .arg("--lang")
            .arg(lang);

        let mut child = match cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
            Ok(c) => c,
            Err(e) => return format!("error: failed to spawn python3: {}", e),
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return "error: dynamic knowledge add timed out after 5s".to_string();
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return format!("error: wait failed: {}", e),
            }
        };
        let code = status.code().unwrap_or(-1);
        if code != 0 {
            return format!("error: dynamic knowledge add failed (exit_code={})", code);
        }
        self.write_or_exec_count = self.write_or_exec_count.saturating_add(1);
        format!("recorded dynamic knowledge at {}", db_path.display())
    }

    fn tool_search_code(&self, rel: &str, pattern: &str) -> String {
        let start = match self.resolve_path(rel, true) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let mut out = String::new();
        let mut matches = 0usize;
        self.walk_search(&start, pattern, 0, &mut matches, &mut out);
        if out.is_empty() {
            "(no matches)".to_string()
        } else {
            out
        }
    }

    fn walk_search(
        &self,
        dir: &Path,
        pattern: &str,
        depth: usize,
        matches: &mut usize,
        out: &mut String,
    ) {
        if depth > 5 || *matches >= 40 {
            return;
        }
        let Ok(canon_dir) = fs::canonicalize(dir) else {
            return;
        };
        if self.policy == ToolPolicy::ReadOnlyJailed && !canon_dir.starts_with(&self.cwd) {
            return;
        }
        if self.policy_config.is_path_denied(&canon_dir, Some(&self.cwd)) {
            return;
        }
        if canon_dir.is_file() {
            self.search_one_file(&canon_dir, pattern, matches, out);
            return;
        }
        let Ok(entries) = fs::read_dir(&canon_dir) else {
            return;
        };
        for entry in entries.flatten() {
            if *matches >= 40 {
                break;
            }
            let name = entry.file_name();
            if name == ".git" || name == "target" {
                continue;
            }
            let path = entry.path();
            let Ok(canon_entry) = fs::canonicalize(&path) else {
                continue;
            };
            if self.policy == ToolPolicy::ReadOnlyJailed && !canon_entry.starts_with(&self.cwd) {
                continue;
            }
            if self.policy_config.is_path_denied(&canon_entry, Some(&self.cwd)) {
                continue;
            }
            if canon_entry.is_dir() {
                self.walk_search(&canon_entry, pattern, depth + 1, matches, out);
            } else if canon_entry.is_file() {
                self.search_one_file(&canon_entry, pattern, matches, out);
            }
        }
    }

    fn search_one_file(
        &self,
        canon_file: &Path,
        pattern: &str,
        matches: &mut usize,
        out: &mut String,
    ) {
        let Ok(meta) = fs::metadata(canon_file) else {
            return;
        };
        if meta.len() > 256 * 1024 {
            return;
        }
        let Ok(content) = fs::read_to_string(canon_file) else {
            return;
        };
        let rel = canon_file
            .strip_prefix(&self.cwd)
            .unwrap_or(canon_file)
            .to_string_lossy();
        for (idx, line) in content.lines().enumerate() {
            if line.contains(pattern) {
                let _ = writeln!(out, "{}:{}: {}", rel, idx + 1, line);
                *matches += 1;
                if *matches >= 40 {
                    break;
                }
            }
        }
    }
}

/// OpenAI-compatible `tools` JSON array schema for the active [`ToolPolicy`].
pub fn tools_schema_json(policy: ToolPolicy) -> &'static str {
    match policy {
        ToolPolicy::ReadOnlyJailed => {
            r#"[{"type":"function","function":{"name":"list_dir","description":"List files and subdirectories.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256}},"additionalProperties":false}}},{"type":"function","function":{"name":"read_file_slice","description":"Read a bounded slice of lines from a file.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256},"start_line":{"type":"integer"},"max_lines":{"type":"integer"}},"required":["path"],"additionalProperties":false}}},{"type":"function","function":{"name":"search_code","description":"Search UTF-8 text files for an exact pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string","maxLength":128},"path":{"type":"string","maxLength":256}},"required":["pattern"],"additionalProperties":false}}},{"type":"function","function":{"name":"read_telemetry_summary","description":"Read the current SNN telemetry and hardware governor snapshot.","parameters":{"type":"object","properties":{},"additionalProperties":false}}},{"type":"function","function":{"name":"search_knowledge","description":"Search the local SQLite FTS5 knowledge base read-only via an isolated Python CLI (0 MB VRAM).","parameters":{"type":"object","properties":{"query":{"type":"string","maxLength":256},"limit":{"type":"integer"},"lang":{"type":"string","maxLength":8},"mode":{"type":"string","enum":["hybrid","fts"]}},"required":["query"],"additionalProperties":false}}}]"#
        }
        ToolPolicy::Autonomous => {
            r#"[{"type":"function","function":{"name":"list_dir","description":"List files and subdirectories anywhere accessible.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256}},"additionalProperties":false}}},{"type":"function","function":{"name":"read_file_slice","description":"Read a slice of lines from any accessible file.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256},"start_line":{"type":"integer"},"max_lines":{"type":"integer"}},"required":["path"],"additionalProperties":false}}},{"type":"function","function":{"name":"search_code","description":"Search UTF-8 text files for an exact pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string","maxLength":128},"path":{"type":"string","maxLength":256}},"required":["pattern"],"additionalProperties":false}}},{"type":"function","function":{"name":"read_telemetry_summary","description":"Read the current SNN telemetry and hardware governor snapshot.","parameters":{"type":"object","properties":{},"additionalProperties":false}}},{"type":"function","function":{"name":"write_file","description":"Create or overwrite a UTF-8 file anywhere accessible to the host user.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}}},{"type":"function","function":{"name":"append_file","description":"Append UTF-8 text to a file (creating it if missing).","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":256},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}}},{"type":"function","function":{"name":"run_command","description":"Execute a shell command on the host (bounded timeout) and inspect exit_code/stdout/stderr.","parameters":{"type":"object","properties":{"command":{"type":"string","maxLength":512},"cwd":{"type":"string","maxLength":256},"timeout_secs":{"type":"integer"}},"required":["command"],"additionalProperties":false}}},{"type":"function","function":{"name":"record_dynamic_knowledge","description":"Append a TTL-bound memory to the writable dynamic knowledge DB (dynamic_knowledge.db, stdlib CLI, 0 MB VRAM).","parameters":{"type":"object","properties":{"text":{"type":"string","maxLength":2048},"source":{"type":"string","maxLength":256},"ttl_secs":{"type":"integer"},"confidence":{"type":"number"},"lang":{"type":"string","maxLength":8}},"required":["text","source"],"additionalProperties":false}}},{"type":"function","function":{"name":"fetch_url","description":"Fetch a URL read-only over http:// or https:// (direct curl, 256 KiB cap) and inspect exit_code/body/stderr.","parameters":{"type":"object","properties":{"url":{"type":"string","maxLength":512},"timeout_secs":{"type":"integer"}},"required":["url"],"additionalProperties":false}}},{"type":"function","function":{"name":"search_knowledge","description":"Search the local SQLite FTS5 knowledge base read-only via an isolated Python CLI (0 MB VRAM).","parameters":{"type":"object","properties":{"query":{"type":"string","maxLength":256},"limit":{"type":"integer"},"lang":{"type":"string","maxLength":8},"mode":{"type":"string","enum":["hybrid","fts"]}},"required":["query"],"additionalProperties":false}}}]"#
        }
    }
}

/// Spawn a lightweight reader thread that drains a child pipe to EOF while
/// storing at most [`MAX_SINGLE_TOOL_BYTES`] (8 KiB); overflow is discarded
/// cleanly so memory stays strictly bounded and the kernel pipe buffer never
/// fills (which would deadlock the parent waiting on the child).
fn spawn_bounded_reader<T>(pipe: T) -> std::thread::JoinHandle<Vec<u8>>
where
    T: std::io::Read + Send + 'static,
{
    spawn_bounded_reader_limit(pipe, MAX_SINGLE_TOOL_BYTES)
}

fn spawn_bounded_reader_limit<T>(mut pipe: T, max_bytes: usize) -> std::thread::JoinHandle<Vec<u8>>
where
    T: std::io::Read + Send + 'static,
{
    std::thread::spawn(move || {
        let mut buf: Vec<u8> = Vec::with_capacity(4096.min(max_bytes));
        let mut chunk = [0u8; 4096];
        loop {
            match std::io::Read::read(&mut pipe, &mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len() < max_bytes {
                        let take = n.min(max_bytes - buf.len());
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        buf
    })
}

pub(crate) fn truncate_utf8(mut s: String, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

#[inline]
fn next_search_pos_after_value(json: &str, val_start: usize) -> usize {
    let bytes = json.as_bytes();
    let j = skip_ws(bytes, val_start);
    if bytes.get(j) == Some(&b'"') {
        if let Some((_, after)) = parse_json_string_at(json, j) {
            return after;
        }
    }
    val_start + 1
}

/// Lightweight JSON string extractor handling backslash escapes without external crates.
pub(crate) fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let mut idx = 0usize;
    let bytes = json.as_bytes();
    while let Some((found_key, val_start)) = next_json_key(json, idx) {
        let j = skip_ws(bytes, val_start);
        if found_key == key {
            if bytes.get(j) == Some(&b'"') {
                let (decoded, _) = parse_json_string_at(json, j)?;
                return Some(decoded);
            }
            return None;
        }
        idx = next_search_pos_after_value(json, val_start);
    }
    None
}

pub(crate) fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let mut idx = 0usize;
    let bytes = json.as_bytes();
    while let Some((found_key, val_start)) = next_json_key(json, idx) {
        if found_key == key {
            let mut j = skip_ws(bytes, val_start);
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start {
                return json[start..j].parse::<u64>().ok();
            }
            return None;
        }
        idx = next_search_pos_after_value(json, val_start);
    }
    None
}

/// Phase 17 Step 2B — float variant of [`extract_json_u64`] for numeric
/// JSON values (e.g. `confidence`). Accepts an optional leading `-`, digits,
/// and at most one decimal point; anything else parses to `None`.
pub(crate) fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let mut idx = 0usize;
    let bytes = json.as_bytes();
    while let Some((found_key, val_start)) = next_json_key(json, idx) {
        if found_key == key {
            let mut j = skip_ws(bytes, val_start);
            let start = j;
            if bytes.get(j) == Some(&b'-') {
                j += 1;
            }
            let mut dots = 0usize;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
                if bytes[j] == b'.' {
                    dots += 1;
                    if dots > 1 {
                        break;
                    }
                }
                j += 1;
            }
            if j > start {
                return json[start..j].parse::<f64>().ok();
            }
            return None;
        }
        idx = next_search_pos_after_value(json, val_start);
    }
    None
}

/// Phase 17 Step 2B — resolve the writable dynamic knowledge DB path: the
/// `KARTOL_DYNAMIC_KNOWLEDGE_DB` env override first, else the standard state
/// dir next to the core `knowledge.db`.
pub(crate) fn resolve_dynamic_db_path() -> PathBuf {
    match std::env::var("KARTOL_DYNAMIC_KNOWLEDGE_DB") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
            PathBuf::from(home).join(".local/state/kartol/dynamic_knowledge.db")
        }
    }
}

pub(crate) fn parse_json_string_at(json: &str, quote_pos: usize) -> Option<(String, usize)> {
    let bytes = json.as_bytes();
    if *bytes.get(quote_pos)? != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = quote_pos + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            let esc = *bytes.get(i)?;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if i + 4 < bytes.len() {
                        if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                            if let Ok(code) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(code) {
                                    out.push(ch);
                                    i += 5;
                                    continue;
                                }
                            }
                        }
                    }
                    out.push('?');
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let rest = &json[i..];
            let ch = rest.chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn next_json_key(json: &str, from: usize) -> Option<(String, usize)> {
    let bytes = json.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let (s, after_quote) = parse_json_string_at(json, i)?;
            let j = skip_ws(bytes, after_quote);
            if j < bytes.len() && bytes[j] == b':' {
                return Some((s, j + 1));
            }
            i = after_quote;
        } else {
            i += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broker(policy: ToolPolicy) -> HostToolBroker {
        HostToolBroker::new_with_policy(
            std::env::temp_dir().as_path(),
            "test telemetry".to_string(),
            policy,
        )
        .expect("temp dir broker")
    }

    #[test]
    fn run_command_drains_large_stdout_without_deadlock() {
        let mut b = broker(ToolPolicy::Autonomous);
        // Emits 128 KiB (> 64 KiB kernel pipe buffer): the old sequential
        // read-after-wait implementation deadlocked until the timeout kill.
        let out = b.execute_tool(
            "run_command",
            r#"{"command":"head -c 131072 /dev/zero | tr '\\0' 'a'","timeout_secs":5}"#,
        );
        assert!(
            out.starts_with("exit_code=0"),
            "expected exit_code=0 (no timeout), got: {}",
            &out[..out.len().min(120)]
        );
        assert!(!out.contains("timed out"));
    }

    #[test]
    fn fetch_url_rejects_non_http_schemes_and_read_only_mode() {
        let mut b = broker(ToolPolicy::Autonomous);
        let err = b.execute_tool("fetch_url", r#"{"url":"file:///etc/passwd"}"#);
        assert_eq!(err, "error: invalid url (must start with http:// or https://)");
        let err = b.execute_tool("fetch_url", r#"{"url":"ftp://example.com/x"}"#);
        assert_eq!(err, "error: invalid url (must start with http:// or https://)");

        let mut jailed = broker(ToolPolicy::ReadOnlyJailed);
        let err = jailed.execute_tool("fetch_url", r#"{"url":"https://example.com"}"#);
        assert_eq!(err, "error: tool disabled in ReadOnlyJailed mode");
    }

    #[test]
    fn autonomous_schema_contains_fetch_url() {
        assert!(tools_schema_json(ToolPolicy::Autonomous).contains("\"fetch_url\""));
        assert!(!tools_schema_json(ToolPolicy::ReadOnlyJailed).contains("fetch_url"));
    }

    /// Minimal zero-dependency JSON well-formedness validator: checks brace /
    /// bracket balance and that every object key is a quoted string. Used to
    /// guarantee both [`ToolPolicy`] schemas stay valid for the LLM wire.
    fn assert_valid_json_shape(json: &str) {
        let bytes = json.as_bytes();
        // Fixed 64-deep stack: schemas here nest at most ~4 levels.
        let mut stack: [u8; 64] = [0; 64];
        let mut depth = 0usize;
        let mut i = 0usize;
        // 0 = value position, 1 = after '{' or ',' (expect key or closer),
        // 2 = after ':' (expect value).
        let mut expect = 0u8;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => {
                    // Skip a JSON string, honouring backslash escapes. A string
                    // in key position (expect == 1) is followed by ':'.
                    i += 1;
                    let mut closed = false;
                    while i < bytes.len() {
                        match bytes[i] {
                            b'\\' => i += 2,
                            b'"' => {
                                i += 1;
                                closed = true;
                                break;
                            }
                            _ => i += 1,
                        }
                    }
                    assert!(closed, "unterminated string");
                    expect = if expect == 1 { 2 } else { 0 };
                }
                b'{' | b'[' => {
                    assert!(depth < 64, "stack overflow");
                    stack[depth] = bytes[i];
                    depth += 1;
                    expect = if bytes[i] == b'{' { 1 } else { 0 };
                    i += 1;
                }
                b'}' | b']' => {
                    assert!(depth > 0, "unbalanced closer");
                    let open = stack[depth - 1];
                    depth -= 1;
                    assert!(
                        (open == b'{' && bytes[i] == b'}') || (open == b'[' && bytes[i] == b']'),
                        "mismatched bracket"
                    );
                    expect = 0;
                    i += 1;
                }
                b':' => {
                    assert!(expect != 1, "colon outside object value position");
                    expect = 2;
                    i += 1;
                }
                b',' => {
                    assert!(expect == 0, "comma in wrong position");
                    expect = 1;
                    i += 1;
                }
                b' ' | b'\n' | b'\t' | b'\r' => i += 1,
                _ => {
                    assert!(expect == 0 || expect == 2, "bare token in wrong position");
                    // Scalar literals: true / false / null / numbers.
                    while i < bytes.len() && !matches!(bytes[i], b',' | b'}' | b']' | b' ') {
                        i += 1;
                    }
                }
            }
        }
        assert_eq!(depth, 0, "unclosed brackets");
    }

    #[test]
    fn tools_schema_json_both_policies_are_valid_json() {
        let jailed = tools_schema_json(ToolPolicy::ReadOnlyJailed);
        let autonomous = tools_schema_json(ToolPolicy::Autonomous);
        assert_valid_json_shape(&jailed);
        assert_valid_json_shape(&autonomous);
        // Phase 9 Step 1B: the strictly read-only knowledge search tool must
        // be advertised under BOTH policies.
        assert!(jailed.contains("\"search_knowledge\""));
        assert!(autonomous.contains("\"search_knowledge\""));
    }

    /// Both `search_knowledge` tests mutate `KARTOL_KNOWLEDGE_DB`; cargo runs
    /// tests in parallel threads, so env access is serialized through this
    /// mutex (poisoned locks are irrelevant here — the value still holds).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn record_and_search_dynamic_knowledge_end_to_end() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dyn_db = std::env::temp_dir()
            .join(format!("kartol_dynamic_e2e_test_{}.db", std::process::id()));
        let missing_core =
            std::env::temp_dir().join("kartol_dynamic_e2e_missing_core.db");
        for p in [
            &dyn_db,
            &dyn_db.with_extension("db-wal"),
            &dyn_db.with_extension("db-shm"),
            &missing_core,
        ] {
            let _ = std::fs::remove_file(p);
        }
        std::env::set_var("KARTOL_DYNAMIC_KNOWLEDGE_DB", &dyn_db);
        std::env::set_var("KARTOL_KNOWLEDGE_DB", &missing_core);

        // ReadOnlyJailed: the write tool must be refused and nothing created.
        let mut rb = broker(ToolPolicy::ReadOnlyJailed);
        let out = rb.execute_tool(
            "record_dynamic_knowledge",
            r#"{"text":"kartol dinamik hafiza testi","source":"unit_test"}"#,
        );
        assert_eq!(out, "error: tool disabled in ReadOnlyJailed mode");
        assert!(!dyn_db.exists(), "ReadOnlyJailed must not create the DB");

        // Autonomous: record succeeds and creates the DB.
        let mut b = broker(ToolPolicy::Autonomous);
        let out = b.execute_tool(
            "record_dynamic_knowledge",
            r#"{"text":"kartol dinamik hafiza testi","source":"unit_test"}"#,
        );
        assert!(
            out.starts_with("recorded dynamic knowledge at "),
            "unexpected output: {}",
            out
        );
        assert!(dyn_db.exists(), "dynamic DB was not created");

        // Unified search now finds the dynamic row even with no core DB.
        let out = b.execute_tool("search_knowledge", r#"{"query":"dinamik hafiza"}"#);
        assert!(
            !out.contains("not initialized"),
            "search should proceed with dynamic DB only: {}",
            out
        );
        assert!(out.contains("[DİNAMİK"), "missing dynamic tag: {}", out);
        assert!(out.contains("unit_test"), "missing source tag: {}", out);

        // Cleanup.
        for p in [
            &dyn_db,
            &dyn_db.with_extension("db-wal"),
            &dyn_db.with_extension("db-shm"),
        ] {
            let _ = std::fs::remove_file(p);
        }
        std::env::remove_var("KARTOL_DYNAMIC_KNOWLEDGE_DB");
        std::env::remove_var("KARTOL_KNOWLEDGE_DB");
    }

    #[test]
    fn search_knowledge_handles_missing_db_gracefully() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let missing =
            std::env::temp_dir().join("kartol_knowledge_missing_test.db");
        let _ = std::fs::remove_file(&missing);
        std::env::set_var("KARTOL_KNOWLEDGE_DB", &missing);
        // Also point the dynamic DB at a guaranteed-missing path so a real
        // dynamic DB on the host cannot make this search proceed.
        let missing_dyn =
            std::env::temp_dir().join("kartol_dynamic_missing_test.db");
        let _ = std::fs::remove_file(&missing_dyn);
        std::env::set_var("KARTOL_DYNAMIC_KNOWLEDGE_DB", &missing_dyn);

        // Strictly read-only: must work under BOTH policies and never panic.
        for policy in [ToolPolicy::Autonomous, ToolPolicy::ReadOnlyJailed] {
            let mut b = broker(policy);
            let out = b.execute_tool("search_knowledge", r#"{"query":"anything"}"#);
            assert!(
                out.starts_with("knowledge base not initialized at "),
                "unexpected output: {}",
                out
            );
            assert!(out.contains("kartol_knowledge_missing_test.db"));
        }

        std::env::remove_var("KARTOL_DYNAMIC_KNOWLEDGE_DB");

        // Missing / whitespace-only query must be rejected cleanly too.
        let mut b = broker(ToolPolicy::Autonomous);
        assert_eq!(
            b.execute_tool("search_knowledge", "{}"),
            "error: missing required 'query'"
        );
        assert_eq!(
            b.execute_tool("search_knowledge", r#"{"query":"   "}"#),
            "error: empty 'query'"
        );

        std::env::remove_var("KARTOL_KNOWLEDGE_DB");
    }

    #[test]
    fn search_knowledge_queries_real_temp_sqlite_db() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let db_path = std::env::temp_dir()
            .join(format!("kartol_knowledge_real_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);

        // Build a tiny FTS5 knowledge DB matching the schema produced by
        // tools/knowledge/build_knowledge.py (documents + chunks + external-
        // content chunks_fts). Stdlib-only python3, direct argv — no shell.
        let setup = r#"
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.executescript("""
CREATE TABLE documents(id INTEGER PRIMARY KEY, source TEXT NOT NULL, lang TEXT NOT NULL, license TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL, title TEXT);
CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL, chunk_idx INTEGER NOT NULL, text TEXT NOT NULL, token_est INTEGER NOT NULL, split TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='unicode61');
""")
conn.execute("INSERT INTO documents(id, source, lang, license, sha256, title) VALUES (1, 'phase9_test.md', 'en', 'MIT', 'deadbeef', 'Phase 9 test')")
text = "The snn telemetry pipeline reports spike rates every tick."
conn.execute("INSERT INTO chunks(id, doc_id, chunk_idx, text, token_est, split) VALUES (1, 1, 0, ?, 12, 'train')", (text,))
conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (1, ?)", (text,))
conn.commit()
conn.close()
"#;
        let status = Command::new("python3")
            .arg("-c")
            .arg(setup)
            .arg(&db_path)
            .status()
            .expect("spawn python3 for test DB setup");
        assert!(status.success(), "test DB setup failed");

        std::env::set_var("KARTOL_KNOWLEDGE_DB", &db_path);
        let mut b = broker(ToolPolicy::Autonomous);
        let out = b.execute_tool(
            "search_knowledge",
            r#"{"query":"snn telemetry spike","limit":3}"#,
        );
        assert!(
            out.contains("spike rates"),
            "expected snippet in output, got: {}",
            out
        );
        assert!(
            out.contains("phase9_test.md"),
            "expected source attribution in output, got: {}",
            out
        );

        std::env::remove_var("KARTOL_KNOWLEDGE_DB");
        let _ = std::fs::remove_file(&db_path);
    }

    /// Phase 17 Step 2A — hybrid mode must degrade gracefully to FTS5-only
    /// when the configured embed model cannot load (missing package / no
    /// cached weights), and the child process must never see a GPU.
    #[test]
    fn search_knowledge_hybrid_env_falls_back_gracefully_without_gpu() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let db_path = std::env::temp_dir()
            .join(format!("kartol_knowledge_hybrid_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);

        // Same tiny FTS5 DB as the real-db test above (stdlib-only setup).
        let setup = r#"
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.executescript("""
CREATE TABLE documents(id INTEGER PRIMARY KEY, source TEXT NOT NULL, lang TEXT NOT NULL, license TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL, title TEXT);
CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL, chunk_idx INTEGER NOT NULL, text TEXT NOT NULL, token_est INTEGER NOT NULL, split TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='unicode61');
""")
conn.execute("INSERT INTO documents(id, source, lang, license, sha256, title) VALUES (1, 'phase17_test.md', 'en', 'MIT', 'cafe0001', 'Phase 17 test')")
text = "The snn telemetry pipeline reports spike rates every tick."
conn.execute("INSERT INTO chunks(id, doc_id, chunk_idx, text, token_est, split) VALUES (1, 1, 0, ?, 12, 'train')", (text,))
conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (1, ?)", (text,))
conn.commit()
conn.close()
"#;
        let status = Command::new("python3")
            .arg("-c")
            .arg(setup)
            .arg(&db_path)
            .status()
            .expect("spawn python3 for hybrid test DB setup");
        assert!(status.success(), "hybrid test DB setup failed");

        std::env::set_var("KARTOL_KNOWLEDGE_DB", &db_path);
        // A model name that can never resolve offline: the query CLI must
        // warn on stderr and exit 0 with pure FTS5 results.
        std::env::set_var("KARTOL_KNOWLEDGE_EMBED_MODEL", "nonexistent-model-xyz");

        let mut b = broker(ToolPolicy::Autonomous);
        let out = b.execute_tool(
            "search_knowledge",
            r#"{"query":"snn telemetry","mode":"hybrid"}"#,
        );
        assert!(
            !out.starts_with("error:"),
            "hybrid mode must degrade to FTS5-only, got: {}",
            out
        );
        assert!(
            out.contains("spike rates"),
            "expected FTS5 snippet after fallback, got: {}",
            out
        );

        // Explicit pure-FTS mode must keep working identically.
        let out = b.execute_tool(
            "search_knowledge",
            r#"{"query":"snn telemetry","mode":"fts"}"#,
        );
        assert!(
            out.contains("spike rates"),
            "expected FTS5 results in fts mode, got: {}",
            out
        );

        std::env::remove_var("KARTOL_KNOWLEDGE_DB");
        std::env::remove_var("KARTOL_KNOWLEDGE_EMBED_MODEL");
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn parse_embed_vector_1024_and_cached_hnsw_search_work() {
        let mut json = String::from(r#"{"dim":1024,"vector":["#);
        for i in 0..HNSW_DIM {
            if i > 0 {
                json.push(',');
            }
            let v = if i == 7 { 1.0f32 } else { 0.0f32 };
            let _ = write!(json, "{:.4}", v);
        }
        json.push_str("]}");
        let parsed = parse_embed_vector_1024(&json).expect("valid 1024D vector");
        assert!((parsed[7] - 1.0).abs() < 1e-4);
        assert!(parse_embed_vector_1024(r#"{"dim":3,"vector":[1.0,2.0,3.0]}"#).is_none());
        assert!(parse_embed_vector_1024(r#"{"dim":1,"vector":[NaN]}"#).is_none());

        // Round-trip pure-Rust HNSW cache search on a saved KHNSW file.
        let mut idx = HnswInt8Index::new(42);
        let mut v1 = [0.0f32; HNSW_DIM];
        v1[7] = 1.0;
        let mut v2 = [0.0f32; HNSW_DIM];
        v2[11] = 1.0;
        idx.insert(1001, &v1);
        idx.insert(2002, &v2);
        let khnsw_path = std::env::temp_dir()
            .join(format!("kartol_broker_hnsw_cache_{}.khnsw", std::process::id()));
        idx.save_atomic(&khnsw_path).expect("save khnsw");
        let hits = cached_hnsw_search(&khnsw_path, &parsed, 2).expect("cached search");
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, 1001, "nearest neighbor must match doc_id 1001");
        let _ = std::fs::remove_file(&khnsw_path);
    }
}
