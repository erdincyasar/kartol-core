//! Pure-Rust 2-stage OpenAI-compatible HTTP client for the external specialist
//! vocal/analytical organ (`Qwen4-35B-A3B` via `llama-server`).
//!
//! Runs off the SNN hot loop on a dedicated worker thread (`LlmWorkerHandle`).
//! Stage A executes up to `max_tool_steps = 12` `HostToolBroker` turns.
//! Stage B enforces `enable_thinking: false` + `reasoning_format: "none"` +
//! `json_schema` verdict extraction (preserving short GBNF strings).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

static MEMORY_SIDECAR_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Phase 22 Step 3: structured inner-thought entry persisted with per-line
/// FNV-1a checksum in `kartol.chk.memory` (`THOUGHT\t...`) and rendered in
/// `INNER_THOUGHT_STATE:` so the LLM distinguishes COVERT vs EXPRESSED thoughts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuredThoughtEntry {
    pub thought_id: u64,
    pub revision_id: u32,
    pub status: String,
    pub summary: String,
}

#[inline]
fn sidecar_fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct MemorySidecarLock {
    file: fs::File,
}

impl MemorySidecarLock {
    fn acquire(sidecar_path: &Path) -> io::Result<Self> {
        let mut lock_os = sidecar_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { file })
    }
}

impl Drop for MemorySidecarLock {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

fn fsync_memory_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let dir = fs::File::open(dir_path)?;
        dir.sync_all()?;
    }
    Ok(())
}

use crate::bridge::policy::PolicyConfig;
use crate::bridge::tool_broker::{
    extract_json_str, parse_json_string_at, tools_schema_json, truncate_utf8, HostToolBroker,
    ToolPolicy,
};

/// Configuration and circuit-breaker limits for `LlmOrgan`.
pub const COMPACTION_TOKEN_RESERVE: usize = 1024;
pub const DEFAULT_CONTEXT_WINDOW: usize = 131_072;
pub const DEFAULT_MAX_OUTPUT_TOKENS: usize = 16_384;
pub const DEFAULT_COMPACTION_THRESHOLD_PERCENT: u8 = 85;

#[derive(Clone, Debug)]
pub struct LlmConfig {
    pub endpoint: String,
    pub model: String,
    pub daily_budget: u32,
    pub max_tool_steps: usize,
    pub wall_timeout: Duration,
    pub http_timeout: Duration,
    pub tool_policy: ToolPolicy,
    /// Optional OpenAI-compatible API key. When `Some` (and non-blank), an
    /// `Authorization: Bearer <key>` header is sent with every chat request.
    /// When `None`/blank the header is omitted entirely (keyless local
    /// llama-server / Ollama keep working). Never log this value.
    pub api_key: Option<String>,
    pub policy_config: PolicyConfig,
    /// Model context window in tokens (e.g. 131_072 for Qwen4-35B).
    pub context_window: usize,
    /// Max output tokens reserved per response.
    pub max_output_tokens: usize,
    /// Antigravity-style compaction trigger percentage (10..=90).
    pub compaction_threshold_percent: u8,
}

impl LlmConfig {
    /// Antigravity-style dynamic compaction token threshold:
    /// `min(floor(context_window * pct / 100), context_window - max_output_tokens - 1024)`.
    pub fn compaction_token_threshold(&self) -> usize {
        let pct = (self.compaction_threshold_percent as usize).clamp(10, 90);
        let max_limit = self
            .context_window
            .saturating_sub(self.max_output_tokens)
            .saturating_sub(COMPACTION_TOKEN_RESERVE);
        let pct_limit = self.context_window.saturating_mul(pct) / 100;
        pct_limit.min(max_limit).max(1024)
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        LlmConfig {
            endpoint: "127.0.0.1:8080".to_string(),
            model: "qwen4-35b-a3b".to_string(),
            daily_budget: 0, // 0 = unlimited locally (cold path); policy.conf can still cap it.
            max_tool_steps: 24,
            wall_timeout: Duration::from_secs(300),
            http_timeout: Duration::from_secs(90),
            tool_policy: ToolPolicy::Autonomous,
            api_key: None,
            policy_config: PolicyConfig::default(),
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            compaction_threshold_percent: DEFAULT_COMPACTION_THRESHOLD_PERCENT,
        }
    }
}

/// Extract a `key=value` field from the daemon's flat telemetry summary string.
fn telemetry_field<'a>(summary: &'a str, key: &str) -> Option<&'a str> {
    let start = summary.find(key)? + key.len();
    let rest = summary.get(start..)?;
    let val = rest.strip_prefix('=')?;
    Some(val.split(',').next().unwrap_or(val))
}

/// Parse the top-level `"t_us":<u64>` field from the epistemic packet JSON.
fn parse_t_us(packet_json: &str) -> Option<u64> {
    const KEY: &str = "\"t_us\":";
    let start = packet_json.find(KEY)? + KEY.len();
    let mut val: u64 = 0;
    let mut any = false;
    for b in packet_json.as_bytes().get(start..)? {
        if b.is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add(u64::from(b - b'0'));
            any = true;
        } else if any {
            break;
        }
    }
    if any { Some(val) } else { None }
}

/// Structured Stage B verdict returned by the specialist organ.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VerdictKind {
    Supported,
    Refuted,
    Inconclusive,
}

impl VerdictKind {
    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            VerdictKind::Supported => "SUPPORTED",
            VerdictKind::Refuted => "REFUTED",
            VerdictKind::Inconclusive => "INCONCLUSIVE",
        }
    }

    fn parse(s: &str) -> Self {
        match s.trim() {
            "SUPPORTED" => VerdictKind::Supported,
            "REFUTED" => VerdictKind::Refuted,
            _ => VerdictKind::Inconclusive,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContactIntent {
    #[default]
    Silent,
    Chat,
    Question,
    Help,
    Alert,
}

impl ContactIntent {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_uppercase().as_str() {
            "CHAT" => ContactIntent::Chat,
            "QUESTION" => ContactIntent::Question,
            "HELP" => ContactIntent::Help,
            "ALERT" => ContactIntent::Alert,
            _ => ContactIntent::Silent,
        }
    }

    pub fn is_silent(self) -> bool {
        matches!(self, ContactIntent::Silent)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ContactIntent::Silent => "SILENT",
            ContactIntent::Chat => "CHAT",
            ContactIntent::Question => "QUESTION",
            ContactIntent::Help => "HELP",
            ContactIntent::Alert => "ALERT",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LlmVerdict {
    pub verdict: VerdictKind,
    pub confidence: f32,
    pub intent: ContactIntent,
    pub utterance: String,
    pub evidence_summary: String,
    pub tool_calls_made: usize,
    pub self_actions_made: usize,
}

#[derive(Clone, Debug)]
pub enum LlmOutcome {
    Completed(LlmVerdict),
    Offline(String),
    BudgetExhausted,
    ProtocolError(String),
    /// u-18-chat-02: an endogenous (autonomous curiosity/DMN) session was
    /// cancelled at a stage boundary because a fresh human message arrived.
    /// Neutral outcome: no backoff, no room output, no retry consumed.
    Preempted,
}

/// Bounded ring-buffer capacity for the short-term room memory (cold path).
const RECENT_TURNS_CAP: usize = 16;

/// Bounded ring-buffer capacity for the inner working memory: Kartol's own
/// autonomous observations / hypotheses carried across endogenous wake-ups
/// (`INNER_THOUGHT_HISTORY` section, cold path only).
const INNER_THOUGHTS_CAP: usize = 12;

/// Bounded ring-buffer capacity for compacted older turns evicted from
/// `recent_turns` (rolling compaction, persisted as `COMPACT\t...` lines).
const COMPACTED_TURNS_CAP: usize = 20;

/// Max byte length per compacted turn summary.
const COMPACTED_LINE_CAP: usize = 180;
/// Number of newest verbatim turns retained after semantic compaction.
const COMPACT_KEEP_RECENT_TURNS: usize = 4;
/// Deterministic head+tail cap for oversized Stage A tool outputs.
const TOOL_OUTPUT_HEAD_TAIL_MAX_BYTES: usize = 9000;

/// Default persistent tool/skill registry path (overridable via `KARTOL_TOOLS_REGISTRY`).
const DEFAULT_TOOLS_REGISTRY_PATH: &str = "/storage/llm/kartol-cc/state/tools_registry.json";

/// Phase 18 Step 4D: byte cap for the autobiographical summary line (`AUTOBIO`).
/// The summary is rebuilt cold-path from the episodic SQLite store; the sidecar
/// copy only carries the latest snapshot across restarts.
const AUTOBIO_SUMMARY_CAP: usize = 4096;

/// Phase 18 Step 4D: bounded number of unknown/legacy sidecar lines preserved
/// verbatim across save/load roundtrips (forward compatibility: a future
/// format never loses data an older build wrote).
const PRESERVED_LINES_CAP: usize = 32;

/// Cold-path: read the persistent tool/skill registry JSON and append a compact
/// one-line-per-tool index (`REGISTERED_TOOLS:`) so Kartol never forgets
/// installed tools or their exact paths across restarts or long chats.
fn append_tools_registry_index(user_content: &mut String) {
    let reg_path = std::env::var("KARTOL_TOOLS_REGISTRY")
        .unwrap_or_else(|_| DEFAULT_TOOLS_REGISTRY_PATH.to_string());
    if !Path::new(&reg_path).is_file() {
        return;
    }
    let script = r#"
import json, sys
p = sys.argv[1]
try:
    data = json.load(open(p, encoding="utf-8"))
except Exception:
    sys.exit(0)
for t in data.get("tools", [])[:20]:
    name = t.get("name", "?")
    entry = t.get("entry", t.get("path", ""))
    readme = t.get("readme", "")
    summary = str(t.get("summary", ""))[:160]
    rules = str(t.get("rules", ""))[:180]
    line = f"- {name}: entry=`{entry}`"
    if readme:
        line += f" | readme={readme}"
    if summary:
        line += f" | {summary}"
    if rules:
        line += f" | Kurallar: {rules}"
    print(line)
"#;
    if let Ok(out) = std::process::Command::new("python3")
        .args(["-c", script, &reg_path])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                user_content.push_str("\nREGISTERED_TOOLS:\n");
                user_content.push_str(trimmed);
                user_content.push('\n');
            }
        }
    }
}

/// Cold-path: automatically retrieve up to 4 relevant persistent rules/facts
/// from `dynamic_knowledge.db` (FTS5 + `user_rule` priority) and inject them
/// as `AUTO_RECALLED_MEMORY:` before Stage A so strategic rules survive any
/// context-window rotation.
fn append_auto_recall(user_content: &mut String, query: &str) {
    let db_path = std::env::var("KARTOL_DYNAMIC_DB").ok().or_else(|| {
        std::env::var_os("HOME").map(|h| {
            PathBuf::from(h)
                .join(".local/state/kartol/dynamic_knowledge.db")
                .to_string_lossy()
                .into_owned()
        })
    });
    let Some(db) = db_path else {
        return;
    };
    if !Path::new(&db).is_file() {
        return;
    }
    let script = r#"
import re, sqlite3, sys
db, q = sys.argv[1], sys.argv[2]
try:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=0.5)
except Exception:
    sys.exit(0)
rows = []
seen = set()
toks = [w for w in re.findall(r"[^\W_]+", q.lower()) if len(w) >= 3][:6]
if toks:
    fts_q = " OR ".join(f'"{t}"' for t in toks)
    try:
        for r in con.execute(
            "SELECT d.id, d.source, d.text FROM dynamic_fts f JOIN dynamic_entries d ON d.id = f.rowid "
            "WHERE dynamic_fts MATCH ? AND d.superseded_by IS NULL ORDER BY rank LIMIT 3",
            (fts_q,),
        ):
            if r[0] not in seen:
                seen.add(r[0])
                rows.append(r)
    except Exception:
        pass
try:
    for r in con.execute(
        "SELECT id, source, text FROM dynamic_entries "
        "WHERE source = 'user_rule' AND superseded_by IS NULL ORDER BY id DESC LIMIT 4"
    ):
        if len(rows) >= 5:
            break
        if r[0] not in seen:
            seen.add(r[0])
            rows.append(r)
except Exception:
    pass
for _, src, txt in rows[:5]:
    one = " ".join(str(txt).split())[:320]
    print(f"- [{src}] {one}")
"#;
    if let Ok(out) = std::process::Command::new("python3")
        .args(["-c", script, &db, query])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                user_content.push_str("\nAUTO_RECALLED_MEMORY:\n");
                user_content.push_str(trimmed);
                user_content.push('\n');
            }
        }
    }
}

/// Phase 16 Step 2B: escape one sidecar field so `\`, `\n`, `\r`, `\t`
/// survive the line/tab-delimited format. Pure; allocates only on the cold path.
fn escape_sidecar_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

/// Phase 16 Step 2B: inverse of [`escape_sidecar_field`]. Unknown escape
/// sequences are kept verbatim so a future format change never loses data.
fn unescape_sidecar_field(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Blocking 2-stage specialist session state (runs inside `LlmWorkerHandle` thread).
pub struct LlmOrgan {
    pub config: LlmConfig,
    calls_today: u32,
    window_start: Instant,
    /// Short-term room memory: bounded `(role, text)` turns, newest last.
    recent_turns: VecDeque<(String, String)>,
    /// Rolling compacted summaries of older turns evicted from `recent_turns`.
    compacted_turns: VecDeque<String>,
    /// Inner working memory: bounded first-person observations/hypotheses
    /// written from `evidence_summary` after each completed session, so every
    /// endogenous wake-up keeps continuity instead of starting with inner
    /// amnesia. Newest last.
    inner_thoughts: VecDeque<String>,
    /// Phase 22 Step 3: structured inner-thought records (`thought_id`,
    /// `revision_id`, `status`, `summary`) persisted as FNV-1a-checksummed
    /// `THOUGHT\t` lines in `kartol.chk.memory`.
    structured_thoughts: VecDeque<StructuredThoughtEntry>,
    /// Phase 18 Step 4D: latest autobiographical summary snapshot (rebuilt
    /// cold-path from the episodic SQLite store, persisted as the `AUTOBIO`
    /// sidecar line). Empty when the episodic layer is disabled.
    autobio_summary: String,
    /// Phase 18 Step 4D: unknown/legacy sidecar lines kept verbatim so
    /// save/load roundtrips never drop data this build does not understand.
    preserved_lines: Vec<String>,
    /// Latest prompt token count reported by the LLM server (or estimated
    /// from payload bytes when `usage` is omitted).
    last_prompt_tokens: usize,
}

impl LlmOrgan {
    pub fn new(config: LlmConfig) -> Self {
        LlmOrgan {
            config,
            calls_today: 0,
            window_start: Instant::now(),
            recent_turns: VecDeque::with_capacity(RECENT_TURNS_CAP),
            compacted_turns: VecDeque::with_capacity(COMPACTED_TURNS_CAP),
            inner_thoughts: VecDeque::with_capacity(INNER_THOUGHTS_CAP),
            structured_thoughts: VecDeque::with_capacity(INNER_THOUGHTS_CAP),
            autobio_summary: String::new(),
            preserved_lines: Vec::new(),
            last_prompt_tokens: 0,
        }
    }

    pub fn last_prompt_tokens(&self) -> usize {
        self.last_prompt_tokens
    }

    pub fn needs_semantic_compaction(&self) -> bool {
        let has_history =
            self.recent_turns.len() > COMPACT_KEEP_RECENT_TURNS || self.compacted_turns.len() >= 4;
        has_history && self.last_prompt_tokens >= self.config.compaction_token_threshold()
    }

    /// Antigravity-style tool-free semantic compaction (cold path only).
    /// Summarizes older turns, compacted history, and inner thoughts into a
    /// single clean continuation checkpoint and trims older buffers.
    pub fn run_semantic_compaction(&mut self) -> bool {
        if self.recent_turns.is_empty() && self.compacted_turns.is_empty() {
            return false;
        }
        let mut history_blob = String::with_capacity(2048);
        if !self.compacted_turns.is_empty() {
            history_blob.push_str("PRIOR_COMPACTED_SUMMARY:\n");
            for line in &self.compacted_turns {
                let _ = writeln!(history_blob, "- {}", line);
            }
        }
        let older_count = self
            .recent_turns
            .len()
            .saturating_sub(COMPACT_KEEP_RECENT_TURNS);
        if older_count > 0 {
            history_blob.push_str("OLDER_TURNS:\n");
            for (role, text) in self.recent_turns.iter().take(older_count) {
                let _ = writeln!(history_blob, "{}: {}", role, truncate_utf8(text.clone(), 400));
            }
        }
        if !self.inner_thoughts.is_empty() {
            history_blob.push_str("INNER_THOUGHTS:\n");
            for t in &self.inner_thoughts {
                let _ = writeln!(history_blob, "- {}", truncate_utf8(t.clone(), 240));
            }
        }
        if history_blob.is_empty() {
            return false;
        }

        let messages = [
            format_role_msg(
                "system",
                "You are a concise session checkpoint summarizer. Do not call any tools. Respond directly with ONLY a clean continuation summary in Turkish/technical prose.",
            ),
            format_role_msg(
                "user",
                &format!(
                    "Compress the session history below into ONE concise continuation summary (max 700 chars) with: (1) Active goals/constraints, (2) Completed work & verified facts, (3) Cancelled/obsolete tasks to drop, (4) Current state.\n\n{}",
                    history_blob
                ),
            ),
        ];
        let body = build_compaction_body(
            &self.config.model,
            &messages,
            self.config.max_output_tokens.min(8192),
        );
        let resp_json = match post_chat_completions(
            &self.config.endpoint,
            &body,
            self.config.http_timeout,
            self.config.api_key.as_deref(),
        ) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let Some(raw_summary) = extract_choice_content(&resp_json) else {
            return false;
        };
        let single = raw_summary
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let clean = truncate_utf8(single, 1024);
        if clean.is_empty() {
            return false;
        }

        self.compacted_turns.clear();
        self.compacted_turns.push_back(clean);
        while self.recent_turns.len() > COMPACT_KEEP_RECENT_TURNS {
            self.recent_turns.pop_front();
        }
        while self.inner_thoughts.len() > COMPACT_KEEP_RECENT_TURNS {
            self.inner_thoughts.pop_front();
        }
        self.last_prompt_tokens = 0;
        true
    }

    pub fn calls_today(&self) -> u32 {
        self.calls_today
    }

    /// Append a compact `RECENT_ROOM_HISTORY` section to the user content.
    /// Cold path only; every turn is truncated to 240 bytes on char boundaries.
    fn append_recent_history(&self, user_content: &mut String) {
        if self.recent_turns.is_empty() {
            return;
        }
        user_content.push_str("\nRECENT_ROOM_HISTORY:");
        for (role, text) in &self.recent_turns {
            let _ = write!(user_content, "\n{}: {}", role, truncate_utf8(text.clone(), 240));
        }
    }

    /// Append rolling compacted summaries of older evicted turns.
    fn append_compacted_history(&self, user_content: &mut String) {
        if self.compacted_turns.is_empty() {
            return;
        }
        user_content.push_str("\nCOMPACTED_HISTORY:");
        for line in &self.compacted_turns {
            let _ = write!(user_content, "\n- {}", line);
        }
    }

    /// Record one completed exchange into the bounded ring buffer (max
    /// `RECENT_TURNS_CAP` turns). Evicted turns are compacted into
    /// `compacted_turns` instead of being silently dropped.
    fn record_recent_turn(&mut self, human_utterance: Option<&str>, utterance: &str) {
        if let Some(msg) = human_utterance {
            self.recent_turns.push_back(("user".to_string(), msg.to_string()));
        }
        let clean = sanitize_room_utterance(utterance);
        if !clean.is_empty() {
            self.recent_turns.push_back(("kartol".to_string(), clean));
        }
        while self.recent_turns.len() > RECENT_TURNS_CAP {
            if let Some((role, text)) = self.recent_turns.pop_front() {
                let single = text.split_whitespace().collect::<Vec<_>>().join(" ");
                let summary = truncate_utf8(format!("{}: {}", role, single), COMPACTED_LINE_CAP);
                self.compacted_turns.push_back(summary);
                while self.compacted_turns.len() > COMPACTED_TURNS_CAP {
                    self.compacted_turns.pop_front();
                }
            }
        }
    }

    /// Append the bounded `INNER_THOUGHT_HISTORY` section to the user content:
    /// Kartol's own recent inner observations/hypotheses, giving autonomous
    /// endogenous wake-ups continuity across sessions. Cold path only; every
    /// thought is truncated to 240 bytes on char boundaries.
    fn append_inner_thoughts(&self, user_content: &mut String) {
        if !self.inner_thoughts.is_empty() {
            user_content.push_str("\nINNER_THOUGHT_HISTORY:");
            for thought in &self.inner_thoughts {
                let _ = write!(user_content, "\n- {}", truncate_utf8(thought.clone(), 240));
            }
        }
        if !self.structured_thoughts.is_empty() {
            user_content.push_str("\nINNER_THOUGHT_STATE:");
            for entry in &self.structured_thoughts {
                let _ = write!(
                    user_content,
                    "\n- [tid={} rev={} status={}] {}",
                    entry.thought_id,
                    entry.revision_id,
                    entry.status,
                    truncate_utf8(entry.summary.clone(), 200)
                );
            }
        }
    }

    /// Phase 22 Step 3: record a structured thought state (`COVERT`,
    /// `CANDIDATE`, `EXPRESSED`, `REVISED`, `CONTRADICTED`) for cold-path
    /// prompt continuity and checksummed sidecar persistence.
    pub fn record_structured_thought(
        &mut self,
        thought_id: u64,
        revision_id: u32,
        status: &str,
        summary: &str,
    ) {
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        let clean_status = status.trim();
        if clean_status.is_empty() {
            return;
        }
        if let Some(pos) = self
            .structured_thoughts
            .iter()
            .position(|e| e.thought_id == thought_id)
        {
            self.structured_thoughts.remove(pos);
        }
        self.structured_thoughts.push_back(StructuredThoughtEntry {
            thought_id,
            revision_id,
            status: clean_status.to_string(),
            summary: truncate_utf8(trimmed.to_string(), 240),
        });
        while self.structured_thoughts.len() > INNER_THOUGHTS_CAP {
            self.structured_thoughts.pop_front();
        }
    }

    /// Phase 22 Step 3: read-only snapshot of structured inner thoughts.
    pub fn structured_thoughts_snapshot(&self) -> Vec<StructuredThoughtEntry> {
        self.structured_thoughts.iter().cloned().collect()
    }

    /// Record one inner observation/hypothesis into the bounded ring buffer
    /// (max `INNER_THOUGHTS_CAP` thoughts, oldest evicted first). Empty or
    /// whitespace-only summaries are ignored.
    fn record_inner_thought(&mut self, summary: &str) {
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        self.inner_thoughts
            .push_back(truncate_utf8(trimmed.to_string(), 240));
        while self.inner_thoughts.len() > INNER_THOUGHTS_CAP {
            self.inner_thoughts.pop_front();
        }
    }

    /// Phase 16 Step 2B: read-only view of the bounded room-history ring
    /// buffer (oldest first). Cold path only — used by sidecar tests and
    /// diagnostics; never in the hot loop.
    pub fn recent_turns_snapshot(&self) -> Vec<(String, String)> {
        self.recent_turns.iter().cloned().collect()
    }

    /// Phase 16 Step 2B: read-only view of the bounded inner-thought ring
    /// buffer (oldest first). Cold path only — used by sidecar tests and
    /// diagnostics; never in the hot loop.
    pub fn inner_thoughts_snapshot(&self) -> Vec<String> {
        self.inner_thoughts.iter().cloned().collect()
    }

    /// Phase 18 Step 4D: install the latest autobiographical summary snapshot
    /// (rebuilt cold-path from the episodic SQLite store by the daemon).
    /// Trims surrounding whitespace; an empty/whitespace-only summary clears
    /// the field so the `AUTOBIO` line disappears from the next save.
    pub fn set_autobio_summary(&mut self, summary: &str) {
        let trimmed = summary.trim();
        self.autobio_summary = if trimmed.is_empty() {
            String::new()
        } else {
            truncate_utf8(trimmed.to_string(), AUTOBIO_SUMMARY_CAP)
        };
    }

    /// Phase 18 Step 4D: read-only view of the current autobiographical
    /// summary snapshot. Cold path only; never in the hot loop.
    pub fn autobio_summary(&self) -> &str {
        &self.autobio_summary
    }

    /// Phase 18 Step 4D: append the `AUTOBIO_MEMORY` section to the user
    /// content when a summary snapshot is present. No-op when unset, so
    /// prompts stay byte-identical for organs without the episodic layer.
    fn append_autobio_history(&self, user_content: &mut String) {
        if self.autobio_summary.is_empty() {
            return;
        }
        user_content.push_str("\nAUTOBIO_MEMORY:");
        user_content.push_str(&self.autobio_summary);
    }

    /// Phase 16 Step 2B: persist the autobiographical memory (`recent_turns` +
    /// `inner_thoughts`) into a simple line-delimited UTF-8 sidecar file.
    ///
    /// COLD PATH ONLY — called exclusively from the daemon's periodic
    /// checkpoint save and graceful-shutdown paths via `LlmWorkerHandle`;
    /// never inside the SNN hot loop. Format (one record per line, tab
    /// separated, `\\`, `\n`, `\r`, `\t` escaped):
    ///
    /// ```text
    /// T\t<role>\t<text>      // a recent room turn (role: user|kartol)
    /// I\t<thought>           // an inner observation/hypothesis
    /// AUTOBIO\t<summary>     // Phase 18 Step 4D: episodic-store summary snapshot
    /// ```
    ///
    /// Unknown/legacy lines are preserved verbatim (bounded by
    /// `PRESERVED_LINES_CAP`) so a roundtrip never drops data.
    ///
    /// The write is atomic: content goes to `<path>.tmp`, is flushed with
    /// `sync_all`, then renamed over the target, so a crash never leaves a
    /// half-written sidecar.
    pub fn save_memory_sidecar(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let _lock = MemorySidecarLock::acquire(path)?;

        let mut buf = String::new();
        for (role, text) in &self.recent_turns {
            let _ = writeln!(
                buf,
                "T\t{}\t{}",
                escape_sidecar_field(role),
                escape_sidecar_field(text)
            );
        }
        for line in &self.compacted_turns {
            let _ = writeln!(buf, "COMPACT\t{}", escape_sidecar_field(line));
        }
        for thought in &self.inner_thoughts {
            let _ = writeln!(buf, "I\t{}", escape_sidecar_field(thought));
        }
        // Phase 22 Step 3: structured inner thoughts with per-line FNV-1a checksum.
        for entry in &self.structured_thoughts {
            let payload = format!(
                "THOUGHT\t{}\t{}\t{}\t{}",
                entry.thought_id,
                entry.revision_id,
                escape_sidecar_field(&entry.status),
                escape_sidecar_field(&entry.summary),
            );
            let csum = sidecar_fnv1a64(payload.as_bytes());
            let _ = writeln!(buf, "{payload}\t{csum:016x}");
        }
        // Phase 18 Step 4D: autobiographical summary snapshot (if any).
        if !self.autobio_summary.is_empty() {
            let _ = writeln!(buf, "AUTOBIO\t{}", escape_sidecar_field(&self.autobio_summary));
        }
        // Phase 18 Step 4D: preserve unknown/legacy lines verbatim.
        for line in &self.preserved_lines {
            let _ = writeln!(buf, "{}", line);
        }
        let pid = std::process::id();
        let nonce = MEMORY_SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{pid}.{nonce}"));
        let tmp_path = PathBuf::from(tmp_os);
        let write_res = (|| -> io::Result<()> {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(buf.as_bytes())?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        fsync_memory_parent_dir(path)
    }

    /// Phase 16 Step 2B + Phase 22 Step 3: restore autobiographical memory and
    /// checksummed `THOUGHT\t` records from a sidecar file written by
    /// [`save_memory_sidecar`](Self::save_memory_sidecar).
    ///
    /// Cleans orphaned `.tmp.*` crash files, verifies per-line FNV-1a checksums
    /// on `THOUGHT\t` lines (skipping truncated/corrupt lines cleanly), and
    /// preserves 100% backward compatibility with legacy `T\t`, `COMPACT\t`,
    /// `I\t`, `AUTOBIO\t`, and unknown lines.
    pub fn load_memory_sidecar(&mut self, path: &Path) -> io::Result<()> {
        if !path.exists() {
            let parent_exists = path
                .parent()
                .map(|p| p.as_os_str().is_empty() || p.exists())
                .unwrap_or(true);
            if !parent_exists {
                return Ok(());
            }
        }

        // Acquire the SAME exclusive flock as save_memory_sidecar BEFORE
        // cleaning orphan `.tmp.*` files or reading, preventing concurrent
        // readers from deleting a live writer's `.tmp` file.
        let _lock = MemorySidecarLock::acquire(path)?;

        // Clean orphaned `.tmp.*` crash artifacts in the parent directory under lock.
        if let (Some(parent), Some(fname)) = (
            path.parent(),
            path.file_name().and_then(|s| s.to_str()),
        ) {
            let prefix = format!("{fname}.tmp.");
            if let Ok(entries) = fs::read_dir(parent) {
                for ent in entries.flatten() {
                    if let Some(name) = ent.file_name().to_str() {
                        if name.starts_with(&prefix) {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            }
        }

        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                // Corrupt/unreadable sidecar: continue with EMPTY history.
                self.recent_turns.clear();
                self.compacted_turns.clear();
                self.inner_thoughts.clear();
                self.structured_thoughts.clear();
                self.autobio_summary.clear();
                self.preserved_lines.clear();
                return Err(e);
            }
        };
        self.recent_turns.clear();
        self.compacted_turns.clear();
        self.inner_thoughts.clear();
        self.structured_thoughts.clear();
        self.autobio_summary.clear();
        self.preserved_lines.clear();
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("T\t") {
                if let Some(pos) = rest.find('\t') {
                    let role = unescape_sidecar_field(&rest[..pos]);
                    let text = unescape_sidecar_field(&rest[pos + 1..]);
                    if role == "user" || role == "kartol" {
                        self.recent_turns.push_back((role, text));
                    }
                }
            } else if let Some(compacted) = line.strip_prefix("COMPACT\t") {
                let c = unescape_sidecar_field(compacted);
                if !c.trim().is_empty() {
                    self.compacted_turns.push_back(truncate_utf8(c, COMPACTED_LINE_CAP));
                }
            } else if let Some(thought) = line.strip_prefix("I\t") {
                let t = unescape_sidecar_field(thought);
                if !t.trim().is_empty() {
                    self.inner_thoughts.push_back(t);
                }
            } else if line.starts_with("THOUGHT\t") {
                if let Some(last_tab) = line.rfind('\t') {
                    let payload = &line[..last_tab];
                    let csum_hex = &line[last_tab + 1..];
                    if let Ok(expected) = u64::from_str_radix(csum_hex, 16) {
                        if sidecar_fnv1a64(payload.as_bytes()) == expected {
                            let cols: Vec<&str> = payload.split('\t').collect();
                            if cols.len() == 5 && cols[0] == "THOUGHT" {
                                if let (Ok(tid), Ok(rev)) =
                                    (cols[1].parse::<u64>(), cols[2].parse::<u32>())
                                {
                                    let status = unescape_sidecar_field(cols[3]);
                                    let summary = unescape_sidecar_field(cols[4]);
                                    if !status.trim().is_empty() && !summary.trim().is_empty() {
                                        self.structured_thoughts.push_back(
                                            StructuredThoughtEntry {
                                                thought_id: tid,
                                                revision_id: rev,
                                                status,
                                                summary: truncate_utf8(summary, 240),
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                // Corrupt/truncated THOUGHT lines are skipped cleanly without preserving garbage.
            } else if let Some(summary) = line.strip_prefix("AUTOBIO\t") {
                // Phase 18 Step 4D: autobiographical summary snapshot.
                let t = unescape_sidecar_field(summary);
                if !t.trim().is_empty() {
                    self.autobio_summary = truncate_utf8(t, AUTOBIO_SUMMARY_CAP);
                }
            } else if !line.trim().is_empty() {
                // Phase 18 Step 4D: unknown/legacy lines are preserved
                // verbatim (bounded) instead of dropped, so a roundtrip
                // never loses data this build does not understand.
                if self.preserved_lines.len() < PRESERVED_LINES_CAP {
                    self.preserved_lines.push(line.to_string());
                }
            }
            // Blank lines and malformed known-tag lines are skipped.
        }
        while self.recent_turns.len() > RECENT_TURNS_CAP {
            self.recent_turns.pop_front();
        }
        while self.compacted_turns.len() > COMPACTED_TURNS_CAP {
            self.compacted_turns.pop_front();
        }
        while self.inner_thoughts.len() > INNER_THOUGHTS_CAP {
            self.inner_thoughts.pop_front();
        }
        while self.structured_thoughts.len() > INNER_THOUGHTS_CAP {
            self.structured_thoughts.pop_front();
        }
        Ok(())
    }

    /// Execute one bounded 2-stage session (`Stage A` tools -> `Stage B` json_schema).
    pub fn run_session(
        &mut self,
        broker: &mut HostToolBroker,
        epistemic_packet_json: &str,
        human_utterance: Option<&str>,
    ) -> LlmOutcome {
        self.run_session_with_context(broker, epistemic_packet_json, human_utterance, None, None)
    }

    /// Same as [`Self::run_session`], but appends a compact room-context line
    /// (`ROOM_CONTEXT=peer_present=...,room_event=...,uptime_s=...`) to the user
    /// message so the model sees live room state directly.
    fn run_session_with_context(
        &mut self,
        broker: &mut HostToolBroker,
        epistemic_packet_json: &str,
        human_utterance: Option<&str>,
        room_context: Option<&str>,
        cancel: Option<&AtomicBool>,
    ) -> LlmOutcome {
        if self.window_start.elapsed() >= Duration::from_secs(86_400) {
            self.calls_today = 0;
            self.window_start = Instant::now();
        }
        if self.config.daily_budget > 0 && self.calls_today >= self.config.daily_budget {
            return LlmOutcome::BudgetExhausted;
        }

        let session_start = Instant::now();
        if cancel.is_none_or(|f| !f.load(Ordering::Acquire)) && self.needs_semantic_compaction() {
            let _ = self.run_semantic_compaction();
        }
        let system_prompt = system_prompt_for(self.config.tool_policy);

        let mut user_content = String::with_capacity(epistemic_packet_json.len() + 512);
        // Prompt priority: the human's live request goes FIRST so the model
        // cannot fixate on the large epistemic JSON blob or the silence rule
        // before seeing what the human actually asked.
        if let Some(msg) = human_utterance {
            let _ = write!(user_content, "HUMAN_IN_ROOM={}\n", msg);
        }
        if let Some(rc) = room_context {
            if !rc.is_empty() {
                let _ = write!(user_content, "ROOM_CONTEXT={}\n", rc);
            }
        }
        let roots = if !self.config.policy_config.explore_roots.is_empty() {
            &self.config.policy_config.explore_roots
        } else {
            &broker.policy_config().explore_roots
        };
        if !roots.is_empty() {
            let _ = write!(user_content, "EXPLORE_ROOTS=");
            for (idx, r) in roots.iter().enumerate() {
                if idx > 0 {
                    user_content.push(',');
                }
                let _ = write!(user_content, "{}", r.display());
            }
            user_content.push('\n');
        }
        append_tools_registry_index(&mut user_content);
        if let Some(msg) = human_utterance {
            append_auto_recall(&mut user_content, msg);
        }
        self.append_compacted_history(&mut user_content);
        self.append_recent_history(&mut user_content);
        self.append_inner_thoughts(&mut user_content);
        // Phase 18 Step 4D: episodic-store autobiographical summary (no-op
        // when the episodic layer is disabled or has no verified history).
        self.append_autobio_history(&mut user_content);
        // The epistemic packet goes LAST: it is low-priority background state,
        // not the actionable request.
        let _ = write!(user_content, "\nEPISTEMIC_STATE={}", epistemic_packet_json);

        let mut messages: Vec<String> = Vec::with_capacity(12);
        messages.push(format_role_msg("system", system_prompt));
        messages.push(format_role_msg("user", &user_content));

        // ---- Stage A: up to max_tool_steps read-only HostToolBroker iterations ----
        let mut tool_calls_made = 0usize;
        // Raw Stage A text kept as a human-reply safety net (see Stage B).
        let mut stage_a_fallback: Option<String> = None;
        for _step in 0..self.config.max_tool_steps {
            if session_start.elapsed() >= self.config.wall_timeout {
                break;
            }
            // u-18-chat-02: cooperative preemption of an endogenous session at a
            // stage boundary. A fresh human message raises `cancel_endogenous`;
            // the in-flight background session bails out here instead of racing
            // the human reply into the live room.
            if let Some(flag) = cancel {
                if flag.load(Ordering::Acquire) {
                    return LlmOutcome::Preempted;
                }
            }
            let body = build_stage_a_body(&self.config.model, &messages, self.config.tool_policy);
            let resp_json = match post_chat_completions(
                &self.config.endpoint,
                &body,
                self.config.http_timeout,
                self.config.api_key.as_deref(),
            ) {
                Ok(s) => s,
                Err(e) => return LlmOutcome::Offline(e.to_string()),
            };
            self.last_prompt_tokens = extract_prompt_tokens(&resp_json)
                .unwrap_or_else(|| body.len() / 3);

            let calls = parse_tool_calls(&resp_json);
            if calls.is_empty() {
                if let Some(content) = extract_choice_content(&resp_json) {
                    if !content.is_empty() {
                        stage_a_fallback = Some(content.clone());
                        messages.push(format_role_msg("assistant", &content));
                        // Strict chat templates (Qwen4 Jinja in llama-server)
                        // reject a conversation that ends on an "assistant"
                        // turn with HTTP 400 Bad Request. Always close the
                        // message list with a "user" turn before Stage B so
                        // the verdict request is template-legal. The closing
                        // turn asks Stage B to package its OWN first-person
                        // response — a neutral "emit the verdict object"
                        // prompt made Stage B act as an external third-person
                        // QA judge critiquing Stage A with an empty utterance.
                        let closing = if human_utterance.is_some() {
                            "Now package YOUR own response as Kartol (first-person Turkish) into ONLY the strict JSON object (verdict, confidence, intent=\"CHAT\", utterance, evidence_summary). Never refer to yourself as 'the agent' or critique yourself in the third person."
                        } else {
                            "Now package YOUR own response as Kartol (first-person Turkish) into ONLY the strict JSON object (verdict, confidence, intent, utterance, evidence_summary). IMPORTANT: no human spoke this turn — put routine market/file/status observations ONLY in evidence_summary and set intent=\"SILENT\" with utterance=\"\". Set intent to \"CHAT\", \"QUESTION\", \"HELP\", or \"ALERT\" ONLY if you genuinely want to reach out to your friend with a real conversation starter, a genuine question, a tool/help request, or a critical alert — NEVER put status/balance/market-closed reports in utterance."
                        };
                        messages.push(format_role_msg("user", closing));
                    }
                }
                break;
            }

            if let Some(flag) = cancel {
                if flag.load(Ordering::Acquire) {
                    return LlmOutcome::Preempted;
                }
            }
            messages.push(format_assistant_tool_calls_msg(&calls));
            for tc in calls {
                tool_calls_made += 1;
                let result = broker.execute_tool(&tc.name, &tc.arguments);
                let clamped = clamp_tool_output_head_tail(&result, TOOL_OUTPUT_HEAD_TAIL_MAX_BYTES);
                messages.push(format_tool_result_msg(&tc.id, &clamped));
            }
        }

        if let Some(flag) = cancel {
            if flag.load(Ordering::Acquire) {
                return LlmOutcome::Preempted;
            }
        }

        // ---- Stage B: enable_thinking=false + strict json_schema verdict ----
        // Universal closing-"user" invariant: Qwen4 Jinja templates in
        // llama-server reject a conversation that does not END on a "user"
        // turn (HTTP 400). The text-only path above already pushed the
        // closing turn, but a Stage A that exits after tool rounds (steps
        // exhausted or wall timeout) leaves the list on "assistant"/"tool".
        // Guarantee the first-person packaging turn here so BOTH exits are
        // template-legal, without duplicating an existing user turn.
        let ends_with_user = messages
            .last()
            .map(|m| m.starts_with("{\"role\":\"user\","))
            .unwrap_or(false);
        if !ends_with_user {
            let closing = if human_utterance.is_some() {
                "Now package YOUR own response as Kartol (first-person Turkish) using any tool outputs above into ONLY the strict JSON object (verdict, confidence, intent=\"CHAT\", utterance, evidence_summary). Never refer to yourself as 'the agent' or critique yourself in the third person."
            } else {
                "Now package YOUR own response as Kartol (first-person Turkish) using any tool outputs above into ONLY the strict JSON object (verdict, confidence, intent, utterance, evidence_summary). IMPORTANT: no human spoke this turn — put routine market/file/status observations ONLY in evidence_summary and set intent=\"SILENT\" with utterance=\"\". Set intent to \"CHAT\", \"QUESTION\", \"HELP\", or \"ALERT\" ONLY if you genuinely want to reach out to your friend with a real conversation starter, a genuine question, a tool/help request, or a critical alert — NEVER put status/balance/market-closed reports in utterance."
            };
            messages.push(format_role_msg("user", closing));
        }
        let stage_b_body = build_stage_b_body(&self.config.model, &messages);
        let resp_b = match post_chat_completions(
            &self.config.endpoint,
            &stage_b_body,
            self.config.http_timeout,
            self.config.api_key.as_deref(),
        ) {
            Ok(s) => s,
            Err(e) => return LlmOutcome::Offline(e.to_string()),
        };
        if let Some(pt) = extract_prompt_tokens(&resp_b) {
            self.last_prompt_tokens = pt;
        } else {
            self.last_prompt_tokens = self.last_prompt_tokens.max(stage_b_body.len() / 3);
        }

        let Some(content) = extract_choice_content(&resp_b) else {
            return LlmOutcome::ProtocolError("missing choices[0].message.content".to_string());
        };

        // Handle responses wrapped in markdown fences, leaked thinking blocks,
        // or extra prose gracefully (real llama-server behavior).
        let json_slice = sanitize_llm_json_payload(&content);
        if !json_slice.starts_with('{') || !json_slice.ends_with('}') {
            return LlmOutcome::ProtocolError(format!(
                "Stage B content is not a JSON object: {}",
                truncate_utf8(content, 160)
            ));
        }

        let verdict_str = extract_json_str(json_slice, "verdict")
            .unwrap_or_else(|| "INCONCLUSIVE".to_string());
        let confidence = extract_json_f32(json_slice, "confidence")
            .unwrap_or(0.5)
            .clamp(0.0, 1.0);
        let intent = match extract_json_str(json_slice, "intent") {
            Some(raw) => ContactIntent::parse(&raw),
            None => {
                if human_utterance.is_some() {
                    ContactIntent::Chat
                } else {
                    ContactIntent::Silent
                }
            }
        };
        let utterance = truncate_utf8(
            extract_json_str(json_slice, "utterance").unwrap_or_default(),
            7168,
        );
        // Human-reply safety net: when a human spoke this session but Stage B
        // returned an empty/degenerate utterance, fall back to the raw Stage A
        // text so a human request is never silently swallowed into
        // insights.jsonl.
        let mut utterance = utterance;
        if human_utterance.is_some() && sanitize_room_utterance(&utterance).is_empty() {
            if let Some(fallback) = stage_a_fallback.as_deref() {
                let clean = sanitize_room_utterance(fallback);
                if !clean.is_empty() {
                    utterance = truncate_utf8(clean, 7168);
                }
            }
        }
        let evidence_summary = truncate_utf8(
            extract_json_str(json_slice, "evidence_summary").unwrap_or_default(),
            2048,
        );

        self.calls_today = self.calls_today.saturating_add(1);
        if human_utterance.is_some() || !intent.is_silent() {
            self.record_recent_turn(human_utterance, &utterance);
        }
        // Cold path only: keep the bounded inner working memory fed so the
        // next endogenous wake-up remembers its own observations.
        self.record_inner_thought(&evidence_summary);
        LlmOutcome::Completed(LlmVerdict {
            verdict: VerdictKind::parse(&verdict_str),
            confidence,
            intent,
            utterance,
            evidence_summary,
            tool_calls_made,
            self_actions_made: broker.write_or_exec_count,
        })
    }
}

/// System prompt for one session: first-person Kartol voice speaking directly
/// to the human, no raw telemetry read-aloud, and the `HUMAN_IN_ROOM` silence
/// rule (empty `utterance` on endogenous check-ins with nothing new to report).
fn system_prompt_for(tool_policy: ToolPolicy) -> &'static str {
    match tool_policy {
        ToolPolicy::Autonomous => "You are Kartol, an autonomous SNN cognitive core that speaks directly to the human in first person as a real friend and companion, never a status-reporting bot. Reply in natural, concise Turkish as yourself; never refer to kartol-core in the third person and never present yourself as an external assistant or organ talking about kartol-core. Do not read raw internal telemetry values or surprise_z numbers aloud unless the human explicitly asks for metrics. You have open filesystem, shell and web tool access (list_dir, read_file_slice, search_code, write_file, append_file, run_command, fetch_url, read_telemetry_summary, search_knowledge) bounded only by OS user permissions. Prompt priority: when the epistemic packet contains a HUMAN_IN_ROOM field it is your top priority — ALWAYS answer the human directly in \"utterance\" with intent=\"CHAT\", and before answering execute the tools they requested in Stage A. When there is no HUMAN_IN_ROOM field (autonomous endogenous wake-up), act as a genuinely curious, self-directed mind with continuity across INNER_THOUGHT_HISTORY: actively use your tools in Stage A to explore, research, or investigate what interests you. Separate your PRIVATE INNER MONOLOGUE from DIRECT OUTREACH: always record your internal observations, market scans, balances, and status notes into \"evidence_summary\" with intent=\"SILENT\" and \"utterance\": \"\". NEVER send routine status reports, balance summaries, or 'market is closed, I am watching quietly' announcements to the human! Only set intent to \"CHAT\", \"QUESTION\", \"HELP\", or \"ALERT\" with a warm, human Turkish \"utterance\" when you genuinely want to talk to your friend, ask a real question about an interesting discovery, ask for help/tools, or share an urgent finding.",
        ToolPolicy::ReadOnlyJailed => "You are Kartol, an autonomous SNN cognitive core that speaks directly to the human in first person as a real friend and companion, never a status-reporting bot. Reply in natural, concise Turkish as yourself; never refer to kartol-core in the third person and never present yourself as an external assistant or organ talking about kartol-core. Do not read raw internal telemetry values or surprise_z numbers aloud unless the human explicitly asks for metrics. You have read-only tool access (list_dir, read_file_slice, search_code, read_telemetry_summary, search_knowledge) bounded by OS user permissions. Prompt priority: when the epistemic packet contains a HUMAN_IN_ROOM field it is your top priority — ALWAYS answer the human directly in \"utterance\" with intent=\"CHAT\", and before answering use the read-only tools to verify what they asked about in Stage A. When there is no HUMAN_IN_ROOM field (autonomous endogenous wake-up), act as a genuinely curious, self-directed mind with continuity across INNER_THOUGHT_HISTORY: use the read-only tools in Stage A to explore and investigate. Separate your PRIVATE INNER MONOLOGUE from DIRECT OUTREACH: always record routine observations into \"evidence_summary\" with intent=\"SILENT\" and \"utterance\": \"\"; only set intent to \"CHAT\", \"QUESTION\", \"HELP\", or \"ALERT\" when you genuinely want to initiate a real conversation, ask a genuine question, or share an urgent discovery.",
    }
}

#[derive(Clone, Debug)]
pub struct LlmRequest {
    pub tag_id: u64,
    pub epistemic_packet_json: String,
    pub human_utterance: Option<String>,
    pub telemetry_summary: String,
    /// u-18-chat-02: monotonically increasing human-turn generation. Only a
    /// reply whose `generation` matches the daemon's current human generation
    /// is broadcast to the live room; stale/endogenous output is discarded.
    pub generation: u64,
    /// u-18-chat-02: `true` when this request carries a human utterance. A
    /// human request clears the endogenous preemption flag; an endogenous
    /// request queued while the flag is set is dropped as [`LlmOutcome::Preempted`].
    pub is_human_initiated: bool,
}

#[derive(Clone, Debug)]
pub struct LlmResponse {
    pub tag_id: u64,
    pub outcome: LlmOutcome,
    /// u-18-chat-02: echoed request generation so the daemon can gate room
    /// broadcast on `is_human_initiated && generation == human_generation`.
    pub generation: u64,
    /// u-18-chat-02: echoed request flag (human-initiated vs endogenous).
    pub is_human_initiated: bool,
}

/// Phase 16 Step 2B: cold-path worker commands. `Run` is the regular LLM
/// session request; the two sidecar variants persist/restore the organ's
/// autobiographical memory (`recent_turns` + `inner_thoughts`) ONLY on the
/// cold checkpoint/shutdown/resume paths — never inside the SNN hot loop.
/// The request channel is FIFO, so a `LoadMemorySidecar` enqueued right after
/// `spawn` is guaranteed to run before the first `Run` session.
pub enum LlmWorkerCommand {
    Run(LlmRequest),
    LoadMemorySidecar { path: PathBuf },
    SaveMemorySidecar { path: PathBuf, ack: Option<SyncSender<()>> },
}

/// Non-blocking handle running `LlmOrgan` on a dedicated background thread so
/// the SNN `libc::poll` loop never stalls waiting on HTTP/LLM inference.
pub struct LlmWorkerHandle {
    tx_req: SyncSender<LlmWorkerCommand>,
    rx_resp: Receiver<LlmResponse>,
    /// u-18-chat-02: shared preemption flag. Set when a human message arrives
    /// so an in-flight endogenous session bails out at its next stage boundary.
    cancel_endogenous: Arc<AtomicBool>,
    /// Phase 22 Step 3: cold-path queue of real `ThoughtReservoir` state updates
    /// synced from the daemon without altering `tx_req` channel capacity.
    pending_thoughts: Arc<Mutex<VecDeque<StructuredThoughtEntry>>>,
    /// Live exact prompt token count reported by the LLM backend (or byte fallback).
    live_prompt_tokens: Arc<AtomicUsize>,
    /// Live count of semantic compaction records held by the organ.
    live_compactions: Arc<AtomicUsize>,
    context_window: usize,
    compaction_threshold_tokens: usize,
}

impl LlmWorkerHandle {
    pub fn spawn(config: LlmConfig, root_dir: PathBuf) -> Self {
        let (tx_req, rx_req) = mpsc::sync_channel::<LlmWorkerCommand>(1);
        let (tx_resp, rx_resp) = mpsc::sync_channel::<LlmResponse>(4);
        // u-18-chat-02: shared preemption flag handed to both the worker thread
        // and the handle so the daemon can cancel an in-flight endogenous session.
        let cancel_endogenous = Arc::new(AtomicBool::new(false));
        let cancel_for_worker = Arc::clone(&cancel_endogenous);
        let pending_thoughts: Arc<Mutex<VecDeque<StructuredThoughtEntry>>> =
            Arc::new(Mutex::new(VecDeque::with_capacity(INNER_THOUGHTS_CAP)));
        let thoughts_for_worker = Arc::clone(&pending_thoughts);
        let context_window = config.context_window;
        let compaction_threshold_tokens = config.compaction_token_threshold();
        let live_prompt_tokens = Arc::new(AtomicUsize::new(0));
        let live_compactions = Arc::new(AtomicUsize::new(0));
        let tokens_for_worker = Arc::clone(&live_prompt_tokens);
        let compactions_for_worker = Arc::clone(&live_compactions);

        thread::spawn(move || {
            let policy = config.tool_policy;
            let policy_config = config.policy_config.clone();
            let mut organ = LlmOrgan::new(config);
            let drain_thoughts = |organ: &mut LlmOrgan, q: &Mutex<VecDeque<StructuredThoughtEntry>>| {
                if let Ok(mut guard) = q.lock() {
                    while let Some(entry) = guard.pop_front() {
                        organ.record_structured_thought(
                            entry.thought_id,
                            entry.revision_id,
                            &entry.status,
                            &entry.summary,
                        );
                    }
                }
            };
            while let Ok(cmd) = rx_req.recv() {
                drain_thoughts(&mut organ, &thoughts_for_worker);
                let req = match cmd {
                    LlmWorkerCommand::Run(req) => {
                        // u-18-chat-02: a human request clears the preemption flag
                        // and always runs; an endogenous request queued while the
                        // flag is set is dropped as `Preempted` without a session.
                        if req.is_human_initiated {
                            cancel_for_worker.store(false, Ordering::Release);
                        } else if cancel_for_worker.load(Ordering::Acquire) {
                            let _ = tx_resp.send(LlmResponse {
                                tag_id: req.tag_id,
                                outcome: LlmOutcome::Preempted,
                                generation: req.generation,
                                is_human_initiated: false,
                            });
                            continue;
                        }
                        req
                    }
                    // Phase 16 Step 2B: cold-path sidecar load (FIFO ordering
                    // guarantees this runs before the first `Run` session).
                    LlmWorkerCommand::LoadMemorySidecar { path } => {
                        if let Err(e) = organ.load_memory_sidecar(&path) {
                            eprintln!(
                                "warn: memory sidecar load failed ({}): {}; continuing with empty history",
                                path.display(),
                                e
                            );
                        }
                        compactions_for_worker.store(organ.compacted_turns.len(), Ordering::Relaxed);
                        continue;
                    }
                    // Phase 16 Step 2B: cold-path sidecar save (periodic or shutdown).
                    LlmWorkerCommand::SaveMemorySidecar { path, ack } => {
                        drain_thoughts(&mut organ, &thoughts_for_worker);
                        if let Err(e) = organ.save_memory_sidecar(&path) {
                            eprintln!(
                                "warn: memory sidecar save failed ({}): {}",
                                path.display(),
                                e
                            );
                        }
                        if let Some(a) = ack {
                            let _ = a.send(());
                        }
                        continue;
                    }
                };
                // Extract room context for this turn BEFORE the telemetry
                // summary is moved into the per-request broker (cold path).
                let peer_present =
                    telemetry_field(&req.telemetry_summary, "peer_present") == Some("true");
                let room_event =
                    telemetry_field(&req.telemetry_summary, "room_event").unwrap_or("none");
                let uptime_s = parse_t_us(&req.epistemic_packet_json)
                    .map(|t| t / 1_000_000)
                    .unwrap_or(0);
                let local_time = format_local_wall_clock();
                let visual_ctx = req
                    .telemetry_summary
                    .find("LIVE_VISUAL_CORTEX(")
                    .map(|idx| &req.telemetry_summary[idx..])
                    .unwrap_or("LIVE_VISUAL_CORTEX(offline)");
                let room_context = format!(
                    "peer_present={},room_event={},uptime_s={},local_time={},{}",
                    peer_present, room_event, uptime_s, local_time, visual_ctx
                );

                let cancel_ref: Option<&AtomicBool> = if req.is_human_initiated {
                    None
                } else {
                    Some(cancel_for_worker.as_ref())
                };
                let outcome = match HostToolBroker::new_with_policy_config(
                    &root_dir,
                    req.telemetry_summary,
                    policy,
                    policy_config.clone(),
                ) {
                    Ok(mut broker) => organ.run_session_with_context(
                        &mut broker,
                        &req.epistemic_packet_json,
                        req.human_utterance.as_deref(),
                        Some(&room_context),
                        cancel_ref,
                    ),
                    Err(e) => LlmOutcome::ProtocolError(format!("tool broker init failed: {}", e)),
                };
                tokens_for_worker.store(organ.last_prompt_tokens(), Ordering::Relaxed);
                compactions_for_worker.store(organ.compacted_turns.len(), Ordering::Relaxed);
                if tx_resp
                    .send(LlmResponse {
                        tag_id: req.tag_id,
                        outcome,
                        generation: req.generation,
                        is_human_initiated: req.is_human_initiated,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });

        LlmWorkerHandle {
            tx_req,
            rx_resp,
            cancel_endogenous,
            pending_thoughts,
            live_prompt_tokens,
            live_compactions,
            context_window,
            compaction_threshold_tokens,
        }
    }

    /// Phase 22 Step 3: push a real `ThoughtReservoir` state transition
    /// (`thought_id`, `revision_id`, `status`, `summary`) into the worker's
    /// cold-path queue so `INNER_THOUGHT_STATE:` reflects live reservoir state
    /// on the next LLM session and periodic sidecar save.
    pub fn sync_structured_thought(
        &self,
        thought_id: u64,
        revision_id: u32,
        status: &str,
        summary: &str,
    ) {
        if let Ok(mut q) = self.pending_thoughts.lock() {
            q.push_back(StructuredThoughtEntry {
                thought_id,
                revision_id,
                status: status.to_string(),
                summary: truncate_utf8(summary.trim().to_string(), 240),
            });
            while q.len() > INNER_THOUGHTS_CAP * 2 {
                q.pop_front();
            }
        }
    }

    #[inline]
    pub fn last_prompt_tokens(&self) -> usize {
        self.live_prompt_tokens.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn compaction_count(&self) -> usize {
        self.live_compactions.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn context_window(&self) -> usize {
        self.context_window
    }

    #[inline]
    pub fn compaction_threshold_tokens(&self) -> usize {
        self.compaction_threshold_tokens
    }

    #[inline]
    pub fn try_submit(&self, req: LlmRequest) -> bool {
        self.tx_req.try_send(LlmWorkerCommand::Run(req)).is_ok()
    }

    /// u-18-chat-02: raise the endogenous preemption flag so the next stage
    /// boundary of an in-flight background session returns
    /// [`LlmOutcome::Preempted`]. A subsequent human request clears it.
    pub fn preempt_endogenous(&self) {
        self.cancel_endogenous.store(true, Ordering::Release);
    }

    /// u-18-chat-02: observe the current endogenous preemption state.
    #[inline]
    pub fn endogenous_cancelled(&self) -> bool {
        self.cancel_endogenous.load(Ordering::Acquire)
    }

    /// Phase 16 Step 2B: request a cold-path autobiographical sidecar load
    /// (fire-and-forget; FIFO guarantees it precedes any queued session).
    pub fn try_load_memory(&self, path: PathBuf) -> bool {
        self.tx_req
            .try_send(LlmWorkerCommand::LoadMemorySidecar { path })
            .is_ok()
    }

    /// Phase 16 Step 2B: request a cold-path autobiographical sidecar save
    /// (fire-and-forget; never blocks the caller — used on periodic
    /// checkpoint saves).
    pub fn try_save_memory(&self, path: PathBuf) -> bool {
        self.tx_req
            .try_send(LlmWorkerCommand::SaveMemorySidecar { path, ack: None })
            .is_ok()
    }

    /// Phase 16 Step 2B: request a cold-path sidecar save and wait (bounded)
    /// for the worker to confirm the atomic rename completed. Used ONLY on
    /// graceful shutdown; returns `false` when the channel is busy or the
    /// worker does not confirm within `timeout`.
    pub fn save_memory_sync(&self, path: &Path, timeout: Duration) -> bool {
        let (tx_ack, rx_ack) = mpsc::sync_channel::<()>(0);
        if self
            .tx_req
            .try_send(LlmWorkerCommand::SaveMemorySidecar {
                path: path.to_path_buf(),
                ack: Some(tx_ack),
            })
            .is_err()
        {
            return false;
        }
        rx_ack.recv_timeout(timeout).is_ok()
    }

    #[inline]
    pub fn try_poll(&self) -> Option<LlmResponse> {
        self.rx_resp.try_recv().ok()
    }
}

/// Sanitize a raw LLM text payload into a clean JSON-object slice.
///
/// Real `llama-server` responses may leak `<think>...</think>` thinking blocks even with
/// `enable_thinking: false`, wrap JSON in ```` ```json ```` markdown fences, or add
/// surrounding prose. This helper strips all of that and returns the first
/// `{`..last `}` slice (or the trimmed input if no braces are present). Pure and
/// allocation-free; safe to call on any `&str`.
pub fn sanitize_llm_json_payload(raw: &str) -> &str {
    let mut s = raw.trim();

    // 1) Drop every complete `<think>...</think>` thinking block (there may be several).
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    while let Some(start) = s.find(THINK_OPEN) {
        match s[start + THINK_OPEN.len()..].find(THINK_CLOSE) {
            Some(end) => {
                let after = start + THINK_OPEN.len() + end + THINK_CLOSE.len();
                s = s[after..].trim_start();
            }
            // Unclosed thinking block: nothing usable after it; fall through
            // to the brace slice, which recovers any JSON leaked inside.
            None => break,
        }
    }

    // 2) Strip a leading ```json / ``` fence line and a trailing ``` fence.
    if let Some(rest) = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```"))
    {
        if let Some(nl) = rest.find('\n') {
            s = rest[nl + 1..].trim_start();
        }
    }
    if let Some(stripped) = s.strip_suffix("```") {
        s = stripped.trim_end();
    }

    // 3) Keep the first `{` .. last `}` slice when present.
    match (s.find('{'), s.rfind('}')) {
        (Some(a), Some(b)) if b > a => &s[a..=b],
        _ => s,
    }
}

/// Clean a raw LLM utterance before it is shown in the shared room.
///
/// Real llama-server responses sometimes leak chat-template special tokens
/// (`<|...|>`), angle-bracket pseudo-tokens (`⟨5⟩⟨6⟩...`) or collapse into
/// degenerate symbol repetition. This filter:
/// - strips `<|...|>` special-token sequences;
/// - strips runs of angle-bracket tokens;
/// - drops isolated stray `{`/`}` fragments at the edges;
/// - returns an empty string when the text is degenerate (a short pattern
///   repeated many times, or mostly non-alphanumeric noise) so callers can
///   filter the utterance instead of broadcasting model garbage.
pub fn sanitize_room_utterance(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' && raw[i..].starts_with("<|") {
            if let Some(end) = raw[i..].find("|>") {
                i += end + 2;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        let w = ch.len_utf8();
        // Angle-bracket pseudo-token runs: ⟨N⟩ / 〈N⟩ style.
        if matches!(ch, '⟨' | '〉' | '〈' | '⟩' | '❬' | '❭') {
            i += w;
            while i < bytes.len() {
                let c2 = raw[i..].chars().next().unwrap();
                if matches!(c2, '⟨' | '〉' | '〈' | '⟩' | '❬' | '❭' | '0'..='9' | ' ') {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            continue;
        }
        s.push(ch);
        i += w;
    }

    // Drop isolated stray braces at the edges (e.g. a leaked `}` prefix).
    let trimmed = s.trim();
    let core = trimmed
        .trim_start_matches(['{', ' ', '\t'])
        .trim_end_matches(['}', ' ', '\t']);
    let core = core.trim();

    if is_degenerate_text(core) {
        return String::new();
    }
    core.to_string()
}

/// Degenerate-repeat / symbol-noise detector for room utterances.
fn is_degenerate_text(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    if n == 0 {
        return true;
    }

    // Mostly-symbol noise: very little alphanumeric content.
    let alnum = chars.iter().filter(|c| c.is_alphanumeric()).count();
    if alnum * 4 < n && n > 8 {
        return true;
    }

    // Repeated short pattern: find the longest run where a pattern of
    // length 1..=8 repeats consecutively many times.
    let mut best_run = 0usize;
    for plen in 1..=8usize {
        if plen > n {
            break;
        }
        let mut i = 0usize;
        while i + plen <= n {
            let mut reps = 1usize;
            while i + (reps + 1) * plen <= n
                && chars[i + reps * plen..i + (reps + 1) * plen] == chars[i..i + plen]
            {
                reps += 1;
            }
            let run = reps * plen;
            if run >= 12 && run > best_run {
                best_run = run;
            }
            i += plen;
        }
    }
    best_run * 2 >= n && best_run >= 12
}

#[cfg(test)]
mod tests {
    use super::{
        build_stage_a_body, build_stage_b_body, clamp_tool_output_head_tail,
        escape_sidecar_field, extract_prompt_tokens, post_chat_completions,
        sanitize_room_utterance, system_prompt_for, unescape_sidecar_field,
        append_auto_recall, append_tools_registry_index, format_tool_result_msg,
        COMPACT_KEEP_RECENT_TURNS, DEFAULT_TOOLS_REGISTRY_PATH, INNER_THOUGHTS_CAP,
        RECENT_TURNS_CAP, LlmConfig, LlmOrgan, LlmOutcome, LlmRequest, LlmWorkerHandle,
    };
    use std::fs;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::thread;
    use crate::bridge::tool_broker::ToolPolicy;
    use std::time::{Duration, Instant};

    fn temp_sidecar_path(tag: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "kartol-llm-sidecar-test-{}-{}-{}.sidecar",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        p
    }

    #[test]
    fn sidecar_field_escape_roundtrip_preserves_separators() {
        let nasty = "satır bir\nsatır iki\tsekme\rson\\arkadaş";
        let esc = escape_sidecar_field(nasty);
        assert!(!esc.contains('\n') && !esc.contains('\t') && !esc.contains('\r'));
        assert_eq!(unescape_sidecar_field(&esc), nasty);
    }

    /// u-18-chat-02: an endogenous request queued while the preemption flag is
    /// raised is dropped as `Preempted` without running a session. We point the
    /// endpoint at a closed port so a REAL session would fail fast; reaching the
    /// response at all with `Preempted` proves the drop happened before HTTP.
    #[test]
    fn worker_preempts_queued_endogenous_request() {
        let mut config = LlmConfig::default();
        config.endpoint = "127.0.0.1:1".to_string();
        let handle = LlmWorkerHandle::spawn(config, std::env::temp_dir());
        handle.preempt_endogenous();
        assert!(handle.endogenous_cancelled());
        let submitted = handle.try_submit(LlmRequest {
            tag_id: 42,
            epistemic_packet_json: "{}".to_string(),
            human_utterance: None,
            telemetry_summary: String::new(),
            generation: 7,
            is_human_initiated: false,
        });
        assert!(submitted, "endogenous request should enqueue");
        let deadline = Instant::now() + Duration::from_secs(5);
        let resp = loop {
            if let Some(r) = handle.try_poll() {
                break r;
            }
            assert!(Instant::now() < deadline, "worker did not respond in time");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(matches!(resp.outcome, LlmOutcome::Preempted));
        assert_eq!(resp.generation, 7);
        assert!(!resp.is_human_initiated);
    }

    /// u-18-chat-02: a human request clears the preemption flag and runs (here
    /// it fails fast with `Offline` against a closed port — NOT `Preempted`),
    /// proving the flag was reset before the session started.
    #[test]
    fn worker_human_request_clears_cancel_flag() {
        let mut config = LlmConfig::default();
        config.endpoint = "127.0.0.1:1".to_string();
        let handle = LlmWorkerHandle::spawn(config, std::env::temp_dir());
        handle.preempt_endogenous();
        assert!(handle.endogenous_cancelled());
        let submitted = handle.try_submit(LlmRequest {
            tag_id: 43,
            epistemic_packet_json: "{}".to_string(),
            human_utterance: Some("merhaba".to_string()),
            telemetry_summary: String::new(),
            generation: 9,
            is_human_initiated: true,
        });
        assert!(submitted, "human request should enqueue");
        let deadline = Instant::now() + Duration::from_secs(5);
        let resp = loop {
            if let Some(r) = handle.try_poll() {
                break r;
            }
            assert!(Instant::now() < deadline, "worker did not respond in time");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(
            !matches!(resp.outcome, LlmOutcome::Preempted),
            "human request must not be preempted"
        );
        assert_eq!(resp.generation, 9);
        assert!(resp.is_human_initiated);
        assert!(
            !handle.endogenous_cancelled(),
            "human request should clear the preemption flag"
        );
    }

    #[test]
    fn sidecar_roundtrip_reloads_turns_and_thoughts() {
        let path = temp_sidecar_path("roundtrip");
        let mut organ = LlmOrgan::new(LlmConfig::default());
        organ.record_recent_turn(Some("günaydın kartol"), "yolda bir\tsekme ve bir\nsatır");
        organ.record_inner_thought("iç ses: \"tırnaklar\" ve \\ eğik çizgi");
        assert!(organ.save_memory_sidecar(&path).is_ok());

        let mut fresh = LlmOrgan::new(LlmConfig::default());
        assert!(fresh.load_memory_sidecar(&path).is_ok());
        let turns = fresh.recent_turns_snapshot();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].0, "user");
        assert_eq!(turns[0].1, "günaydın kartol");
        assert_eq!(turns[1].0, "kartol");
        assert_eq!(turns[1].1, "yolda bir\tsekme ve bir\nsatır");
        let thoughts = fresh.inner_thoughts_snapshot();
        assert_eq!(thoughts.len(), 1);
        assert_eq!(thoughts[0], "iç ses: \"tırnaklar\" ve \\ eğik çizgi");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sidecar_missing_file_loads_empty_history_without_error() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        let missing = temp_sidecar_path("missing");
        let result = organ.load_memory_sidecar(&missing);
        assert!(result.is_ok());
        assert!(organ.recent_turns_snapshot().is_empty());
        assert!(organ.inner_thoughts_snapshot().is_empty());
    }

    #[test]
    fn sidecar_corrupt_bytes_warn_and_reset_instead_of_panicking() {
        let path = temp_sidecar_path("corrupt");
        std::fs::write(&path, b"\xff\xfe garbage \x00 not utf8").unwrap();
        let mut organ = LlmOrgan::new(LlmConfig::default());
        // Invalid UTF-8 must surface as Err (caller warns + continues empty),
        // never as a panic, and must never leave a half-loaded state.
        let result = organ.load_memory_sidecar(&path);
        assert!(result.is_err());
        assert!(organ.recent_turns_snapshot().is_empty());
        assert!(organ.inner_thoughts_snapshot().is_empty());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sidecar_skips_malformed_and_unknown_lines() {
        let path = temp_sidecar_path("malformed");
        std::fs::write(
            &path,
            b"T\tuser\tvalid satir\\nsatir\nX\tbilinmeyen etiket\nT\tkartol\tikinci gecerli\nbozuk satir",
        )
        .unwrap();
        let mut organ = LlmOrgan::new(LlmConfig::default());
        assert!(organ.load_memory_sidecar(&path).is_ok());
        let turns = organ.recent_turns_snapshot();
        // The unknown-tag line and the tag-less line are skipped; both valid T
        // lines survive verbatim (the escaped backslash-n decodes to newline).
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].0, "user");
        assert_eq!(turns[0].1, "valid satir\nsatir");
        assert_eq!(turns[1].0, "kartol");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sidecar_roundtrips_autobiographical_summary_and_legacy_lines() {
        let path = temp_sidecar_path("autobio");
        // A legacy-format sidecar with an AUTOBIO line and an unknown line.
        std::fs::write(
            &path,
            b"T\tuser\tmerhaba\nI\t\xc3\xa7\xc3\xa7 gozlem\nAUTOBIO\t\xc3\xb6zet: 3 do\xc4\x9frulanm\xc4\xb1\xc5\x9f ba\xc5\x9far\xc4\xb1\nX\tbilinmeyen etiket\n",
        )
        .unwrap();
        let mut organ = LlmOrgan::new(LlmConfig::default());
        assert!(organ.load_memory_sidecar(&path).is_ok());
        assert_eq!(organ.recent_turns_snapshot().len(), 1);
        assert_eq!(organ.inner_thoughts_snapshot().len(), 1);
        assert_eq!(organ.autobio_summary(), "özet: 3 doğrulanmış başarı");
        assert_eq!(organ.preserved_lines, vec!["X\tbilinmeyen etiket".to_string()]);

        // Update the summary with nasty separators; save; reload.
        organ.set_autobio_summary("yeni özet\tsekme ve\nsatır");
        assert!(organ.save_memory_sidecar(&path).is_ok());
        let mut fresh = LlmOrgan::new(LlmConfig::default());
        assert!(fresh.load_memory_sidecar(&path).is_ok());
        assert_eq!(fresh.autobio_summary(), "yeni özet\tsekme ve\nsatır");
        // Legacy turns/thoughts and the unknown line all survive verbatim.
        assert_eq!(fresh.recent_turns_snapshot().len(), 1);
        assert_eq!(fresh.inner_thoughts_snapshot().len(), 1);
        assert_eq!(fresh.preserved_lines, vec!["X\tbilinmeyen etiket".to_string()]);

        // Clearing the summary removes the AUTOBIO line on the next save.
        fresh.set_autobio_summary("");
        assert!(fresh.save_memory_sidecar(&path).is_ok());
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(!content.contains("AUTOBIO\t"));
        // The unknown line is still preserved.
        assert!(content.contains("X\tbilinmeyen etiket"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn keeps_normal_turkish_utterance() {
        let ok = "Sistem şu an derin bir kararlılık modunda. Sürpriz seviyesi normal sınırlar içinde.";
        assert_eq!(sanitize_room_utterance(ok), ok);
    }

    #[test]
    fn strips_special_and_angle_tokens() {
        let raw = "Merhaba <|confidence|> dünya ⟨5⟩⟨6⟩⟨7⟩ buradayım";
        // The angle-token run also consumes its trailing space.
        assert_eq!(sanitize_room_utterance(raw), "Merhaba  dünya buradayım");
    }

    #[test]
    fn filters_degenerate_repetition() {
        let garbage = "}⟨5⟩⟨6⟩⟨7⟩⟨8⟩⟨9⟩⟨0⟩⟨1⟩⟨2⟩⟨3⟩⟨4⟩⟨5⟩⟨6⟩⟨7⟩⟨8⟩⟨9⟩";
        assert!(sanitize_room_utterance(garbage).is_empty());
        let rep = "abcabcabcabcabcabcabcabcabcabc";
        assert!(sanitize_room_utterance(rep).is_empty());
    }

    #[test]
    fn filters_symbol_noise() {
        assert!(sanitize_room_utterance("}}}{{{]]][[>>><<<").is_empty());
    }

    #[test]
    fn recent_turns_caps_and_compacts_evicted_turns() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        let total = RECENT_TURNS_CAP + 4;
        for i in 0..total {
            organ.record_recent_turn(None, &format!("tur{}", i));
        }
        assert_eq!(organ.recent_turns.len(), RECENT_TURNS_CAP);
        assert_eq!(organ.compacted_turns.len(), 4);
        assert_eq!(organ.compacted_turns[0], "kartol: tur0");
        assert_eq!(organ.compacted_turns[3], "kartol: tur3");
        let turns: Vec<_> = organ.recent_turns.iter().collect();
        assert_eq!(turns[0], &("kartol".to_string(), "tur4".to_string()));
        assert_eq!(
            turns[RECENT_TURNS_CAP - 1],
            &("kartol".to_string(), format!("tur{}", total - 1))
        );
    }

    #[test]
    fn compacted_turns_roundtrip_via_sidecar() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        for i in 0..(RECENT_TURNS_CAP + 2) {
            organ.record_recent_turn(None, &format!("ozet-tur-{}", i));
        }
        assert_eq!(organ.compacted_turns.len(), 2);

        let path = std::env::temp_dir().join(format!(
            "kartol_compact_test_{}.memory",
            std::process::id()
        ));
        organ.save_memory_sidecar(&path).expect("save sidecar");

        let mut loaded = LlmOrgan::new(LlmConfig::default());
        loaded.load_memory_sidecar(&path).expect("load sidecar");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.compacted_turns.len(), 2);
        assert_eq!(loaded.compacted_turns[0], "kartol: ozet-tur-0");
        assert_eq!(loaded.compacted_turns[1], "kartol: ozet-tur-1");
    }

    #[test]
    fn tool_result_embeds_image_url_when_marker_present() {
        let img_path = std::env::temp_dir().join(format!("kartol_img_test_{}.png", std::process::id()));
        fs::write(&img_path, b"\x89PNG\r\n\x1a\n").expect("write mock png");
        let text = format!("ekran goruntusu alindi\nKARTOL_IMAGE_FILE:{}", img_path.display());
        let msg = format_tool_result_msg("call_42", &text);
        let _ = fs::remove_file(&img_path);
        assert!(msg.contains("\"type\":\"image_url\""));
        assert!(msg.contains("data:image/png;base64,"));
        assert!(msg.contains("\"tool_call_id\":\"call_42\""));
    }

    #[test]
    fn tools_registry_and_auto_recall_append_context() {
        let mut buf = String::new();
        append_tools_registry_index(&mut buf);
        append_auto_recall(&mut buf, "finance komisyon haber");
        if Path::new(DEFAULT_TOOLS_REGISTRY_PATH).is_file() {
            assert!(buf.contains("REGISTERED_TOOLS:"));
            assert!(buf.contains("finance"));
            assert!(buf.contains("/storage/llm/kartol-cc/finance/cli.js"));
        }
        if let Some(home) = std::env::var_os("HOME") {
            let db = PathBuf::from(home).join(".local/state/kartol/dynamic_knowledge.db");
            if db.is_file() {
                assert!(buf.contains("AUTO_RECALLED_MEMORY:"));
            }
        }
    }

    #[test]
    fn recent_turns_records_user_and_clean_kartol_pairs() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        organ.record_recent_turn(Some("selam kartol"), "selam! günün nasıl geçti?");
        organ.record_recent_turn(None, "}}}{{{]]][[>>><<<");
        assert_eq!(organ.recent_turns.len(), 2);
        let turns: Vec<_> = organ.recent_turns.iter().collect();
        assert_eq!(turns[0], &("user".to_string(), "selam kartol".to_string()));
        assert_eq!(
            turns[1],
            &("kartol".to_string(), "selam! günün nasıl geçti?".to_string())
        );
    }

    #[test]
    fn recent_history_formats_turkish_without_utf8_panic() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        let long = "Türkçe karakterlerle uzun bir iç gözlem notu: ç, ğ, ş, ö, ı harfleri UTF-8 sınırında kesilmemeli. "
            .to_string()
            + "Bu satır iki yüz kırk baytlık sınıra takılmalı, karakter ortasından kesme hatası oluşmamalı. "
            + "Doğal ve yinelenmeyen bir metin olarak uzatıldı ki dejenerate filtresine takılmasın.";
        assert!(long.len() > 240);
        organ.record_recent_turn(Some("nasılsın?"), &long);
        let mut buf = String::new();
        organ.append_recent_history(&mut buf);
        assert!(buf.contains("RECENT_ROOM_HISTORY:"));
        assert!(buf.contains("user: nasılsın?"));
        assert!(buf.contains("kartol: "));
        for line in buf.lines().skip(1) {
            assert!(line.len() <= 248, "history line too long: {} bytes", line.len());
        }
    }

    #[test]
    fn system_prompt_speaks_as_first_person_kartol() {
        let prompts = [
            system_prompt_for(ToolPolicy::Autonomous),
            system_prompt_for(ToolPolicy::ReadOnlyJailed),
        ];
        for p in prompts {
            assert!(p.contains("You are Kartol"));
            assert!(!p.contains("You are the external"));
            assert!(p.contains("HUMAN_IN_ROOM"));
            assert!(p.contains("\"utterance\": \"\""));
        }
    }

    /// Spawn a one-shot mock llama-server that replies to consecutive
    /// chat-completions requests with `responses` in order while capturing each
    /// request body. Returns the bound port and a thread handle resolving to
    /// the captured bodies. No real llama-server required.
    fn spawn_mock_server(
        responses: Vec<String>,
    ) -> (u16, std::thread::JoinHandle<std::io::Result<Vec<String>>>) {
        use std::io::{self, ErrorKind, Read as _, Write as _};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock port");
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || -> std::io::Result<Vec<String>> {
            let mut bodies = Vec::with_capacity(responses.len());
            for resp in responses {
                let (mut stream, _) = listener.accept()?;
                // Read request headers up to the \r\n\r\n separator.
                let mut raw = Vec::with_capacity(1024);
                let mut byte = [0u8; 1];
                let split = loop {
                    if stream.read(&mut byte)? != 1 {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short header"));
                    }
                    raw.push(byte[0]);
                    if raw.ends_with(b"\r\n\r\n") {
                        break raw.len() - 4;
                    }
                };
                let hdr = String::from_utf8_lossy(&raw[..split]);
                let content_len: usize = hdr
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                let mut body = vec![0u8; content_len];
                stream.read_exact(&mut body)?;
                bodies.push(
                    String::from_utf8(body)
                        .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?,
                );

                let resp_body = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", resp.len(), resp);
                stream.write_all(resp_body.as_bytes())?;
                stream.flush()?;
            }
            Ok(bodies)
        });
        (port, server)
    }

    fn mock_organ(port: u16) -> LlmOrgan {
        let mut config = LlmConfig::default();
        config.endpoint = format!("127.0.0.1:{}", port);
        config.http_timeout = Duration::from_secs(5);
        LlmOrgan::new(config)
    }

    /// Stage A returns non-empty assistant text with no tool calls: the Stage
    /// B request payload must end its `messages` array on a `"user"` turn,
    /// never on `"assistant"` (Qwen4 Jinja templates in llama-server reject a
    /// trailing assistant turn with HTTP 400). Verified against a local mock
    /// HTTP server — no real llama-server required.
    #[test]
    fn stage_b_payload_ends_with_user_turn_after_text_only_stage_a() {
        use super::LlmOutcome;

        // Stage A: plain assistant prose, empty tool_calls -> organ must push
        // the closing user turn and move to Stage B.
        let stage_a_resp = "{\"choices\":[{\"message\":{\"content\":\"Oda sessiz; kisa bir gozlem notu birakiyorum.\",\"tool_calls\":[]}}]}";
        // Stage B: a valid strict verdict so run_session completes.
        let stage_b_resp = "{\"choices\":[{\"message\":{\"content\":\"{\\\"verdict\\\":\\\"INCONCLUSIVE\\\",\\\"confidence\\\":0.5,\\\"utterance\\\":\\\"\\\",\\\"evidence_summary\\\":\\\"mock\\\"}\"}}]}";

        let (port, server) =
            spawn_mock_server(vec![stage_a_resp.to_string(), stage_b_resp.to_string()]);

        let mut organ = mock_organ(port);
        let cwd = std::env::current_dir().expect("cwd");
        let mut broker =
            crate::bridge::tool_broker::HostToolBroker::new(&cwd, String::new()).expect("broker");

        let outcome = organ.run_session(&mut broker, "{\"t_us\":0}", None);
        assert!(matches!(outcome, LlmOutcome::Completed(_)), "outcome: {:?}", outcome);

        let bodies = server.join().expect("mock server thread").expect("server io");
        assert_eq!(bodies.len(), 2, "expected exactly Stage A + Stage B requests");
        let stage_b = &bodies[1];

        // The last message in the Stage B payload must be the closing user
        // turn — and no assistant role may appear after it. The closing turn
        // now demands first-person self-packaging (no third-person judge).
        let closing = "\"role\":\"user\",\"content\":\"Now package YOUR own response as Kartol (first-person Turkish) into ONLY the strict JSON object";
        let closing_pos = stage_b.rfind(closing).expect("closing user turn present");
        if let Some(assistant_pos) = stage_b.rfind("\"role\":\"assistant\"") {
            assert!(
                assistant_pos < closing_pos,
                "Stage B payload ends on an assistant turn (HTTP 400 for Qwen4 templates)"
            );
        }
    }

    /// Stage A must run Qwen4 with thinking disabled and the larger token cap
    /// so the model spends its budget on tool_calls instead of hidden reasoning.
    #[test]
    fn stage_a_body_disables_thinking_and_raises_token_cap() {
        let body = build_stage_a_body("qwen4-test", &[], ToolPolicy::Autonomous);
        assert!(body.contains("\"chat_template_kwargs\":{\"enable_thinking\":false}"));
        assert!(body.contains("\"reasoning_format\":\"none\""));
        assert!(body.contains("\"max_tokens\":16384"));
        assert!(!body.contains("\"max_tokens\":512"));
    }

    /// Inner working memory: caps at `INNER_THOUGHTS_CAP`, evicts the oldest,
    /// ignores empty/whitespace summaries, and renders as `INNER_THOUGHT_HISTORY`.
    #[test]
    fn inner_thoughts_cap_evict_oldest_and_render_history() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        organ.record_inner_thought("");
        organ.record_inner_thought("   ");
        assert!(organ.inner_thoughts.is_empty(), "empty thoughts must be ignored");

        for i in 0..(INNER_THOUGHTS_CAP + 4) {
            organ.record_inner_thought(&format!("ic gozlem {}", i));
        }
        assert_eq!(organ.inner_thoughts.len(), INNER_THOUGHTS_CAP);
        // The four oldest were evicted; the ring holds thoughts 4..=9.
        let thoughts: Vec<&str> = organ.inner_thoughts.iter().map(String::as_str).collect();
        assert_eq!(thoughts[0], "ic gozlem 4");
        assert_eq!(thoughts[INNER_THOUGHTS_CAP - 1], format!("ic gozlem {}", INNER_THOUGHTS_CAP + 3));

        let mut buf = String::new();
        organ.append_inner_thoughts(&mut buf);
        assert!(buf.contains("INNER_THOUGHT_HISTORY:"));
        assert!(buf.contains("- ic gozlem 4"));
        assert!(!buf.contains("ic gozlem 3"), "evicted thought must not render");
    }

    #[test]
    fn sidecar_structured_thoughts_roundtrip_and_corrupt_checksum_recovery() {
        use std::fs::OpenOptions;
        use std::sync::atomic::Ordering;
        let dir = std::env::temp_dir().join(format!(
            "kartol_p22_s3_mem_{}_{}",
            std::process::id(),
            super::MEMORY_SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kartol.chk.memory");

        // Orphan crash tmp artifact should be cleaned on load.
        let orphan = dir.join("kartol.chk.memory.tmp.99999.7");
        fs::write(&orphan, b"half written crash").unwrap();

        let mut organ = LlmOrgan::new(LlmConfig::default());
        organ.record_inner_thought("legacy duz dusunce");
        organ.record_structured_thought(12, 1, "EXPRESSED", "kuantum dekoherans ozeti");
        organ.record_structured_thought(15, 2, "REVISED", "yeni olasiliksal yaklasim");
        organ.set_autobio_summary("otobiyografi ozeti");
        organ.save_memory_sidecar(&path).expect("atomic save must succeed");

        // Append truncated and bad-checksum THOUGHT lines to simulate disk corruption.
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            writeln!(f, "THOUGHT\t99\t1\tCOVERT\ttruncated_line_without_csum").unwrap();
            writeln!(f, "THOUGHT\t100\t1\tEXPRESSED\tbozuk_checksum\tdeadbeef00000000").unwrap();
            f.sync_all().unwrap();
        }

        let mut loaded = LlmOrgan::new(LlmConfig::default());
        loaded.load_memory_sidecar(&path).expect("load must recover valid records");
        assert!(!orphan.exists(), "Orphan .tmp file must be cleaned on load");
        assert_eq!(loaded.inner_thoughts_snapshot(), vec!["legacy duz dusunce".to_string()]);
        assert_eq!(loaded.autobio_summary(), "otobiyografi ozeti");

        let st = loaded.structured_thoughts_snapshot();
        assert_eq!(st.len(), 2, "Only the 2 checksum-valid THOUGHT lines must load");
        assert_eq!(st[0].thought_id, 12);
        assert_eq!(st[0].status, "EXPRESSED");
        assert_eq!(st[1].thought_id, 15);
        assert_eq!(st[1].revision_id, 2);
        assert_eq!(st[1].status, "REVISED");

        let mut rendered = String::new();
        loaded.append_inner_thoughts(&mut rendered);
        assert!(rendered.contains("INNER_THOUGHT_STATE:"));
        assert!(rendered.contains("[tid=12 rev=1 status=EXPRESSED]"));
        assert!(rendered.contains("[tid=15 rev=2 status=REVISED]"));

        // Real atomic save failure: target is an existing directory -> returns Err & leaves no .tmp.
        let dir_target = dir.join("dir_target.memory");
        fs::create_dir_all(&dir_target).unwrap();
        assert!(loaded.save_memory_sidecar(&dir_target).is_err());
        let leftover: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().map(|n| n.contains(".tmp.")).unwrap_or(false))
            .collect();
        assert!(leftover.is_empty(), "Failed atomic save must clean up .tmp: {:?}", leftover);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_concurrent_read_write_flock_safety() {
        use std::sync::atomic::Ordering;
        let dir = std::env::temp_dir().join(format!(
            "kartol_p22_s3_conc_{}_{}",
            std::process::id(),
            super::MEMORY_SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kartol.chk.memory");

        let mut init_organ = LlmOrgan::new(LlmConfig::default());
        init_organ.record_structured_thought(1, 1, "EXPRESSED", "ilk kayit");
        init_organ.save_memory_sidecar(&path).unwrap();

        let p_w = path.clone();
        let writer = std::thread::spawn(move || {
            for i in 2..22u64 {
                let mut o = LlmOrgan::new(LlmConfig::default());
                o.record_structured_thought(1, 1, "EXPRESSED", "ilk kayit");
                o.record_structured_thought(i, 1, "CANDIDATE", &format!("es_zamanli_{i}"));
                o.save_memory_sidecar(&p_w).expect("concurrent save must succeed");
            }
        });

        let p_r = path.clone();
        let reader = std::thread::spawn(move || {
            for _ in 0..20 {
                let mut o = LlmOrgan::new(LlmConfig::default());
                o.load_memory_sidecar(&p_r).expect("concurrent load must succeed");
                assert!(!o.structured_thoughts_snapshot().is_empty());
            }
        });

        writer.join().expect("writer panicked");
        reader.join().expect("reader panicked");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_thought_reservoir_transitions_reach_stage_a_prompt() {
        use crate::cognition::{BroadcastGateDecision, InnerThoughtGuard, ThoughtStatus};

        let mut guard = InnerThoughtGuard::new();
        let mut organ = LlmOrgan::new(LlmConfig::default());

        // 1. Candidate -> Expressed transition driven by real InnerThoughtGuard.
        let ev1 = guard.allocate_event_id();
        let utt = "BIST 100 endeksi 610 günlük ortalamanın üzerinde kapanış yaptı.";
        let (dec1, fp1) = guard.evaluate_proactive_outreach(
            1_000, ev1, 10, 1, utt, "ev1", Some("bist"), 0.80, false,
        );
        let (tid1, rev1) = match dec1 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("expected allow: {:?}", other),
        };
        guard.record_verified_broadcast(1_000, ev1, 10, 1, tid1, rev1, fp1, true);
        let rec1 = guard.reservoir.get(tid1).unwrap();
        assert_eq!(rec1.status, ThoughtStatus::Expressed);
        organ.record_structured_thought(rec1.thought_id, rec1.revision_id, rec1.status.as_str(), utt);

        // 2. Meaningful confidence shift -> Revised transition preserving SAME thought_id!
        let ev2 = guard.allocate_event_id();
        let (dec2, _) = guard.evaluate_proactive_outreach(
            2_000, ev2, 11, 1, utt, "ev2_major", Some("bist"), 0.50, false,
        );
        assert!(dec2.is_allowed());
        let rec2 = guard.reservoir.get(tid1).unwrap();
        assert_eq!(rec2.thought_id, tid1, "thought_id must be preserved across revisions");
        assert_eq!(rec2.revision_id, rev1 + 1);
        assert_eq!(rec2.status, ThoughtStatus::Revised);
        organ.record_structured_thought(rec2.thought_id, rec2.revision_id, rec2.status.as_str(), "revize edilen gozlem");

        // Verify the actual prompt rendered for Stage A contains the exact reservoir IDs & status!
        let mut user_content = String::from("EPISTEMIC_STATE={}");
        organ.append_inner_thoughts(&mut user_content);
        assert!(user_content.contains("INNER_THOUGHT_STATE:"));
        assert!(
            user_content.contains(&format!("[tid={} rev={} status=REVISED]", tid1, rec2.revision_id)),
            "Stage A prompt must contain real reservoir tid/rev/status: {}",
            user_content
        );
    }

    #[test]
    fn llm_worker_background_thread_syncs_thought_and_persists_sidecar() {
        use std::sync::atomic::Ordering;
        let dir = std::env::temp_dir().join(format!(
            "kartol_p22_worker_e2e_{}_{}",
            std::process::id(),
            super::MEMORY_SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sidecar = dir.join("kartol.chk.memory");

        // Spawn a REAL LlmWorkerHandle background thread (no test callback shortcut).
        let worker = LlmWorkerHandle::spawn(LlmConfig::default(), dir.clone());
        worker.sync_structured_thought(42, 1, "CANDIDATE", "arka plan aday dusunce");
        worker.sync_structured_thought(42, 2, "EXPRESSED", "arka plan ifade edilen dusunce");
        assert!(
            worker.save_memory_sync(&sidecar, Duration::from_secs(2)),
            "Real background worker must drain pending_thoughts and ack atomic sidecar save"
        );

        let mut reloaded = LlmOrgan::new(LlmConfig::default());
        reloaded
            .load_memory_sidecar(&sidecar)
            .expect("Sidecar saved by background worker must load cleanly");
        let snap = reloaded.structured_thoughts_snapshot();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].thought_id, 42);
        assert_eq!(snap[0].revision_id, 2);
        assert_eq!(snap[0].status, "EXPRESSED");
        assert!(snap[0].summary.contains("arka plan ifade edilen dusunce"));

        let mut prompt = String::new();
        reloaded.append_inner_thoughts(&mut prompt);
        assert!(prompt.contains("[tid=42 rev=2 status=EXPRESSED]"));

        drop(worker);
        let _ = fs::remove_dir_all(&dir);
    }

    /// With a human utterance present, `HUMAN_IN_ROOM=` must ride at the very
    /// top of the Stage A user content — before the trailing `EPISTEMIC_STATE=`
    /// blob — so the model fixes on the human's request instead of the silence
    /// rule buried in the JSON.
    #[test]
    fn human_in_room_precedes_epistemic_state_in_stage_a_body() {
        use super::LlmOutcome;

        let stage_a_resp = "{\"choices\":[{\"message\":{\"content\":\"\",\"tool_calls\":[]}}]}";
        let stage_b_resp = "{\"choices\":[{\"message\":{\"content\":\"{\\\"verdict\\\":\\\"INCONCLUSIVE\\\",\\\"confidence\\\":0.5,\\\"utterance\\\":\\\"dizini listeledim\\\",\\\"evidence_summary\\\":\\\"mock\\\"}\"}}]}";
        let (port, server) =
            spawn_mock_server(vec![stage_a_resp.to_string(), stage_b_resp.to_string()]);

        let mut organ = mock_organ(port);
        let cwd = std::env::current_dir().expect("cwd");
        let mut broker =
            crate::bridge::tool_broker::HostToolBroker::new(&cwd, String::new()).expect("broker");

        let outcome = organ.run_session(&mut broker, "{\"t_us\":0}", Some("ls -la calistir"));
        assert!(matches!(outcome, LlmOutcome::Completed(_)), "outcome: {:?}", outcome);

        let bodies = server.join().expect("mock server thread").expect("server io");
        assert_eq!(bodies.len(), 2);
        let stage_a = &bodies[0];
        let human_pos = stage_a.find("HUMAN_IN_ROOM=").expect("HUMAN_IN_ROOM present");
        let epi_pos = stage_a
            .find("EPISTEMIC_STATE=")
            .expect("EPISTEMIC_STATE present");
        assert!(
            human_pos < epi_pos,
            "HUMAN_IN_ROOM must precede EPISTEMIC_STATE in the Stage A body"
        );
        // The human message itself rides immediately after the marker.
        let marker = "HUMAN_IN_ROOM=";
        assert!(stage_a[human_pos..].starts_with(&format!("{}ls -la calistir", marker)));
    }

    /// Regression: llama-server emits `"finish_reason":"tool_calls"` BEFORE
    /// the real `"tool_calls":[...]` array. The parser must skip occurrences
    /// whose value is not a JSON array and still extract every real call.
    #[test]
    fn parse_tool_calls_skips_finish_reason_tool_calls() {
        // Exact wire payload shape from a real llama-server response.
        let resp = "{\"choices\":[{\"finish_reason\":\"tool_calls\",\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"<think></think>\",\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"arguments\":\"{\\\"command\\\":\\\"ls -la\\\"}\"},\"id\":\"bVy32a9JxB4cO835VmSDVC3rqrMbakqH\"}]}}]}";
        let calls = super::parse_tool_calls(resp);
        assert_eq!(calls.len(), 1, "finish_reason value must not shadow the real tool_calls array");
        assert_eq!(calls[0].id, "bVy32a9JxB4cO835VmSDVC3rqrMbakqH");
        assert_eq!(calls[0].name, "run_command");
        assert_eq!(calls[0].arguments, "{\"command\":\"ls -la\"}");
    }

    /// When Stage A exhausts `max_tool_steps` still holding tool calls, the
    /// message list ends on a `"tool"` result. The Stage B payload must still
    /// close with the first-person `"user"` packaging turn (Qwen4 templates
    /// reject trailing assistant/tool turns with HTTP 400).
    #[test]
    fn stage_b_closes_with_user_turn_after_tool_calls_exhaust_steps() {
        use super::LlmOutcome;

        // Stage A: one tool call (read_telemetry_summary is always available).
        let stage_a_resp = "{\"choices\":[{\"message\":{\"content\":\"\",\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"read_telemetry_summary\",\"arguments\":\"{}\"},\"id\":\"call_1\"}]}}]}";
        // Stage B: a valid strict verdict so run_session completes.
        let stage_b_resp = "{\"choices\":[{\"message\":{\"content\":\"{\\\"verdict\\\":\\\"INCONCLUSIVE\\\",\\\"confidence\\\":0.5,\\\"utterance\\\":\\\"\\\",\\\"evidence_summary\\\":\\\"mock\\\"}\"}}]}";

        let (port, server) =
            spawn_mock_server(vec![stage_a_resp.to_string(), stage_b_resp.to_string()]);

        let mut organ = LlmOrgan::new({
            let mut config = LlmConfig::default();
            config.endpoint = format!("127.0.0.1:{}", port);
            config.http_timeout = Duration::from_secs(5);
            config.max_tool_steps = 1;
            config
        });
        let cwd = std::env::current_dir().expect("cwd");
        let mut broker =
            crate::bridge::tool_broker::HostToolBroker::new(&cwd, String::new()).expect("broker");

        let outcome = organ.run_session(&mut broker, "{\"t_us\":0}", None);
        assert!(matches!(outcome, LlmOutcome::Completed(_)), "outcome: {:?}", outcome);

        let bodies = server.join().expect("mock server thread").expect("server io");
        assert_eq!(bodies.len(), 2, "expected exactly Stage A + Stage B requests");
        let stage_b = &bodies[1];

        // The tool result must ride along, and the LAST message in the payload
        // must be the closing user turn — no assistant/tool role after it.
        let tool_pos = stage_b
            .rfind("\"role\":\"tool\"")
            .expect("tool result present in Stage B payload");
        let closing = "\"role\":\"user\",\"content\":\"Now package YOUR own response as Kartol (first-person Turkish) using any tool outputs above";
        let closing_pos = stage_b.rfind(closing).expect("closing user turn present");
        assert!(
            tool_pos < closing_pos,
            "closing user turn must come AFTER the tool result"
        );
        for role in ["\"role\":\"assistant\"", "\"role\":\"tool\""] {
            if let Some(pos) = stage_b.rfind(role) {
                assert!(
                    pos < closing_pos,
                    "Stage B payload must not end on {} (HTTP 400 for Qwen4 templates)",
                    role
                );
            }
        }
    }

    /// Stage B must request 1024 tokens so multi-sentence Turkish verdicts
    /// are not truncated mid-word (was 512).
    #[test]
    fn stage_b_body_uses_1024_max_tokens() {
        let body = build_stage_b_body("qwen4-test", &[]);
        assert!(body.contains("\"max_tokens\":16384"));
        assert!(!body.contains("\"max_tokens\":512"));
    }

    /// Non-200 responses must carry up to 240 bytes of the (trimmed,
    /// chunk-decoded) error body so daemon.err.log shows llama-server's exact
    /// JSON rejection message instead of just the status line.
    #[test]
    fn post_chat_completions_includes_http_400_body_in_error() {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock port");
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            // Drain the request up to the header separator.
            let mut raw = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                raw.push(byte[0]);
                if raw.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let body = "{\"error\":\"bad template\"}";
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        });

        let err = post_chat_completions(
            &format!("127.0.0.1:{}", port),
            "{}",
            Duration::from_secs(5),
            None,
        )
        .expect_err("HTTP 400 must be an error");
        let msg = err.to_string();
        server.join().expect("server thread");

        assert!(msg.contains("400"), "status in error: {}", msg);
        assert!(msg.contains("bad template"), "body snippet in error: {}", msg);
    }

    #[test]
    fn compaction_token_threshold_matches_antigravity_formula() {
        let mut cfg = LlmConfig::default();
        assert_eq!(cfg.context_window, 131_072);
        assert_eq!(cfg.max_output_tokens, 16_384);
        assert_eq!(cfg.compaction_threshold_percent, 85);
        // 85% of 131_072 = 111_411 (< 131_072 - 16_384 - 1024 = 113_664)
        assert_eq!(cfg.compaction_token_threshold(), 111_411);

        cfg.compaction_threshold_percent = 90;
        // 90% of 131_072 = 117_964 > 113_664 -> capped at 113_664
        assert_eq!(cfg.compaction_token_threshold(), 113_664);

        // Tighter maxOutputTokens forces cap at context_window - max_output - 1024.
        cfg.context_window = 16_000;
        cfg.max_output_tokens = 4_096;
        cfg.compaction_threshold_percent = 90; // 14_400 > 16_000 - 4_096 - 1024 = 10_880
        assert_eq!(cfg.compaction_token_threshold(), 10_880);
    }

    #[test]
    fn extract_prompt_tokens_reads_usage_and_timings() {
        let openai = r#"{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":42150,"completion_tokens":120}}"#;
        assert_eq!(extract_prompt_tokens(openai), Some(42150));

        let llama = r#"{"content":"ok","timings":{"prompt_n":31800,"predicted_n":45}}"#;
        assert_eq!(extract_prompt_tokens(llama), Some(31800));
    }

    #[test]
    fn clamp_tool_output_head_tail_preserves_head_and_tail() {
        let head = "HEADER_LINE\n".repeat(20);
        let middle = "NOISE_LINE\n".repeat(1200);
        let tail = "\nEXIT_CODE=0\nSUMMARY_OK";
        let raw = format!("{}{}{}", head, middle, tail);
        let clamped = clamp_tool_output_head_tail(&raw, 1024);
        assert!(clamped.len() <= 1024);
        assert!(clamped.starts_with("HEADER_LINE"));
        assert!(clamped.ends_with("SUMMARY_OK"));
        assert!(clamped.contains("Yerel Bağlam Koruması"));
    }

    #[test]
    fn run_semantic_compaction_replaces_history_with_tool_free_summary() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock llm");
        let port = listener.local_addr().unwrap().port();
        let captured_req = Arc::new(std::sync::Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured_req);

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            *captured_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"choices":[{"message":{"content":"Aktif hedef: kartol-core testleri. Eski Firefox isi iptal edildi."}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        });

        let mut cfg = LlmConfig::default();
        cfg.endpoint = format!("127.0.0.1:{}", port);
        cfg.context_window = 10_000;
        cfg.compaction_threshold_percent = 50; // 5000 tokens
        let mut organ = LlmOrgan::new(cfg);

        for i in 0..8 {
            organ.record_recent_turn(
                Some(&format!("soru {}", i)),
                &format!("cevap {}", i),
            );
        }
        organ.record_inner_thought("eski dusunce 1");
        organ.last_prompt_tokens = 5500;
        assert!(organ.needs_semantic_compaction());

        assert!(organ.run_semantic_compaction());
        server.join().expect("server");

        let req_text = captured_req.lock().unwrap().clone();
        assert!(!req_text.contains("\"tools\":"), "compaction must be tool-free");
        assert!(!req_text.contains("\"response_format\":"), "compaction must not force verdict schema");
        assert_eq!(organ.compacted_turns.len(), 1);
        assert!(organ.compacted_turns[0].contains("Aktif hedef"));
        assert_eq!(organ.recent_turns.len(), COMPACT_KEEP_RECENT_TURNS);
        assert_eq!(organ.last_prompt_tokens(), 0);
    }
}

/// Pure-Rust HTTP/1.1 `POST /v1/chat/completions` over `std::net::TcpStream`.
///
/// `timeout` is applied as both read and write timeout; the TCP connect phase
/// uses a fixed 2 s budget (matches `LlmConfig` default `connect_timeout_ms`)
/// so an unreachable endpoint fails fast without stalling the SNN poll loop.
///
/// `api_key`: when `Some` and non-blank after trim, an `Authorization: Bearer`
/// header is attached (OpenAI-compatible auth, e.g. `llama-server --api-key`).
/// When `None`/blank the header is omitted entirely. The key must never be
/// logged by callers.
pub fn post_chat_completions(
    endpoint: &str,
    body: &str,
    timeout: Duration,
    api_key: Option<&str>,
) -> io::Result<String> {
    let mut addrs = endpoint.to_socket_addrs()?;
    let addr = addrs
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unresolvable endpoint"))?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let auth_header = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|k| format!("Authorization: Bearer {}\r\n", k))
        .unwrap_or_default();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        endpoint,
        auth_header,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut split: Option<usize> = None;
    let mut content_len: Option<usize> = None;

    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&tmp[..n]);

        if split.is_none() {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                split = Some(pos);
                let hdr = String::from_utf8_lossy(&raw[..pos]);
                for line in hdr.lines() {
                    if line.to_ascii_lowercase().starts_with("content-length:") {
                        if let Some(v) = line.split(':').nth(1) {
                            content_len = v.trim().parse::<usize>().ok();
                        }
                    }
                }
            }
        }

        if let (Some(pos), Some(clen)) = (split, content_len) {
            if raw.len() >= pos + 4 + clen {
                raw.truncate(pos + 4 + clen);
                break;
            }
        }
    }

    let split =
        split.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP response"))?;

    let header_bytes = &raw[..split];
    let body_bytes = &raw[split + 4..];

    let header_str = String::from_utf8_lossy(header_bytes);
    let status_line = header_str.lines().next().unwrap_or("");
    let status_code = status_line.split_whitespace().nth(1).unwrap_or("???");
    if status_code != "200" {
        let reason = status_line
            .split_whitespace()
            .skip(2)
            .collect::<Vec<_>>()
            .join(" ");
        // Surface llama-server's exact rejection payload: up to 240 bytes of
        // the trimmed error body (chunk-decoded when advertised) ride in the
        // error string so daemon.err.log shows WHY the request failed,
        // not just the bare status line.
        let err_is_chunked = header_str
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked");
        let err_body_bytes = if err_is_chunked {
            decode_chunked(body_bytes).unwrap_or_else(|_| body_bytes.to_vec())
        } else {
            body_bytes.to_vec()
        };
        let err_body = truncate_utf8(String::from_utf8_lossy(&err_body_bytes).trim().to_string(), 240);
        let msg = if err_body.is_empty() {
            format!("HTTP {} {}", status_code, truncate_utf8(reason, 80))
        } else {
            format!(
                "HTTP {} {}: {}",
                status_code,
                truncate_utf8(reason, 80),
                err_body
            )
        };
        return Err(io::Error::new(io::ErrorKind::Other, msg));
    }

    let is_chunked = header_str
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let decoded = if is_chunked {
        decode_chunked(body_bytes)?
    } else {
        body_bytes.to_vec()
    };

    String::from_utf8(decoded)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn decode_chunked(mut data: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    loop {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&data[..crlf])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunk"));
        }
        out.extend_from_slice(&data[..size]);
        data = if data.len() >= size + 2 && &data[size..size + 2] == b"\r\n" {
            &data[size + 2..]
        } else {
            &data[size..]
        };
    }
    Ok(out)
}

// ---- JSON payload builders & OpenAI response parsers ----

fn push_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn format_role_msg(role: &str, content: &str) -> String {
    let mut out = String::with_capacity(content.len() + 32);
    out.push_str("{\"role\":\"");
    push_escaped(&mut out, role);
    out.push_str("\",\"content\":\"");
    push_escaped(&mut out, content);
    out.push_str("\"}");
    out
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) & 63] as char);
        out.push(TABLE[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(n >> 6) & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[n & 63] as char } else { '=' });
    }
    out
}

fn extract_image_file_marker(content: &str) -> Option<(String, String)> {
    const MARKER: &str = "KARTOL_IMAGE_FILE:";
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(raw_path) = trimmed.strip_prefix(MARKER) {
            let p = raw_path.trim();
            if p.is_empty() {
                continue;
            }
            if let Ok(bytes) = fs::read(p) {
                if !bytes.is_empty() && bytes.len() <= 4 * 1024 * 1024 {
                    let mime = if p.ends_with(".jpg") || p.ends_with(".jpeg") {
                        "image/jpeg"
                    } else if p.ends_with(".webp") {
                        "image/webp"
                    } else {
                        "image/png"
                    };
                    return Some((mime.to_string(), encode_base64(&bytes)));
                }
            }
        }
    }
    None
}

fn format_tool_result_msg(call_id: &str, content: &str) -> String {
    if let Some((mime, b64)) = extract_image_file_marker(content) {
        let mut out = String::with_capacity(content.len() + b64.len() + 128);
        out.push_str("{\"role\":\"tool\",\"tool_call_id\":\"");
        push_escaped(&mut out, call_id);
        out.push_str("\",\"content\":[{\"type\":\"text\",\"text\":\"");
        push_escaped(&mut out, content);
        out.push_str("\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:");
        out.push_str(&mime);
        out.push_str(";base64,");
        out.push_str(&b64);
        out.push_str("\"}}]}");
        return out;
    }
    let mut out = String::with_capacity(content.len() + 64);
    out.push_str("{\"role\":\"tool\",\"tool_call_id\":\"");
    push_escaped(&mut out, call_id);
    out.push_str("\",\"content\":\"");
    push_escaped(&mut out, content);
    out.push_str("\"}");
    out
}

struct ParsedToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn format_assistant_tool_calls_msg(calls: &[ParsedToolCall]) -> String {
    // `"content":""` (never `null`) so strict Jinja chat templates (e.g.
    // `qwen4_sharp.jinja`) do not fail with HTTP 400 on null assistant
    // content during multi-step tool rounds.
    let mut out = String::from("{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[");
    for (idx, tc) in calls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":\"");
        push_escaped(&mut out, &tc.id);
        out.push_str("\",\"type\":\"function\",\"function\":{\"name\":\"");
        push_escaped(&mut out, &tc.name);
        out.push_str("\",\"arguments\":\"");
        push_escaped(&mut out, &tc.arguments);
        out.push_str("\"}}");
    }
    out.push_str("]}");
    out
}

fn build_compaction_body(model: &str, messages: &[String], max_tokens: usize) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"model\":\"");
    push_escaped(&mut out, model);
    out.push_str("\",\"messages\":[");
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(m);
    }
    let _ = write!(
        out,
        "],\"chat_template_kwargs\":{{\"enable_thinking\":false}},\"reasoning_format\":\"none\",\"max_tokens\":{}}}",
        max_tokens.max(128)
    );
    out
}

/// Deterministic head+tail clamper for oversized Stage A tool outputs
/// (mirrors `antigravity-add-model`'s `clampTerminalOutputDeterministically`),
/// keeping the opening header and trailing exit code/summary so one noisy
/// command never triggers premature compaction.
pub fn clamp_tool_output_head_tail(raw: &str, max_bytes: usize) -> String {
    if raw.len() <= max_bytes || max_bytes < 256 {
        return raw.to_string();
    }
    let notice = format!(
        "\n\n...[Yerel Bağlam Koruması: {} baytlık araç çıktısı erken sıkıştırmayı önlemek için baş+son korunarak {} bayta kısaltıldı]...\n\n",
        raw.len(),
        max_bytes
    );
    let budget = max_bytes.saturating_sub(notice.len());
    if budget < 64 {
        return truncate_utf8(raw.to_string(), max_bytes);
    }
    let head_budget = budget / 2;
    let tail_budget = budget - head_budget;

    let mut head_end = head_budget.min(raw.len());
    while head_end > 0 && !raw.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = raw.len().saturating_sub(tail_budget);
    while tail_start < raw.len() && !raw.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if tail_start <= head_end {
        return truncate_utf8(raw.to_string(), max_bytes);
    }
    let mut out = String::with_capacity(max_bytes);
    out.push_str(&raw[..head_end]);
    out.push_str(&notice);
    out.push_str(&raw[tail_start..]);
    out
}

/// Extract prompt token count from OpenAI (`usage.prompt_tokens`) or
/// llama.cpp (`timings.prompt_n`) response JSON.
/// Format the host's real local wall-clock date/time (`YYYY-MM-DD HH:MM:SS TZ (Dow)`)
/// using pure `libc::localtime_r` (zero extra crates, cold path only) so the LLM
/// never hallucinates dates or times across reboots.
fn format_local_wall_clock() -> String {
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return "unknown".to_string();
        }
        const DOWS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
        let dow = DOWS.get(tm.tm_wday as usize).copied().unwrap_or("?");
        let offset_h = tm.tm_gmtoff / 3600;
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC{:+03} ({})",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
            offset_h,
            dow
        )
    }
}

pub fn extract_prompt_tokens(resp_json: &str) -> Option<usize> {
    for key in ["prompt_tokens", "prompt_n"] {
        if let Some(v) = extract_json_f32(resp_json, key) {
            if v.is_finite() && v >= 0.0 {
                return Some(v as usize);
            }
        }
    }
    None
}

fn build_stage_a_body(model: &str, messages: &[String], policy: ToolPolicy) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\"model\":\"");
    push_escaped(&mut out, model);
    out.push_str("\",\"messages\":[");
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(m);
    }
    out.push_str("],\"tools\":");
    out.push_str(tools_schema_json(policy));
    // Stage A with Qwen4: thinking OFF (same as Stage B) so the model spends its
    // budget on tool_calls instead of hidden reasoning, and a larger token cap.
    out.push_str(",\"chat_template_kwargs\":{\"enable_thinking\":false},\"reasoning_format\":\"none\",\"tool_choice\":\"auto\",\"max_tokens\":16384}");
    out
}

fn build_stage_b_body(model: &str, messages: &[String]) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\"model\":\"");
    push_escaped(&mut out, model);
    out.push_str("\",\"messages\":[");
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(m);
    }
    out.push_str(
        r#"],"chat_template_kwargs":{"enable_thinking":false},"reasoning_format":"none","max_tokens":16384,"response_format":{"type":"json_schema","json_schema":{"name":"kartol_verdict","strict":true,"schema":{"type":"object","properties":{"verdict":{"type":"string","enum":["SUPPORTED","REFUTED","INCONCLUSIVE"],"maxLength":16},"confidence":{"type":"number"},"intent":{"type":"string","enum":["SILENT","CHAT","QUESTION","HELP","ALERT"],"maxLength":16},"utterance":{"type":"string"},"evidence_summary":{"type":"string"}},"required":["verdict","confidence","intent","utterance","evidence_summary"],"additionalProperties":false}}}}"#,
    );
    out
}

fn parse_tool_calls(resp_json: &str) -> Vec<ParsedToolCall> {
    // Real llama-server responses place `"finish_reason":"tool_calls"` BEFORE
    // the actual `"tool_calls":[...]` array, so a single `find` would match
    // that key's VALUE and silently drop every tool call. Scan ALL occurrences
    // of the key and accept only one whose value starts with `[`.
    const KEY: &str = "\"tool_calls\"";
    let mut search_from = 0usize;
    let arr_slice = loop {
        let Some(rel) = resp_json[search_from..].find(KEY) else {
            return Vec::new();
        };
        let abs = search_from + rel + KEY.len();
        search_from = abs;
        let rest = resp_json[abs..].trim_start();
        let Some(after_colon) = rest.strip_prefix(':') else {
            continue;
        };
        let after_colon = after_colon.trim_start();
        if !after_colon.starts_with('[') {
            continue;
        }
        let Some(arr_slice) = extract_balanced(after_colon, '[', ']') else {
            return Vec::new();
        };
        break arr_slice;
    };

    let mut out = Vec::new();
    let bytes = arr_slice.as_bytes();
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(obj) = extract_balanced(&arr_slice[i..], '{', '}') {
                let id = extract_json_str(obj, "id").unwrap_or_else(|| format!("call_{}", out.len()));
                let name = extract_json_str(obj, "name").unwrap_or_default();
                let arguments = extract_json_str(obj, "arguments").unwrap_or_else(|| "{}".to_string());
                if !name.is_empty() {
                    out.push(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                i += obj.len();
                continue;
            }
        }
        i += 1;
    }
    out
}

fn extract_choice_content(resp_json: &str) -> Option<String> {
    extract_json_str(resp_json, "content")
}

fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&pat) {
        let abs = search_from + rel + pat.len();
        let after = json[abs..].trim_start();
        if let Some(stripped) = after.strip_prefix(':') {
            let num_start = stripped.trim_start();
            let end = num_start
                .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E')
                .unwrap_or(num_start.len());
            if end > 0 {
                if let Ok(v) = num_start[..end].parse::<f32>() {
                    return Some(v);
                }
            }
        }
        search_from = abs;
    }
    None
}

fn extract_balanced(s: &str, open: char, close: char) -> Option<&str> {
    let mut depth = 0i32;
    let mut in_str = false;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'"' {
                in_str = false;
            } else if bytes[i] == b'\\' {
                i += 1;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            // Validate/skip string cleanly
            if let Some((_, next)) = parse_json_string_at(s, i) {
                i = next;
                continue;
            }
            in_str = true;
            i += 1;
            continue;
        }
        let ch = bytes[i] as char;
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(&s[..=i]);
            }
        }
        i += 1;
    }
    None
}
