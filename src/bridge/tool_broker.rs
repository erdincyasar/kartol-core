//! Read-only host tool broker jailed inside a canonical root directory.
//!
//! No write or shell execution tools exist. Every path argument (including
//! symlinks traversed during `search_code`) is checked via `fs::canonicalize`
//! against `canon_root`. Session evidence is capped at 64 KiB.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Maximum total evidence bytes handed back to the LLM per session (64 KiB).
pub const MAX_SESSION_EVIDENCE_BYTES: usize = 65_536;
/// Maximum bytes returned by a single tool invocation (8 KiB).
pub const MAX_SINGLE_TOOL_BYTES: usize = 8_192;

/// Read-only host tool broker enforcing canonical root jail and byte budgets.
pub struct HostToolBroker {
    canon_root: PathBuf,
    pub used_bytes: usize,
    telemetry_summary: String,
}

impl HostToolBroker {
    pub fn new(root: &Path, telemetry_summary: String) -> io::Result<Self> {
        let canon_root = fs::canonicalize(root)?;
        Ok(HostToolBroker {
            canon_root,
            used_bytes: 0,
            telemetry_summary,
        })
    }

    pub fn root(&self) -> &Path {
        &self.canon_root
    }

    /// Resolve `rel` strictly inside `self.canon_root`, rejecting traversal or escaping symlinks.
    pub fn resolve_jailed(&self, rel: &str) -> Result<PathBuf, String> {
        if rel.contains('\0') {
            return Err("error: invalid NUL byte in path".to_string());
        }
        let trimmed = rel.trim();
        let candidate = if trimmed.is_empty() || trimmed == "." {
            self.canon_root.clone()
        } else {
            let p = Path::new(trimmed);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.canon_root.join(p)
            }
        };
        let canon = fs::canonicalize(&candidate)
            .map_err(|e| format!("error: cannot access '{}': {}", trimmed, e))?;
        if !canon.starts_with(&self.canon_root) {
            return Err("error: path escapes root jail".to_string());
        }
        Ok(canon)
    }

    /// Execute one read-only tool call and return bounded UTF-8 text evidence.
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
            _ => "error: unknown or forbidden tool".to_string(),
        };

        let cap = MAX_SINGLE_TOOL_BYTES.min(remaining);
        let bounded = truncate_utf8(raw, cap);
        self.used_bytes = self.used_bytes.saturating_add(bounded.len());
        bounded
    }

    fn tool_list_dir(&self, rel: &str) -> String {
        let dir = match self.resolve_jailed(rel) {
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
            if let Ok(canon) = fs::canonicalize(&path) {
                if !canon.starts_with(&self.canon_root) {
                    continue;
                }
            } else {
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
        let file = match self.resolve_jailed(rel) {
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

    fn tool_search_code(&self, rel: &str, pattern: &str) -> String {
        let start = match self.resolve_jailed(rel) {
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
        if !canon_dir.starts_with(&self.canon_root) {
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
            if !canon_entry.starts_with(&self.canon_root) {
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
            .strip_prefix(&self.canon_root)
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

/// OpenAI-compatible `tools` JSON array schema for the 4 read-only tools.
pub fn tools_schema_json() -> &'static str {
    r#"[{"type":"function","function":{"name":"list_dir","description":"List files and subdirectories inside the watched root directory.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":128}},"additionalProperties":false}}},{"type":"function","function":{"name":"read_file_slice","description":"Read a bounded slice of lines from a file inside the watched root.","parameters":{"type":"object","properties":{"path":{"type":"string","maxLength":128},"start_line":{"type":"integer"},"max_lines":{"type":"integer"}},"required":["path"],"additionalProperties":false}}},{"type":"function","function":{"name":"search_code","description":"Search UTF-8 text files inside the watched root for an exact pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string","maxLength":128},"path":{"type":"string","maxLength":128}},"required":["pattern"],"additionalProperties":false}}},{"type":"function","function":{"name":"read_telemetry_summary","description":"Read the current SNN telemetry and hardware governor snapshot.","parameters":{"type":"object","properties":{},"additionalProperties":false}}}]"#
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
            let mut j = after_quote;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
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
