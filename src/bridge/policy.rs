//! Pure-Rust line-based `policy.conf` configuration and path/command guardrails.
//!
//! By default (`PolicyConfig::default()`), `kartol-core` operates with full
//! autonomous discovery open (`allow_write = true`, `allow_exec = true`,
//! empty `deny_paths`, empty `deny_commands`). Users can optionally restrict
//! paths, commands, capabilities, or LLM budgets via
//! `~/.config/kartol/policy.conf` or `--policy <PATH>`.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Pure-Rust `policy.conf` configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyConfig {
    pub deny_paths: Vec<PathBuf>,
    pub deny_commands: Vec<String>,
    pub explore_roots: Vec<PathBuf>,
    pub allow_write: bool,
    pub allow_exec: bool,
    pub daily_budget: Option<u32>,
    pub max_tool_steps: Option<usize>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        PolicyConfig {
            deny_paths: Vec::new(),
            deny_commands: Vec::new(),
            explore_roots: Vec::new(),
            allow_write: true,
            allow_exec: true,
            daily_budget: None,
            max_tool_steps: None,
        }
    }
}

impl PolicyConfig {
    /// Default user configuration file path: `$HOME/.config/kartol/policy.conf`.
    pub fn default_user_path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/kartol/policy.conf"))
    }

    /// Load a `key = value` policy file using only `std`.
    ///
    /// Missing files are NOT an error and return `Ok(PolicyConfig::default())`
    /// (completely open autonomous discovery).
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => {
                return Err(format!(
                    "failed to read policy file {}: {}",
                    path.display(),
                    e
                ))
            }
        };

        let mut cfg = PolicyConfig::default();
        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                return Err(format!(
                    "policy.conf:{}: expected 'key = value'",
                    line_no
                ));
            };
            let key = raw_key.trim();
            let val = raw_val.trim();
            match key {
                "deny_path" => {
                    if !val.is_empty() {
                        cfg.deny_paths.push(expand_tilde(val));
                    }
                }
                "deny_command" => {
                    if !val.is_empty() {
                        cfg.deny_commands.push(val.to_string());
                    }
                }
                "explore_root" => {
                    if !val.is_empty() {
                        cfg.explore_roots.push(expand_tilde(val));
                    }
                }
                "allow_write" => {
                    cfg.allow_write = parse_bool(val).ok_or_else(|| {
                        format!(
                            "policy.conf:{}: invalid boolean for allow_write: '{}'",
                            line_no, val
                        )
                    })?;
                }
                "allow_exec" => {
                    cfg.allow_exec = parse_bool(val).ok_or_else(|| {
                        format!(
                            "policy.conf:{}: invalid boolean for allow_exec: '{}'",
                            line_no, val
                        )
                    })?;
                }
                "daily_budget" => {
                    let n = val.parse::<u32>().map_err(|_| {
                        format!(
                            "policy.conf:{}: invalid u32 for daily_budget: '{}'",
                            line_no, val
                        )
                    })?;
                    cfg.daily_budget = Some(n);
                }
                "max_tool_steps" => {
                    let n = val.parse::<usize>().map_err(|_| {
                        format!(
                            "policy.conf:{}: invalid usize for max_tool_steps: '{}'",
                            line_no, val
                        )
                    })?;
                    cfg.max_tool_steps = Some(n);
                }
                other => {
                    return Err(format!(
                        "policy.conf:{}: unknown key '{}'",
                        line_no, other
                    ));
                }
            }
        }
        Ok(cfg)
    }

    /// Check whether `target` falls under any configured `deny_path` prefix,
    /// resolving symlinks or the nearest existing ancestor directory.
    pub fn is_path_denied(&self, target: &Path, cwd: Option<&Path>) -> bool {
        if self.deny_paths.is_empty() {
            return false;
        }
        let target_canon = canonicalize_best_effort(target);
        let target_lex = lexical_normalize(target);

        // Also check symlink target directly if `target` itself is an unresolved/dangling symlink.
        let dangling_canon = fs::read_link(target).ok().map(|lt| {
            let joined = if lt.is_absolute() {
                lt
            } else {
                target.parent().unwrap_or_else(|| Path::new("/")).join(lt)
            };
            canonicalize_best_effort(&joined)
        });

        for deny in &self.deny_paths {
            let deny_resolved = if !deny.is_absolute() {
                if let Some(base) = cwd {
                    base.join(deny)
                } else {
                    deny.clone()
                }
            } else {
                deny.clone()
            };
            let deny_canon = canonicalize_best_effort(&deny_resolved);
            let deny_lex = lexical_normalize(&deny_resolved);

            if target_canon.starts_with(&deny_canon)
                || target_lex.starts_with(&deny_lex)
                || target_lex.starts_with(&deny_canon)
            {
                return true;
            }
            if let Some(ref dc) = dangling_canon {
                if dc.starts_with(&deny_canon) || dc.starts_with(&deny_lex) {
                    return true;
                }
            }
        }
        false
    }

    /// Check whether a shell command string matches any `deny_command` substring
    /// (case-insensitive) or references any configured `deny_path`.
    pub fn is_command_denied(&self, command: &str, cwd: Option<&Path>) -> bool {
        let cmd_lower = command.to_ascii_lowercase();
        for pat in &self.deny_commands {
            let p = pat.trim().to_ascii_lowercase();
            if !p.is_empty() && cmd_lower.contains(&p) {
                return true;
            }
        }
        if self.deny_paths.is_empty() {
            return false;
        }
        let home = std::env::var("HOME").ok();
        for deny in &self.deny_paths {
            let deny_resolved = if !deny.is_absolute() {
                if let Some(base) = cwd {
                    base.join(deny)
                } else {
                    deny.clone()
                }
            } else {
                deny.clone()
            };

            let raw_str = deny.to_string_lossy();
            if !raw_str.is_empty() && command.contains(raw_str.as_ref()) {
                return true;
            }
            let resolved_str = deny_resolved.to_string_lossy();
            if !resolved_str.is_empty() && command.contains(resolved_str.as_ref()) {
                return true;
            }
            let canon = canonicalize_best_effort(&deny_resolved);
            let canon_str = canon.to_string_lossy();
            if !canon_str.is_empty() && command.contains(canon_str.as_ref()) {
                return true;
            }
            if let Some(ref h) = home {
                let h_path = Path::new(h);
                if let Ok(rel) = deny_resolved.strip_prefix(h_path) {
                    let tilde_form = if rel.as_os_str().is_empty() {
                        "~".to_string()
                    } else {
                        format!("~/{}", rel.display())
                    };
                    if command.contains(&tilde_form) {
                        return true;
                    }
                    let home_var_form = if rel.as_os_str().is_empty() {
                        "$HOME".to_string()
                    } else {
                        format!("$HOME/{}", rel.display())
                    };
                    if command.contains(&home_var_form) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Expand leading `~` or `~/` against `$HOME` (falling back to `/tmp`).
pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" || trimmed.starts_with("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        if trimmed == "~" {
            PathBuf::from(home)
        } else {
            PathBuf::from(home).join(&trimmed[2..])
        }
    } else {
        PathBuf::from(trimmed)
    }
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

pub(crate) fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut tail: Vec<Component<'_>> = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(canon_anc) = fs::canonicalize(cur) {
            let mut out = canon_anc;
            for comp in tail.into_iter().rev() {
                match comp {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        out.pop();
                    }
                    Component::Normal(s) => out.push(s),
                    _ => {}
                }
            }
            return out;
        }
        let mut comps = cur.components();
        match comps.next_back() {
            Some(c @ (Component::Normal(_) | Component::CurDir | Component::ParentDir)) => {
                tail.push(c);
                cur = comps.as_path();
            }
            _ => break,
        }
    }
    lexical_normalize(path)
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}
