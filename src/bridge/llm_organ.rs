//! Pure-Rust 2-stage OpenAI-compatible HTTP client for the external specialist
//! vocal/analytical organ (`Qwen4-35B-A3B` via `llama-server`).
//!
//! Runs off the SNN hot loop on a dedicated worker thread (`LlmWorkerHandle`).
//! Stage A executes up to `max_tool_steps = 12` `HostToolBroker` turns.
//! Stage B enforces `enable_thinking: false` + `reasoning_format: "none"` +
//! `json_schema` verdict extraction (preserving short GBNF strings).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use crate::bridge::policy::PolicyConfig;
use crate::bridge::tool_broker::{
    extract_json_str, parse_json_string_at, tools_schema_json, truncate_utf8, HostToolBroker,
    ToolPolicy,
};

/// Configuration and circuit-breaker limits for `LlmOrgan`.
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
}

impl Default for LlmConfig {
    fn default() -> Self {
        LlmConfig {
            endpoint: "127.0.0.1:8080".to_string(),
            model: "qwen4-35b-a3b".to_string(),
            daily_budget: 0, // 0 = unlimited locally (cold path); policy.conf can still cap it.
            max_tool_steps: 12,
            wall_timeout: Duration::from_secs(180),
            http_timeout: Duration::from_secs(60),
            tool_policy: ToolPolicy::Autonomous,
            api_key: None,
            policy_config: PolicyConfig::default(),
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

#[derive(Clone, Debug)]
pub struct LlmVerdict {
    pub verdict: VerdictKind,
    pub confidence: f32,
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
}

/// Bounded ring-buffer capacity for the short-term room memory (cold path).
const RECENT_TURNS_CAP: usize = 6;

/// Blocking 2-stage specialist session state (runs inside `LlmWorkerHandle` thread).
pub struct LlmOrgan {
    pub config: LlmConfig,
    calls_today: u32,
    window_start: Instant,
    /// Short-term room memory: bounded `(role, text)` turns, newest last.
    recent_turns: VecDeque<(String, String)>,
}

impl LlmOrgan {
    pub fn new(config: LlmConfig) -> Self {
        LlmOrgan {
            config,
            calls_today: 0,
            window_start: Instant::now(),
            recent_turns: VecDeque::with_capacity(RECENT_TURNS_CAP),
        }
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

    /// Record one completed exchange into the bounded ring buffer (max
    /// `RECENT_TURNS_CAP` turns, oldest evicted first).
    fn record_recent_turn(&mut self, human_utterance: Option<&str>, utterance: &str) {
        if let Some(msg) = human_utterance {
            self.recent_turns.push_back(("user".to_string(), msg.to_string()));
        }
        let clean = sanitize_room_utterance(utterance);
        if !clean.is_empty() {
            self.recent_turns.push_back(("kartol".to_string(), clean));
        }
        while self.recent_turns.len() > RECENT_TURNS_CAP {
            self.recent_turns.pop_front();
        }
    }

    /// Execute one bounded 2-stage session (`Stage A` tools -> `Stage B` json_schema).
    pub fn run_session(
        &mut self,
        broker: &mut HostToolBroker,
        epistemic_packet_json: &str,
        human_utterance: Option<&str>,
    ) -> LlmOutcome {
        self.run_session_with_context(broker, epistemic_packet_json, human_utterance, None)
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
    ) -> LlmOutcome {
        if self.window_start.elapsed() >= Duration::from_secs(86_400) {
            self.calls_today = 0;
            self.window_start = Instant::now();
        }
        if self.config.daily_budget > 0 && self.calls_today >= self.config.daily_budget {
            return LlmOutcome::BudgetExhausted;
        }

        let session_start = Instant::now();
        let system_prompt = system_prompt_for(self.config.tool_policy);

        let mut user_content = String::with_capacity(epistemic_packet_json.len() + 256);
        let _ = write!(user_content, "EPISTEMIC_STATE={}", epistemic_packet_json);
        let roots = if !self.config.policy_config.explore_roots.is_empty() {
            &self.config.policy_config.explore_roots
        } else {
            &broker.policy_config().explore_roots
        };
        if !roots.is_empty() {
            let _ = write!(user_content, "\nEXPLORE_ROOTS=");
            for (idx, r) in roots.iter().enumerate() {
                if idx > 0 {
                    user_content.push(',');
                }
                let _ = write!(user_content, "{}", r.display());
            }
        }
        if let Some(msg) = human_utterance {
            let _ = write!(user_content, "\nHUMAN_IN_ROOM={}", msg);
        }
        if let Some(rc) = room_context {
            if !rc.is_empty() {
                let _ = write!(user_content, "\nROOM_CONTEXT={}", rc);
            }
        }
        self.append_recent_history(&mut user_content);

        let mut messages: Vec<String> = Vec::with_capacity(12);
        messages.push(format_role_msg("system", system_prompt));
        messages.push(format_role_msg("user", &user_content));

        // ---- Stage A: up to max_tool_steps read-only HostToolBroker iterations ----
        let mut tool_calls_made = 0usize;
        for _step in 0..self.config.max_tool_steps {
            if session_start.elapsed() >= self.config.wall_timeout {
                break;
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

            let calls = parse_tool_calls(&resp_json);
            if calls.is_empty() {
                if let Some(content) = extract_choice_content(&resp_json) {
                    if !content.is_empty() {
                        messages.push(format_role_msg("assistant", &content));
                        // Strict chat templates (Qwen4 Jinja in llama-server)
                        // reject a conversation that ends on an "assistant"
                        // turn with HTTP 400 Bad Request. Always close the
                        // message list with a "user" turn before Stage B so
                        // the verdict request is template-legal.
                        messages.push(format_role_msg(
                            "user",
                            "Now emit ONLY the strict JSON verdict object matching the schema.",
                        ));
                    }
                }
                break;
            }

            messages.push(format_assistant_tool_calls_msg(&calls));
            for tc in calls {
                tool_calls_made += 1;
                let result = broker.execute_tool(&tc.name, &tc.arguments);
                messages.push(format_tool_result_msg(&tc.id, &result));
            }
        }

        // ---- Stage B: enable_thinking=false + strict json_schema verdict ----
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
        let utterance = truncate_utf8(
            extract_json_str(json_slice, "utterance").unwrap_or_default(),
            1024,
        );
        let evidence_summary = truncate_utf8(
            extract_json_str(json_slice, "evidence_summary").unwrap_or_default(),
            1024,
        );

        self.calls_today = self.calls_today.saturating_add(1);
        self.record_recent_turn(human_utterance, &utterance);
        LlmOutcome::Completed(LlmVerdict {
            verdict: VerdictKind::parse(&verdict_str),
            confidence,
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
        ToolPolicy::Autonomous => "You are Kartol, an autonomous SNN cognitive core that speaks directly to the human in first person. Reply in natural, concise Turkish as yourself; never refer to kartol-core in the third person and never present yourself as an external assistant or organ talking about kartol-core. Do not read raw internal telemetry values or surprise_z numbers aloud unless the human explicitly asks for metrics. You have open filesystem and shell tool access (list_dir, read_file_slice, search_code, write_file, append_file, run_command, read_telemetry_summary) bounded only by OS user permissions. Explore, verify, create, or execute what is genuinely needed. Silence rule: if the epistemic packet has no HUMAN_IN_ROOM field (autonomous endogenous check-in) and you have nothing genuinely new to report, return \"utterance\": \"\" and keep your internal observation in \"evidence_summary\" only. If HUMAN_IN_ROOM is present, always answer the human naturally in \"utterance\". If telemetry shows room_event=peer_entered with no HUMAN_IN_ROOM, a human just entered the room; you may naturally greet them or stay quiet, as you choose.",
        ToolPolicy::ReadOnlyJailed => "You are Kartol, an autonomous SNN cognitive core that speaks directly to the human in first person. Reply in natural, concise Turkish as yourself; never refer to kartol-core in the third person and never present yourself as an external assistant or organ talking about kartol-core. Do not read raw internal telemetry values or surprise_z numbers aloud unless the human explicitly asks for metrics. Use the read-only tools when you need to verify files or telemetry mentioned in the epistemic packet. Silence rule: if the epistemic packet has no HUMAN_IN_ROOM field (autonomous endogenous check-in) and you have nothing genuinely new to report, return \"utterance\": \"\" and keep your internal observation in \"evidence_summary\" only. If HUMAN_IN_ROOM is present, always answer the human naturally in \"utterance\". If telemetry shows room_event=peer_entered with no HUMAN_IN_ROOM, a human just entered the room; you may naturally greet them or stay quiet, as you choose.",
    }
}

#[derive(Clone, Debug)]
pub struct LlmRequest {
    pub tag_id: u64,
    pub epistemic_packet_json: String,
    pub human_utterance: Option<String>,
    pub telemetry_summary: String,
}

#[derive(Clone, Debug)]
pub struct LlmResponse {
    pub tag_id: u64,
    pub outcome: LlmOutcome,
}

/// Non-blocking handle running `LlmOrgan` on a dedicated background thread so
/// the SNN `libc::poll` loop never stalls waiting on HTTP/LLM inference.
pub struct LlmWorkerHandle {
    tx_req: SyncSender<LlmRequest>,
    rx_resp: Receiver<LlmResponse>,
}

impl LlmWorkerHandle {
    pub fn spawn(config: LlmConfig, root_dir: PathBuf) -> Self {
        let (tx_req, rx_req) = mpsc::sync_channel::<LlmRequest>(1);
        let (tx_resp, rx_resp) = mpsc::sync_channel::<LlmResponse>(4);

        thread::spawn(move || {
            let policy = config.tool_policy;
            let policy_config = config.policy_config.clone();
            let mut organ = LlmOrgan::new(config);
            while let Ok(req) = rx_req.recv() {
                // Extract room context for this turn BEFORE the telemetry
                // summary is moved into the per-request broker (cold path).
                let peer_present =
                    telemetry_field(&req.telemetry_summary, "peer_present") == Some("true");
                let room_event =
                    telemetry_field(&req.telemetry_summary, "room_event").unwrap_or("none");
                let uptime_s = parse_t_us(&req.epistemic_packet_json)
                    .map(|t| t / 1_000_000)
                    .unwrap_or(0);
                let room_context = format!(
                    "peer_present={},room_event={},uptime_s={}",
                    peer_present, room_event, uptime_s
                );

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
                    ),
                    Err(e) => LlmOutcome::ProtocolError(format!("tool broker init failed: {}", e)),
                };
                if tx_resp
                    .send(LlmResponse {
                        tag_id: req.tag_id,
                        outcome,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });

        LlmWorkerHandle { tx_req, rx_resp }
    }

    #[inline]
    pub fn try_submit(&self, req: LlmRequest) -> bool {
        self.tx_req.try_send(req).is_ok()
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
    use super::{sanitize_room_utterance, system_prompt_for, LlmConfig, LlmOrgan};
    use crate::bridge::tool_broker::ToolPolicy;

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
    fn recent_turns_caps_at_six() {
        let mut organ = LlmOrgan::new(LlmConfig::default());
        for i in 0..10 {
            organ.record_recent_turn(None, &format!("tur{}", i));
        }
        assert_eq!(organ.recent_turns.len(), 6);
        let turns: Vec<_> = organ.recent_turns.iter().collect();
        assert_eq!(turns[0], &("kartol".to_string(), "tur4".to_string()));
        assert_eq!(turns[5], &("kartol".to_string(), "tur9".to_string()));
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

    /// Stage A returns non-empty assistant text with no tool calls: the Stage
    /// B request payload must end its `messages` array on a `"user"` turn,
    /// never on `"assistant"` (Qwen4 Jinja templates in llama-server reject a
    /// trailing assistant turn with HTTP 400). Verified against a local mock
    /// HTTP server — no real llama-server required.
    #[test]
    fn stage_b_payload_ends_with_user_turn_after_text_only_stage_a() {
        use std::io::{self, ErrorKind, Read as _, Write as _};
        use std::net::TcpListener;
        use std::time::Duration;

        use super::LlmOutcome;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock port");
        let port = listener.local_addr().unwrap().port();

        // Stage A: plain assistant prose, empty tool_calls -> organ must push
        // the closing user turn and move to Stage B.
        let stage_a_resp = "{\"choices\":[{\"message\":{\"content\":\"Oda sessiz; kisa bir gozlem notu birakiyorum.\",\"tool_calls\":[]}}]}";
        // Stage B: a valid strict verdict so run_session completes.
        let stage_b_resp = "{\"choices\":[{\"message\":{\"content\":\"{\\\"verdict\\\":\\\"INCONCLUSIVE\\\",\\\"confidence\\\":0.5,\\\"utterance\\\":\\\"\\\",\\\"evidence_summary\\\":\\\"mock\\\"}\"}}]}";

        let server = std::thread::spawn(move || -> std::io::Result<Vec<String>> {
            let mut bodies = Vec::with_capacity(2);
            for resp in [stage_a_resp, stage_b_resp] {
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

        let mut config = LlmConfig::default();
        config.endpoint = format!("127.0.0.1:{}", port);
        config.http_timeout = Duration::from_secs(5);
        let mut organ = LlmOrgan::new(config);
        let cwd = std::env::current_dir().expect("cwd");
        let mut broker =
            crate::bridge::tool_broker::HostToolBroker::new(&cwd, String::new()).expect("broker");

        let outcome = organ.run_session(&mut broker, "{\"t_us\":0}", None);
        assert!(matches!(outcome, LlmOutcome::Completed(_)), "outcome: {:?}", outcome);

        let bodies = server.join().expect("mock server thread").expect("server io");
        assert_eq!(bodies.len(), 2, "expected exactly Stage A + Stage B requests");
        let stage_b = &bodies[1];

        // The last message in the Stage B payload must be the closing user
        // turn — and no assistant role may appear after it.
        let closing = "\"role\":\"user\",\"content\":\"Now emit ONLY the strict JSON verdict object matching the schema.\"";
        let closing_pos = stage_b.rfind(closing).expect("closing user turn present");
        if let Some(assistant_pos) = stage_b.rfind("\"role\":\"assistant\"") {
            assert!(
                assistant_pos < closing_pos,
                "Stage B payload ends on an assistant turn (HTTP 400 for Qwen4 templates)"
            );
        }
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
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("HTTP {} {}", status_code, truncate_utf8(reason, 80)),
        ));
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

fn format_tool_result_msg(call_id: &str, content: &str) -> String {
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
    let mut out = String::from("{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[");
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
    out.push_str(",\"tool_choice\":\"auto\",\"max_tokens\":512}");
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
        r#"],"chat_template_kwargs":{"enable_thinking":false},"reasoning_format":"none","max_tokens":512,"response_format":{"type":"json_schema","json_schema":{"name":"kartol_verdict","strict":true,"schema":{"type":"object","properties":{"verdict":{"type":"string","enum":["SUPPORTED","REFUTED","INCONCLUSIVE"],"maxLength":16},"confidence":{"type":"number"},"utterance":{"type":"string"},"evidence_summary":{"type":"string"}},"required":["verdict","confidence","utterance","evidence_summary"],"additionalProperties":false}}}}"#,
    );
    out
}

fn parse_tool_calls(resp_json: &str) -> Vec<ParsedToolCall> {
    let Some(tc_key_pos) = resp_json.find("\"tool_calls\"") else {
        return Vec::new();
    };
    let rest = &resp_json[tc_key_pos + "\"tool_calls\"".len()..];
    let Some(colon) = rest.find(':') else {
        return Vec::new();
    };
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('[') {
        return Vec::new();
    }
    let Some(arr_slice) = extract_balanced(after_colon, '[', ']') else {
        return Vec::new();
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
