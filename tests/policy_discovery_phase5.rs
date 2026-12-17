//! Görev 12 doğrulama testleri:
//! 1. `PolicyConfig` varsayılan açık keşif + `policy.conf` kısıtlama kuralları
//! 2. Boş `--watch` dizininde içsel keşif + oda sosyal mesajıyla `insights.jsonl` üretimi
//! 3. Kalıcı harici `--llm-endpoint` VRAM muafiyeti + `>= 92°C` termal freni

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::symlink;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kartol_core::bridge::{HostToolBroker, LlmConfig, LlmOrgan, LlmOutcome, PolicyConfig, ToolPolicy};
use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::sensory::GpuMetrics;

fn unique_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("krtl_g12_{}_{}_{}", tag, std::process::id(), nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 1024];
    let mut content_len = None;
    let mut header_end = None;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));

    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if line.to_ascii_lowercase().starts_with("content-length:") {
                                if let Some(v) = line.split(':').nth(1) {
                                    content_len = v.trim().parse::<usize>().ok();
                                }
                            }
                        }
                    }
                }
                if let (Some(hend), Some(clen)) = (header_end, content_len) {
                    if buf.len() >= hend + clen {
                        return String::from_utf8_lossy(&buf[hend..hend + clen]).into_owned();
                    }
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn spawn_mock_llama_server(max_requests: usize) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let (tx, rx) = mpsc::channel::<String>();

    thread::spawn(move || {
        for stream in listener.incoming().take(max_requests) {
            let Ok(mut st) = stream else { break };
            let req_body = read_http_request(&mut st);
            let _ = tx.send(req_body.clone());

            let is_stage_b = req_body.contains("kartol_verdict");
            let reply_json = if is_stage_b {
                let utt = if req_body.contains("HUMAN_IN_ROOM=") {
                    "Oda mesaji alindi, cevre kesfedildi."
                } else {
                    "Ic durtu ile sessiz ortam kesfi tamamlandi."
                };
                let verdict_obj = format!(
                    "{{\"verdict\":\"SUPPORTED\",\"confidence\":0.92,\"utterance\":\"{}\",\"evidence_summary\":\"empty-watch autonomous discovery\"}}",
                    utt
                );
                format!(
                    "{{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}]}}",
                    escape_json_str(&verdict_obj)
                )
            } else {
                "{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"Kesif tamam.\"},\"finish_reason\":\"stop\"}]}"
                    .to_string()
            };

            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply_json.len(),
                reply_json
            );
            let _ = st.write_all(http_resp.as_bytes());
            let _ = st.flush();
        }
    });

    (addr, rx)
}

#[test]
fn test_policy_conf_default_open_and_deny_rules() {
    let root = unique_dir("policy");
    let secret_dir = root.join("secret_vault");
    let allowed_dir = root.join("public_docs");
    fs::create_dir_all(&secret_dir).unwrap();
    fs::create_dir_all(&allowed_dir).unwrap();

    let secret_file = secret_dir.join("id_rsa.txt");
    let allowed_file = allowed_dir.join("readme.txt");
    fs::write(&secret_file, "TOP_SECRET_KEY\n").unwrap();
    fs::write(&allowed_file, "PUBLIC_KNOWLEDGE\n").unwrap();

    // Symlink inside allowed_dir pointing into secret_dir
    let sneaky_link = allowed_dir.join("sneaky_link.txt");
    symlink(&secret_file, &sneaky_link).unwrap();

    // 1) Missing policy.conf -> PolicyConfig::default() (completely open)
    let missing = root.join("nonexistent_policy.conf");
    let default_cfg = PolicyConfig::load_from_file(&missing).expect("missing policy.conf must not fail");
    assert_eq!(default_cfg, PolicyConfig::default());
    assert!(default_cfg.allow_write);
    assert!(default_cfg.allow_exec);
    assert!(default_cfg.deny_paths.is_empty());
    assert!(default_cfg.deny_commands.is_empty());

    let mut open_broker = HostToolBroker::new(&root, "open".to_string()).unwrap();
    let r_secret_open = open_broker.execute_tool(
        "read_file_slice",
        &format!(r#"{{"path":"{}"}}"#, secret_file.display()),
    );
    assert!(r_secret_open.contains("TOP_SECRET_KEY"));
    let w_open = open_broker.execute_tool(
        "write_file",
        &format!(r#"{{"path":"{}/open_note.txt","content":"ok\n"}}"#, allowed_dir.display()),
    );
    assert!(w_open.starts_with("ok: wrote"));
    let cmd_open = open_broker.execute_tool("run_command", r#"{"command":"echo policy-open-ok"}"#);
    assert!(cmd_open.contains("policy-open-ok"));

    // 2) Restricted policy.conf with deny_path, deny_command, allow_write = false, daily_budget = 0
    let conf_path = root.join("policy.conf");
    let conf_text = format!(
        "# Comment line\n\
         deny_path = {}\n\
         deny_command = rm -rf /\n\
         deny_command = SECRET_DUMP\n\
         explore_root = {}\n\
         allow_write = false\n\
         allow_exec = true\n\
         daily_budget = 0\n\
         max_tool_steps = 12\n",
        secret_dir.display(),
        allowed_dir.display()
    );
    fs::write(&conf_path, conf_text).unwrap();

    let loaded = PolicyConfig::load_from_file(&conf_path).expect("valid policy.conf must parse");
    assert!(!loaded.allow_write);
    assert!(loaded.allow_exec);
    assert_eq!(loaded.daily_budget, Some(0));
    assert_eq!(loaded.max_tool_steps, Some(12));
    assert_eq!(loaded.explore_roots, vec![allowed_dir.clone()]);

    let mut restricted = HostToolBroker::new_with_policy_config(
        &root,
        "restricted".to_string(),
        ToolPolicy::Autonomous,
        loaded.clone(),
    )
    .unwrap();

    // Direct access to denied dir & file blocked
    let deny_read = restricted.execute_tool(
        "read_file_slice",
        &format!(r#"{{"path":"{}"}}"#, secret_file.display()),
    );
    assert!(
        deny_read.contains("blocked by policy.conf deny_path"),
        "expected deny_path block, got: {}",
        deny_read
    );
    let deny_ls = restricted.execute_tool(
        "list_dir",
        &format!(r#"{{"path":"{}"}}"#, secret_dir.display()),
    );
    assert!(deny_ls.contains("blocked by policy.conf deny_path"));

    // Symlink pointing into denied dir MUST also be blocked
    let deny_sym = restricted.execute_tool(
        "read_file_slice",
        &format!(r#"{{"path":"{}"}}"#, sneaky_link.display()),
    );
    assert!(
        deny_sym.contains("blocked by policy.conf deny_path"),
        "symlink into deny_path must be blocked, got: {}",
        deny_sym
    );

    // search_code must not leak secret content
    let search = restricted.execute_tool("search_code", r#"{"pattern":"TOP_SECRET_KEY"}"#);
    assert!(!search.contains("TOP_SECRET_KEY"), "search_code leaked denied file: {}", search);

    // allow_write = false blocks write_file & append_file
    let deny_wr = restricted.execute_tool(
        "write_file",
        &format!(r#"{{"path":"{}/new.txt","content":"x"}}"#, allowed_dir.display()),
    );
    assert!(deny_wr.contains("blocked by policy.conf allow_write=false"));

    // deny_command (case-insensitive) and command referencing deny_path are blocked
    let deny_cmd = restricted.execute_tool("run_command", r#"{"command":"echo secret_dump"}"#);
    assert!(deny_cmd.contains("blocked by policy.conf deny_command"));
    let deny_cmd_path = restricted.execute_tool(
        "run_command",
        &format!(r#"{{"command":"cat {}"}}"#, secret_file.display()),
    );
    assert!(
        deny_cmd_path.contains("blocked by policy.conf deny_command"),
        "command referencing deny_path must be blocked, got: {}",
        deny_cmd_path
    );

    // Allowed dir & allowed command still work cleanly
    let ok_read = restricted.execute_tool(
        "read_file_slice",
        &format!(r#"{{"path":"{}"}}"#, allowed_file.display()),
    );
    assert!(ok_read.contains("PUBLIC_KNOWLEDGE"), "allowed read failed: {}", ok_read);
    let ok_cmd = restricted.execute_tool("run_command", r#"{"command":"echo allowed-exec"}"#);
    assert!(ok_cmd.contains("allowed-exec"));

    // Verify daily_budget = 0 means unlimited in LlmOrgan + EXPLORE_ROOTS injected
    let (addr, rx) = spawn_mock_llama_server(2);
    let mut lcfg = LlmConfig::default();
    lcfg.endpoint = addr;
    lcfg.daily_budget = 0; // unlimited
    lcfg.policy_config = loaded;
    let mut organ = LlmOrgan::new(lcfg);
    let out = organ.run_session(&mut restricted, "{\"t_us\":1}", None);
    assert!(matches!(out, LlmOutcome::Completed(_)), "daily_budget=0 must succeed: {:?}", out);
    let req = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(req.contains("EXPLORE_ROOTS="), "expected EXPLORE_ROOTS in prompt: {}", req);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_daemon_empty_watch_social_and_endogenous_discovery() {
    let base = unique_dir("empty_watch");
    let empty_watch = base.join("watch_empty");
    fs::create_dir_all(&empty_watch).unwrap();
    let sock_path = base.join("room.sock");
    let insights_path = base.join("insights.jsonl");
    let log_path = base.join("daemon.jsonl");

    // Expect at least 2 sessions (endogenous + social) * 2 HTTP calls = 4; allow extra room
    let (addr, rx) = spawn_mock_llama_server(12);
    let daemon_bin = env!("CARGO_BIN_EXE_kartol-daemon");
    let room_bin = env!("CARGO_BIN_EXE_kartol-room");

    let child = Command::new(daemon_bin)
        .arg("--watch")
        .arg(&empty_watch)
        .arg("--socket")
        .arg(&sock_path)
        .arg("--insights")
        .arg(&insights_path)
        .arg("--log")
        .arg(&log_path)
        .arg("--report-ms")
        .arg("400")
        .arg("--duration-secs")
        .arg("12")
        .arg("--llm-endpoint")
        .arg(&addr)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-daemon spawn failed");

    // Wait for socket creation
    let sock_deadline = Instant::now() + Duration::from_secs(4);
    while !sock_path.exists() && Instant::now() < sock_deadline {
        thread::sleep(Duration::from_millis(25));
    }
    assert!(sock_path.exists(), "daemon socket was not created");

    // 1) Wait for endogenous curiosity discovery in completely empty watch dir (no room message yet)
    let endo_deadline = Instant::now() + Duration::from_secs(8);
    let mut endo_lines = 0usize;
    while Instant::now() < endo_deadline {
        if let Ok(text) = fs::read_to_string(&insights_path) {
            endo_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
            if endo_lines >= 1 {
                break;
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert!(
        endo_lines >= 1,
        "expected endogenous discovery insight in empty --watch directory, got 0"
    );

    // 2) Send a social utterance from kartol-room
    let room_status = Command::new(room_bin)
        .arg("--socket")
        .arg(&sock_path)
        .arg("--say")
        .arg("etrafi kesfet")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("kartol-room failed");
    assert!(room_status.success(), "kartol-room exited non-zero: {:?}", room_status);

    // Wait for the social insight to arrive in insights.jsonl (>= 2 lines total)
    let social_deadline = Instant::now() + Duration::from_secs(5);
    let mut insights_content = String::new();
    let mut total_lines = 0usize;
    while Instant::now() < social_deadline {
        if let Ok(text) = fs::read_to_string(&insights_path) {
            total_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
            insights_content = text;
            if total_lines >= 2 {
                break;
            }
        }
        thread::sleep(Duration::from_millis(100));
    }

    // Stop daemon cleanly
    let pid = child.id() as libc::pid_t;
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "daemon failed: {:?}, stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(
        total_lines >= 2,
        "expected >= 2 insights (endogenous + social), got {}:\n{}",
        total_lines,
        insights_content
    );
    assert!(
        insights_content.contains("Oda mesaji alindi"),
        "expected social insight in insights.jsonl, got:\n{}",
        insights_content
    );

    // Verify EXPLORE_ROOTS was passed in LLM prompt
    let mut saw_explore_roots = false;
    while let Ok(req) = rx.try_recv() {
        if req.contains("EXPLORE_ROOTS=") {
            saw_explore_roots = true;
            break;
        }
    }
    assert!(saw_explore_roots, "expected EXPLORE_ROOTS in daemon LLM requests");

    // Verify governor_state / throttle in daemon JSONL heartbeat log are healthy
    let log_text = fs::read_to_string(&log_path).expect("daemon JSONL log missing");
    let heartbeats: Vec<&str> = log_text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(!heartbeats.is_empty(), "expected >= 1 heartbeat line");
    for hb in &heartbeats {
        assert!(
            !hb.contains("\"governor_state\":\"Braked\""),
            "unexpected Braked governor_state: {}",
            hb
        );
        if let Some(idx) = hb.find("\"throttle\":") {
            let rest = &hb[idx + "\"throttle\":".len()..];
            let end = rest.find(',').unwrap_or(rest.len());
            let thr: f32 = rest[..end].trim().parse().unwrap_or(0.0);
            assert!(thr >= 0.5, "unhealthy throttle {} in {}", thr, hb);
        }
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_external_llm_resident_vram_exemption_persists() {
    let mut gov = HardwareGovernor::default();
    // Persistent external --llm-endpoint mode
    gov.regime_b_sticky = true;
    gov.regime_b_active = true;

    let total = 8 * 1024 * 1024 * 1024u64;
    let vram_92_pct = GpuMetrics {
        total_bytes: total,
        used_bytes: (total as f64 * 0.92) as u64,
        free_bytes: (total as f64 * 0.08) as u64,
        temp_c: 64,
    };

    // Simulate repeated LLM response cycles with 92% VRAM and < 85 C temperature
    for _ in 0..8 {
        gov.set_regime_b_active(true);
        gov.set_regime_b_active(false); // must remain active due to sticky mode
        assert!(gov.regime_b_active);
        let thr_gpu = gov.update_gpu(vram_92_pct);
        let thr_sys = gov.update(0.35, 0.45, 0.92);
        assert_ne!(gov.state, SafetyMachine::Braked);
        assert!((thr_gpu - 1.0).abs() < 1e-6);
        assert!((thr_sys - 1.0).abs() < 1e-6);
        assert!(gov.can_enter_regime_b(0));
    }

    // Temperature >= 92 C MUST immediately brake even with sticky exemption active
    let hot_92 = GpuMetrics {
        temp_c: 92,
        ..vram_92_pct
    };
    let thr_hot = gov.update_gpu(hot_92);
    assert_eq!(gov.state, SafetyMachine::Braked);
    assert!((thr_hot - 0.1).abs() < 1e-6);
    assert!(!gov.can_enter_regime_b(0));
}
