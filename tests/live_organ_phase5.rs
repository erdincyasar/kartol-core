//! Phase 5 live-organ resilience tests: think-block/fence sanitization,
//! HTTP 503 handling, and malformed Stage B JSON parsing against a local
//! `TcpListener` mock server (no real `llama-server` required).

use std::io::{Read, Write};
use std::net::Shutdown;
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use kartol_core::bridge::{
    sanitize_llm_json_payload, HostToolBroker, LlmConfig, LlmOrgan, LlmOutcome, VerdictKind,
};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "kartol_live_organ_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Spawn a mock HTTP server that replies with `response` to every request
/// for `conns` connections, then returns its `127.0.0.1:port` address.
fn spawn_mock_server(response: String, conns: usize) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    thread::spawn(move || {
        for _ in 0..conns {
            let Ok((mut stream, _)) = listener.accept() else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            // Drain request headers, then the Content-Length body.
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let split = loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break None,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break Some(pos);
                        }
                    }
                    Err(_) => break None,
                }
            };
            if let Some(pos) = split {
                let hdr = String::from_utf8_lossy(&buf[..pos]).to_ascii_lowercase();
                let clen: usize = hdr
                    .lines()
                    .find(|l| l.starts_with("content-length:"))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                let have = buf.len().saturating_sub(pos + 4);
                let mut remaining = clen.saturating_sub(have);
                while remaining > 0 {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => remaining -= n.min(remaining),
                        Err(_) => break,
                    }
                }
            }
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Write);
        }
    });
    addr
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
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

fn http_200_response(content: &str) -> String {
    let body = format!(
        "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}}}}]}}",
        json_escape(content)
    );
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

#[test]
fn test_sanitize_llm_json_payload_handles_think_and_fences() {
    let verdict = "{\"summary\":\"ok\"}";

    // Plain fenced JSON.
    let fenced = format!("```json\n{}\n```", verdict);
    assert_eq!(sanitize_llm_json_payload(&fenced), verdict);

    // Leaked thinking block followed by fenced JSON.
    let leaked = format!("<think>dusunce</think>\n```json\n{}\n```", verdict);
    assert_eq!(sanitize_llm_json_payload(&leaked), verdict);

    // Think block containing braces + markdown fence together, plus surrounding prose.
    let mixed = format!(
        "Bazi govde metni <think>ignore {{fake}}</think>\n```json\n{}\n``` sonraki metin",
        verdict
    );
    assert_eq!(sanitize_llm_json_payload(&mixed), verdict);

    // Multiple think blocks.
    let multi = format!("<think>bir</think><think>iki</think>plain {}", verdict);
    assert_eq!(sanitize_llm_json_payload(&multi), verdict);

    // Already-clean input passes through unchanged.
    assert_eq!(sanitize_llm_json_payload(verdict), verdict);
}

#[test]
fn test_llm_organ_handles_http_503_without_panic() {
    let response = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 13\r\nConnection: close\r\n\r\nLoading model".to_string();
    let addr = spawn_mock_server(response, 1);

    let dir = temp_dir("http503");
    let mut cfg = LlmConfig::default();
    cfg.endpoint = addr;
    cfg.http_timeout = Duration::from_secs(5);
    let mut organ = LlmOrgan::new(cfg);
    let mut broker = HostToolBroker::new(&dir, "http503_test".to_string()).unwrap();

    let outcome = organ.run_session(&mut broker, "{\"t_us\":1}", None);
    println!("[LIVE-ORGAN-503] outcome={:?}", outcome);
    match outcome {
        LlmOutcome::Offline(msg) => {
            assert!(msg.contains("503"), "expected 503 in error: {}", msg);
        }
        other => panic!("expected Offline for 503, got {:?}", other),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_llm_organ_handles_malformed_json_and_think_leak() {
    let dirty_content = format!(
        "<think>verdict thinking {{not json}}</think>\n```json\n{{\"verdict\":\"SUPPORTED\",\"confidence\":0.9,\"utterance\":\"mock tamam\",\"evidence_summary\":\"mock\"}}\n```",
    );
    let addr = spawn_mock_server(http_200_response(&dirty_content), 2);

    let dir = temp_dir("thinkleak");
    let mut cfg = LlmConfig::default();
    cfg.endpoint = addr;
    cfg.http_timeout = Duration::from_secs(5);
    let mut organ = LlmOrgan::new(cfg);
    let mut broker = HostToolBroker::new(&dir, "thinkleak_test".to_string()).unwrap();

    let outcome = organ.run_session(&mut broker, "{\"t_us\":1}", None);
    println!("[LIVE-ORGAN-LEAK] outcome={:?}", outcome);
    match outcome {
        LlmOutcome::Completed(v) => {
            assert_eq!(v.verdict, VerdictKind::Supported);
            assert!((v.confidence - 0.9).abs() < 1e-6);
            assert_eq!(v.utterance, "mock tamam");
            assert_eq!(v.evidence_summary, "mock");
        }
        other => panic!("expected Completed with parsed verdict, got {:?}", other),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_daemon_offline_backoff_and_fast_autonomy() {
    // Bind then immediately drop a listener to obtain a definitely-closed port.
    let dead_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };

    let dir = temp_dir("offline_backoff");
    let log_path = dir.join("heartbeat.jsonl");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");
    let status = std::process::Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--llm-endpoint")
        .arg(format!("127.0.0.1:{}", dead_port))
        .arg("--duration-secs")
        .arg("2")
        .arg("--report-ms")
        .arg("500")
        .arg("--log")
        .arg(&log_path)
        .status()
        .expect("kartol-daemon başlatılamadı");
    assert!(status.success(), "daemon temiz exit 0 vermedi: {:?}", status);

    let raw = std::fs::read_to_string(&log_path).unwrap();
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines.len() >= 2,
        "en az 2 heartbeat satırı bekleniyordu, gelen: {}",
        lines.len()
    );
    for l in &lines {
        assert!(
            l.contains("\"llm_backoff_failures\":"),
            "heartbeat satırında llm_backoff_failures alanı yok: {}",
            l
        );
    }
    println!("[DAEMON-BACKOFF] {} heartbeat satırı, kapalı port {}", lines.len(), dead_port);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_kartol_room_interactive_quit_and_status() {
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};

    use kartol_core::ipc::{RoomInbound, RoomServer};

    let dir = temp_dir("room_interactive");
    let sock = dir.join("room.sock");
    let insights = dir.join("insights.jsonl");
    std::fs::write(
        &insights,
        "{\"t_ms\":1,\"from\":\"kartol\",\"verdict\":\"SUPPORTED\",\"confidence\":0.900,\"text\":\"eski mesaj 1\",\"summary\":\"s1\"}\n\
         {\"t_ms\":2,\"from\":\"kartol\",\"verdict\":\"SUPPORTED\",\"confidence\":0.800,\"text\":\"eski mesaj 2\",\"summary\":\"s2\"}\n",
    )
    .unwrap();

    // RoomServer with pre-seeded insights file; capture the human utterance.
    let sock2 = sock.clone();
    let insights2 = insights.clone();
    let got_utterance = Arc::new(Mutex::new(false));
    let got2 = Arc::clone(&got_utterance);
    let server = thread::spawn(move || {
        let mut srv = RoomServer::bind(&sock2, Some(&insights2)).unwrap();
        let mut buf = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            buf.clear();
            srv.poll_inbound(&mut buf);
            for ev in buf.drain(..) {
                if let RoomInbound::HumanUtterance(t) = ev {
                    if t == "merhaba oda" {
                        *got2.lock().unwrap() = true;
                        return;
                    }
                }
            }
            thread::sleep(Duration::from_millis(20));
        }
    });

    let room_bin = env!("CARGO_BIN_EXE_kartol-room");
    let mut child = Command::new(room_bin)
        .arg("--socket")
        .arg(&sock)
        .arg("--insights")
        .arg(&insights)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-room spawn failed");
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(b"/status\nmerhaba oda\n/quit\n").unwrap();
        stdin.flush().unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let _ = server.join();

    println!("[ROOM-INTERACTIVE] stdout:\n{}", stdout);
    assert!(out.status.success(), "room exit non-zero: {:?}", out.status);
    assert!(
        stdout.contains("eski mesaj 1") && stdout.contains("eski mesaj 2"),
        "insights.jsonl tail not shown by /status"
    );
    assert!(
        *got_utterance.lock().unwrap(),
        "RoomServer did not receive 'merhaba oda'"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_kartol_room_resends_message_after_reconnect() {
    use std::process::{Command, Stdio};

    use kartol_core::ipc::{RoomInbound, RoomServer};

    let dir = temp_dir("room_reconn");
    let sock = dir.join("room.sock");
    let mut srv1 = RoomServer::bind(&sock, None).unwrap();

    let room_bin = env!("CARGO_BIN_EXE_kartol-room");
    let mut child = Command::new(room_bin)
        .arg("--socket")
        .arg(&sock)
        .arg("--reconnect-retries")
        .arg("10")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-room spawn failed");
    let mut stdin = child.stdin.take().unwrap();

    // Wait for initial connection to register on srv1.
    let mut buf = Vec::new();
    let mut connected = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        buf.clear();
        srv1.poll_inbound(&mut buf);
        if buf
            .iter()
            .any(|ev| matches!(ev, RoomInbound::PeerEntered))
        {
            connected = true;
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }
    assert!(connected, "kartol-room failed to connect to srv1");

    // Simulate daemon restart: drop srv1, let reader hit EOF, then bind srv2.
    drop(srv1);
    thread::sleep(Duration::from_millis(150));
    let mut srv2 = RoomServer::bind(&sock, None).unwrap();

    // First line typed while disconnected must trigger reconnect AND be delivered.
    stdin
        .write_all(b"yeniden baglaninca gitmeli\n")
        .unwrap();
    stdin.flush().unwrap();

    let mut delivered = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        buf.clear();
        srv2.poll_inbound(&mut buf);
        if buf.iter().any(|ev| {
            matches!(ev, RoomInbound::HumanUtterance(t) if t == "yeniden baglaninca gitmeli")
        }) {
            delivered = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        delivered,
        "kartol-room dropped line instead of resending after reconnect"
    );

    stdin.write_all(b"/quit\n").unwrap();
    stdin.flush().unwrap();
    drop(stdin);

    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("[ROOM-RECONNECT] stdout:\n{}", stdout);
    assert!(out.status.success(), "room exit non-zero: {:?}", out.status);

    let _ = std::fs::remove_dir_all(&dir);
}


/// Spawn a mock server that captures the raw request text of each of `conns`
/// connections and replies with `response`. Returns the address and a channel
/// receiver yielding one raw request string per connection.
fn spawn_capture_server(response: String, conns: usize) -> (String, std::sync::mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    thread::spawn(move || {
        for _ in 0..conns {
            let Ok((mut stream, _)) = listener.accept() else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let split = loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break None,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break Some(pos);
                        }
                    }
                    Err(_) => break None,
                }
            };
            if let Some(pos) = split {
                let clen: usize = String::from_utf8_lossy(&buf[..pos])
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                let have = buf.len().saturating_sub(pos + 4);
                let mut remaining = clen.saturating_sub(have);
                while remaining > 0 {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => remaining -= n.min(remaining),
                        Err(_) => break,
                    }
                }
            }
            let raw = String::from_utf8_lossy(&buf).to_string();
            let _ = tx.send(raw);
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (addr, rx)
}

/// Drain all requests captured so far (non-blocking after a short wait).
fn drain_captured(rx: &std::sync::mpsc::Receiver<String>) -> Vec<String> {
    let mut out = Vec::new();
    while let Ok(r) = rx.recv_timeout(Duration::from_millis(300)) {
        out.push(r);
    }
    out
}

#[test]
fn test_llm_organ_bearer_auth_header_optional() {
    let verdict_content =
        "{\"verdict\":\"SUPPORTED\",\"confidence\":0.9,\"utterance\":\"ok\",\"evidence_summary\":\"ok\"}";
    // 2 runs x 2 requests (Stage A + Stage B) = 4 captured connections.
    let (addr, rx) = spawn_capture_server(http_200_response(verdict_content), 4);
    let dir = temp_dir("bearer_auth");

    // --- Case 1: api_key set -> Authorization: Bearer header must be present.
    let mut cfg = LlmConfig::default();
    cfg.endpoint = addr.clone();
    cfg.api_key = Some("sk-test-secret".to_string());
    cfg.http_timeout = Duration::from_secs(5);
    let mut organ = LlmOrgan::new(cfg);
    let mut broker = HostToolBroker::new(&dir, "bearer_auth_test".to_string()).unwrap();
    let outcome = organ.run_session(&mut broker, "{\"t_us\":1}", None);
    assert!(
        matches!(outcome, LlmOutcome::Completed(_)),
        "expected Completed with Bearer auth, got {:?}",
        outcome
    );
    let reqs = drain_captured(&rx);
    assert_eq!(reqs.len(), 2, "Stage A + Stage B istekleri bekleniyordu");
    assert!(
        reqs.iter()
            .all(|r| r.contains("Authorization: Bearer sk-test-secret")),
        "Bearer başlığı her iki istekte de bulunmalıydı: {:?}",
        reqs
    );

    // --- Case 2: api_key None -> no Authorization header at all.
    let mut cfg2 = LlmConfig::default();
    cfg2.endpoint = addr.clone();
    cfg2.api_key = None;
    cfg2.http_timeout = Duration::from_secs(5);
    let mut organ2 = LlmOrgan::new(cfg2);
    let mut broker2 = HostToolBroker::new(&dir, "bearer_auth_test2".to_string()).unwrap();
    let outcome2 = organ2.run_session(&mut broker2, "{\"t_us\":1}", None);
    assert!(
        matches!(outcome2, LlmOutcome::Completed(_)),
        "expected Completed without Bearer auth, got {:?}",
        outcome2
    );
    let reqs2 = drain_captured(&rx);
    assert_eq!(reqs2.len(), 2, "Stage A + Stage B istekleri bekleniyordu");
    assert!(
        reqs2.iter().all(|r| !r.contains("Authorization:")),
        "api_key None iken Authorization başlığı gönderilmemeliydi: {:?}",
        reqs2
    );

    println!(
        "[BEARER-AUTH] anahtarlı istekte Bearer başlığı doğrulandı, anahtarsızda yok"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_daemon_llm_model_and_env_api_key_no_leak() {
    let dir = temp_dir("model_env_key");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");
    let out = std::process::Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--duration-secs")
        .arg("1")
        .arg("--report-ms")
        .arg("500")
        .arg("--llm-model")
        .arg("qwen4-35b")
        .env("OPENAI_API_KEY", "sk-never-leak-999")
        .env_remove("KARTOL_LLM_API_KEY")
        .output()
        .expect("kartol-daemon başlatılamadı");
    assert!(
        out.status.success(),
        "daemon exit 0 vermedi: {:?}",
        out.status
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !combined.contains("sk-never-leak-999"),
        "OPENAI_API_KEY değeri stdout/stderr'de sızmış!"
    );
    println!("[DAEMON-NOLEAK] exit 0, ortam anahtarı çıktıda geçmiyor");
    let _ = std::fs::remove_dir_all(&dir);
}