//! KARTOL-CC v2.4 Faz 4 (Parça 2/2) — Tam otonom `HostToolBroker` (`Autonomous`
//! varsayılan + opsiyonel `ReadOnlyJailed`), Rejim B 7.5 GB VRAM + termal fren
//! kapısı, bloklamasız 2 aşamalı `LlmOrgan` + `kartol-room` testleri.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kartol_core::bridge::{HostToolBroker, LlmConfig, LlmOrgan, LlmOutcome, ToolPolicy};
use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::sensory::GpuMetrics;

fn unique_tag(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{}_{}_{}", prefix, std::process::id(), nanos)
}

#[test]
fn test_host_tool_broker_autonomous_and_optional_sandbox() {
    let root = std::env::temp_dir().join(unique_tag("krtl_auto_root"));
    let outside = std::env::temp_dir().join(unique_tag("krtl_auto_outside"));
    let outside_name = outside.file_name().unwrap().to_string_lossy().into_owned();
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&outside).unwrap();

    fs::write(root.join("hello.rs"), "fn alpha() {}\nfn beta_signal() {}\n").unwrap();
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "OPEN_WORLD_SIGNAL\n").unwrap();
    symlink(&outside_file, root.join("link_outside.txt")).unwrap();

    // 1) Default ToolPolicy::Autonomous: full open navigation, write_file, append_file, run_command.
    let mut auto_broker = HostToolBroker::new(&root, "firing_hz=2.10,state=Healthy".to_string())
        .expect("Autonomous HostToolBroker init failed");
    assert_eq!(auto_broker.policy(), ToolPolicy::Autonomous);

    let ls = auto_broker.execute_tool("list_dir", "{}");
    assert!(ls.contains("hello.rs"));
    let slice = auto_broker.execute_tool(
        "read_file_slice",
        r#"{"path":"hello.rs","start_line":1,"max_lines":10}"#,
    );
    assert!(slice.contains("beta_signal"));
    let search = auto_broker.execute_tool("search_code", r#"{"pattern":"beta_signal"}"#);
    assert!(search.contains("hello.rs:2:"));
    let tel = auto_broker.execute_tool("read_telemetry_summary", "{}");
    assert!(tel.contains("firing_hz=2.10"));

    // Open navigation outside cwd via ../ and symlink works seamlessly.
    let sibling_rel = format!("../{}/secret.txt", outside_name);
    let sibling_read = auto_broker.execute_tool(
        "read_file_slice",
        &format!(r#"{{"path":"{}","start_line":1,"max_lines":5}}"#, sibling_rel),
    );
    assert!(sibling_read.contains("OPEN_WORLD_SIGNAL"), "autonomous ../ read failed: {}", sibling_read);
    let link_read = auto_broker.execute_tool(
        "read_file_slice",
        r#"{"path":"link_outside.txt","start_line":1,"max_lines":5}"#,
    );
    assert!(link_read.contains("OPEN_WORLD_SIGNAL"), "autonomous symlink read failed: {}", link_read);

    // write_file + append_file + run_command
    let wr = auto_broker.execute_tool(
        "write_file",
        r#"{"path":"created/note.txt","content":"first_line\n"}"#,
    );
    assert!(wr.starts_with("ok: wrote"), "write_file failed: {}", wr);
    let ap = auto_broker.execute_tool(
        "append_file",
        r#"{"path":"created/note.txt","content":"second_line\n"}"#,
    );
    assert!(ap.starts_with("ok: appended"), "append_file failed: {}", ap);
    let verify_wr = auto_broker.execute_tool(
        "read_file_slice",
        r#"{"path":"created/note.txt","start_line":1,"max_lines":10}"#,
    );
    assert!(verify_wr.contains("first_line") && verify_wr.contains("second_line"));

    let cmd = auto_broker.execute_tool("run_command", r#"{"command":"echo kartol-autonomous-hands"}"#);
    assert!(cmd.contains("exit_code=0") && cmd.contains("kartol-autonomous-hands"), "run_command failed: {}", cmd);
    assert_eq!(auto_broker.write_or_exec_count, 3);

    // 2) Explicit ToolPolicy::ReadOnlyJailed (--sandbox-readonly) still blocks escape & writes.
    let mut jailed = HostToolBroker::new_with_policy(
        &root,
        "sandbox".to_string(),
        ToolPolicy::ReadOnlyJailed,
    )
    .unwrap();
    let trav = jailed.execute_tool("read_file_slice", r#"{"path":"../"}"#);
    assert!(trav.contains("escapes root jail"), "sandbox traversal not blocked: {}", trav);
    let sym = jailed.execute_tool("read_file_slice", r#"{"path":"link_outside.txt"}"#);
    assert!(sym.contains("escapes root jail"), "sandbox symlink not blocked: {}", sym);
    let sym_search = jailed.execute_tool("search_code", r#"{"pattern":"OPEN_WORLD_SIGNAL"}"#);
    assert!(!sym_search.contains("OPEN_WORLD_SIGNAL"));
    let wr_denied = jailed.execute_tool("write_file", r#"{"path":"x.txt","content":"y"}"#);
    assert!(wr_denied.contains("ReadOnlyJailed"));
    let cmd_denied = jailed.execute_tool("run_command", r#"{"command":"echo no"}"#);
    assert!(cmd_denied.contains("ReadOnlyJailed"));

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&outside);
}

#[test]
fn test_governor_regime_b_7_5gb_vram_exemption_and_thermal_brake() {
    let mut gov = HardwareGovernor::default();
    let vram_7_55gb = GpuMetrics {
        total_bytes: 8 * 1024 * 1024 * 1024,
        used_bytes: (7.55 * 1024.0 * 1024.0 * 1024.0) as u64,
        free_bytes: 460 * 1024 * 1024,
        temp_c: 68,
    };

    // Regime A: 94.4% VRAM utilization (> 90%) triggers safety brake.
    gov.update_gpu(vram_7_55gb);
    assert_eq!(gov.state, SafetyMachine::Braked);

    // Regime B (Qwen4 loaded): static 7.55 GB VRAM is exempted; Healthy persists.
    gov = HardwareGovernor::default();
    gov.set_regime_b_active(true);
    let t1 = gov.update(0.30, 0.50, 0.944);
    let t2 = gov.update_gpu(vram_7_55gb);
    assert_eq!(gov.state, SafetyMachine::Healthy);
    assert!((t1 - 1.0).abs() < 1e-6 && (t2 - 1.0).abs() < 1e-6);

    // Thermal limit (93 C >= 92 C) MUST still brake during Regime B.
    let hot_gpu = GpuMetrics {
        temp_c: 93,
        ..vram_7_55gb
    };
    gov.update_gpu(hot_gpu);
    assert_eq!(gov.state, SafetyMachine::Braked);

    // RAM limit (0.90 > 0.85) MUST still brake during Regime B.
    gov = HardwareGovernor::default();
    gov.set_regime_b_active(true);
    gov.update(0.30, 0.90, 0.944);
    assert_eq!(gov.state, SafetyMachine::Braked);
}

fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 1024];
    let mut content_len = None;
    let mut header_end = None;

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
    String::new()
}

fn write_http_ok(mut stream: std::net::TcpStream, json_body: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        json_body.len(),
        json_body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn accept_timeout(listener: &TcpListener, timeout: Duration) -> std::net::TcpStream {
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                return stream;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    panic!("mock TcpListener accept timed out after {:?}", timeout);
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("mock TcpListener accept error: {}", e),
        }
    }
}

#[test]
fn test_end_to_end_mock_qwen_tool_loop_room_socket_and_offline_autonomy() {
    let dir = std::env::temp_dir().join(unique_tag("krtl_e2e"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("note.txt"), "line1\nkartol-secret-42\n").unwrap();

    // Short socket path well under Linux SUN_PATH (108 bytes).
    let sock_path = std::path::PathBuf::from(format!("/tmp/{}.sock", unique_tag("krtl")));
    let insights_path = dir.join("insights.jsonl");

    // 1) In-process 2-stage mock OpenAI /v1/chat/completions server.
    let listener = TcpListener::bind("127.0.0.1:0").expect("mock TcpListener bind failed");
    listener.set_nonblocking(true).unwrap();
    let mock_addr = listener.local_addr().unwrap().to_string();
    let dir_for_assert = dir.clone();

    let server_handle = thread::spawn(move || {
        // Request 1 (Stage A): verify autonomous tools (write_file + run_command) are advertised, then request read_file_slice.
        let mut s1 = accept_timeout(&listener, Duration::from_secs(6));
        let req1 = read_http_request(&mut s1);
        assert!(req1.contains("\"tools\""), "Stage A missing tools: {}", req1);
        assert!(req1.contains("\"write_file\""), "Stage A missing autonomous write_file tool: {}", req1);
        assert!(req1.contains("\"run_command\""), "Stage A missing autonomous run_command tool: {}", req1);
        assert!(req1.contains("note.txt") || req1.contains("Merhaba") || req1.contains("EPISTEMIC_STATE"));
        write_http_ok(
            s1,
            r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file_slice","arguments":"{\"path\":\"note.txt\",\"start_line\":1,\"max_lines\":10}"}}]}}]}"#,
        );

        // Request 2 (Stage A follow-up): verify tool output reached the model!
        let mut s2 = accept_timeout(&listener, Duration::from_secs(6));
        let req2 = read_http_request(&mut s2);
        assert!(
            req2.contains("kartol-secret-42"),
            "Stage A tool result did not include note.txt contents: {}",
            req2
        );
        write_http_ok(
            s2,
            r#"{"choices":[{"message":{"role":"assistant","content":"note.txt verified"}}]}"#,
        );

        // Request 3 (Stage B): verify enable_thinking=false & json_schema -> final verdict.
        let mut s3 = accept_timeout(&listener, Duration::from_secs(6));
        let req3 = read_http_request(&mut s3);
        assert!(
            req3.contains("\"enable_thinking\":false"),
            "Stage B missing enable_thinking:false: {}",
            req3
        );
        assert!(
            req3.contains("\"json_schema\""),
            "Stage B missing json_schema: {}",
            req3
        );
        write_http_ok(
            s3,
            r#"{"choices":[{"message":{"role":"assistant","content":"{\"verdict\":\"SUPPORTED\",\"confidence\":0.88,\"utterance\":\"Odayi ve note.txt dosyasini inceledim, buradayim.\",\"evidence_summary\":\"note.txt verified\"}"}}]}"#,
        );
        let _ = dir_for_assert;
    });

    // 2) Launch kartol-daemon wired to mock LLM & room socket.
    let daemon_bin = env!("CARGO_BIN_EXE_kartol-daemon");
    let room_bin = env!("CARGO_BIN_EXE_kartol-room");

    let daemon_child = Command::new(daemon_bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--socket")
        .arg(&sock_path)
        .arg("--insights")
        .arg(&insights_path)
        .arg("--llm-endpoint")
        .arg(&mock_addr)
        .arg("--duration-secs")
        .arg("3")
        .arg("--report-ms")
        .arg("400")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-daemon spawn failed");

    // Wait up to 4 s for socket creation (accounting for parallel test load) and verify 0600 permissions.
    let sock_deadline = Instant::now() + Duration::from_millis(4000);
    while !sock_path.exists() && Instant::now() < sock_deadline {
        thread::sleep(Duration::from_millis(20));
    }
    if !sock_path.exists() {
        let out = daemon_child.wait_with_output().unwrap();
        panic!(
            "room socket was not created; status={:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let mode = fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "socket permissions must be 0600, got {:o}", mode);

    // 3) Connect via kartol-room, speak naturally, and receive autonomous utterance.
    let room_out = Command::new(room_bin)
        .arg("--socket")
        .arg(&sock_path)
        .arg("--say")
        .arg("Merhaba orada misin?")
        .arg("--wait-ms")
        .arg("2200")
        .output()
        .expect("kartol-room failed");

    let daemon_out = daemon_child.wait_with_output().unwrap();
    server_handle.join().expect("mock server thread panicked");

    let room_stdout = String::from_utf8_lossy(&room_out.stdout);
    let insights_text = fs::read_to_string(&insights_path).unwrap_or_default();

    println!("[PHASE4-ROOM] stdout:\n{}", room_stdout);
    println!("[PHASE4-INSIGHTS] content:\n{}", insights_text);

    assert!(daemon_out.status.success(), "daemon exit non-zero");
    assert!(room_out.status.success(), "room exit non-zero");
    assert!(
        room_stdout.contains("Odayi ve note.txt dosyasini inceledim"),
        "kartol-room did not receive autonomous utterance"
    );
    assert!(insights_text.contains("SUPPORTED"));
    assert!(insights_text.contains("note.txt verified"));

    // 4) SNN Offline Autonomy Lock: unreachable endpoint fails fast (< 500 ms) with LlmOutcome::Offline.
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_addr = closed_listener.local_addr().unwrap().to_string();
    drop(closed_listener);

    let mut cfg = LlmConfig::default();
    cfg.endpoint = dead_addr;
    let mut organ = LlmOrgan::new(cfg);
    let mut broker = HostToolBroker::new(&dir, "offline_test".to_string()).unwrap();
    let t0 = Instant::now();
    let outcome = organ.run_session(&mut broker, "{\"t_us\":1}", None);
    let elapsed_ms = t0.elapsed().as_millis();
    println!("[PHASE4-OFFLINE] outcome={:?} in {} ms", outcome, elapsed_ms);
    assert!(matches!(outcome, LlmOutcome::Offline(_)));
    assert!(elapsed_ms < 500, "offline check took too long: {} ms", elapsed_ms);

    let _ = fs::remove_file(&sock_path);
    let _ = fs::remove_dir_all(&dir);
}
