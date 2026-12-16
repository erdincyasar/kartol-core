//! KARTOL-CC v2.4 Faz 2 (Parça 2/2) — `kartol-daemon` canlı gözlem ve
//! `SIGTERM` zarif kapatma entegrasyon testleri.

use std::fs::{self, File};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kartol_daemon_{}_{}_{}",
        tag,
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("geçici test dizini oluşturulamadı");
    dir
}

/// Extract a numeric field value from a flat JSONL line without external JSON crates.
fn extract_json_number(line: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\":", key);
    let idx = line.find(&needle)? + needle.len();
    let rest = &line[idx..];
    let end = rest
        .find(|c: char| c == ',' || c == '}')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

#[test]
fn test_kartol_daemon_live_smoke_and_graceful_exit() {
    let dir = make_temp_dir("smoke");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");

    let child = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--duration-secs")
        .arg("2")
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-daemon başlatılamadı");

    // Daemon inotify watch kurduktan sonra 50 dosya oluştur/değiştir.
    std::thread::sleep(Duration::from_millis(200));
    for i in 0..50usize {
        let p = dir.join(format!("live_{}.txt", i));
        let mut f = File::create(&p).expect("dosya oluşturulamadı");
        let _ = f.write_all(b"kartol-phase2");
    }

    let output = child.wait_with_output().expect("daemon beklenemedi");
    let _ = fs::remove_dir_all(&dir);

    assert!(
        output.status.success(),
        "kartol-daemon sıfır dışı kodla çıktı: {:?}, stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    println!("[DAEMON-SMOKE] {} JSONL kalp atışı üretildi", lines.len());
    for l in &lines {
        println!("  {}", l);
    }

    assert!(
        lines.len() >= 2,
        "en az 2 JSONL kalp atışı bekleniyordu, üretilen: {}",
        lines.len()
    );

    let mut max_raw_inotify = 0.0f64;
    for line in &lines {
        assert!(line.starts_with('{') && line.ends_with('}'), "geçersiz JSONL satırı: {}", line);
        let firing_hz = extract_json_number(line, "firing_hz")
            .expect("firing_hz alanı bulunamadı");
        let raw_inotify = extract_json_number(line, "raw_inotify")
            .expect("raw_inotify alanı bulunamadı");
        assert!(
            firing_hz >= 0.0 && firing_hz < 80.0,
            "epileptik taşma tespit edildi: firing_hz = {}",
            firing_hz
        );
        if raw_inotify > max_raw_inotify {
            max_raw_inotify = raw_inotify;
        }
    }
    assert!(
        max_raw_inotify > 0.0,
        "daemon dosya olaylarını yakalayamadı (raw_inotify = 0)"
    );
}

#[test]
fn test_kartol_daemon_sigterm_shutdown() {
    let dir = make_temp_dir("sigterm");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");

    let mut child = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("kartol-daemon başlatılamadı");

    let pid = child.id() as libc::pid_t;
    std::thread::sleep(Duration::from_millis(500));

    // SIGTERM gönder ve 2 saniye içinde temiz kapanmayı doğrula.
    let rc = unsafe { libc::kill(pid, libc::SIGTERM) };
    assert_eq!(rc, 0, "SIGTERM gönderilemedi");

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut exit_status = None;
    while Instant::now() < deadline {
        if let Some(st) = child.try_wait().expect("try_wait hatası") {
            exit_status = Some(st);
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    if exit_status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let _ = fs::remove_dir_all(&dir);

    let st = exit_status.expect("kartol-daemon SIGTERM sonrası 2 saniye içinde kapanmadı");
    println!("[DAEMON-SIGTERM] temiz çıkış durumu: {:?}", st);
    assert!(st.success(), "SIGTERM sonrası çıkış kodu 0 olmalı, alınan: {:?}", st);
}
