//! Faz 5 dayanıklılık (soak) testi: 10 sn'lik otonom daemon yaşam döngüsü,
//! burst + quiet dosya olayları, `KRTLCHK2` checkpoint sürekliliği ve izole
//! `--room` soketi üzerinden `--resume` kesintisiz devamı.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kartol_soak_{}_{}_{}",
        tag,
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("geçici test dizini oluşturulamadı");
    dir
}

fn extract_json_number(line: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\":", key);
    let idx = line.find(&needle)? + needle.len();
    let rest = &line[idx..];
    let end = rest
        .find(|c: char| c == ',' || c == '}')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

/// İzlenen klasörde `count` dosya oluştur + sil (burst dönemi).
fn file_burst(dir: &std::path::Path, tag: &str, count: usize) {
    for i in 0..count {
        let p = dir.join(format!("soak_{}_{}.tmp", tag, i));
        let mut f = File::create(&p).unwrap();
        let _ = f.write_all(b"soak");
        let _ = fs::remove_file(&p);
    }
}

#[test]
fn test_phase5_endurance_and_krtlchk2_continuity() {
    let dir = make_temp_dir("soak");
    let chk_path = dir.join("soak.chk");
    let sock_path = std::env::temp_dir().join(format!(
        "krtl_soak_{}_{}.sock",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");

    // 1. Çalıştırma: 10 sn izole --room soketiyle; 2. ve 6. saniyelerde
    //    30'ar dosyalık burst'ler (burst + quiet dönemleri).
    let sock_arg = sock_path.clone();
    let dir_arg = dir.clone();
    let burst = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));
        file_burst(&dir_arg, "a", 30);
        std::thread::sleep(Duration::from_secs(4));
        file_burst(&dir_arg, "b", 30);
    });

    let out1 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--checkpoint-secs")
        .arg("3")
        .arg("--report-ms")
        .arg("1000")
        .arg("--duration-secs")
        .arg("10")
        .arg("--room")
        .arg("--socket")
        .arg(&sock_arg)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("kartol-daemon (run 1) başlatılamadı");
    let _ = burst.join();

    assert!(
        out1.status.success(),
        "run 1 başarısız: {:?}, stderr: {}",
        out1.status,
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(chk_path.exists(), "kapanışta checkpoint dosyası oluşmadı");

    // 2. İlk 8 bayt Phase 18 Step 6A'dan beri KRTLCHK6 olmalı (v2/v3/v4/v5 yükleyicileri de kabul eder).
    let mut head = [0u8; 8];
    File::open(&chk_path)
        .and_then(|mut f| f.read_exact(&mut head))
        .expect("checkpoint başlığı okunamadı");
    assert_eq!(&head, b"KRTLCHK6", "checkpoint v6 sihirli baytları taşımalı");

    // 3. Tüm JSONL heartbeat'lerinde overflows == 0 ve sağlıklı firing_hz.
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    let heartbeats: Vec<&str> = stdout1
        .lines()
        .filter(|l| l.contains("\"overflows\":"))
        .collect();
    assert!(!heartbeats.is_empty(), "JSONL heartbeat bulunamadı");
    let mut last_t1 = None;
    for (i, line) in heartbeats.iter().enumerate() {
        let ov = extract_json_number(line, "overflows").expect("overflows alanı okunamadı");
        let hz = extract_json_number(line, "firing_hz").expect("firing_hz alanı okunamadı");
        assert_eq!(ov, 0.0, "heartbeat {}: overflows != 0", i);
        assert!(hz > 0.0 && hz < 80.0, "heartbeat {}: firing_hz {}", i, hz);
        last_t1 = extract_json_number(line, "t_ms");
    }
    let last_t1 = last_t1.expect("run 1 JSONL t_ms bulunamadı");

    // 4. Aynı checkpoint + aynı izole soketle --resume: monoton devam.
    let sock_arg2 = sock_path.clone();
    let out2 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--resume")
        .arg("--duration-secs")
        .arg("3")
        .arg("--report-ms")
        .arg("1000")
        .arg("--room")
        .arg("--socket")
        .arg(&sock_arg2)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("kartol-daemon (run 2 --resume) başlatılamadı");

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_file(&sock_path);

    assert!(
        out2.status.success(),
        "run 2 (--resume) başarısız: {:?}, stderr: {}",
        out2.status,
        String::from_utf8_lossy(&out2.stderr)
    );
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let first_t2 = stdout2
        .lines()
        .filter_map(|l| extract_json_number(l, "t_ms"))
        .next()
        .expect("run 2 JSONL t_ms bulunamadı");
    assert!(
        first_t2 > last_t1,
        "t_ms monoton devam etmeliydi: run1 son = {}, run2 ilk = {}",
        last_t1,
        first_t2
    );
    println!(
        "test_phase5_endurance_and_krtlchk2_continuity: heartbeat = {}, run1 son t_ms = {}, run2 ilk t_ms = {}",
        heartbeats.len(),
        last_t1,
        first_t2
    );
}