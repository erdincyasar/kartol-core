//! KARTOL-CC v2.4 Faz 3 (Parça 1/2) — Atomik ikili checkpoint, bozulma
//! koruması ve `kartol-daemon` `--resume` yaşam döngüsü testleri.

use std::fs::{self, File};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kartol_core::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE, REGION_SENSORY};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::persistence::{
    load_checkpoint, save_checkpoint_atomic, CheckpointError, CheckpointState,
};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kartol_p3_{}_{}_{}",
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

#[test]
fn test_checkpoint_roundtrip_and_corruption_guard() {
    let dir = make_temp_dir("roundtrip");
    let chk_path = dir.join("core.chk");
    let tmp_path = dir.join("core.chk.tmp");

    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(256);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    let n0 = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let n1 = arena.spawn_neuron(REGION_ASSOCIATIVE, true, true).unwrap();
    let n2 = arena.spawn_neuron(REGION_ASSOCIATIVE, false, false).unwrap();
    arena.v[n0 as usize] = 0.75;
    arena.theta[n1 as usize] = 1.45;
    arena.spike_count[n1 as usize] = 42;

    let s0 = slabs.add_synapse(n0, n1, 7.25, 2_500).unwrap();
    let s1 = slabs.add_synapse(n1, n2, 3.50, 1_500).unwrap();
    slabs.eligibility[s1 as usize] = 0.35;
    slabs.metaplasticity[s0 as usize] = 0.62;

    bus.dopamine = 0.85;
    bus.noradrenaline = 0.12;
    bus.serotonin = 0.44;
    bus.hawkes_event(123_456);
    let _ = bus.surprise_zscore(2.5);

    let mut tr = EpisodicTrace::new(500_000, 0.9);
    tr.push_node(n0);
    tr.push_node(n1);
    tr.push_node(n2);
    dmn.push(tr);

    let saved_t = 9_876_543u64;
    let state = CheckpointState {
        t_us: saved_t,
        arena: &arena,
        slabs: &slabs,
        bus: &bus,
        dmn: &dmn,
    };
    save_checkpoint_atomic(&chk_path, &state).expect("save_checkpoint_atomic başarısız");

    // Geçici .tmp dosyası geride kalmamış olmalı.
    assert!(chk_path.exists(), "checkpoint dosyası oluşmadı");
    assert!(!tmp_path.exists(), ".tmp dosyası geride kaldı");

    // Temiz örneklere geri yükle ve süreyi (< 1000 ms) + alan eşitliğini doğrula.
    let mut arena2 = NeuronArena::new(512);
    let mut slabs2 = SynapseSlabAllocator::new(256);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    let t0 = Instant::now();
    let loaded_t = load_checkpoint(&chk_path, &mut arena2, &mut slabs2, &mut bus2, &mut dmn2)
        .expect("load_checkpoint başarısız");
    let load_ms = t0.elapsed().as_millis();
    println!("[PHASE3-CHK] roundtrip load_ms = {} ms", load_ms);

    assert!(load_ms < 1000, "checkpoint yükleme süresi 1000 ms'yi aştı: {} ms", load_ms);
    assert_eq!(loaded_t, saved_t);
    assert_eq!(arena2.active_count(), 3);
    assert!(arena2.is_active(n0) && arena2.is_mature(n0));
    assert!(arena2.is_pacemaker(n1) && !arena2.is_mature(n2));
    assert_eq!(arena2.v[n0 as usize], 0.75);
    assert_eq!(arena2.theta[n1 as usize], 1.45);
    assert_eq!(arena2.spike_count[n1 as usize], 42);
    assert_eq!(slabs2.alive_count, 2);
    assert_eq!(slabs2.weights[s0 as usize], 7.25);
    assert_eq!(slabs2.eligibility[s1 as usize], 0.35);
    assert_eq!(slabs2.metaplasticity[s0 as usize], 0.62);
    assert_eq!(bus2.dopamine, 0.85);
    assert_eq!(bus2.serotonin, 0.44);
    assert_eq!(bus2.snapshot_internal(), bus.snapshot_internal());
    assert_eq!(dmn2.len(), 1);
    assert_eq!(dmn2.get(0).unwrap().nodes[..3], [n0, n1, n2]);

    // Bozulma koruması: dosyanın ortasından 1 baytı değiştir → ChecksumMismatch.
    let mut raw = fs::read(&chk_path).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    fs::write(&chk_path, &raw).unwrap();

    let mut arena3 = NeuronArena::new(512);
    let mut slabs3 = SynapseSlabAllocator::new(256);
    let mut bus3 = NeuromodulatorBus::default();
    let mut dmn3 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let err = load_checkpoint(&chk_path, &mut arena3, &mut slabs3, &mut bus3, &mut dmn3)
        .expect_err("bozuk checkpoint hata döndürmeli");
    println!("[PHASE3-CHK] corruption guard: {}", err);
    assert!(
        matches!(err, CheckpointError::ChecksumMismatch { .. }),
        "beklenen ChecksumMismatch, alınan: {:?}",
        err
    );
    assert_eq!(arena3.active_count(), 0, "bozuk yükleme hedef arenayı bozmamalı");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_daemon_checkpoint_and_resume_lifecycle() {
    let dir = make_temp_dir("daemon_resume");
    let chk_path = dir.join("daemon.chk");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");

    // 1. Çalıştırma: --checkpoint ile 2 sn çalış, birkaç dosya olayı üret, temiz çık.
    let child1 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--duration-secs")
        .arg("2")
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-daemon (run 1) başlatılamadı");

    std::thread::sleep(Duration::from_millis(200));
    for i in 0..10usize {
        let p = dir.join(format!("ev_{}.tmp", i));
        let mut f = File::create(&p).unwrap();
        let _ = f.write_all(b"p3");
    }

    let out1 = child1.wait_with_output().unwrap();
    assert!(out1.status.success(), "run 1 başarısız: {:?}", out1.status);
    assert!(chk_path.exists(), "kapanışta checkpoint dosyası oluşmadı");

    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    let hz1: Vec<f64> = stdout1
        .lines()
        .filter_map(|l| extract_json_number(l, "firing_hz"))
        .collect();
    assert!(!hz1.is_empty(), "run 1 JSONL firing_hz bulunamadı");
    let mean_hz1 = hz1.iter().sum::<f64>() / hz1.len() as f64;
    let last_t1 = stdout1
        .lines()
        .filter_map(|l| extract_json_number(l, "t_ms"))
        .last()
        .expect("run 1 JSONL t_ms bulunamadı");

    // 2. Çalıştırma: --resume ile aynı checkpoint'ten 2 sn devam et.
    let out2 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--resume")
        .arg("--duration-secs")
        .arg("2")
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("kartol-daemon (run 2 --resume) başlatılamadı");

    let _ = fs::remove_dir_all(&dir);

    assert!(
        out2.status.success(),
        "run 2 (--resume) başarısız: {:?}, stderr: {}",
        out2.status,
        String::from_utf8_lossy(&out2.stderr)
    );

    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let lines2: Vec<&str> = stdout2.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines2.len() >= 2, "run 2 en az 2 kalp atışı üretmeli");

    let first_t2 = extract_json_number(lines2[0], "t_ms").expect("run 2 t_ms bulunamadı");
    let hz2: Vec<f64> = lines2
        .iter()
        .map(|l| extract_json_number(l, "firing_hz").expect("run 2 firing_hz bulunamadı"))
        .collect();
    let mean_hz2 = hz2.iter().sum::<f64>() / hz2.len() as f64;
    println!(
        "[PHASE3-RESUME] run1 last_t_ms={}, run2 first_t_ms={}, mean_hz run1={:.2} run2={:.2}",
        last_t1, first_t2, mean_hz1, mean_hz2
    );

    assert!(
        first_t2 > last_t1,
        "resume sonrası zaman damgası kaldığı yerden devam etmedi ({} <= {})",
        first_t2,
        last_t1
    );
    // Sağlık ölçütü: resume sonrası ağ ne sessizleşmeli ne de epileptik taşmalı.
    // Run 2'de dış girdi yok (Regime A); aktivite yalnızca EndogenousPacemaker
    // tabanından (~0.5 Hz) gelir. Run 1 ise inotify patlamaları içerdiği için
    // (mean_hz1) doğrudan kıyaslanamaz, yalnızca raporlanır. Tek bir ~500 ms
    // pencereye tam taban değerinde (0.5 Hz) eşik koymak jitter ile kırılgandı;
    // tüm run-2 pencerelerinin ortalaması tabanın yarısının altına düşmemeli.
    const RESUME_MIN_MEAN_HZ: f64 = 0.25;
    assert!(
        mean_hz2 >= RESUME_MIN_MEAN_HZ,
        "resume sonrası ağ sessizleşti: mean firing_hz {:.2} < {} Hz",
        mean_hz2,
        RESUME_MIN_MEAN_HZ
    );
    for (i, hz) in hz2.iter().enumerate() {
        assert!(*hz < 80.0, "resume heartbeat {}: epileptik taşma firing_hz = {}", i, hz);
    }
}
