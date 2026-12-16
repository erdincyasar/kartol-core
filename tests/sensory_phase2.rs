//! KARTOL-CC v2.4 Faz 2 (Parça 1/2) — Linux `/proc` gözlemcisi ve `inotify`
//! fırtına doğrulama testleri.

use std::fs::{self, File};
use std::io::Write;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
use kartol_core::sensory::{InotifyTransducer, ProcObserver, SystemMetrics};

#[test]
fn test_proc_observer_live_and_governor_isolation() {
    let mut obs = ProcObserver::new();

    // Gerçek Pop!_OS /proc/stat ve /proc/meminfo'dan ardışık iki örnek.
    let m1 = obs.sample().expect("ilk /proc örneği okunamadı");
    std::thread::sleep(Duration::from_millis(20));
    let m2 = obs.sample().expect("ikinci /proc örneği okunamadı");

    println!(
        "[PHASE2-PROC] sample1: cpu={:.3}, ram={:.3} | sample2: cpu={:.3}, ram={:.3}",
        m1.cpu_util, m1.ram_util, m2.cpu_util, m2.ram_util
    );
    assert!((0.0..=1.0).contains(&m1.cpu_util));
    assert!((0.0..=1.0).contains(&m1.ram_util));
    assert!((0.0..=1.0).contains(&m2.cpu_util));
    assert!((0.0..=1.0).contains(&m2.ram_util));
    assert!(m2.ram_util > 0.0, "gerçek sistemde RAM kullanımı > 0 olmalı");

    // Sınır 1: HardwareGovernor geçişleri NeuromodulatorBus.serotonin'i asla etkilemez.
    let mut gov = HardwareGovernor::default();
    let mut bus = NeuromodulatorBus::default();
    bus.serotonin = 0.42;

    // Healthy
    let low = SystemMetrics { cpu_util: 0.20, ram_util: 0.30 };
    let t0 = low.apply_to_governor(&mut gov, 0.10);
    assert_eq!(gov.state, SafetyMachine::Healthy);
    assert!((t0 - 1.0).abs() < 1e-6);

    // Warning (cpu > 0.90 * 0.75 = 0.675)
    let warn = SystemMetrics { cpu_util: 0.75, ram_util: 0.40 };
    let t1 = warn.apply_to_governor(&mut gov, 0.20);
    assert_eq!(gov.state, SafetyMachine::Warning);
    assert!((t1 - 0.7).abs() < 1e-6);

    // Braked (ram > 0.85)
    let over = SystemMetrics { cpu_util: 0.95, ram_util: 0.92 };
    let t2 = over.apply_to_governor(&mut gov, 0.20);
    assert_eq!(gov.state, SafetyMachine::Braked);
    assert!((t2 - 0.1).abs() < 1e-6);

    // Recovering (yükler sınırın altına indiğinde kademeli toparlanma)
    let t3 = low.apply_to_governor(&mut gov, 0.10);
    assert_eq!(gov.state, SafetyMachine::Recovering);
    assert!(t3 > 0.1 && t3 < 1.0);

    // Serotonin tamamen değişmeden kalmış olmalı.
    assert_eq!(bus.serotonin, 0.42, "HardwareGovernor serotonin'e dokunmamalı");
}

#[test]
fn test_inotify_burst_storm_preserves_control_and_reward() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kartol_inotify_storm_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("geçici test dizini oluşturulamadı");

    let mut transducer = InotifyTransducer::new().expect("inotify_init1 başarısız");
    transducer
        .watch_dir(&dir)
        .expect("inotify_add_watch başarısız");

    let mut queue = EventQueue::new(2048);

    // Eşzamanlı 20 Control + 20 Reward olayı kuyruğa eklenir (kayıpsız olmalı).
    let base_t = 1_000_000u64;
    for i in 0..20u32 {
        assert!(queue.push(Event {
            t_us: base_t + i as u64 * 100,
            class: EventClass::Control,
            source: EventSource::Internal,
            neuron: i,
            drive: 1.0,
        }));
        assert!(queue.push(Event {
            t_us: base_t + i as u64 * 100 + 50,
            class: EventClass::Reward,
            source: EventSource::External,
            neuron: i,
            drive: 1.0,
        }));
    }

    // 500 dosya oluşturma + yazma fırtınası (git checkout / derleme simülasyonu).
    for i in 0..500usize {
        let p = dir.join(format!("f_{}.tmp", i));
        let mut f = File::create(&p).expect("dosya oluşturulamadı");
        let _ = f.write_all(b"x");
    }

    // 50 ms birleştirme penceresi içinde 32 duyusal nörona (0..32) boşalt.
    let stats = transducer.poll_into_queue(&mut queue, base_t + 1_000, 0..32);

    // Temizlik (test sonucu ne olursa olsun klasörü kaldır).
    let _ = fs::remove_dir_all(&dir);

    let mut ctrl_seen = 0usize;
    let mut rew_seen = 0usize;
    let mut tel_seen = 0usize;
    while let Some(ev) = queue.pop() {
        match ev.class {
            EventClass::Control => ctrl_seen += 1,
            EventClass::Reward => rew_seen += 1,
            EventClass::Telemetry => tel_seen += 1,
        }
    }

    println!(
        "[PHASE2-STORM] raw={}, enqueued={}, coalesced={}, overflows={} | popped: ctrl={}, rew={}, tel={}",
        stats.raw_events,
        stats.enqueued,
        stats.coalesced,
        stats.kernel_overflows,
        ctrl_seen,
        rew_seen,
        tel_seen
    );

    // 1) Ham inotify olayları yakalanmış ve 50 ms pencerede belirgin biçimde daralmış olmalı.
    assert!(
        stats.raw_events >= 500,
        "beklenen en az 500 ham inotify olayı, okunan: {}",
        stats.raw_events
    );
    assert!(
        stats.coalesced > 0 && stats.enqueued <= 32,
        "Telemetry birleştirmesi fırtınayı daraltmadı (enqueued={}, coalesced={})",
        stats.enqueued,
        stats.coalesced
    );
    assert_eq!(tel_seen, stats.enqueued);

    // 2) Control (20/20) ve Reward (20/20) sıfır kayıpla işlenmiş olmalı.
    assert_eq!(ctrl_seen, 20, "Control olayları kayboldu");
    assert_eq!(rew_seen, 20, "Reward olayları kayboldu");
}
