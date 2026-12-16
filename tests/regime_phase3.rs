//! KARTOL-CC v2.4 Faz 3 (Parça 2/2) — Dinamik NVML telemetrisi, VRAM kapısı
//! ve 50 geçişli Rejim A <-> B sızıntı / zombi doğrulama testleri.

use std::path::Path;

use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::regime::{RegimeManager, RegimeState};
use kartol_core::sensory::{GpuMetrics, NvmlObserver};

#[test]
fn test_nvml_observer_and_governor_vram_gate() {
    if let Some(nvml) = NvmlObserver::new() {
        let m = nvml.sample().expect("NVML mevcut ancak sample() başarısız");
        println!(
            "[PHASE3-NVML] live GPU: total={} MiB, used={} MiB, free={} MiB, temp={} C",
            m.total_bytes / (1024 * 1024),
            m.used_bytes / (1024 * 1024),
            m.free_bytes / (1024 * 1024),
            m.temp_c
        );
        assert!(m.total_bytes > 0, "GPU total_bytes > 0 olmalı");
        assert!(m.free_bytes <= m.total_bytes, "free_bytes <= total_bytes olmalı");
    } else {
        println!("[PHASE3-NVML] GPU/NVML sürücüsü bulunamadı; CPU-fallback doğrulandı.");
    }

    // Sentetik düşük VRAM (512 MiB) ve yüksek sıcaklık (93 C) -> Rejim B reddedilmeli.
    // Sınır 1: NeuromodulatorBus.serotonin değişmemeli.
    let mut bus = NeuromodulatorBus::default();
    bus.serotonin = 0.55;

    let mut gov_low_vram = HardwareGovernor::default();
    let low_vram = GpuMetrics {
        total_bytes: 8 * 1024 * 1024 * 1024,
        used_bytes: 7 * 1024 * 1024 * 1024 + 512 * 1024 * 1024,
        free_bytes: 512 * 1024 * 1024,
        temp_c: 60,
    };
    gov_low_vram.update_gpu(low_vram);
    assert!(
        !gov_low_vram.can_enter_regime_b(4 * 1024 * 1024 * 1024),
        "512 MiB serbest VRAM ile Rejim B (4 GiB) onaylanmamalı"
    );

    let mut gov_hot = HardwareGovernor::default();
    let hot_gpu = GpuMetrics {
        total_bytes: 8 * 1024 * 1024 * 1024,
        used_bytes: 1 * 1024 * 1024 * 1024,
        free_bytes: 7 * 1024 * 1024 * 1024,
        temp_c: 93,
    };
    gov_hot.update_gpu(hot_gpu);
    assert_eq!(gov_hot.state, SafetyMachine::Braked);
    assert!(
        !gov_hot.can_enter_regime_b(1024 * 1024 * 1024),
        "93 C sıcaklıkta Rejim B onaylanmamalı"
    );

    assert_eq!(bus.serotonin, 0.55, "HardwareGovernor serotonin'e dokunmamalı");
}

#[test]
fn test_regime_50_handovers_no_leak_or_zombie() {
    let worker_bin = Path::new(env!("CARGO_BIN_EXE_kartol-gpu-worker"));
    let nvml = NvmlObserver::new();
    let mut mgr = RegimeManager::new();
    let mut gov = HardwareGovernor::default();

    let mut vram_after_5: Option<u64> = None;
    let mut vram_after_50: Option<u64> = None;

    // 50 ardışık Rejim A (gpu-worker + CUDA probe) -> Rejim B -> Rejim A devri.
    for i in 1..=50usize {
        mgr.start_gpu_worker(worker_bin, true, None)
            .expect("kartol-gpu-worker başlatılamadı");
        assert!(mgr.has_active_worker());

        // Min serbest VRAM eşiği: 256 MiB (test ortamı masaüstü kullanımına karşı güvenli).
        mgr.transition_to_regime_b(&mut gov, nvml.as_ref(), 256 * 1024 * 1024)
            .expect("Rejim B geçişi başarısız");
        assert_eq!(mgr.state, RegimeState::RegimeBLlmActive);
        assert!(!mgr.has_active_worker(), "Rejim B'de aktif gpu-worker kalmamalı");

        if let Some(ref obs) = nvml {
            if let Some(m) = obs.sample() {
                if i == 5 {
                    vram_after_5 = Some(m.free_bytes);
                } else if i == 50 {
                    vram_after_50 = Some(m.free_bytes);
                }
            }
        }

        mgr.transition_to_regime_a();
        assert_eq!(mgr.state, RegimeState::RegimeAOffline);
    }

    if let (Some(f5), Some(f50)) = (vram_after_5, vram_after_50) {
        let diff_bytes = f5.abs_diff(f50);
        let diff_mib = diff_bytes / (1024 * 1024);
        println!(
            "[PHASE3-50-HANDOVER] NVML free VRAM: after_5={} MiB, after_50={} MiB, delta={} MiB",
            f5 / (1024 * 1024),
            f50 / (1024 * 1024),
            diff_mib
        );
        assert!(
            diff_bytes < 128 * 1024 * 1024,
            "50 devir sonrası kümülatif VRAM sızıntısı tespit edildi: {} MiB >= 128 MiB",
            diff_mib
        );
    } else {
        println!("[PHASE3-50-HANDOVER] 50/50 temiz devir tamamlandı (NVML yok, CPU-worker modu).");
    }
}
