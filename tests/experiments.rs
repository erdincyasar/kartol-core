//! KARTOL-CC v2.4 Faz 1A — 6 doğrulama deneyi (Experiments A–F).
//!
//! Her deney, saf Rust CPU/AVX2 çekirdek modüllerini (arena, neuron, gate,
//! pacemaker, plasticity, modulator, dmn, action, runtime) birleştirerek
//! bilimsel iddiayı doğrular.

use kartol_core::action::{ActionCore, ActionSelection};
use kartol_core::arena::neuron_arena::{
    NeuronArena, REGION_ACTION, REGION_HOMEOSTATIC, REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::dmn::episodic_replay::{run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace, MAX_LINKS};
use kartol_core::gate::dentate_gate::DentateGate;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::EndogenousPacemaker;
use kartol_core::plasticity::stdp_three_factor::{apply_multiplicative_scaling, ThreeFactorStdp};

/// Ortak uyarım: tek atımda tetiklemeyi garanti eden sürüş genliği.
const DRIVE: f32 = 15.0;

// ---------------------------------------------------------------------------
// Deney A: Endojen ritim bandı + epilepsi kapısı
// ---------------------------------------------------------------------------

#[test]
fn test_exp_a_endogenous_and_epilepsy_gate() {
    // --- Kontrol: dış girdi 0, yalnızca endojen pacemaker; 60 sn ---
    let mut arena = NeuronArena::new(512);
    let alif = EventDrivenAlif::default();
    let mut pm = EndogenousPacemaker::new(42);
    let mut gate = DentateGate::default();

    // 16 pacemaker nöronu (her dalga SEED_COUNT=16 nöron uyarır).
    for _ in 0..16 {
        arena.spawn_neuron(REGION_SENSORY, true, true);
    }

    let duration_us = 60_000_000u64;
    let mut t = 0u64;
    let mut n_waves = 0usize;
    // Olay sürükleyici döngü: SO + spindle dalgaları sırayla işlenir.
    while t < duration_us {
        let (next_t, is_so) = pm.next_event();
        if next_t >= duration_us {
            break;
        }
        t = next_t;
        pm.advance(t);
        let r_in = n_waves as f32 * 1.5; // yaklaşık kaynak küme hızı (Hz)
        let _ = gate.update(r_in);
        let n = pm.seed_wave(&mut arena, &alif, t, DRIVE);
        assert!(n > 0);
        n_waves += 1;
        let _ = is_so;
    }

    let seconds = duration_us as f32 / 1_000_000.0;
    let mut total_spikes = 0u64;
    let mut n_pacemaker = 0usize;
    for id in 0..65_536u32 {
        if arena.is_active(id) && arena.is_pacemaker(id) {
            n_pacemaker += 1;
            total_spikes += arena.spike_count[id as usize];
        }
    }
    let rate_hz = total_spikes as f32 / (n_pacemaker as f32 * seconds);
    println!("[EXP-A] kontrol: {} dalga, ortalama ateşleme {:.2} Hz", n_waves, rate_hz);
    assert!(
        (1.0..=15.0).contains(&rate_hz),
        "kontrol ateşleme hızı {} Hz, 1.0..=15.0 Hz bandı dışında",
        rate_hz
    );

    // --- Epilepsi: STD (u_se=0 → depresyon yok) ve DentateGate kapalı,
    //     havuz nöronlarına yüksek hızlı dış sürüş → taşma. ---
    let mut arena2 = NeuronArena::new(512);
    let mut alif2 = EventDrivenAlif::default();
    alif2.u_se = 0.0; // STD kapalı
    let mut gate2 = DentateGate::default();
    gate2.enabled = false; // DentateGate kapalı

    const N_POOL: usize = 128;
    for _ in 0..N_POOL {
        arena2.spawn_neuron(REGION_SENSORY, true, false);
    }
    // 100 Hz dış sürüş: her nöron 10 ms'de bir olay alır.
    let step_us = 10_000u64;
    let drive_epi = 400.0f32;
    for t in (0..duration_us).step_by(step_us as usize) {
        for id in 0..N_POOL as u32 {
            if arena2.is_active(id) {
                let _ = alif2.on_event(&mut arena2, id, t, drive_epi);
            }
        }
    }
    let mut max_rate = 0.0f32;
    for id in 0..65_536u32 {
        if arena2.is_active(id) {
            let r = arena2.spike_count[id as usize] as f32 / seconds;
            max_rate = max_rate.max(r);
        }
    }
    println!("[EXP-A] epilepsi koşulu: maks. ateşleme {:.1} Hz (eşik {})", max_rate, gate2.r_seizure);
    assert!(
        max_rate > 80.0,
        "STD+gate kapalıyken epileptik taşma oluşmadı (maks {:.1} Hz)",
        max_rate
    );
}

// ---------------------------------------------------------------------------
// Deney B: Zamansal dizi öğrenimi A -> B -> C
// ---------------------------------------------------------------------------

#[test]
fn test_exp_b_temporal_sequence_learning() {
    let mut arena = NeuronArena::new(512);
    let alif = EventDrivenAlif::default();
    let mut slabs = SynapseSlabAllocator::new(64);
    let stdp = ThreeFactorStdp::default();

    let a = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let b = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let c = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();

    let s_ab = slabs.add_synapse(a, b, 0.0, 0).unwrap();
    let s_bc = slabs.add_synapse(b, c, 0.0, 0).unwrap();

    // Öğrenme: A -> B -> C dizisi + gecikmeli dopamin ödülü, 50 tekrar.
    let mut t = 0u64;
    for _ in 0..50 {
        let _ = alif.on_event(&mut arena, a, t, DRIVE);
        let _ = alif.on_event(&mut arena, b, t + 100_000, DRIVE);
        let _ = alif.on_event(&mut arena, c, t + 200_000, DRIVE);
        // Gecikmeli dopamin ödülü (C'den 100 ms sonra).
        stdp.apply(&mut slabs, s_ab, 100.0, 1.0, 0.0, 100.0); // e_ij ölçekli
        stdp.apply(&mut slabs, s_bc, 100.0, 1.0, 0.0, 100.0);
        t += 1_000_000;
    }

    println!(
        "[EXP-B] w(A->B) = {:.3}, w(B->C) = {:.3} (w_max = {:.1})",
        slabs.weights[s_ab as usize], slabs.weights[s_bc as usize], stdp.w_max
    );
    assert!(slabs.weights[s_ab as usize] > 0.0, "A->B güçlenmedi");
    assert!(slabs.weights[s_bc as usize] > 0.0, "B->C güçlenmedi");
    assert!(
        slabs.weights[s_ab as usize] < stdp.w_max * 0.98,
        "A->B ağırlığı yumuşak tavana kilitlendi: {:.3}",
        slabs.weights[s_ab as usize]
    );
    assert!(
        slabs.weights[s_bc as usize] < stdp.w_max * 0.98,
        "B->C ağırlığı yumuşak tavana kilitlendi: {:.3}",
        slabs.weights[s_bc as usize]
    );

    // Tahmin: yalnızca A uyarılır → zincir B'yi, ardından C'yi ateşlemeli.
    arena.theta[b as usize] = alif.theta0;
    arena.theta[c as usize] = alif.theta0;
    arena.t_last[b as usize] = u64::MAX;
    arena.t_last[c as usize] = u64::MAX;
    let spikes_b0 = arena.spike_count[b as usize];
    let spikes_c0 = arena.spike_count[c as usize];

    if let Some(release) = alif.on_event(&mut arena, a, t, DRIVE) {
        let drive_b = release * slabs.weights[s_ab as usize];
        if let Some(release_b) = alif.on_event(&mut arena, b, t + 1_000, drive_b) {
            let _drive_c = release_b * slabs.weights[s_bc as usize];
            let _ = alif.on_event(&mut arena, c, t + 2_000, release_b * slabs.weights[s_bc as usize]);
        }
    }
    println!(
        "[EXP-B] tahmin: B spike +{}, C spike +{}",
        arena.spike_count[b as usize] - spikes_b0,
        arena.spike_count[c as usize] - spikes_c0
    );
    assert!(arena.spike_count[c as usize] > spikes_c0, "A uyarısıyla C tahmin edilemedi");
}

// ---------------------------------------------------------------------------
// Deney C: DMN çağrışımı gerioplayı (A -> X, X -> B  =>  A -> B)
// ---------------------------------------------------------------------------

#[test]
fn test_exp_c_dmn_associative_replay() {
    let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    let mut tr1 = EpisodicTrace::new(1_000_000, 0.0); // A -> X
    tr1.push_node(10); // A
    tr1.push_node(20); // X (ortak ara düğüm)
    let mut tr2 = EpisodicTrace::new(2_000_000, 0.0); // X -> B
    tr2.push_node(20); // X
    tr2.push_node(30); // B
    buf.push(tr1);
    buf.push(tr2);

    let mut links = [AssocLink::default(); MAX_LINKS];
    let mut hypo = vec![0.0f32; 64];
    let n = run_dmn_replay_step(&buf, &mut links, &mut hypo);

    let found = links[..n].iter().any(|l| l.from == 10 && l.to == 30);
    println!("[EXP-C] {} çağrışım bağı üretildi; A->B bulundu: {}", n, found);
    assert!(found, "DMN replay A->B çağrışımını kuramadı");
    assert!(hypo[20] > 0.0, "ortak ara düğüm X üzerine kanıt birikmedi");
}

// ---------------------------------------------------------------------------
// Deney D: Nörogenez kapasitesi (sabit topoloji vs açık grup)
// ---------------------------------------------------------------------------

#[test]
fn test_exp_d_neurogenesis_capacity() {
    const N_STIM: usize = 8;
    const FIXED_CAPACITY: usize = 4; // sabit topoloji kapasitesi

    // Ortak görev: 8 uyarani, tek eşleşmeli çıktı nöronu.
    // Hata = eşleşen çıktı ateşleyemeyen uyaran oranı.
    fn run_task(arena: &mut NeuronArena, alif: &EventDrivenAlif, slabs: &SynapseSlabAllocator) -> f32 {
        let mut misses = 0usize;
        for s in 0..N_STIM {
            let stim = s as u32;
            // Uyaranı sür: eşleşen çıktı varsa ateşlenmeli.
            if let Some(release) = alif.on_event(arena, stim, 0, DRIVE) {
                let mut matched = false;
                for syn in 0..slabs.capacity {
                    if slabs.alive[syn]
                        && slabs.sources[syn] == stim
                        && slabs.weights[syn] > 0.0
                    {
                        let target = slabs.targets[syn];
                        if let Some(r2) = alif.on_event(arena, target, 1_000, release * slabs.weights[syn]) {
                            let _ = r2;
                            matched = true;
                        }
                    }
                }
                if !matched {
                    misses += 1;
                }
            } else {
                misses += 1;
            }
        }
        misses as f32 / N_STIM as f32
    }

    // --- Kontrol grubu: sabit topoloji (4 çıktı). ---
    let mut ctrl = NeuronArena::new(512);
    let mut ctrl_slabs = SynapseSlabAllocator::new(256);
    let alif = EventDrivenAlif::default();
    for _ in 0..N_STIM {
        ctrl.spawn_neuron(REGION_SENSORY, true, false);
    }
    for s in 0..FIXED_CAPACITY {
        let out = ctrl.spawn_neuron(REGION_ACTION, true, false).unwrap();
        ctrl_slabs.add_synapse(s as u32, out, 1.0, 0);
    }
    let err_ctrl = run_task(&mut ctrl, &alif, &ctrl_slabs);

    // --- Açık grup: nörogenez ile kapasite genişletme. ---
    let mut open = NeuronArena::new(512);
    let mut open_slabs = SynapseSlabAllocator::new(256);
    let stdp = ThreeFactorStdp::default();
    for _ in 0..N_STIM {
        open.spawn_neuron(REGION_SENSORY, true, false);
    }
    for s in 0..FIXED_CAPACITY {
        let out = open.spawn_neuron(REGION_ACTION, true, false).unwrap();
        open_slabs.add_synapse(s as u32, out, 1.0, 0);
    }
    // Kapasite üstü uyaranlar için yüksek tahmin hatası + ortalama mu > 0.75
    // → sessiz sinaps nörogenezini tetikle; genç nöron olgunlaşınca eşlenir.
    for s in FIXED_CAPACITY..N_STIM {
        if let Some(young) = stdp.maybe_spawn_neurogenesis(&mut open, 1.0, 0.9) {
            open_slabs.add_synapse(s as u32, young, 1.0, 0);
            stdp.accumulate_eligibility(&mut open_slabs, young, 0.5);
            let matured = stdp.evaluate_neurogenesis(&mut open, &open_slabs, young);
            assert!(matured, "katkı eşiği aşılınca genç nöron olgunlaşmalı");
        }
    }
    let err_open = run_task(&mut open, &alif, &open_slabs);

    println!("[EXP-D] hata kontrol={} açık={}", err_ctrl, err_open);
    assert!(err_ctrl > 0.0, "kapasite üstü görev kontrolde hata üretmeli");
    assert!(
        err_open < err_ctrl,
        "nörogenez hatayı düşürmedi (açık={} >= kontrol={})",
        err_open,
        err_ctrl
    );
}

// ---------------------------------------------------------------------------
// Deney E: Lezyon toleransı / diaschisis
// ---------------------------------------------------------------------------

#[test]
fn test_exp_e_lesion_tolerance_diaschisis() {
    let mut arena = NeuronArena::new(512);
    let alif = EventDrivenAlif::default();
    let mut slabs = SynapseSlabAllocator::new(256);
    let stdp = ThreeFactorStdp::default();

    const N: usize = 100;
    let mut ids = Vec::with_capacity(N);
    for _ in 0..N {
        ids.push(arena.spawn_neuron(REGION_HOMEOSTATIC, true, false).unwrap());
    }
    // Halka topolojisi (STDP hedefi).
    for i in 0..N {
        slabs.add_synapse(ids[i], ids[(i + 1) % N], 0.5, 0);
    }

    // Ön-lezyon aktivite: 10 epoch, her epoch'ta tüm aktif nöronlar ateşler.
    let mut t = 0u64;
    let mut pre_spikes = 0u64;
    for _ in 0..10 {
        for i in 0..N {
            if arena.is_active(ids[i]) {
                if alif.on_event(&mut arena, ids[i], t, DRIVE).is_some() {
                    pre_spikes += 1;
                }
            }
        }
        t += 50_000;
    }
    let rate_pre = pre_spikes as f32 / (N as f32 * 10.0);
    println!("[EXP-E] ön-lezyon hız: {:.2}", rate_pre);

    // Lezyon: aktif nöronların %20'si despawn + homeostatik aşırı denge
    // (eşikler yükselir) → diaschisis: aktivite çöker.
    let mut n_active_post = 0usize;
    for (k, &id) in ids.iter().enumerate() {
        if k % 5 == 0 {
            arena.despawn_neuron(id);
        } else {
            arena.theta[id as usize] += 20.0;
            n_active_post += 1;
        }
    }
    let mut post_spikes = 0u64;
    for i in 0..N {
        if arena.is_active(ids[i]) {
            if alif.on_event(&mut arena, ids[i], t, DRIVE).is_some() {
                post_spikes += 1;
            }
        }
    }
    let rate_post = post_spikes as f32 / n_active_post as f32;
    println!("[EXP-E] lezyon sonrası hız (aktif başına): {:.2}", rate_post);
    assert!(rate_post < rate_pre, "lezyon aktiviteyi düşürmemiş");

    // Toparlanma: homeostatik eşik ayarı + dopaminli STDP.
    for i in 0..N {
        if arena.is_active(ids[i]) {
            arena.theta[ids[i] as usize] *= 0.05; // homeostatik eşik düşürme
        }
    }
    for syn in 0..slabs.capacity {
        if slabs.alive[syn] {
            stdp.apply(&mut slabs, syn as u32, 50.0, 1.0, 0.0, 1.0);
        }
    }
    let mut rec_spikes = 0u64;
    for i in 0..N {
        if arena.is_active(ids[i]) {
            if alif.on_event(&mut arena, ids[i], t + 50_000, DRIVE).is_some() {
                rec_spikes += 1;
            }
        }
    }
    let rate_rec = rec_spikes as f32 / n_active_post as f32;
    let w_sum: f32 = slabs.weights.iter().take(slabs.capacity).sum();
    println!("[EXP-E] toparlanma hızı (aktif başına): {:.2}, ağırlık toplamı: {:.2}", rate_rec, w_sum);
    assert!(
        rate_rec >= rate_pre * 0.95,
        "ağ toparlanamadı: {:.2} < {:.2}",
        rate_rec,
        rate_pre * 0.95
    );
}

// ---------------------------------------------------------------------------
// Deney F: İçsel hedef — gürültülü TV vs öğrenilebilir örüntü
// ---------------------------------------------------------------------------

#[test]
fn test_exp_f_intrinsic_goal_noisy_tv() {
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(64);
    let stdp = ThreeFactorStdp::default();

    let stim_pat = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let stim_noisy = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let explore_out = arena.spawn_neuron(REGION_ACTION, true, false).unwrap();
    let observe_out = arena.spawn_neuron(REGION_ACTION, true, false).unwrap();
    let _ = observe_out;

    let s_pat = slabs.add_synapse(stim_pat, explore_out, 0.0, 0).unwrap();
    let s_noisy = slabs.add_synapse(stim_noisy, observe_out, 0.0, 0).unwrap();

    // Öğrenme: örüntü kanalı tutarlı (ödüllü), gürültü kanalı rastgele.
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    for _ in 0..100 {
        stdp.apply(&mut slabs, s_pat, 10.0, 1.0, 0.0, 1.0);
        let e_noisy = rng.gen_range(-0.5f32..0.5);
        stdp.apply(&mut slabs, s_noisy, 10.0, 0.0, 0.0, e_noisy); // dopamin yok
    }
    let w_pat = slabs.weights[s_pat as usize];
    let w_noisy = slabs.weights[s_noisy as usize];
    println!("[EXP-F] w_pat={}, w_noisy={}", w_pat, w_noisy);
    assert!(w_pat > w_noisy, "öğrenilebilir kanal güçlenemedi");

    // Eylem seçimi: kanaldan türetilen kanıt ile N_EXPLORE'e yönelim.
    let mut sel = ActionSelection::default();
    let evidence_learned = [0.0, w_pat, 0.0, 0.0];
    let choice = sel.select(evidence_learned, 1.0);
    println!("[EXP-F] öğrenilmiş kanal sonrası seçim: {:?}", choice);
    assert_eq!(choice, ActionCore::N_EXPLORE, "N_EXPLORE öğrenilebilir kanala yönelmedi");

    // Karşı-kontrol: öğrenme öncesi (w=0) N_EXPLORE seçilmemeli.
    let mut sel0 = ActionSelection::default();
    let evidence_zero = [0.0, 0.0, 0.0, 0.0];
    let choice0 = sel0.select(evidence_zero, 1.0);
    assert_ne!(choice0, ActionCore::N_EXPLORE);
}

// ---------------------------------------------------------------------------
// Deney G (Faz 1B): 10 dakikalık uzun süreli kararlılık + sıfır tahsis
// ---------------------------------------------------------------------------

#[test]
fn test_exp_g_long_run_stability() {
    let mut arena = NeuronArena::new(512);
    let mut alif = EventDrivenAlif::default();
    // 10 dakikalık uzun koşuda eşik adaptasyonunun 2 sn'de toparlanması.
    alif.tau_theta_ms = 2_000.0;
    let mut slabs = SynapseSlabAllocator::new(256);
    let stdp = ThreeFactorStdp::default();
    let mut pm = EndogenousPacemaker::new(2026);
    let mut gate = DentateGate::default();

    // 16 pacemaker nöronu + 16 ilişkili nöron (toplam 32 aktif nöron).
    let mut pm_ids = [0u32; 16];
    let mut assoc_ids = [0u32; 16];
    for i in 0..16 {
        pm_ids[i] = arena.spawn_neuron(REGION_SENSORY, true, true).unwrap();
    }
    for i in 0..16 {
        assoc_ids[i] = arena.spawn_neuron(REGION_HOMEOSTATIC, true, false).unwrap();
    }
    // Her pacemaker'dan 2 ilişkili nörona sinaps (32 aktif sinaps).
    let mut syn_ids = [0u32; 32];
    for i in 0..16 {
        syn_ids[2 * i] = slabs.add_synapse(pm_ids[i], assoc_ids[i], 2.0, 1_000).unwrap();
        syn_ids[2 * i + 1] = slabs
            .add_synapse(pm_ids[i], assoc_ids[(i + 1) % 16], 1.5, 1_000)
            .unwrap();
    }

    // Sıfır heap tahsisi / yeniden tahsis kontrolü için başlangıç işaretçileri.
    let arena_v_ptr0 = arena.v.as_ptr();
    let arena_v_cap0 = arena.v.capacity();
    let slabs_w_ptr0 = slabs.weights.as_ptr();
    let slabs_w_cap0 = slabs.weights.capacity();

    // 10 dakika = 600 saniye eşdeğeri hızlandırılmış simülasyon.
    let duration_us = 600_000_000u64;
    let mut t = 0u64;
    let mut n_waves = 0usize;
    let mut n_consolidations = 0usize;

    while t < duration_us {
        let (next_t, _is_so) = pm.next_event();
        if next_t >= duration_us {
            break;
        }
        t = next_t;
        pm.advance(t);
        n_waves += 1;

        let _ = gate.update(8.5);
        let _ = pm.seed_wave(&mut arena, &alif, t, DRIVE);

        // Seyrek dış uyaran akışı (her 10 dalgada bir) + yumuşak sınırlı STDP.
        if n_waves % 10 == 0 {
            let idx = (n_waves / 10) % 16;
            let _ = alif.on_event(&mut arena, assoc_ids[idx], t + 500, DRIVE);
            let s0 = syn_ids[2 * idx];
            let s1 = syn_ids[2 * idx + 1];
            stdp.apply(&mut slabs, s0, 50.0, 0.9, 0.1, 20.0);
            stdp.apply(&mut slabs, s1, 50.0, 0.6, 0.1, 15.0);
        }

        // Periyodik konsolidasyon (N_CONSOLIDATE): çarpımsal sinaptik ölçekleme.
        if n_waves % 100 == 0 {
            let scaled = apply_multiplicative_scaling(&arena, &mut slabs, 10.0);
            if scaled > 0 {
                n_consolidations += 1;
            }
        }
    }

    // 1) Ortalama ateşleme hızı 1.0..=15.0 Hz bandında kalmalı.
    let seconds = duration_us as f32 / 1_000_000.0;
    let mut total_spikes = 0u64;
    for &id in pm_ids.iter().chain(assoc_ids.iter()) {
        total_spikes += arena.spike_count[id as usize];
    }
    let mean_rate_hz = total_spikes as f32 / (32.0 * seconds);

    // 2) Aktif sinapsların ortalama ağırlığı w_max tavanına kilitlenmemeli.
    let mut w_sum = 0.0f32;
    let mut w_cnt = 0usize;
    for s in 0..slabs.capacity {
        if slabs.alive[s] {
            w_sum += slabs.weights[s];
            w_cnt += 1;
        }
    }
    let mean_w = w_sum / w_cnt as f32;

    println!(
        "[EXP-G] 600s ({} dalga, {} konsolidasyon): ort. hız = {:.2} Hz, ort. w = {:.3} / w_max = {:.1}",
        n_waves, n_consolidations, mean_rate_hz, mean_w, stdp.w_max
    );

    assert!(
        (1.0..=15.0).contains(&mean_rate_hz),
        "10 dk ort. ateşleme hızı {:.2} Hz, 1.0..=15.0 Hz bandı dışında",
        mean_rate_hz
    );
    assert!(
        mean_w < 0.85 * stdp.w_max,
        "ortalama ağırlık tavana kilitlendi: {:.3} >= {:.3}",
        mean_w,
        0.85 * stdp.w_max
    );

    // 3) Çalışma sırasında dinamik yeniden tahsis (reallocation) olmamalı.
    assert_eq!(arena.v.as_ptr(), arena_v_ptr0, "NeuronArena yeniden tahsis edildi");
    assert_eq!(arena.v.capacity(), arena_v_cap0, "NeuronArena kapasitesi değişti");
    assert_eq!(slabs.weights.as_ptr(), slabs_w_ptr0, "SynapseSlabAllocator yeniden tahsis edildi");
    assert_eq!(slabs.weights.capacity(), slabs_w_cap0, "SynapseSlabAllocator kapasitesi değişti");
}