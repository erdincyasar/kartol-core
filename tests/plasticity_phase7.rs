//! Phase 7C — Deterministic, offline A/B proof suite for the three
//! Phase 7 neuro-plasticity mechanisms. No `llama-server`, no GPU VRAM:
//! every test runs on the pure-Rust zero-heap core in milliseconds.
//!
//! Proves:
//! 1. **AGMP 4th factor** (`AstrocyteGate`): consistently active neurons
//!    retain Task-1 weights strictly better under conflicting refutation
//!    updates (catastrophic-forgetting protection).
//! 2. **Silent-synapse neurogenesis**: high prediction error + mean
//!    metaplasticity > 0.75 spawns young neurons; earned eligibility matures
//!    them, unearned ones are despawned (live spawn/prune lifecycle).
//! 3. **BTSP** (Phase 7B): a single plateau binds a 2.5 s-old presynaptic
//!    trace in one shot, while astrocyte + metaplasticity locks keep heavily
//!    reinforced synapses strictly less remodelled.

use kartol_core::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::plasticity::btsp::BtspRule;
use kartol_core::plasticity::{AstrocyteGate, ThreeFactorStdp, mean_alive_metaplasticity};

/// Phase 7A (AGMP): two identical Task-1 synapses receive the same sequence of
/// conflicting negative-dopamine/refutation updates ("Task 2"). Arm A carries a
/// saturated `AstrocyteGate` trace on the Task-1 presynaptic neuron (repeated
/// firing during acquisition); arm B is the unlocked baseline (gate 1.0). The
/// gated arm must retain strictly more of its Task-1 weight, and the refutation
/// updates must leave a real metaplasticity footprint above 0.0.
#[test]
fn test_agmp_astrocyte_gate_reduces_catastrophic_forgetting() {
    let stdp = ThreeFactorStdp::default();
    const W_TASK1: f32 = 15.0;

    // Identical slab state in both arms: one Task-1 synapse (pre 10 -> post 20).
    let mut slabs_a = SynapseSlabAllocator::new(2048);
    let syn_a = slabs_a.add_synapse(10, 20, W_TASK1, 1_000).unwrap();
    let mut slabs_b = SynapseSlabAllocator::new(2048);
    let syn_b = slabs_b.add_synapse(10, 20, W_TASK1, 1_000).unwrap();

    // Arm A: astrocyte trace saturated by repeated Task-1 firing -> gate 0.15.
    let mut astro_a = AstrocyteGate::new();
    for _ in 0..64 {
        astro_a.on_spike(10);
    }
    let gate_a = astro_a.plasticity_gate(10);
    assert!(gate_a <= 0.15 + f32::EPSILON, "saturated trace must floor the gate");

    // Arm B: fresh gate -> full plasticity (gate 1.0).
    let astro_b = AstrocyteGate::new();
    let gate_b = astro_b.plasticity_gate(10);
    assert!((gate_b - 1.0).abs() < f32::EPSILON);

    // Identical conflicting Task-2 refutation sequence: negative dopamine
    // (dopamine = -1.0) plus noradrenergic refutation, positive eligibility.
    // m_eff = -1.0 - 0.3 * 0.5 = -1.15, so each raw update is negative.
    for _ in 0..6 {
        stdp.apply_astrocyte_gated(&mut slabs_a, syn_a, 20.0, -1.0, 0.5, 2.0, gate_a);
        stdp.apply_astrocyte_gated(&mut slabs_b, syn_b, 20.0, -1.0, 0.5, 2.0, gate_b);
    }

    let w_a = slabs_a.weights[syn_a as usize];
    let w_b = slabs_b.weights[syn_b as usize];

    // Both arms are depressed (the refutation is real), but the astrocyte-gated
    // arm retains strictly more of its Task-1 weight.
    assert!(w_a < W_TASK1 && w_b < W_TASK1, "refutation must depress weights");
    assert!(
        w_a > w_b,
        "astrocyte-gated retention {} must exceed baseline retention {}",
        w_a,
        w_b
    );

    // Both arms leave a durable metaplasticity footprint (|dw| > 0.002 locks).
    let mu_a = mean_alive_metaplasticity(&slabs_a);
    let mu_b = mean_alive_metaplasticity(&slabs_b);
    assert!(mu_a > 0.0, "gated arm must accumulate metaplasticity, got {}", mu_a);
    assert!(mu_b > 0.0, "baseline arm must accumulate metaplasticity, got {}", mu_b);
    // The gate suppresses the lock growth relative to the ungated arm.
    assert!(mu_a < mu_b, "gated metaplasticity {} must stay below baseline {}", mu_a, mu_b);
}

/// Phase 7A: live silent-synapse neurogenesis lifecycle on the pre-allocated
/// arena — spawn (high error + mean mu > 0.75), immature eligibility
/// accumulation, then end-of-window evaluation: earned neurons mature,
/// unearned ones are despawned.
#[test]
fn test_neurogenesis_spawn_mature_and_prune_lifecycle() {
    let stdp = ThreeFactorStdp::default();
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(2048);

    // 384 active mature baseline neurons.
    for _ in 0..384 {
        assert!(arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).is_some());
    }
    assert_eq!(arena.active_count(), 384);

    // Slab state with mean metaplasticity above the 0.75 neurogenesis gate.
    slabs.add_synapse(10, 20, 1.0, 1_000).expect("slab pool must have free slots");
    stdp.raise_metaplasticity(&mut slabs, 10, 0.9);
    let mean_mu = mean_alive_metaplasticity(&slabs);
    assert!(mean_mu > 0.75, "gate requires mean mu > 0.75, got {}", mean_mu);

    // Two high-prediction-error events spawn two young neurons.
    let young1 = stdp
        .maybe_spawn_neurogenesis(&mut arena, 1.0, mean_mu)
        .expect("high error + mean mu > 0.75 must spawn neuron 1");
    let young2 = stdp
        .maybe_spawn_neurogenesis(&mut arena, 1.0, mean_mu)
        .expect("high error + mean mu > 0.75 must spawn neuron 2");
    assert_eq!(arena.active_count(), 386);
    assert!(!arena.is_mature(young1) && !arena.is_mature(young2), "spawned neurons start immature");

    // Young neuron 1 earns eligibility above the contribution threshold;
    // young neuron 2 stays at 0.0 (no incoming synapses).
    assert!(slabs.add_synapse(11, young1, 0.5, 1_000).is_some());
    stdp.accumulate_eligibility(&mut slabs, young1, 0.15);
    assert!(slabs.target_eligibility(young1) >= stdp.contribution_threshold);
    assert_eq!(slabs.target_eligibility(young2), 0.0);

    // End-of-window evaluation: earned neuron matures, unearned is despawned.
    assert!(stdp.evaluate_neurogenesis(&mut arena, &slabs, young1));
    assert!(arena.is_mature(young1) && arena.is_active(young1));
    assert!(!stdp.evaluate_neurogenesis(&mut arena, &slabs, young2));
    assert!(!arena.is_active(young2), "unearned young neuron is despawned");
    assert_eq!(arena.active_count(), 385);
}

/// Phase 7B (BTSP): a single dendritic plateau binds a 2.5 s-old eligibility
/// trace in one shot (seconds-scale delay, millisecond STDP cannot), while the
/// astrocyte gate and metaplasticity lock keep a heavily reinforced synapse
/// strictly less remodelled under the same plateau.
#[test]
fn test_btsp_bridges_seconds_scale_delay_and_respects_lock() {
    let btsp = BtspRule::default();
    let mut slabs = SynapseSlabAllocator::new(64);

    // s_free: fresh unlocked synapse; s_locked: heavily reinforced (mu = 0.8)
    // with a saturated astrocyte trace on its presynaptic neuron.
    let s_free = slabs.add_synapse(10, 20, 1.0, 1_000).unwrap();
    let s_locked = slabs.add_synapse(11, 21, 1.0, 1_000).unwrap();
    slabs.metaplasticity[s_locked as usize] = 0.8;

    let mut astro = AstrocyteGate::new();
    for _ in 0..64 {
        astro.on_spike(11); // saturate the trace -> gate 0.15
    }
    assert!(astro.plasticity_gate(11) <= 0.15 + f32::EPSILON);

    // Stamp presynaptic spikes on both synapses, then let 2.5 s pass:
    // eligibility decays by exp(-2500 / 3000) ~ 0.435 (tau = 3 s).
    btsp.mark_presynaptic_spike(&mut slabs, 10, 2.0);
    btsp.mark_presynaptic_spike(&mut slabs, 11, 2.0);
    btsp.decay_eligibility(&mut slabs, 2_500.0);

    // One plateau event bridges the multi-second delay.
    let remodeled = btsp.apply_plateau(&mut slabs, 1.0, &astro);

    let dw_free = slabs.weights[s_free as usize] - 1.0;
    let dw_locked = slabs.weights[s_locked as usize] - 1.0;

    // The free synapse undergoes a strong one-shot update (> 0.1) despite the
    // 2.5 s gap; the locked synapse changes strictly less.
    assert!(dw_free > 0.1, "one-shot binding must exceed 0.1, got {}", dw_free);
    assert!(dw_locked < dw_free, "locked change {} must be below free {}", dw_locked, dw_free);
    // Only the free synapse crosses the meaningful-dw remodel threshold.
    assert_eq!(remodeled, 1, "only the unlocked synapse must count as remodeled");
}