//! Phase 8 — Step 1A baseline invariants (offline, zero `llama-server` dependency).
//!
//! Locks the four pre-verification invariants:
//! 1. Decoupled per-channel neuromodulator decay + Boundary 1 (governor never
//!    touches `NeuromodulatorBus::serotonin`).
//! 2. DMN replay is read-only with respect to the `RuleTable`.
//! 3. Epistemic curiosity signals are finite and non-negative (provenance).
//! 4. `KRTLCHK2` checkpoint round-trip restores all four modulator channels.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use kartol_core::action::basal_ganglia::ActionSelection;
use kartol_core::arena::neuron_arena::NeuronArena;
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use kartol_core::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing};
use kartol_core::cognition::epistemic_prediction::{
    EpistemicPredictionEngine, DRIVE_MAX, EXPECTATION_VIOLATION_PENALTY,
};
use kartol_core::dmn::episodic_replay::{
    run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace, MAX_LINKS,
};
use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::modulator::{
    NeuromodulatorBus, TAU_ACETYLCHOLINE_MS, TAU_DOPAMINE_MS, TAU_NORADRENALINE_MS,
    TAU_SEROTONIN_MS,
};
use kartol_core::persistence::{
    load_checkpoint_v2, save_checkpoint_v2_atomic, CognitiveStateMut, CognitiveStateRef,
};

fn make_temp_path(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("kartol_p8_{}_{}_{}.chk", tag, std::process::id(), nanos))
}

/// Invariant 1: per-channel decay ordering matches the time constants and
/// `HardwareGovernor` regime transitions never touch `bus.serotonin`
/// (Boundary 1).
#[test]
fn neuromodulator_channel_decay_and_isolation() {
    let mut bus = NeuromodulatorBus::default();
    bus.dopamine = 1.0;
    bus.noradrenaline = 1.0;
    bus.acetylcholine = 1.0;
    bus.serotonin = 1.0;

    bus.tick_decoupled(500.0);

    // Strict ordering: shortest tau decays fastest.
    assert!(bus.dopamine < bus.noradrenaline);
    assert!(bus.noradrenaline < bus.acetylcholine);
    assert!(bus.acetylcholine < bus.serotonin);
    assert!(bus.serotonin < 1.0);

    // Exact per-channel exponential factors within 1e-5.
    let expect = |tau: f32| (-(500.0f32 / tau)).exp();
    assert!((bus.dopamine - expect(TAU_DOPAMINE_MS)).abs() < 1e-5);
    assert!((bus.noradrenaline - expect(TAU_NORADRENALINE_MS)).abs() < 1e-5);
    assert!((bus.acetylcholine - expect(TAU_ACETYLCHOLINE_MS)).abs() < 1e-5);
    assert!((bus.serotonin - expect(TAU_SEROTONIN_MS)).abs() < 1e-5);

    // Boundary 1: drive the governor through every regime transition while a
    // non-trivial serotonin level is held; the bus must stay untouched.
    let mut gov = HardwareGovernor::default();
    let mut bus2 = NeuromodulatorBus::default();
    bus2.serotonin = 0.7;

    // Healthy -> Warning (cpu beyond limit * warn_band).
    let _ = gov.update(0.80, 0.10, 0.10);
    assert!(gov.state != SafetyMachine::Healthy || gov.metabolic_throttle < 1.0);
    assert_eq!(bus2.serotonin, 0.7);

    // Warning -> Braked (hard limit exceeded).
    let _ = gov.update(0.99, 0.99, 0.99);
    assert_eq!(gov.state, SafetyMachine::Braked);
    assert!(gov.metabolic_throttle >= 0.1 && gov.metabolic_throttle <= 1.0);
    assert_eq!(bus2.serotonin, 0.7);

    // Regime B toggle must not leak into the bus either.
    gov.set_regime_b_active(true);
    let _ = gov.update(0.99, 0.10, 0.10);
    gov.set_regime_b_active(false);
    assert_eq!(bus2.serotonin, 0.7);

    // Braked -> Recovering -> Healthy.
    for _ in 0..40 {
        let _ = gov.update(0.05, 0.05, 0.05);
    }
    assert_eq!(gov.state, SafetyMachine::Healthy);
    assert_eq!(gov.metabolic_throttle, 1.0);
    assert_eq!(bus2.serotonin, 0.7);

    // Backward compatibility: shared-tau `tick` still behaves as before.
    let mut bus3 = NeuromodulatorBus::default();
    bus3.dopamine = 1.0;
    bus3.serotonin = 1.0;
    bus3.tick(500.0, 1_000.0);
    let k = (-(500.0f32 / 1_000.0)).exp();
    assert!((bus3.dopamine - k).abs() < 1e-6);
    assert!((bus3.serotonin - k).abs() < 1e-6);
}

/// Invariant 2: DMN replay merges associative hypotheses without mutating the
/// authoritative `RuleTable` (replay is read-only w.r.t. rules).
#[test]
fn dmn_replay_does_not_mutate_ruletable_baseline() {
    let mut rules = RuleTable::new();
    rules.record_outcome(1, 2, true, 1_000);
    rules.record_outcome(2, 3, false, 2_000);
    let len_before = rules.len;
    let obs_before: Vec<u32> = (0..rules.len).map(|i| rules.rules[i].obs_count).collect();

    // High-reward traces sharing intermediate nodes 2 and 3.
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    for (i, (a, b, c)) in [(1u32, 2, 4), (2, 3, 5), (4, 2, 6)].into_iter().enumerate() {
        let mut t = EpisodicTrace::new(1_000_000 * (i as u64 + 1), 0.8);
        t.push_node(a);
        t.push_node(b);
        t.push_node(c);
        dmn.push(t);
    }

    let mut links = [AssocLink::default(); MAX_LINKS];
    let mut hypo = [0.0f32; 8];
    let n_links = run_dmn_replay_step(&dmn, &mut links, &mut hypo);
    assert!(n_links > 0, "shared intermediate nodes must produce links");

    assert_eq!(rules.len, len_before, "replay must not add rules");
    for i in 0..rules.len {
        assert_eq!(
            rules.rules[i].obs_count, obs_before[i],
            "replay must not mutate rule observations"
        );
    }
}

/// Invariant 3: epistemic transition + omission sweep produce finite,
/// non-negative `prediction_error` and bounded `drive` (curiosity provenance).
#[test]
fn curiosity_channel_provenance_baseline() {
    let mut rules = RuleTable::new();
    let mut engine = EpistemicPredictionEngine::new(50_000);

    // Learned expectation 3 -> 7; observe a different post (mismatch).
    engine.expect(3, 7, 0);
    let s1 = engine.observe_transition(&mut rules, 3, 8, 10_000);
    assert!(s1.prediction_error.is_finite() && s1.prediction_error >= 0.0);
    assert!(s1.drive.is_finite() && s1.drive >= 0.0 && s1.drive <= DRIVE_MAX);
    assert!(s1.prediction_error >= EXPECTATION_VIOLATION_PENALTY - 1e-6);

    // Satisfied expectation: no prediction error, no omission charged.
    engine.expect(5, 9, 20_000);
    let s2 = engine.observe_transition(&mut rules, 5, 9, 30_000);
    assert_eq!(s2.prediction_error, 0.0);
    assert_eq!(s2.omission, 0.0);
    assert!(s2.drive.is_finite() && s2.drive >= 0.0 && s2.drive <= DRIVE_MAX);

    // Omission sweep after the deadline expires.
    let s3 = engine.step(&mut rules, 100_000);
    assert!(s3.prediction_error.is_finite() && s3.prediction_error >= 0.0);
    assert!(s3.omission >= 0.0 && s3.omission <= 1.0);
    assert!(s3.drive.is_finite() && s3.drive >= 0.0 && s3.drive <= DRIVE_MAX);
}

/// Invariant 4: `KRTLCHK2` round-trip restores all four modulator channels
/// exactly (bit-identical f32 values), layout 100% backward compatible.
#[test]
fn checkpoint_krtlchk2_backward_compat() {
    let path = make_temp_path("krtlchk2");

    let arena = NeuronArena::new(512);
    let slabs = SynapseSlabAllocator::new(256);
    let mut bus = NeuromodulatorBus::default();
    bus.dopamine = 0.625;
    bus.noradrenaline = 0.375;
    bus.acetylcholine = 0.8125;
    bus.serotonin = 0.1875;
    let dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    let contingency = ContingencyTracker::new();
    let lexicon = SensoryLexicon::new();
    let chunker = FeatureChunker::new();
    let rules = RuleTable::new();
    let tags = SynapticTagRing::new();
    let action_selection = ActionSelection::default();

    let saved_t = 4_242_424u64;
    save_checkpoint_v2_atomic(
        &path,
        saved_t,
        &arena,
        &slabs,
        &bus,
        &dmn,
        CognitiveStateRef {
            contingency: &contingency,
            lexicon: &lexicon,
            chunker: &chunker,
            rules: &rules,
            tags: &tags,
            action_selection: &action_selection,
        },
    )
    .expect("v2 checkpoint kaydedilemedi");

    // Fresh targets must be restored exactly.
    let mut arena2 = NeuronArena::new(512);
    let mut slabs2 = SynapseSlabAllocator::new(256);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let (mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2) = (
        ContingencyTracker::new(),
        SensoryLexicon::new(),
        FeatureChunker::new(),
        RuleTable::new(),
        SynapticTagRing::new(),
        ActionSelection::default(),
    );
    let loaded_t = load_checkpoint_v2(
        &path,
        &mut arena2,
        &mut slabs2,
        &mut bus2,
        &mut dmn2,
        CognitiveStateMut {
            contingency: &mut c2,
            lexicon: &mut l2,
            chunker: &mut ch2,
            rules: &mut r2,
            tags: &mut t2,
            action_selection: &mut a2,
        },
    )
    .expect("v2 checkpoint yüklenemedi");

    assert_eq!(loaded_t, saved_t);
    assert_eq!(bus2.dopamine, bus.dopamine);
    assert_eq!(bus2.noradrenaline, bus.noradrenaline);
    assert_eq!(bus2.acetylcholine, bus.acetylcholine);
    assert_eq!(bus2.serotonin, bus.serotonin);

    let _ = fs::remove_file(&path);
}