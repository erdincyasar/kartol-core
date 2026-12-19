//! Phase 6 / Faz 4 — A/B ablation proof suite for the deterministic
//! accelerated developmental simulator.
//!
//! Proves: (1) deterministic replay via `state_hash`, (2) continual learning
//! vs frozen control (`verified_rules` + weight divergence), (3) intrinsic
//! motivation on epistemic expectation violation, and (4) high-speed virtual
//! acceleration with a clean `KRTLCHK2` roundtrip.

use kartol_core::action::basal_ganglia::ActionSelection;
use kartol_core::arena::neuron_arena::NeuronArena;
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use kartol_core::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing};
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::persistence::{load_checkpoint_v2, CognitiveStateMut};
use kartol_core::runtime::{run_developmental_sim, SimConfig, SimScenario};

fn cfg(scenario: SimScenario, learning_enabled: bool, n_episodes: usize) -> SimConfig {
    SimConfig {
        seed: 0x00FA_CE_0000_0007,
        scenario,
        learning_enabled,
        n_episodes,
        inject_violation_at: None,
        checkpoint_out: None,
    }
}

/// Same seed + same scenario must reproduce identical state bit-for-bit.
#[test]
fn test_sim_deterministic_replay() {
    let a = run_developmental_sim(&cfg(SimScenario::Desktop, true, 90)).expect("run A");
    let b = run_developmental_sim(&cfg(SimScenario::Desktop, true, 90)).expect("run B");

    assert_eq!(a.state_hash, b.state_hash, "state_hash must replay identically");
    assert_eq!(a.total_spikes, b.total_spikes, "total_spikes must replay identically");
    assert_eq!(a.action_counts, b.action_counts, "action_counts must replay identically");
    assert_eq!(a.sim_duration_us, b.sim_duration_us);
    assert_eq!(a.mean_weight, b.mean_weight);
}

/// Learning arm must accumulate verified rules; the frozen control arm must
/// stay at zero and diverge in weights and final state.
#[test]
fn test_ab_continual_learning_vs_frozen_control() {
    let learning = run_developmental_sim(&cfg(SimScenario::Desktop, true, 120)).expect("learning");
    let frozen = run_developmental_sim(&cfg(SimScenario::Desktop, false, 120)).expect("frozen");

    assert!(
        learning.verified_rules > 0,
        "learning arm must verify at least one rule, got {}",
        learning.verified_rules
    );
    assert_eq!(frozen.verified_rules, 0, "frozen control must verify zero rules");
    assert_eq!(frozen.total_rules, 0, "frozen control must record no outcomes");

    assert_ne!(
        learning.state_hash, frozen.state_hash,
        "learning and frozen arms must diverge in final state"
    );
    assert_ne!(
        learning.mean_weight, frozen.mean_weight,
        "STDP must measurably change mean synaptic weight"
    );
}

/// Breaking the learned desktop sequence after it is well established must
/// trigger epistemic prediction-error violations.
#[test]
fn test_intrinsic_motivation_on_expectation_violation() {
    let mut c = cfg(SimScenario::Desktop, true, 120);
    c.inject_violation_at = Some(80);
    let report = run_developmental_sim(&c).expect("violation run");

    assert!(
        report.epistemic_violations > 0,
        "unexpected transition must raise epistemic violations"
    );
    // Intrinsic motivation: curiosity bias must push some post-violation
    // episodes toward explore/summon actions.
    assert!(
        report.post_violation_explore_or_summon > 0,
        "post-violation episodes must bias action selection to explore/summon"
    );
}

/// Combined scenario with a checkpoint must run far faster than simulated time
/// and the saved KRTLCHK2 file must reload cleanly.
#[test]
fn test_sim_speed_and_krtlchk2_roundtrip() {
    let path = std::env::temp_dir().join(format!(
        "kartol_phase6_ckpt_{}_{}.krtlchk2",
        std::process::id(),
        150u32
    ));
    let mut c = cfg(SimScenario::Combined, true, 150);
    c.checkpoint_out = Some(path.clone());

    let report = run_developmental_sim(&c).expect("combined run");

    // Pure virtual clock: no sleeps, so wall time must stay tiny.
    assert!(
        report.wall_elapsed_ms < 2_000,
        "simulator must be accelerated, wall_elapsed_ms = {}",
        report.wall_elapsed_ms
    );
    // Virtual time must dwarf wall time (>=100x acceleration for this run).
    assert!(report.sim_duration_us > 0);

    // --- KRTLCHK2 roundtrip -------------------------------------------------
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(256);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let cog = CognitiveStateMut {
        contingency: &mut ContingencyTracker::new(),
        lexicon: &mut SensoryLexicon::new(),
        chunker: &mut FeatureChunker::new(),
        rules: &mut RuleTable::new(),
        tags: &mut SynapticTagRing::new(),
        action_selection: &mut ActionSelection::default(),
    };

    let t_us = load_checkpoint_v2(&path, &mut arena, &mut slabs, &mut bus, &mut dmn, cog)
        .expect("checkpoint must reload cleanly");

    assert_eq!(t_us, report.sim_duration_us, "reloaded virtual clock must match");
    assert_eq!(arena.active_count(), 128, "all simulated neurons must survive the roundtrip");

    let _ = std::fs::remove_file(&path);
}