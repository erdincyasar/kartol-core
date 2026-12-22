//! Phase 9 — Step 2B: offline pretraining harness (`kartol-train`) integration
//! tests.
//!
//! These tests run the trainer binary end-to-end on the synthetic curriculum
//! and verify the full production path:
//!
//! - a KRTLCHK2 checkpoint is produced and loads cleanly into fresh
//!   cognitive state (rule table non-empty, DMN non-empty),
//! - the run actually learns (verified rules > 0),
//! - two runs with the same seed produce identical rule counts (determinism),
//! - hot-loop budget holds (p99 step latency < 1 ms).
//!
//! Offline + deterministic; no network, no GPU.

use kartol_core::action::basal_ganglia::ActionSelection;
use kartol_core::arena::neuron_arena::NeuronArena;
use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY};
use kartol_core::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use kartol_core::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing};
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::persistence::{load_checkpoint_v2, CognitiveStateMut};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const BIN: &str = env!("CARGO_BIN_EXE_kartol-train");

/// Unique temp path (pid + nanos) so parallel test runs never collide.
fn temp_path(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("kartol-train-{tag}-{}-{nanos}.chk", std::process::id()))
}

/// Run the trainer on the synthetic curriculum; returns (stdout, metrics line).
fn run_trainer(out: &std::path::Path, seed: u64) -> (String, String) {
    let output = Command::new(BIN)
        .args([
            "--synthetic-curriculum",
            "--out",
            out.to_str().unwrap(),
            "--seed",
            &seed.to_string(),
        ])
        .output()
        .expect("failed to spawn kartol-train");
    assert!(
        output.status.success(),
        "kartol-train failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let metrics_line = stdout
        .lines()
        .rev()
        .find(|l| l.starts_with('{'))
        .expect("no JSON metrics line on stdout")
        .to_string();
    (stdout, metrics_line)
}

/// Minimal JSON integer/float field extractor (metrics are flat, one level).
fn json_number(json: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat)? + pat.len();
    let rest = json[start..].trim_start();
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c == '\n')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

/// End-to-end: train, load the checkpoint into fresh state, verify learning.
#[test]
fn synthetic_curriculum_learns_and_persists() {
    let out = temp_path("learn");
    let (_stdout, metrics) = run_trainer(&out, 42);

    // Hot-loop budget held under the trainer's own dispatch loop.
    let p99 = json_number(&metrics, "p99_step_us").expect("p99_step_us metric");
    assert!(p99 < 1000.0, "p99 step latency {p99}µs exceeds 1ms budget");
    let rules_len = json_number(&metrics, "rules_len").expect("rules_len metric");
    assert!(rules_len > 0.0, "trainer reported no rules");
    let verified = json_number(&metrics, "verified_rules").expect("verified_rules metric");
    assert!(verified > 0.0, "trainer reported no verified rules");
    assert!(verified <= rules_len, "verified > total rules");

    // Load the checkpoint into completely fresh cognitive state.
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut contingency = ContingencyTracker::default();
    let mut lexicon = SensoryLexicon::default();
    let mut chunker = FeatureChunker::default();
    let mut rules = RuleTable::default();
    let mut tags = SynapticTagRing::default();
    let mut action_selection = ActionSelection::default();

    let t_us = load_checkpoint_v2(
        &out,
        &mut arena,
        &mut slabs,
        &mut bus,
        &mut dmn,
        CognitiveStateMut {
            contingency: &mut contingency,
            lexicon: &mut lexicon,
            chunker: &mut chunker,
            rules: &mut rules,
            tags: &mut tags,
            action_selection: &mut action_selection,
        },
    )
    .expect("checkpoint must load cleanly");
    assert!(t_us > 0, "checkpoint timestamp must be positive");
    assert!(
        rules.len > 0,
        "loaded rule table must be non-empty (learning persisted)"
    );
    assert!(dmn.len() > 0, "loaded DMN must be non-empty (replay persisted)");

    // Neuromodulator bus state survived the round trip.
    assert!(bus.dopamine.is_finite(), "bus dopamine not finite");

    let _ = std::fs::remove_file(&out);
}

/// Determinism: same seed → identical rule counts across runs.
#[test]
fn same_seed_is_deterministic() {
    let out_a = temp_path("det-a");
    let out_b = temp_path("det-b");
    let (_, metrics_a) = run_trainer(&out_a, 7);
    let (_, metrics_b) = run_trainer(&out_b, 7);

    let a = json_number(&metrics_a, "rules_len").expect("rules_len a");
    let b = json_number(&metrics_b, "rules_len").expect("rules_len b");
    assert_eq!(a, b, "same seed must produce identical rule counts");

    let va = json_number(&metrics_a, "verified_rules").expect("verified a");
    let vb = json_number(&metrics_b, "verified_rules").expect("verified b");
    assert_eq!(va, vb, "same seed must produce identical verified counts");

    let _ = std::fs::remove_file(&out_a);
    let _ = std::fs::remove_file(&out_b);
}

/// Resume path: training from an existing checkpoint continues and still
/// produces a loadable checkpoint (cold-path file I/O only).
#[test]
fn resume_from_checkpoint_loads() {
    let out = temp_path("resume");
    // First run creates the checkpoint.
    let (_stdout, _metrics) = run_trainer(&out, 11);
    assert!(out.exists(), "first run must produce a checkpoint");

    // Second run resumes from it (same out path = in-place update).
    let (_stdout, metrics) = run_trainer(&out, 11);
    let rules_len = json_number(&metrics, "rules_len").expect("rules_len after resume");
    assert!(rules_len > 0.0, "resumed run must still report rules");

    // The updated checkpoint still loads.
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut contingency = ContingencyTracker::default();
    let mut lexicon = SensoryLexicon::default();
    let mut chunker = FeatureChunker::default();
    let mut rules = RuleTable::default();
    let mut tags = SynapticTagRing::default();
    let mut action_selection = ActionSelection::default();
    load_checkpoint_v2(
        &out,
        &mut arena,
        &mut slabs,
        &mut bus,
        &mut dmn,
        CognitiveStateMut {
            contingency: &mut contingency,
            lexicon: &mut lexicon,
            chunker: &mut chunker,
            rules: &mut rules,
            tags: &mut tags,
            action_selection: &mut action_selection,
        },
    )
    .expect("resumed checkpoint must load cleanly");

    let _ = std::fs::remove_file(&out);
}