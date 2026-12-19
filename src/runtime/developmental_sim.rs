//! Phase 6 / Faz 4 — Deterministic accelerated developmental simulator.
//!
//! Runs fully offline, zero-HTTP SNN + cognition + social-channel dynamics on a
//! pure virtual microsecond clock (`t_sim_us`): no sleeping and no wall-clock
//! delays inside the loop, so simulated days execute far faster than real time
//! while exact biological inter-event intervals are preserved for STDP, STC,
//! and [`apply_multiplicative_scaling`].
//!
//! The [`SimConfig::learning_enabled`] flag toggles STDP + STC + `RuleTable`
//! outcome recording, giving a clean A/B ablation control; [`SimReport::state_hash`]
//! is a deterministic FNV-1a digest of the final state for replay verification.

use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::action::basal_ganglia::{ActionCore, ActionSelection};
use crate::arena::neuron_arena::{NeuronArena, REGION_SENSORY};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use crate::cognition::epistemic_bridge::{FeatureChunker, RuleStatus, RuleTable, SynapticTagRing};
use crate::cognition::epistemic_prediction::EpistemicPredictionEngine;
use crate::cognition::population_encoder::{PopulationEncoder, TOP_K_SPIKES};
use crate::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use crate::gate::dentate_gate::DentateGate;
use crate::modulator::NeuromodulatorBus;
use crate::neuron::ed_alif::EventDrivenAlif;
use crate::persistence::{save_checkpoint_v2_atomic, CognitiveStateRef};
use crate::plasticity::apply_multiplicative_scaling;
use crate::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};

/// Social presence channel (reserved sensory block index 63).
pub const SOCIAL_CHANNEL: u32 = 63;
/// Desktop window/project labels drive sensory neurons `0..62` only.
const DESKTOP_NEURON_CEILING: u32 = 63;
/// Number of simulated neurons spawned at initialization.
pub const SIM_NEURONS: usize = 128;
/// Number of sparse initial synapses.
pub const SIM_SYNAPSES: usize = 256;

/// Epistemic expectation window (microseconds). Must exceed the maximum
/// inter-episode virtual gap so expectations resolve by mismatch rather than
/// spurious expiry.
const EXPECTATION_WINDOW_US: u64 = 400_000;
/// Responsive social reward applied through STC on engaged episodes.
const SOCIAL_REWARD: f32 = 0.75;
/// Homeostatic multiplicative scaling target (outgoing weight sum per neuron).
const SCALING_TARGET_SUM: f32 = 16.0;
/// Run `apply_multiplicative_scaling` every N episodes.
const SCALING_EVERY_EPISODES: usize = 10;

/// Deterministic desktop labels cycled across episodes.
const DESKTOP_LABEL_A: &str = "vscode:kartol-daemon.rs";
const DESKTOP_LABEL_B: &str = "terminal:cargo test";
/// Unexpected label injected to break the learned desktop sequence.
const VIOLATION_LABEL: &str = "browser:kernel-panic-docs";
/// Deterministic social utterances replayed on engaged episodes.
const SOCIAL_UTTERANCES: [&str; 6] = [
    "kartol sen burada misin",
    "cargo test gecti mi",
    "faz uc tamamlandi",
    "simulator hazir mi",
    "checkpoint alindi mi",
    "iyi calisiyorsun kartol",
];

/// Which scenario the developmental simulator runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimScenario {
    Desktop,
    Social,
    Combined,
}

/// Full configuration of one deterministic simulator run.
#[derive(Clone, Debug)]
pub struct SimConfig {
    /// Deterministic RNG seed (`ChaCha8Rng::seed_from_u64`).
    pub seed: u64,
    /// Scenario selecting desktop / social / interleaved dynamics.
    pub scenario: SimScenario,
    /// Toggles STDP + STC + `RuleTable` outcome recording (A/B ablation control).
    pub learning_enabled: bool,
    /// Number of episodes to simulate.
    pub n_episodes: usize,
    /// Episode index at which an unexpected label breaks the learned sequence.
    pub inject_violation_at: Option<usize>,
    /// Optional path to save the resulting `KRTLCHK2` checkpoint atomically.
    pub checkpoint_out: Option<std::path::PathBuf>,
}

/// Deterministic summary of a completed simulator run.
#[derive(Clone, Debug, Default)]
pub struct SimReport {
    /// Total processed SNN events (spike attempts across all episodes).
    pub total_spikes: u64,
    /// Advanced virtual simulation time in microseconds.
    pub sim_duration_us: u64,
    /// Real elapsed wall time in milliseconds (report only; never hashed).
    pub wall_elapsed_ms: u64,
    /// Rules that reached `RuleStatus::Verified`.
    pub verified_rules: usize,
    /// Total rules in the epistemic rule table.
    pub total_rules: usize,
    /// Mean weight across all alive synapses.
    pub mean_weight: f32,
    /// Selected actions per core, indexed by `ActionCore as usize`.
    pub action_counts: [u64; 4],
    /// Epistemic prediction-error violations observed.
    pub epistemic_violations: u64,
    /// Explore/summon selections after the first violation (intrinsic motivation).
    pub post_violation_explore_or_summon: u64,
    /// FNV-1a hash of final neuron count, quantized weights, rule counts and
    /// action counts — identical across replayed runs with the same seed.
    pub state_hash: u64,
}

/// 64-bit FNV-1a over a byte stream (same constants as the checkpoint layer).
#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fold a little-endian `u64` into an FNV-1a accumulator.
#[inline]
fn fnv_u64(h: &mut u64, v: u64) {
    for i in 0..8 {
        *h ^= ((v >> (8 * i)) & 0xff) as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Deterministic label -> symbolic feature id (`0..127`) for the rule layer.
fn label_feature(label: &str) -> u16 {
    (fnv1a(label.as_bytes()) % crate::cognition::epistemic_bridge::MAX_FEATURES as u64) as u16
}

/// Project a label onto desktop sensory neurons `0..62` via the population
/// encoder's Top-8 SDR bridge. Block 63 is reserved for the social channel and
/// is deterministically folded back below the ceiling.
fn encode_label(encoder: &PopulationEncoder, label: &str) -> [u32; TOP_K_SPIKES] {
    let sdr = encoder.encode_ngram_flyhash(label);
    let top = PopulationEncoder::project_to_snn_top_k(&sdr);
    let mut out = [0u32; TOP_K_SPIKES];
    for (slot, &n) in out.iter_mut().zip(top.iter()) {
        *slot = if n >= DESKTOP_NEURON_CEILING {
            n % DESKTOP_NEURON_CEILING
        } else {
            n
        };
    }
    out
}

/// Extract `"text"` / `"summary"` JSON string values from an `insights.jsonl`
/// file with a pure std byte scan (no `serde`), so real user logs can be
/// replayed deterministically as social utterances.
pub fn load_recorded_utterances_from_jsonl(path: &std::path::Path, max_items: usize) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for key in ["\"text\"", "\"summary\""] {
        let bytes = raw.as_bytes();
        let mut start = 0usize;
        while out.len() < max_items {
            let Some(pos) = raw[start..].find(key) else { break };
            let abs = start + pos + key.len();
            // Skip whitespace and the opening quote.
            let mut i = abs;
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b':') {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'"' {
                start = abs;
                continue;
            }
            i += 1;
            let mut value = String::new();
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' if i + 1 < bytes.len() => {
                        let esc = bytes[i + 1];
                        value.push(match esc {
                            b'n' => '\n',
                            b'r' => '\r',
                            b't' => '\t',
                            other => other as char,
                        });
                        i += 2;
                    }
                    b'"' => break,
                    other => {
                        value.push(other as char);
                        i += 1;
                    }
                }
            }
            if !value.is_empty() {
                out.push(value);
            }
            start = i + 1;
        }
    }
    out.truncate(max_items);
    out
}

/// Deterministic initial wiring: sparse random fan-out from each of the first
/// `SIM_NEURONS` neurons into the shared sensory pool.
fn init_slabs(rng: &mut ChaCha8Rng, slabs: &mut SynapseSlabAllocator) {
    use rand::Rng;
    for _ in 0..SIM_SYNAPSES {
        let from = rng.gen_range(0..SIM_NEURONS as u32);
        let to = rng.gen_range(0..SIM_NEURONS as u32);
        if from == to {
            continue;
        }
        let w = 0.05 + rng.gen::<f32>() * 0.45;
        let delay = 500 + rng.gen_range(0..3_000u32);
        let _ = slabs.add_synapse(from, to, w, delay);
    }
}

/// Sum of incoming synaptic weights (deterministic scan, zero heap).
fn incoming_weight(slabs: &SynapseSlabAllocator, target: u32) -> f32 {
    let mut sum = 0.0f32;
    for s in 0..slabs.capacity {
        if slabs.alive[s] && slabs.targets[s] == target {
            sum += slabs.weights[s];
        }
    }
    sum
}

/// Run the deterministic accelerated developmental simulator to completion.
pub fn run_developmental_sim(cfg: &SimConfig) -> std::io::Result<SimReport> {
    let wall_start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    // --- Core SNN state -----------------------------------------------------
    let mut arena = NeuronArena::new(512);
    for _ in 0..SIM_NEURONS {
        arena.spawn_neuron(REGION_SENSORY, true, false);
    }
    let mut slabs = SynapseSlabAllocator::new(SIM_SYNAPSES);
    init_slabs(&mut rng, &mut slabs);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut queue = EventQueue::new(256);
    let alif = EventDrivenAlif::default();
    let gate = DentateGate::default();
    let stdp = crate::plasticity::stdp_three_factor::ThreeFactorStdp::default();

    // --- Cognition state ----------------------------------------------------
    let encoder = PopulationEncoder::default();
    let mut chunker = FeatureChunker::new();
    let mut engine = EpistemicPredictionEngine::new(EXPECTATION_WINDOW_US);
    // Single authoritative rule table shared by the engine and the KRTLCHK2 checkpoint.
    let mut rules = RuleTable::new();
    let mut tags = SynapticTagRing::new();
    let mut bg = ActionSelection::default();
    let mut contingency = ContingencyTracker::new();
    let lexicon = SensoryLexicon::new();

    // --- Virtual clock + accumulators ---------------------------------------
    let mut t_sim_us: u64 = 0;
    let mut report = SimReport::default();
    let mut violation_seen = false;
    let mut last_feature: Option<u16> = None;

    for ep in 0..cfg.n_episodes {
        // Realistic biological inter-event interval, purely virtual.
        use rand::Rng;
        t_sim_us += 100_000 + rng.gen_range(0..200_001u64);

        let desktop = matches!(cfg.scenario, SimScenario::Desktop)
            || (matches!(cfg.scenario, SimScenario::Combined) && ep % 2 == 0);
        let social = matches!(cfg.scenario, SimScenario::Social)
            || (matches!(cfg.scenario, SimScenario::Combined) && ep % 2 == 1);
        // Social episodes alternate engaged utterances and quiet intervals.
        let engaged = !social || ep % 4 < 2;

        let label: Option<String> = if desktop {
            if cfg.inject_violation_at == Some(ep) {
                Some(VIOLATION_LABEL.to_string())
            } else if ep % 2 == 0 {
                Some(DESKTOP_LABEL_A.to_string())
            } else {
                Some(DESKTOP_LABEL_B.to_string())
            }
        } else if social && engaged {
            let idx = (ep / 4) % SOCIAL_UTTERANCES.len();
            Some(SOCIAL_UTTERANCES[idx].to_string())
        } else {
            None
        };

        // Neuromodulatory dynamics over the inter-event gap.
        bus.tick(
            (t_sim_us.saturating_sub(report.sim_duration_us)) as f32 / 1000.0,
            2_000.0,
        );
        bus.acetylcholine = if label.is_some() { 0.5 } else { 0.1 };

        let neurons: [u32; TOP_K_SPIKES] = match &label {
            Some(l) => encode_label(&encoder, l),
            None => [u32::MAX; TOP_K_SPIKES],
        };

        // --- Sensory drive through the 3-class event queue -------------------
        let mut episode_spikes = 0u64;
        if social {
            // Deterministic social presence on channel 63.
            let _ = queue.push(Event {
                t_us: t_sim_us,
                class: EventClass::Control,
                source: EventSource::External,
                neuron: SOCIAL_CHANNEL,
                drive: 0.4,
            });
        }
        for &n in neurons.iter() {
            if n == u32::MAX {
                continue;
            }
            let _ = queue.push(Event {
                t_us: t_sim_us,
                class: EventClass::Telemetry,
                source: EventSource::External,
                neuron: n,
                drive: 0.0,
            });
        }
        while let Some(ev) = queue.pop() {
            report.total_spikes += 1;
            let drive = if ev.neuron == SOCIAL_CHANNEL {
                ev.drive
            } else {
                0.35 + incoming_weight(&slabs, ev.neuron) * 0.05
            };
            let filtered = gate.filter(drive);
            if let Some(release) = alif.on_event(&mut arena, ev.neuron, ev.t_us, filtered) {
                episode_spikes += 1;
                dmn.push(EpisodicTrace::new(ev.t_us, release));
                if cfg.learning_enabled {
                    bus.hawkes_event(ev.t_us);
                }
            }
            if ev.neuron != SOCIAL_CHANNEL {
                if let Some(fid) = chunker.observe_sensory_spike(ev.neuron, ev.t_us, 50_000, 4) {
                    let _ = fid; // chunk discovery feeds the feature layer implicitly
                }
            }
        }

        // --- Epistemic transition + expectation violation --------------------
        if desktop {
            if let Some(l) = &label {
                let f = label_feature(l);
                if let Some(prev) = last_feature {
                    if cfg.learning_enabled {
                        let sig = engine.observe_transition(&mut rules, prev, f, t_sim_us);
                        if sig.prediction_error > 0.0 || sig.omission > 0.0 {
                            report.epistemic_violations += 1;
                            violation_seen = true;
                            bus.noradrenaline += 0.4;
                            // Intrinsic motivation: curiosity drive biases D1 evidence.
                            if let Some((_, expected)) = sig.violated_rule {
                                engine.expect(prev, expected, t_sim_us);
                            }
                        } else if let Some(rule) = engine.best_match(&rules, f) {
                            if rule.status == RuleStatus::Verified {
                                // Well-learned sequence: predict the next hop.
                                engine.expect(f, rule.post_feature, t_sim_us);
                            }
                        }
                    }
                }
                last_feature = Some(f);
            }
        } else {
            last_feature = None;
        }

        // --- Action selection (D1/D2 competition) ----------------------------
        let drive_bias = if violation_seen { 0.8 } else { 0.0 };
        let evidence = [
            0.2 + episode_spikes as f32 * 0.01,
            0.1 + drive_bias,
            0.3,
            0.15 + drive_bias * 0.5,
        ];
        bus.dopamine = if engaged { 0.6 } else { 0.1 };
        let action = bg.select(evidence, bus.dopamine);
        report.action_counts[ActionSelection::core_index(action)] += 1;
        if violation_seen && matches!(action, ActionCore::N_EXPLORE | ActionCore::N_SUMMON_LLM) {
            report.post_violation_explore_or_summon += 1;
        }
        contingency.record_action(
            match action {
                ActionCore::N_OBSERVE => crate::cognition::contingency::ActionKind::SaccadeInspect,
                ActionCore::N_EXPLORE => crate::cognition::contingency::ActionKind::VocalProbe,
                ActionCore::N_CONSOLIDATE => crate::cognition::contingency::ActionKind::SelfWrite,
                ActionCore::N_SUMMON_LLM => crate::cognition::contingency::ActionKind::VocalProbe,
            },
            t_sim_us,
        );

        // --- Three-factor STDP consolidation (learning arm only) --------------
        if cfg.learning_enabled {
            for s in 0..slabs.capacity {
                if !slabs.alive[s] {
                    continue;
                }
                let pre = slabs.sources[s];
                if neurons.contains(&pre) && pre != u32::MAX {
                    stdp.apply(
                        &mut slabs,
                        s as u32,
                        (t_sim_us.saturating_sub(report.sim_duration_us)) as f32 / 1000.0,
                        bus.dopamine,
                        bus.noradrenaline * 0.1,
                        1.0,
                    );
                }
            }
        }

        // --- STC: delayed social credit (learning arm only) -------------------
        if cfg.learning_enabled && social && engaged {
            let ctx = [bus.dopamine, bus.acetylcholine, 0.25, 0.5];
            let mut syn_list = [0u32; 16];
            let mut n = 0usize;
            for s in 0..slabs.capacity {
                if n >= syn_list.len() {
                    break;
                }
                if slabs.alive[s] && neurons.contains(&slabs.sources[s]) && slabs.sources[s] != u32::MAX {
                    syn_list[n] = s as u32;
                    n += 1;
                }
            }
            let tag_id = tags.tag_episode(t_sim_us, action, ctx, &syn_list[..n], None);
            let _ = tags.apply_delayed_credit(tag_id, SOCIAL_REWARD, &stdp, &mut slabs, &mut bg);
        }

        // --- Homeostatic multiplicative scaling (both arms) --------------------
        if (ep + 1) % SCALING_EVERY_EPISODES == 0 {
            let _ = apply_multiplicative_scaling(&arena, &mut slabs, SCALING_TARGET_SUM);
        }

        report.sim_duration_us = t_sim_us;
    }

    // --- Final report ---------------------------------------------------------
    let mut wsum = 0.0f64;
    let mut wcount = 0u64;
    for s in 0..slabs.capacity {
        if slabs.alive[s] {
            wsum += slabs.weights[s] as f64;
            wcount += 1;
        }
    }
    report.mean_weight = if wcount > 0 { (wsum / wcount as f64) as f32 } else { 0.0 };

    report.total_rules = rules.len;
    report.verified_rules = rules
        .rules[..rules.len]
        .iter()
        .filter(|r| r.status == RuleStatus::Verified)
        .count();

    // Deterministic FNV-1a state digest (wall-clock never enters the hash).
    let mut h = fnv1a(&[cfg.scenario as u8, cfg.learning_enabled as u8]);
    fnv_u64(&mut h, arena.active_count() as u64);
    for s in 0..slabs.capacity {
        if slabs.alive[s] {
            let q = (slabs.weights[s] * 100.0).round() as i64;
            fnv_u64(&mut h, q as u64);
        }
    }
    fnv_u64(&mut h, report.total_rules as u64);
    fnv_u64(&mut h, report.verified_rules as u64);
    for &c in &report.action_counts {
        fnv_u64(&mut h, c);
    }
    report.state_hash = h;

    // --- Optional atomic KRTLCHK2 checkpoint -----------------------------------
    if let Some(path) = &cfg.checkpoint_out {
        save_checkpoint_v2_atomic(
            path,
            t_sim_us,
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
                action_selection: &bg,
            },
        )
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    }

    report.wall_elapsed_ms = wall_start.elapsed().as_millis() as u64;
    Ok(report)
}