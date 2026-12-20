//! KARTOL-CC Phase 9 Step 2B — Offline developmental SNN pre-trainer
//! (`kartol-train`).
//!
//! Feeds either a `train_events.jsonl` export (from
//! `tools/knowledge/build_knowledge.py --export-events`) OR a built-in
//! deterministic multi-stage synthetic curriculum into the real `kartol-core`
//! SNN substrate (ED-ALIF, three-factor STDP with astrocyte gating, BTSP,
//! dentate gate, neuromodulator bus, feature chunker, epistemic prediction
//! engine, DMN episodic replay) and writes a `KRTLCHK2`-compatible checkpoint
//! via [`save_checkpoint_v2_atomic`].
//!
//! Zero-heap hot loop: the JSONL file is parsed OUTSIDE the simulation loop;
//! inside the loop every structure is pre-allocated (`NeuronArena`,
//! `SynapseSlabAllocator`, `EventQueue`, `EpisodicBuffer`, `RuleTable`,
//! `FeatureChunker`, `PopulationEncoder`, `SemanticProjector`). Simulation
//! time is driven purely by the event queue (deterministic, no wall clock in
//! the loop); wall clock is used only for `elapsed_ms` reporting.
//!
//! Boundary 1 is preserved: nothing here ever touches `bus.serotonin`.

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use kartol_core::action::ActionSelection;
use kartol_core::arena::neuron_arena::{
    NeuronArena, REGION_ACTION, REGION_ASSOCIATIVE, REGION_HOMEOSTATIC, REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::{
    ContingencyTracker, EpistemicPredictionEngine, FeatureChunker, PopulationEncoder, RuleStatus,
    RuleTable, SensoryLexicon, SynapticTagRing, DEFAULT_SDR_ACTIVE_BITS, TOP_K_SPIKES,
};
use kartol_core::cognition::SemanticProjector;
use kartol_core::dmn::episodic_replay::{
    consolidate_replay_into_rules, run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace,
    MAX_LINKS, REPLAY_MIN_QUIET_WINDOWS,
};
use kartol_core::gate::dentate_gate::DentateGate;
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::persistence::{
    load_checkpoint_v2, save_checkpoint_v2_atomic, CognitiveStateMut, CognitiveStateRef,
};
use kartol_core::plasticity::btsp::BtspRule;
use kartol_core::plasticity::stdp_three_factor::{AstrocyteGate, ThreeFactorStdp};
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};

/// Same epistemic event window the daemon uses (`kartol-daemon.rs`).
const EPISTEMIC_EVENT_WINDOW_US: u64 = 2_000_000;
/// Inter-spike spacing inside one training item burst (10 ms).
const SPIKE_STEP_US: u64 = 10_000;
/// Idle gap between two consecutive training items (20 ms).
const ITEM_GAP_US: u64 = 20_000;
/// Feature promotion window / spike count (daemon-identical: 500 ms / 2).
const FEATURE_WINDOW_US: u64 = 500_000;
const MIN_FEATURE_SPIKES: u32 = 2;
/// Hard bound on events dispatched per item. The feedback cascade is dense
/// (every spike scans the full slab array and re-pushes up to 4 targets), so
/// an unbounded drain would blow the per-step latency budget. Capping keeps
/// the hot step O(constant) and deterministic; leftover events are dropped.
const MAX_EVENTS_PER_ITEM: usize = 16;
/// DMN trace stride over spikes (daemon-identical).
const TRACE_STRIDE: u64 = 4;
/// Total neurons in the daemon-equivalent topology.
const TOTAL_NEURONS: u32 = 384;
/// One quiet window in simulated time (200 ms of no external events).
const QUIET_WINDOW_US: u64 = 200_000;
/// Per-item neuromodulator / astrocyte / BTSP decay step (ms).
const ITEM_DECAY_MS: f32 = 20.0;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TrainArgs {
    events: Option<PathBuf>,
    out: PathBuf,
    resume: Option<PathBuf>,
    epochs: usize,
    seed: u64,
    quiet_every: usize,
}

fn print_usage() {
    eprintln!(
        "usage: kartol-train (--events <jsonl> | --synthetic-curriculum) --out <ckpt.chk> \
[--in <ckpt.chk>] [--epochs <n>] [--seed <u64>] [--quiet-every <n>]"
    );
}

fn parse_args(argv: &[String]) -> Result<TrainArgs, String> {
    let mut events = None;
    let mut out = None;
    let mut resume = None;
    let mut epochs = 1usize;
    let mut seed = 42u64;
    let mut quiet_every = 32usize;
    let mut synthetic = false;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--events" => {
                i += 1;
                events = Some(PathBuf::from(argv.get(i).ok_or("--events needs a path")?));
            }
            "--synthetic-curriculum" => synthetic = true,
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(argv.get(i).ok_or("--out needs a path")?));
            }
            "--in" => {
                i += 1;
                resume = Some(PathBuf::from(argv.get(i).ok_or("--in needs a path")?));
            }
            "--epochs" => {
                i += 1;
                epochs = argv
                    .get(i)
                    .ok_or("--epochs needs a number")?
                    .parse()
                    .map_err(|_| "--epochs must be a positive integer")?;
                if epochs == 0 {
                    return Err("--epochs must be >= 1".into());
                }
            }
            "--seed" => {
                i += 1;
                seed = argv
                    .get(i)
                    .ok_or("--seed needs a number")?
                    .parse()
                    .map_err(|_| "--seed must be a u64")?;
            }
            "--quiet-every" => {
                i += 1;
                quiet_every = argv
                    .get(i)
                    .ok_or("--quiet-every needs a number")?
                    .parse()
                    .map_err(|_| "--quiet-every must be a positive integer")?;
                if quiet_every == 0 {
                    return Err("--quiet-every must be >= 1".into());
                }
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let out = out.ok_or("--out <path> is required")?;
    if events.is_none() && !synthetic {
        // Spec default: without --events or --synthetic-curriculum, run the
        // built-in deterministic curriculum.
        synthetic = true;
    }
    if events.is_some() && synthetic {
        return Err("--events and --synthetic-curriculum are mutually exclusive".into());
    }
    Ok(TrainArgs {
        events,
        out,
        resume,
        epochs,
        seed,
        quiet_every,
    })
}

// ---------------------------------------------------------------------------
// Training item sources
// ---------------------------------------------------------------------------

/// SplitMix64 (deterministic, zero-heap) — same primitive the substrate uses.
#[inline]
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Parse `"embedding":[f32; 384]` out of one JSONL line (hand-rolled; no
/// crates). Returns `None` when the line has no embedding array.
fn parse_embedding(line: &str) -> Option<[f32; 384]> {
    let key = line.find("\"embedding\"")?;
    let open = line[key..].find('[')? + key;
    let close = line[open..].find(']')? + open;
    let mut emb = [0.0f32; 384];
    let mut n = 0usize;
    for tok in line[open + 1..close].split(',') {
        if n >= 384 {
            break;
        }
        if let Ok(v) = tok.trim().parse::<f32>() {
            emb[n] = v;
            n += 1;
        }
    }
    if n == 384 {
        Some(emb)
    } else {
        None
    }
}

/// Parse `"text":"..."` (with basic JSON escape handling) out of one line.
fn parse_text(line: &str) -> Option<String> {
    let key = line.find("\"text\"")?;
    let colon = line[key..].find(':')? + key;
    let mut it = line[colon + 1..].char_indices();
    // Skip whitespace, expect opening quote.
    loop {
        match it.next() {
            Some((_, c)) if c.is_whitespace() => {}
            Some((_, '"')) => break,
            _ => return None,
        }
    }
    let mut s = String::new();
    while let Some((_, c)) = it.next() {
        match c {
            '"' => return Some(s),
            '\\' => {
                // Consume the escaped character (common JSON escapes only).
                if let Some((_, e)) = it.next() {
                    match e {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        other => s.push(other),
                    }
                }
            }
            other => s.push(other),
        }
    }
    None
}

/// Load all training items from a JSONL export (cold path — heap allowed).
/// Lines with a 384D `"embedding"` go through the Step 2A
/// [`SemanticProjector`]; everything else is encoded from `"text"` with the
/// `PopulationEncoder` n-gram FlyHash. Both end as `TOP_K_SPIKES` sensory
/// neuron ids (0..64) via `project_to_snn_top_k`.
fn load_jsonl_items(path: &Path) -> Result<Vec<[u32; TOP_K_SPIKES]>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let projector = SemanticProjector::default_projector();
    let encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);
    let mut items = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let spikes = if let Some(emb) = parse_embedding(line) {
            projector.project_to_snn_top_k(&emb)
        } else if let Some(text) = parse_text(line) {
            let sdr = encoder.encode_ngram_flyhash(&text);
            PopulationEncoder::project_to_snn_top_k(&sdr)
        } else {
            continue; // Line without text/embedding: skip.
        };
        items.push(spikes);
    }
    if items.is_empty() {
        return Err(format!("no usable training items in {}", path.display()));
    }
    Ok(items)
}

/// Built-in deterministic multi-stage synthetic curriculum: 4 stages x 8
/// cycles x 16 concepts, each cycle sweeping all concepts in order. Each
/// concept maps to a fixed set of `TOP_K_SPIKES` sensory neurons (splitmix64
/// of the seed), so repeated concepts re-spike the same neurons inside the
/// 500 ms feature-promotion window and consecutive concepts produce epistemic
/// transitions that create rules. The 8-cycle sweep makes every adjacent
/// transition (concept i -> concept i+1) recur 7 times, enough for the rule
/// table to promote it past the `obs_count >= 6` verification threshold.
/// Fully deterministic for a given seed.
fn synthetic_curriculum(seed: u64, epochs: usize) -> Vec<[u32; TOP_K_SPIKES]> {
    const STAGES: usize = 4;
    const CONCEPTS: usize = 16;
    const CYCLES: usize = 8;
    let mut items = Vec::with_capacity(STAGES * CONCEPTS * CYCLES * epochs);
    for _epoch in 0..epochs {
        for stage in 0..STAGES {
            for _cycle in 0..CYCLES {
                for concept in 0..CONCEPTS {
                let base = splitmix64(
                    seed ^ ((stage * CONCEPTS + concept) as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
                );
                let mut spikes = [0u32; TOP_K_SPIKES];
                for k in 0..TOP_K_SPIKES {
                    let h = splitmix64(base ^ (k as u64).wrapping_mul(0xA076_1D64_78BD_642F));
                    spikes[k] = (h % 64) as u32; // Sensory region only.
                }
                items.push(spikes);
                } // concept
            } // cycle
        } // stage
    }
    items
}

// ---------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct TrainMetrics {
    events_processed: usize,
    elapsed_ms: u128,
    events_per_sec: f64,
    rules_len: usize,
    verified_rules: usize,
    replay_consolidated: usize,
    mean_weight: f32,
    p99_step_us: u64,
}

fn run(args: &TrainArgs) -> Result<TrainMetrics, String> {
    let wall_start = Instant::now();

    // Pre-allocated substrate (all construction happens here, cold path).
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(2048);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut queue = EventQueue::new(8192);
    let mut chunker = FeatureChunker::new();
    let mut rules = RuleTable::new();
    let mut lexicon = SensoryLexicon::new();
    let mut contingency = ContingencyTracker::new();
    let mut tags = SynapticTagRing::new();
    let mut action_sel = ActionSelection::default();
    let alif = EventDrivenAlif::default();
    let gate = DentateGate::default();
    let mut astro = AstrocyteGate::new();
    let stdp = ThreeFactorStdp::default();
    let btsp = BtspRule::default();
    let mut epe = EpistemicPredictionEngine::new(EPISTEMIC_EVENT_WINDOW_US);
    // Pre-allocated DMN replay scratch buffers (zero heap in loop).
    let mut dmn_links = [AssocLink::default(); MAX_LINKS];
    let mut dmn_hypo = [0.0f32; 512];

    // Resume from an existing KRTLCHK2 checkpoint, else spawn the
    // daemon-equivalent topology and pre-wire sparse synapses so STDP/BTSP
    // have weights to move.
    let mut t_us: u64 = 0;
    let mut resumed = false;
    if let Some(p) = &args.resume {
        if p.exists() {
            let loaded = load_checkpoint_v2(
                p,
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
                    action_selection: &mut action_sel,
                },
            )
            .map_err(|e| format!("load_checkpoint_v2({}) failed: {e}", p.display()))?;
            t_us = loaded;
            resumed = true;
        } else {
            eprintln!("warn: --in {} not found; starting fresh", p.display());
        }
    }
    if !resumed {
        // 0..64 Sensory, 64..320 Associative, 320..352 Homeostatic,
        // 352..384 Action (daemon-equivalent layout, no pacemaker seeds).
        for _ in 0..64 {
            arena.spawn_neuron(REGION_SENSORY, true, false);
        }
        for _ in 0..256 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_HOMEOSTATIC, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_ACTION, true, false);
        }
        // Sparse seeded initial synapses: sensory/associative sources into
        // the associative+higher regions. Setup-time allocation only.
        let mut rng = StdRng::seed_from_u64(args.seed);
        for _ in 0..1024 {
            let src = rng.gen_range(0..320u32);
            let dst = rng.gen_range(64..TOTAL_NEURONS);
            if src != dst {
                let _ = slabs.add_synapse(src, dst, rng.gen_range(0.5..2.0), 1_000);
            }
        }
        // Deterministic sensory -> associative fan-out so every sensory
        // neuron can drive at least one downstream target.
        for s in 0..64u32 {
            let dst = 64 + (s * 7) % 256;
            let _ = slabs.add_synapse(s, dst, 1.0, 1_000);
        }
    }

    // Training items (cold path: file IO + parsing happen before the loop).
    let items: Vec<[u32; TOP_K_SPIKES]> = match &args.events {
        Some(p) => load_jsonl_items(p)?,
        None => synthetic_curriculum(args.seed, args.epochs),
    };
    let epochs = if args.events.is_some() { args.epochs } else { 1 };

    // Per-item dispatch timing samples (pre-reserved; no allocation in loop).
    let mut step_samples: Vec<u64> = Vec::with_capacity(items.len() * epochs);

    let mut events_processed = 0usize;
    let mut window_spikes: u64 = 0;
    let mut last_promoted_feat: Option<u16> = None;
    let mut replay_consolidated = 0usize;
    let mut items_done = 0usize;

    for _epoch in 0..epochs {
        for spikes in items.iter() {
            // Schedule the item's external spike burst.
            for k in 0..TOP_K_SPIKES {
                let _ = queue.push(Event {
                    t_us,
                    class: EventClass::Control,
                    source: EventSource::External,
                    neuron: spikes[k],
                    drive: 1.0,
                });
                t_us += SPIKE_STEP_US;
            }
            let deadline = t_us;
            t_us += ITEM_GAP_US;

            // ---- hot step: dispatch all due events (zero heap) ----
            let step_t0 = Instant::now();
            let mut ev_count = 0usize;
            while let Some(ev) = queue.peek() {
                if ev.t_us > deadline {
                    break;
                }
                let ev = queue.pop().unwrap();
                ev_count += 1;
                if ev_count >= MAX_EVENTS_PER_ITEM {
                    // Bounded-latency guard: drop the remaining cascade.
                    while queue.pop().is_some() {}
                    break;
                }
                if ev.source == EventSource::External {
                    events_processed += 1;
                }

                let raw_drive = if ev.source == EventSource::External {
                    ev.drive * 14.0
                } else {
                    ev.drive
                };
                let drive = gate.filter(raw_drive);
                if let Some(release) = alif.on_event(&mut arena, ev.neuron, ev.t_us, drive) {
                    astro.on_spike(ev.neuron);
                    window_spikes += 1;
                    bus.hawkes_event(ev.t_us);
                    let z = bus.surprise_zscore(drive);
                    // Dopamine reinforcement (daemon-identical rule). NEVER
                    // touches serotonin (Boundary 1).
                    if ev.source == EventSource::External || bus.prefilter(z, 1.2) {
                        bus.dopamine = (bus.dopamine + 0.08).min(1.0);
                    }
                    if ev.source == EventSource::External && ev.neuron < 64 {
                        if let Some(fid) = chunker.observe_sensory_spike(
                            ev.neuron,
                            ev.t_us,
                            FEATURE_WINDOW_US,
                            MIN_FEATURE_SPIKES,
                        ) {
                            if let Some(prev_fid) = last_promoted_feat {
                                if prev_fid != fid {
                                    let sig = epe.observe_transition(
                                        &mut rules,
                                        prev_fid,
                                        fid,
                                        ev.t_us,
                                    );
                                    // High prediction error = dendritic plateau
                                    // candidate (one-shot BTSP remodeling).
                                    if sig.prediction_error >= btsp.plateau_threshold {
                                        let _ = btsp.apply_plateau(
                                            &mut slabs,
                                            sig.prediction_error,
                                            &astro,
                                        );
                                    }
                                }
                            }
                            if let Some(rule) = epe.best_match(&rules, fid) {
                                epe.expect(fid, rule.post_feature, ev.t_us);
                            }
                            last_promoted_feat = Some(fid);
                        }
                    }
                    if arena.is_mature(ev.neuron) {
                        btsp.mark_presynaptic_spike(&mut slabs, ev.neuron, 0.5);
                        let mut fan = 0usize;
                        for s in 0..slabs.capacity {
                            if slabs.alive[s] && slabs.sources[s] == ev.neuron {
                                if !arena.is_mature(slabs.targets[s]) {
                                    let post = slabs.targets[s];
                                    stdp.accumulate_eligibility(&mut slabs, post, release * 0.15);
                                }
                                let post_drive = release * slabs.weights[s] * 10.0;
                                let _ = queue.push(Event {
                                    t_us: ev.t_us + slabs.delays_us[s] as u64,
                                    class: EventClass::Control,
                                    source: EventSource::Internal,
                                    neuron: slabs.targets[s],
                                    drive: post_drive,
                                });
                                if bus.dopamine > 0.15 {
                                    stdp.apply_astrocyte_gated(
                                        &mut slabs,
                                        s as u32,
                                        20.0,
                                        bus.dopamine,
                                        bus.noradrenaline,
                                        2.0,
                                        astro.plasticity_gate(ev.neuron),
                                    );
                                }
                                fan += 1;
                                if fan >= 4 {
                                    break;
                                }
                            }
                        }
                    }
                    if window_spikes % TRACE_STRIDE == 0 {
                        let mut tr = EpisodicTrace::new(ev.t_us, bus.dopamine);
                        tr.push_node(ev.neuron);
                        tr.push_node((ev.neuron + 1) % TOTAL_NEURONS);
                        tr.push_node((ev.neuron + 2) % TOTAL_NEURONS);
                        dmn.push(tr);
                    }
                }
            }
            step_samples.push(step_t0.elapsed().as_micros() as u64);
            // ---- end hot step ----

            // Per-item housekeeping (bounded decay, zero heap).
            bus.tick_decoupled(ITEM_DECAY_MS);
            astro.decay_all(ITEM_DECAY_MS);
            btsp.decay_eligibility(&mut slabs, ITEM_DECAY_MS);

            items_done += 1;
            // Periodic expectation sweep (daemon runs this every cycle).
            if items_done % 8 == 0 {
                let _ = epe.step(&mut rules, t_us);
            }
            // Quiet-window replay consolidation (Phase 8 locks intact).
            if items_done % args.quiet_every == 0 {
                for _q in 0..REPLAY_MIN_QUIET_WINDOWS {
                    t_us += QUIET_WINDOW_US;
                    bus.tick_decoupled(QUIET_WINDOW_US as f32 / 1000.0);
                    let _ = run_dmn_replay_step(&dmn, &mut dmn_links, &mut dmn_hypo);
                    replay_consolidated +=
                        consolidate_replay_into_rules(&mut dmn, &mut rules, REPLAY_MIN_QUIET_WINDOWS, t_us);
                }
            }
        }
        // Multi-epoch JSONL replay: reshuffle deterministically is unnecessary;
        // the same items re-run with updated weights (developmental training).
    }

    // Metrics.
    step_samples.sort_unstable();
    let p99_step_us = if step_samples.is_empty() {
        0
    } else {
        step_samples[((step_samples.len() as f64 * 0.99) as usize).min(step_samples.len() - 1)]
    };
    let mut wsum = 0.0f64;
    let mut n_alive = 0usize;
    for s in 0..slabs.capacity {
        if slabs.alive[s] {
            wsum += slabs.weights[s] as f64;
            n_alive += 1;
        }
    }
    let mean_weight = if n_alive > 0 {
        (wsum / n_alive as f64) as f32
    } else {
        0.0
    };
    let verified_rules = (0..rules.len)
        .filter(|&i| rules.rules[i].status == RuleStatus::Verified)
        .count();
    let elapsed_ms = wall_start.elapsed().as_millis();
    let events_per_sec = if elapsed_ms > 0 {
        events_processed as f64 * 1000.0 / elapsed_ms as f64
    } else {
        events_processed as f64
    };

    // Atomically persist the KRTLCHK2 checkpoint.
    save_checkpoint_v2_atomic(
        &args.out,
        t_us,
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
            action_selection: &action_sel,
        },
    )
    .map_err(|e| format!("save_checkpoint_v2_atomic failed: {e}"))?;

    Ok(TrainMetrics {
        events_processed,
        elapsed_ms,
        events_per_sec,
        rules_len: rules.len,
        verified_rules,
        replay_consolidated,
        mean_weight,
        p99_step_us,
    })
}

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            std::process::exit(1);
        }
    };
    match run(&args) {
        Ok(m) => {
            println!(
                "{{\"events_processed\":{},\"elapsed_ms\":{},\"events_per_sec\":{:.1},\
\"rules_len\":{},\"verified_rules\":{},\"replay_consolidated\":{},\
\"mean_weight\":{:.4},\"p99_step_us\":{},\"checkpoint_path\":\"{}\"}}",
                m.events_processed,
                m.elapsed_ms,
                m.events_per_sec,
                m.rules_len,
                m.verified_rules,
                m.replay_consolidated,
                m.mean_weight,
                m.p99_step_us,
                args.out.display(),
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (run via `cargo test --bin kartol-train`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_out(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "kartol_train_bin_{tag}_{}_{}.chk",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn synthetic_curriculum_is_deterministic() {
        let a = synthetic_curriculum(42, 1);
        let b = synthetic_curriculum(42, 1);
        assert_eq!(a, b);
        assert!(!a.is_empty());
        // All targets stay inside the sensory region.
        assert!(a.iter().flatten().all(|&n| n < 64));
        // Different seeds diverge.
        assert_ne!(synthetic_curriculum(43, 1), a);
    }

    #[test]
    fn jsonl_parsing_extracts_embedding_and_text() {
        let line = "{\"chunk_id\":7,\"text\":\"merhaba dünya\",\"embedding\":[0.1,0.2]}";
        assert_eq!(parse_text(line).as_deref(), Some("merhaba dünya"));
        assert!(parse_embedding(line).is_none()); // Only 2 floats: rejected.
        let mut full = String::from("{\"text\":\"x\",\"embedding\":[");
        for i in 0..384 {
            if i > 0 {
                full.push(',');
            }
            full.push_str(&format!("{}", (i as f32) / 1000.0));
        }
        full.push_str("]}");
        let emb = parse_embedding(&full).expect("384 floats must parse");
        assert_eq!(emb[383], 0.383);
    }

    #[test]
    fn run_is_deterministic_and_learns_rules() {
        let out1 = temp_out("det1");
        let out2 = temp_out("det2");
        let m1 = run(&TrainArgs {
            events: None,
            out: out1.clone(),
            resume: None,
            epochs: 1,
            seed: 42,
            quiet_every: 32,
        })
        .expect("run 1 failed");
        let m2 = run(&TrainArgs {
            events: None,
            out: out2.clone(),
            resume: None,
            epochs: 1,
            seed: 42,
            quiet_every: 32,
        })
        .expect("run 2 failed");
        assert!(out1.exists() && out2.exists());
        assert_eq!(m1.rules_len, m2.rules_len);
        assert!(m1.rules_len > 0, "curriculum must create rules");
        assert!(m1.events_processed > 0);
        assert!(m1.mean_weight > 0.0, "pre-wired weights must exist");
        assert!(m1.p99_step_us < 1_000, "p99 step too slow: {}", m1.p99_step_us);
        let _ = std::fs::remove_file(&out1);
        let _ = std::fs::remove_file(&out2);
    }
}