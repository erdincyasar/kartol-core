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
use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY, SYNAPSE_NONE};
use kartol_core::cognition::{
    ContingencyTracker, EpistemicPredictionEngine, FeatureChunker, PopulationEncoder, RuleStatus,
    RuleTable, SensoryLexicon, SynapticTagRing, DEFAULT_SDR_ACTIVE_BITS, TOP_K_SPIKES,
};
use kartol_core::cognition::SemanticProjector;
use kartol_core::dmn::episodic_replay::{
    apply_dmn_synaptogenesis, compute_trace_priority_signals, consolidate_replay_into_rules,
    run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace, MAX_LINKS,
    REPLAY_MIN_QUIET_WINDOWS,
};
use kartol_core::gate::dentate_gate::DentateGate;
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::cognition::metacognitive::MetacognitiveMonitor;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::SEED_COUNT;
#[cfg(test)]
use kartol_core::persistence::load_checkpoint_v2;
use kartol_core::persistence::{
    load_checkpoint_v5, save_checkpoint_v5_atomic, CognitiveStateMut, CognitiveStateRef,
    ContinuityStateMut, ContinuityStateRef, DaemonContinuityState, ExtendedCognitiveMut,
    ExtendedCognitiveRef, V5ChainRefs, V5ResumeTargets,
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
/// Total neurons in the daemon-equivalent topology.
const TOTAL_NEURONS: u32 = 384;
/// One quiet window in simulated time (200 ms of no external events).
const QUIET_WINDOW_US: u64 = 200_000;
/// Per-item neuromodulator / astrocyte / BTSP decay step (ms).
const ITEM_DECAY_MS: f32 = 20.0;
/// Sensory projection clamp bound: every projected sensory neuron id is
/// mapped into `0..62` so pretraining NEVER injects spikes onto neuron `62`
/// (desktop idle) or neuron `63` (`SOCIAL_CHANNEL`, reserved strictly for
/// human/room social contingency).
const SENSORY_PROJECTION_BOUND: u32 = 62;

/// Phase 11 Step 1A: maximum outgoing fan-out propagated per mature spike
/// while walking the intrusive `first_out` / `next_out` adjacency chain.
const MAX_FAN_OUT: usize = 16;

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
    sensory_mode: SensoryMode,
    threads: usize,
}

/// How JSONL text/embedding items are projected onto the sensory region.
/// `Hybrid` (default) co-activates BOTH the live zero-heap lexical eye
/// (`PopulationEncoder`) and the 384D cross-lingual conceptual eye
/// (`SemanticProjector`), so STDP + `FeatureChunker` bind the semantic
/// channels onto the exact lexical neurons `kartol-daemon` fires live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SensoryMode {
    #[default]
    Hybrid,
    Lexical,
    Semantic,
}

fn print_usage() {
    eprintln!(
        "usage: kartol-train (--events <jsonl> | --synthetic-curriculum) --out <ckpt.chk> \
[--in <ckpt.chk>] [--epochs <n>] [--seed <u64>] [--quiet-every <n>] \
              [--sensory-mode <hybrid|lexical|semantic>] [--threads <n>]"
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
    let mut sensory_mode = SensoryMode::Hybrid;
    let mut threads = 0usize;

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
            "--sensory-mode" => {
                i += 1;
                sensory_mode = match argv.get(i).map(|s| s.as_str()) {
                    Some("hybrid") => SensoryMode::Hybrid,
                    Some("lexical") => SensoryMode::Lexical,
                    Some("semantic") => SensoryMode::Semantic,
                    _ => return Err("--sensory-mode must be hybrid|lexical|semantic".into()),
                };
            }
            "--threads" => {
                i += 1;
                threads = argv
                    .get(i)
                    .ok_or("--threads needs a number")?
                    .parse()
                    .map_err(|_| "--threads must be a non-negative integer")?;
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
    let resolved_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    Ok(TrainArgs {
        events,
        out,
        resume,
        epochs,
        seed,
        quiet_every,
        sensory_mode,
        threads: resolved_threads,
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
/// Every projected neuron id is clamped to `0..62` (`% 62`) so pretraining
/// never fires neuron `62` (desktop idle) or `63` (`SOCIAL_CHANNEL`).
///
/// Per-line projection follows [`SensoryMode`]:
/// - `Hybrid` (default): when both `"text"` and a 384D `"embedding"` are
///   present, the 8-spike array is `[lex_top[0..4], sem_top[0..4]]` — the
///   first 4 lexical `PopulationEncoder` neurons followed by the first 4
///   semantic `SemanticProjector` neurons (each `% 62`). This makes STDP and
///   `FeatureChunker` bind the cross-lingual 384D meaning directly onto the
///   exact `PopulationEncoder` neurons `kartol-daemon` fires live at zero
///   heap cost. Text-only lines use all 8 lexical ids; embedding-only lines
///   use all 8 semantic ids.
/// - `Lexical`: `PopulationEncoder` on `"text"`, falling back to the
///   embedding only when text is missing.
/// - `Semantic`: `SemanticProjector` on the embedding, falling back to text
///   only when the embedding is missing.
fn project_jsonl_line(
    line: &str,
    sensory_mode: SensoryMode,
    encoder: &PopulationEncoder,
    projector: &SemanticProjector,
) -> Option<[u32; TOP_K_SPIKES]> {
    let text_opt = parse_text(line);
    let emb_opt = parse_embedding(line);
    let lex_top = text_opt
        .as_deref()
        .map(|t| PopulationEncoder::project_to_snn_top_k(&encoder.encode_ngram_flyhash(t)));
    let sem_top = emb_opt.as_ref().map(|e| projector.project_to_snn_top_k(e));
    match sensory_mode {
        SensoryMode::Hybrid => match (lex_top, sem_top) {
            (Some(lex), Some(sem)) => {
                // Interleave the two eyes: lexical first 4 + semantic first 4.
                let mut out = [0u32; TOP_K_SPIKES];
                for k in 0..4 {
                    out[k] = lex[k] % SENSORY_PROJECTION_BOUND;
                    out[4 + k] = sem[k] % SENSORY_PROJECTION_BOUND;
                }
                Some(out)
            }
            (Some(lex), None) => Some(std::array::from_fn(|k| lex[k] % SENSORY_PROJECTION_BOUND)),
            (None, Some(sem)) => Some(std::array::from_fn(|k| sem[k] % SENSORY_PROJECTION_BOUND)),
            (None, None) => None, // Line without text/embedding: skip.
        },
        SensoryMode::Lexical => lex_top
            .or(sem_top)
            .map(|top| std::array::from_fn(|k| top[k] % SENSORY_PROJECTION_BOUND)),
        SensoryMode::Semantic => sem_top
            .or(lex_top)
            .map(|top| std::array::from_fn(|k| top[k] % SENSORY_PROJECTION_BOUND)),
    }
}

fn load_jsonl_items(
    path: &Path,
    sensory_mode: SensoryMode,
    threads: usize,
) -> Result<Vec<[u32; TOP_K_SPIKES]>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let n_workers = threads.max(1).min(lines.len().max(1));

    let mut items = Vec::with_capacity(lines.len());
    if n_workers <= 1 || lines.len() < 64 {
        let projector = SemanticProjector::default_projector();
        let encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);
        for line in lines {
            if let Some(spikes) = project_jsonl_line(line, sensory_mode, &encoder, &projector) {
                items.push(spikes);
            }
        }
    } else {
        let chunk_size = lines.len().div_ceil(n_workers);
        let chunk_results: Vec<Vec<[u32; TOP_K_SPIKES]>> = std::thread::scope(|s| {
            let handles: Vec<_> = lines
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let projector = SemanticProjector::default_projector();
                        let encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);
                        let mut local = Vec::with_capacity(chunk.len());
                        for &line in chunk {
                            if let Some(spikes) =
                                project_jsonl_line(line, sensory_mode, &encoder, &projector)
                            {
                                local.push(spikes);
                            }
                        }
                        local
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for chunk in chunk_results {
            items.extend(chunk);
        }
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
                    spikes[k] = (h % SENSORY_PROJECTION_BOUND as u64) as u32; // Sensory region only, never 62/63.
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
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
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
    let mut metacog = MetacognitiveMonitor::new();
    let mut continuity = DaemonContinuityState::default();
    // Phase 16 Step 1B: generation-validated chain references restored by a
    // v5 resume, applied once `last_promoted_feat` / `prev2_promoted_feat`
    // are declared below.
    let mut resumed_v5_chain: Option<V5ChainRefs> = None;
    if let Some(p) = &args.resume {
        if p.exists() {
            // Phase 16 Step 1B: v5 resume also restores generation-validated
            // feature-chain references (train has no URCHIN organ, so the
            // fingerprint check is skipped by the loader).
            let mut v5_targets = V5ResumeTargets::default();
            let loaded = load_checkpoint_v5(
                p,
                &mut arena,
                &mut slabs,
                &mut bus,
                &mut dmn,
                ContinuityStateMut {
                    ext: ExtendedCognitiveMut {
                        cog: CognitiveStateMut {
                            contingency: &mut contingency,
                            lexicon: &mut lexicon,
                            chunker: &mut chunker,
                            rules: &mut rules,
                            tags: &mut tags,
                            action_selection: &mut action_sel,
                        },
                        metacog: &mut metacog,
                        astro: &mut astro,
                        epistemic_engine: &mut epe,
                    },
                    continuity: &mut continuity,
                    urchin: None,
                },
                &mut v5_targets,
            )
            .map_err(|e| format!("load_checkpoint_v5({}) failed: {e}", p.display()))?;
            resumed_v5_chain = Some((v5_targets.last_promoted_feat, v5_targets.prev2_promoted_feat));
            t_us = loaded;
            resumed = true;
        } else {
            eprintln!("warn: --in {} not found; starting fresh", p.display());
        }
    }
    if !resumed {
        // 0..64 Sensory, 64..320 Associative/DMN (first SEED_COUNT pacemaker
        // seeds — daemon-identical), 320..352 Homeostatic, 352..384 Action.
        for _ in 0..64 {
            arena.spawn_neuron(REGION_SENSORY, true, false);
        }
        for i in 0..256 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, i < SEED_COUNT);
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
        // Deterministic pacemaker fan-out — exact same topology the daemon
        // spawns on a fresh start, so `kartol-daemon --resume` inherits a
        // living heart (Boundary 3: discrete EndogenousPacemaker seeds).
        for p in 64..(64 + SEED_COUNT as u32) {
            for k in 0..4u32 {
                let dst = 80 + ((p - 64) * 14 + k * 3) % 240;
                let _ = slabs.add_synapse(p, dst, 4.5, 2_500);
            }
        }
        // Phase 13 Step 1A: deterministic associative -> action/homeostatic
        // "spinal cord" bridges (daemon-identical), so causal STDP can sculpt
        // the SNN's own motor preferences over the training lifetime.
        for a in 0..32u32 {
            let mut src = 80 + (a * 7) % 240;
            if arena.is_inhibitory(src) {
                src = 80 + ((src - 80 + 1) % 240);
            }
            let _ = slabs.add_synapse(src, 352 + a, 1.8, 2_000);
            let _ = slabs.add_synapse(src, 320 + a, 1.5, 2_000);
        }
    }

    // Training items (cold path: file IO + parsing happen before the loop).
    let items: Vec<[u32; TOP_K_SPIKES]> = match &args.events {
        Some(p) => load_jsonl_items(p, args.sensory_mode, args.threads)?,
        None => synthetic_curriculum(args.seed, args.epochs),
    };
    let epochs = if args.events.is_some() { args.epochs } else { 1 };

    // Per-item dispatch timing samples (pre-reserved; no allocation in loop).
    let mut step_samples: Vec<u64> = Vec::with_capacity(items.len() * epochs);

    let mut events_processed = 0usize;
    let mut last_promoted_feat: Option<u16> = None;
    // Phase 10 Step 2B: causal feature-chain tracking for real episodic traces.
    let mut prev2_promoted_feat: Option<u16> = None;
    // Phase 16 Step 1B: apply generation-validated chain references from a
    // v5 resume (discarded references stay `None`).
    if let Some((last_ref, prev2_ref)) = resumed_v5_chain {
        last_promoted_feat = last_ref.map(|(id, _)| id);
        prev2_promoted_feat = prev2_ref.map(|(id, _)| id);
    }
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
                    bus.hawkes_event(ev.t_us);
                    let z = bus.surprise_zscore(drive);
                    // Dopamine reinforcement (daemon-identical rule). NEVER
                    // touches serotonin (Boundary 1). Phase 10 Step 2A:
                    // amplitude surprise only — monotonous repetitive external
                    // spikes no longer saturate the modulator.
                    if bus.prefilter(z, 1.2) {
                        bus.dopamine = (bus.dopamine + 0.08).min(1.0);
                    }
                    if ev.source == EventSource::External && ev.neuron < 64 {
                        // Phase 16 Step 1B: promotion with RuleTable protection —
                        // Verified rules' features are never evicted; when a slot
                        // IS evicted for reuse, invalidate its rules and episodic
                        // traces and drop any chain reference to the stale ID.
                        let (promoted, evicted_fid) = chunker.observe_spike_with_protection(
                            ev.neuron,
                            ev.t_us,
                            FEATURE_WINDOW_US,
                            MIN_FEATURE_SPIKES,
                            rules.verified_feature_mask(),
                        );
                        if let Some(old_fid) = evicted_fid {
                            rules.invalidate_feature(old_fid);
                            dmn.invalidate_feature_node(old_fid);
                            if last_promoted_feat == Some(old_fid) {
                                last_promoted_feat = None;
                            }
                            if prev2_promoted_feat == Some(old_fid) {
                                prev2_promoted_feat = None;
                            }
                        }
                        if let Some((fid, _gen)) = promoted
                        {
                            if let Some(prev_fid) = last_promoted_feat {
                                if prev_fid != fid {
                                    let sig = epe.observe_transition(
                                        &mut rules,
                                        prev_fid,
                                        fid,
                                        ev.t_us,
                                    );
                                    // Phase 10 Step 2A: epistemic learning-progress
                                    // dopamine — confirmed mastery (0.12) or novel
                                    // discovery spark (0.07); refuted transitions
                                    // pay nothing (Noisy-TV resistance).
                                    let da_lp = sig.learning_dopamine_delta();
                                    if da_lp > 0.0 {
                                        bus.dopamine = (bus.dopamine + da_lp).min(1.0);
                                    }
                                    // High prediction error = dendritic plateau
                                    // candidate (one-shot BTSP remodeling).
                                    if sig.prediction_error >= btsp.plateau_threshold {
                                        let _ = btsp.apply_plateau(
                                            &mut slabs,
                                            sig.prediction_error,
                                            &astro,
                                        );
                                    }
                                    // Phase 10 Step 2B: real causal episodic trace —
                                    // lived FeatureChunker chain (exact 2 or 3 nodes of
                                    // real FeatureIds < MAX_FEATURES, no duplicate mid-node),
                                    // daemon-identical.
                                    let mut tr = EpisodicTrace::new(ev.t_us, bus.dopamine);
                                    let mut imp_sum = 0.0f32;
                                    let mut imp_cnt = 0usize;
                                    let mut s_imp = slabs.first_out[ev.neuron as usize];
                                    while s_imp != SYNAPSE_NONE && imp_cnt < 8 {
                                        let si = s_imp as usize;
                                        s_imp = slabs.next_out[si];
                                        if slabs.alive[si] {
                                            imp_sum += slabs.importance[si].max(0.0);
                                            imp_cnt += 1;
                                        }
                                    }
                                    let (nov, pe_sig, imp, corr) = compute_trace_priority_signals(
                                        z,
                                        sig.prediction_error,
                                        imp_sum,
                                        imp_cnt,
                                        metacog.calibration_state().action_outcome_error,
                                        sig.violated_rule.is_some(),
                                    );
                                    tr.novelty = nov;
                                    tr.prediction_error = pe_sig;
                                    tr.importance = imp;
                                    tr.correction = corr;
                                    if let Some(p2) = prev2_promoted_feat {
                                        if p2 != prev_fid && p2 != fid {
                                            tr.push_node(p2 as u32);
                                        }
                                    }
                                    tr.push_node(prev_fid as u32);
                                    tr.push_node(fid as u32);
                                    dmn.push(tr);
                                    prev2_promoted_feat = Some(prev_fid);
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
                        // Phase 11 Step 1B: true temporal causal STDP — potentiate
                        // causal incoming synapses (LTP) and depress anti-causal
                        // outgoing ones (LTD) via decayed pre/post traces.
                        stdp.on_spike_causal_stdp(
                            &arena,
                            &mut slabs,
                            &astro,
                            ev.neuron,
                            ev.t_us,
                            bus.dopamine,
                            bus.noradrenaline,
                        );
                        // Phase 11 Step 1A: walk the intrusive outgoing adjacency
                        // chain in O(degree), capped at MAX_FAN_OUT.
                        let mut fan = 0usize;
                        let mut s_cur = slabs.first_out[ev.neuron as usize];
                        while s_cur != SYNAPSE_NONE && fan < MAX_FAN_OUT {
                            let s = s_cur as usize;
                            s_cur = slabs.next_out[s];
                            if !arena.is_mature(slabs.targets[s]) {
                                let post = slabs.targets[s];
                                stdp.accumulate_eligibility(&mut slabs, post, release * 0.15);
                            }
                            // Phase 12 Step 1A: Dale's Law signed E/I propagation —
                            // GABAergic interneurons (id % 5 == 4) deliver negative
                            // post-synaptic current; stored weights stay >= 0.0.
                            let sign = if arena.is_inhibitory(ev.neuron) { -0.60 } else { 1.0 };
                            let post_drive = sign * release * slabs.weights[s] * 10.0;
                            let _ = queue.push(Event {
                                t_us: ev.t_us + slabs.delays_us[s] as u64,
                                class: EventClass::Control,
                                source: EventSource::Internal,
                                neuron: slabs.targets[s],
                                drive: post_drive,
                            });
                            // Phase 11 Step 1B: the blind `e_ij = 2.0` propagation-time
                            // potentiation was removed — weight changes now come from
                            // the temporal causal STDP update above (LTP/LTD).
                            fan += 1;
                        }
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
                let mut n_links = 0usize;
                for _q in 0..REPLAY_MIN_QUIET_WINDOWS {
                    t_us += QUIET_WINDOW_US;
                    bus.tick_decoupled(QUIET_WINDOW_US as f32 / 1000.0);
                    n_links = run_dmn_replay_step(&dmn, &mut dmn_links, &mut dmn_hypo);
                    replay_consolidated +=
                        consolidate_replay_into_rules(&mut dmn, &mut rules, REPLAY_MIN_QUIET_WINDOWS, t_us);
                }
                // Phase 11 Step 2A: live self-wiring topology turnover —
                // pacemaker-safe pruning of weak unused synapses plus
                // DMN-replay-driven sprouting of new physical bridges.
                let _ = slabs.prune_weak_plastic_synapses(&arena, 0.05);
                let _ = apply_dmn_synaptogenesis(&arena, &mut slabs, &chunker, &dmn_links, n_links, 4);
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

    // Atomically persist the KRTLCHK5 checkpoint (Phase 16 Step 1B: adds
    // generation/provenance extension block and generation-validated chain
    // references; train has no URCHIN organ so the fingerprint is zero).
    save_checkpoint_v5_atomic(
        &args.out,
        t_us,
        &arena,
        &slabs,
        &bus,
        &dmn,
        ContinuityStateRef {
            ext: ExtendedCognitiveRef {
                cog: CognitiveStateRef {
                    contingency: &contingency,
                    lexicon: &lexicon,
                    chunker: &chunker,
                    rules: &rules,
                    tags: &tags,
                    action_selection: &action_sel,
                },
                metacog: &metacog,
                astro: &astro,
                epistemic_engine: &epe,
            },
            continuity: &continuity,
            urchin: None,
        },
        last_promoted_feat.map(|id| (id, chunker.generation_of(id))),
        prev2_promoted_feat.map(|id| (id, chunker.generation_of(id))),
    )
    .map_err(|e| format!("save_checkpoint_v5_atomic failed: {e}"))?;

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
        // All targets stay inside the sensory region, clamped below the
        // 62/63 desktop-idle + SOCIAL_CHANNEL guard.
        assert!(a.iter().flatten().all(|&n| n < SENSORY_PROJECTION_BOUND));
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
            sensory_mode: SensoryMode::Hybrid,
            threads: 1,
        })
        .expect("run 1 failed");
        let m2 = run(&TrainArgs {
            events: None,
            out: out2.clone(),
            resume: None,
            epochs: 1,
            seed: 42,
            quiet_every: 32,
            sensory_mode: SensoryMode::Hybrid,
            threads: 1,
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

    /// Phase 10 Step 1A: a pretrained checkpoint must carry the daemon-identical
    /// pacemaker seed band (neurons `64..64+SEED_COUNT`) through the save/load
    /// roundtrip, so `kartol-daemon --resume` wakes up with a full living heart
    /// instead of a birth-blind, flatlined arena.
    #[test]
    fn pretrained_checkpoint_preserves_pacemaker_seeds() {
        let out = temp_out("pacemaker");
        let m = run(&TrainArgs {
            events: None,
            out: out.clone(),
            resume: None,
            epochs: 1,
            seed: 42,
            quiet_every: 32,
            sensory_mode: SensoryMode::Hybrid,
            threads: 1,
        })
        .expect("pretraining run failed");
        assert!(m.events_processed > 0);

        // Reload into a fresh substrate exactly like `kartol-daemon --resume`.
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        let mut bus = NeuromodulatorBus::default();
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut contingency = ContingencyTracker::new();
        let mut lexicon = SensoryLexicon::new();
        let mut chunker = FeatureChunker::new();
        let mut rules = RuleTable::new();
        let mut tags = SynapticTagRing::new();
        let mut action_sel = ActionSelection::default();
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
                action_selection: &mut action_sel,
            },
        )
        .expect("checkpoint reload failed");
        assert!(t_us > 0, "saved simulation time must survive the roundtrip");

        // The daemon-identical pacemaker band survives: neurons 64..64+SEED_COUNT.
        for id in 64..(64 + SEED_COUNT as u32) {
            assert!(arena.is_pacemaker(id), "pacemaker seed {id} lost in roundtrip");
        }
        // Nothing else is a pacemaker: sensory region and post-seed band.
        for id in 0..64 {
            assert!(!arena.is_pacemaker(id), "sensory neuron {id} must not be a pacemaker");
        }
        for id in (64 + SEED_COUNT as u32)..384 {
            assert!(!arena.is_pacemaker(id), "neuron {id} must not be a pacemaker");
        }
        let _ = std::fs::remove_file(&out);
    }

    /// Phase 10 Step 1A: hybrid JSONL projection co-activates the lexical and
    /// semantic eyes onto the SAME sensory window the daemon fires live, with
    /// every id clamped below 62 (never desktop-idle 62 / SOCIAL_CHANNEL 63).
    #[test]
    fn hybrid_jsonl_binds_lexical_and_semantic_channels_below_62() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "kartol_train_bin_hybrid_{}_{}.jsonl",
            std::process::id(),
            nanos
        ));

        // Deterministic 384D embedding (Display roundtrips f32 exactly).
        let emb: [f32; 384] = std::array::from_fn(|i| (i as f32 * 0.01).sin());
        let mut emb_json = String::from("[");
        for (i, v) in emb.iter().enumerate() {
            if i > 0 {
                emb_json.push(',');
            }
            emb_json.push_str(&format!("{v}"));
        }
        emb_json.push(']');
        std::fs::write(
            &path,
            format!("{{\"text\":\"nöroplastisite\",\"embedding\":{}}}\n", emb_json),
        )
        .expect("write temp jsonl");

        let items = load_jsonl_items(&path, SensoryMode::Hybrid, 1).expect("hybrid load failed");
        assert_eq!(items.len(), 1);
        let spikes = items[0];

        // Hard guarantee: no projected id may ever reach neuron 62 or 63.
        assert!(
            spikes.iter().all(|&n| n < SENSORY_PROJECTION_BOUND),
            "hybrid projection leaked past the 0..62 clamp: {spikes:?}"
        );

        // First 4 = live lexical eye (PopulationEncoder), clamped.
        let encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);
        let lex = PopulationEncoder::project_to_snn_top_k(
            &encoder.encode_ngram_flyhash("nöroplastisite"),
        );
        for k in 0..4 {
            assert_eq!(spikes[k], lex[k] % SENSORY_PROJECTION_BOUND);
        }
        // Last 4 = semantic eye (SemanticProjector on the 384D embedding).
        let projector = SemanticProjector::default_projector();
        let sem = projector.project_to_snn_top_k(&emb);
        for k in 0..4 {
            assert_eq!(spikes[4 + k], sem[k] % SENSORY_PROJECTION_BOUND);
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Phase 10 Step 2A: monotonous repetitive external spam on a single
    /// sensory neuron must NOT saturate dopamine. The old unconditional
    /// `|| ev.source == EventSource::External` rule pinned the bus at 1.0;
    /// the selective amplitude-surprise gate leaves identical drives unpaid
    /// (Welford z collapses to 0.0 once the running statistics converge).
    #[test]
    fn monotonous_single_neuron_spam_does_not_saturate_dopamine() {
        let mut bus = NeuromodulatorBus::default();
        let neuron = 5u32; // single sensory-region neuron, spammed identically
        assert!(neuron < SENSORY_PROJECTION_BOUND);
        let drive = 1.0f32;
        let raw_drive = drive * 14.0; // external spike scaling (daemon-identical)
        let mut legacy_dopamine = 0.0f32;
        for i in 0..200u64 {
            let t_us = i * 20_000; // 20 ms cadence between identical spikes
            let _ = t_us;
            let z = bus.surprise_zscore(raw_drive);
            // Selective gate (exact rule from the simulation loop above):
            // amplitude surprise only — boring repetition pays nothing.
            if bus.prefilter(z, 1.2) {
                bus.dopamine = (bus.dopamine + 0.08).min(1.0);
            }
            // Contrast: the legacy unconditional external rule would pay on
            // every single identical spike and pin the bus to saturation.
            legacy_dopamine = (legacy_dopamine + 0.08).min(1.0);
            bus.tick_decoupled(20.0);
            legacy_dopamine *= (-(20.0 / 1_500.0f32)).exp();
        }
        assert!(
            bus.dopamine < 0.15,
            "monotonous external spam saturated dopamine: {}",
            bus.dopamine
        );
        assert!(
            legacy_dopamine > 0.9,
            "legacy unconditional rule should saturate (control): {}",
            legacy_dopamine
        );
    }

    #[test]
    fn parallel_jsonl_loader_matches_single_thread_exactly() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "kartol_train_parallel_test_{}.jsonl",
            std::process::id()
        ));
        let mut content = String::new();
        for i in 0..200 {
            let mut emb = Vec::with_capacity(384);
            for d in 0..384 {
                emb.push(format!("{:.4}", ((i + d) as f32 * 0.01).sin()));
            }
            content.push_str(&format!(
                "{{\"text\":\"sample item {i} neuroplasticity\",\"embedding\":[{}]}}\n",
                emb.join(",")
            ));
        }
        std::fs::write(&path, content).expect("write temp jsonl");

        let single =
            load_jsonl_items(&path, SensoryMode::Hybrid, 1).expect("single-thread load failed");
        let multi =
            load_jsonl_items(&path, SensoryMode::Hybrid, 8).expect("multi-thread load failed");
        assert_eq!(single.len(), 200);
        assert_eq!(single, multi);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn train_episodic_trace_signals_populate_and_rank_nonzero() {
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut low = EpisodicTrace::new(100, 0.4);
        let (n0, pe0, imp0, corr0) = compute_trace_priority_signals(0.5, 0.05, 0.2, 2, 0.0, false);
        low.novelty = n0;
        low.prediction_error = pe0;
        low.importance = imp0;
        low.correction = corr0;
        dmn.push(low);

        let mut high = EpisodicTrace::new(200, 0.7);
        let (n1, pe1, imp1, corr1) = compute_trace_priority_signals(4.5, 0.9, 1.6, 2, 0.25, true);
        high.novelty = n1;
        high.prediction_error = pe1;
        high.importance = imp1;
        high.correction = corr1;
        dmn.push(high);

        let w = kartol_core::dmn::episodic_replay::ReplayPriorityWeights::default();
        let mut idx = [0usize; 2];
        let n = kartol_core::dmn::episodic_replay::select_top_priority_traces(&dmn, w, &mut idx);
        assert_eq!(n, 2);
        assert_eq!(idx[0], 1, "high-signal trace must outrank low-signal trace");
        assert!(dmn.get(1).unwrap().novelty > 0.8);
        assert!(dmn.get(1).unwrap().prediction_error > 0.8);
        assert!(dmn.get(1).unwrap().importance > 0.7);
        assert!(dmn.get(1).unwrap().correction > 0.5);
    }
}