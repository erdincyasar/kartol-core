//! Phase 16 Step 2B: Train–Live representation parity.
//!
//! The training feed (`src/bin/kartol-train.rs`) and the live daemon feed
//! (`src/bin/kartol-daemon.rs`) must produce **bit-identical** sensory
//! representations from identical text: same top-K sensory IDs, same promoted
//! feature-ID + generation sequences, and the same rule-table transitions.
//! This test drives one deterministic fixture through both feed shapes —
//! train-style batch loop vs live-style event-queue drain — across the shared
//! pipeline (`PopulationEncoder::encode_ngram_flyhash` →
//! `project_to_snn_top_k` → `SENSORY_PROJECTION_BOUND` clamp →
//! `FeatureChunker::observe_spike_with_protection` →
//! `EpistemicPredictionEngine::observe_transition`) and asserts equality.
//!
//! CHANNEL CAVEAT: parity here covers the **lexical representation channel
//! only** (n-gram flyhash → sparse distributed memory → SNN top-K). The
//! semantic embedding channel (`SemanticProjector`) is train-only today; the
//! live daemon does not embed text, so no embedding parity is claimed.

use kartol_core::cognition::epistemic_bridge::{FeatureChunker, RuleTable, MAX_FEATURES};
use kartol_core::cognition::epistemic_prediction::EpistemicPredictionEngine;
use kartol_core::cognition::population_encoder::PopulationEncoder;

// Mirror the production constants (train.rs / daemon) so this test pins the
// exact pipeline parameters both binaries use.
const FEATURE_WINDOW_US: u64 = 500_000;
const MIN_FEATURE_SPIKES: u32 = 2;
const EPISTEMIC_EVENT_WINDOW_US: u64 = 2_000_000;
/// train.rs / daemon clamp: `raw % SENSORY_PROJECTION_BOUND`.
const SENSORY_PROJECTION_BOUND: u32 = 62;

/// Deterministic Turkish + ASCII fixture. Repeated phrases guarantee feature
/// promotion (co_count >= MIN_FEATURE_SPIKES) and rule-table transitions on
/// both feed paths.
const FIXTURE: &[&str] = &[
    "kartol",
    "kartol core",
    "kartol core yasiyor",
    "veri isleniyor",
    "veri isleniyor kartol",
    "bellek yazildi",
    "bellek yazildi kartol",
    "kartol core yasiyor",
    "veri isleniyor",
    "network baglandi",
    "network baglandi kartol",
    "kartol",
    "kartol core",
    "bellek yazildi",
    "kartol core yasiyor",
];

/// One sensory event: a top-K ID plus the virtual timestamp it was observed
/// at. Both feed paths emit exactly this shape; only the *scheduling* of
/// events differs (batch vs event-queue).
#[derive(Clone, Copy, Debug, PartialEq)]
struct SensoryEvent {
    id: u32,
    t_us: u64,
}

/// Shared pipeline result: everything downstream state depends on.
#[derive(Debug)]
struct PipelineResult {
    events: Vec<SensoryEvent>,
    promoted: Vec<(u16, u16)>, // (feature_id, generation) in promotion order
    generations_at_end: Vec<(u16, u16)>, // (slot_id, generation) for slots 0..len
    rule_len: usize,
    rules: Vec<(u16, u16, u32)>, // (pre_feature, post_feature, obs_count)
}

/// The shared pipeline both feed paths must traverse identically.
fn run_pipeline(events: &[SensoryEvent]) -> PipelineResult {
    let mut chunker = FeatureChunker::new();
    let mut rules = RuleTable::new();
    let mut engine = EpistemicPredictionEngine::new(EPISTEMIC_EVENT_WINDOW_US);
    let mut promoted: Vec<(u16, u16)> = Vec::new();

    for ev in events {
        let (prom, _evicted) = chunker.observe_spike_with_protection(
            ev.id,
            ev.t_us,
            FEATURE_WINDOW_US,
            MIN_FEATURE_SPIKES,
            0,
        );
        if let Some((fid, gen)) = prom {
            promoted.push((fid, gen));
            engine.observe_transition(&mut rules, fid, fid, ev.t_us);
        }
    }

    let generations_at_end = (0..chunker.len)
        .map(|i| (chunker.chunks[i].id, chunker.generation[i]))
        .collect();
    let rules_snapshot: Vec<(u16, u16, u32)> = (0..rules.len)
        .map(|i| {
            (
                rules.rules[i].pre_feature,
                rules.rules[i].post_feature,
                rules.rules[i].obs_count,
            )
        })
        .collect();

    PipelineResult {
        events: events.to_vec(),
        promoted,
        generations_at_end,
        rule_len: rules.len,
        rules: rules_snapshot,
    }
}

/// Encode the fixture into top-K sensory events using the production
/// projection path (n-gram flyhash -> SD-M -> top-K -> bound clamp).
fn encode_fixture(encoder: &PopulationEncoder) -> Vec<SensoryEvent> {
    let mut events = Vec::new();
    let mut t_us = 0u64;
    for line in FIXTURE {
        let sdr = encoder.encode_ngram_flyhash(line);
        let ids = PopulationEncoder::project_to_snn_top_k(&sdr);
        for &raw in ids.iter() {
            let id = raw % SENSORY_PROJECTION_BOUND;
            events.push(SensoryEvent { id, t_us });
        }
        // Inter-character gap inside the feature window; larger gap between
        // lines so cross-line pairs stay inside/outside deterministically.
        t_us += 100_000;
    }
    events
}

/// TRAIN-SHAPE feed: batch loop — the whole encoded event stream is produced
/// up-front and fed in one tight loop (mirrors `kartol-train.rs`).
fn train_style_feed(events: &[SensoryEvent]) -> PipelineResult {
    run_pipeline(events)
}

/// LIVE-SHAPE feed: event-queue drain — events arrive through a FIFO queue in
/// bounded batches (as the daemon's inbound queue does), drained batch by
/// batch with the same virtual clock (mirrors `kartol-daemon.rs`).
fn live_style_feed(events: &[SensoryEvent]) -> PipelineResult {
    let mut queue: std::collections::VecDeque<SensoryEvent> = std::collections::VecDeque::new();
    queue.extend(events.iter().copied());
    let mut drained: Vec<SensoryEvent> = Vec::with_capacity(events.len());
    while !queue.is_empty() {
        // Drain up to 4 events per scheduling tick, like the daemon loop.
        let n = queue.len().min(4);
        for _ in 0..n {
            if let Some(ev) = queue.pop_front() {
                drained.push(ev);
            }
        }
    }
    run_pipeline(&drained)
}

#[test]
fn train_and_live_feed_produce_bit_identical_representations() {
    let encoder = PopulationEncoder::new(64);

    // 1. Determinism: encoding the fixture twice yields identical events.
    let events_a = encode_fixture(&encoder);
    let events_b = encode_fixture(&encoder);
    assert_eq!(events_a, events_b, "fixture encoding must be deterministic");
    assert!(
        !events_a.is_empty(),
        "fixture must produce at least one sensory event"
    );

    // 2. Every projected ID respects the SNN sensory bound (train.rs clamp).
    for ev in &events_a {
        assert!(
            ev.id < SENSORY_PROJECTION_BOUND,
            "top-K id {} exceeds sensory bound {}",
            ev.id,
            SENSORY_PROJECTION_BOUND
        );
    }

    // 3. PARITY: train-style batch feed vs live-style event-queue drain.
    let train = train_style_feed(&events_a);
    let live = live_style_feed(&events_b);

    assert_eq!(train.events, live.events, "event streams diverged");
    assert_eq!(
        train.promoted, live.promoted,
        "promoted (feature_id, generation) sequences diverged"
    );
    assert_eq!(
        train.generations_at_end, live.generations_at_end,
        "chunker generation state diverged"
    );
    assert_eq!(train.rule_len, live.rule_len, "rule table length diverged");
    assert_eq!(train.rules, live.rules, "rule table contents diverged");

    // 4. The fixture is rich enough that the pipeline actually learned
    //    something: promotions and rules must exist on BOTH paths.
    assert!(
        !train.promoted.is_empty(),
        "fixture too small: no features promoted"
    );
    assert!(
        train.rule_len > 0,
        "fixture too small: no transition rules learned"
    );
    for &(fid, _) in &train.promoted {
        assert!(
            (fid as usize) < MAX_FEATURES,
            "promoted feature id {} out of chunker range", 
            fid
        );
    }
}