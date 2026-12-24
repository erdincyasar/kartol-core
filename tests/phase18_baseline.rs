//! Phase 18 Step 1A — HEAD baseline suite (commit 8de16f3).
//!
//! Locks in the *current* (pre-Phase-18) behavior of the core data
//! structures before any plasticity / self-layer work lands:
//!
//! 1. `baseline_struct_sizes_and_memory_footprint` — struct sizes and
//!    predicted pre-allocated heap footprint of the five hot structures,
//!    plus a zero-heap `spawn_neuron` check on `NeuronArena`.
//! 2. `baseline_snn_tick_latency_firing_rate_and_active_synapses` —
//!    384-neuron / 2048-synapse topology, 200 ticks @ 10 ms: p50/p95/p99
//!    tick latency, firing rate (Hz) and active-synapse count.
//! 3. `baseline_krtlchk5_roundtrip_intact` — `KRTLCHK5` save/load roundtrip
//!    fidelity for neurons, synapses, neuromodulator bus and DMN buffer.
//!
//! Constraints honored: zero heap allocation inside the tick hot loop,
//! pure CPU (0 MB VRAM), no new dependencies, no `SELF_*` labels.

use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use kartol_core::action::basal_ganglia::ActionSelection;
use kartol_core::arena::neuron_arena::{
    NeuronArena, NEURON_CAPACITY, REGION_ACTION, REGION_ASSOCIATIVE, REGION_HOMEOSTATIC,
    REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::{
    SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY, SYNAPSE_NONE,
};
use kartol_core::cognition::{
    ContingencyTracker, EpistemicPredictionEngine, FeatureChunker, MetacognitiveMonitor,
    RuleTable, SensoryLexicon, SynapticTagRing,
};
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::{EndogenousPacemaker, SEED_COUNT};
use kartol_core::persistence::{
    load_checkpoint_v5, save_checkpoint_v5_atomic, CognitiveStateMut, CognitiveStateRef,
    ContinuityStateMut, ContinuityStateRef, DaemonContinuityState, ExtendedCognitiveMut,
    ExtendedCognitiveRef, V5ResumeTargets,
};
use kartol_core::plasticity::AstrocyteGate;
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};

// ---------------------------------------------------------------------------
// Topology constants (mirror the daemon's 384-neuron layout).
// ---------------------------------------------------------------------------
const N_SENSORY: u32 = 64;
const N_ASSOCIATIVE: u32 = 256;
const N_HOMEOSTATIC: u32 = 32;
const N_ACTION: u32 = 32;
const N_NEURONS: u32 = N_SENSORY + N_ASSOCIATIVE + N_HOMEOSTATIC + N_ACTION; // 384
const N_SYNAPSES: usize = 2048;
const N_TICKS: usize = 200;
const DT_US: u64 = 10_000; // 10 ms tick
const MAX_FAN_OUT: u32 = 64;

/// Unique-synapse cap guard: fan-out per spike is capped like the daemon.
fn build_topology(arena: &mut NeuronArena, slabs: &mut SynapseSlabAllocator, rng: &mut StdRng) {
    // 64 sensory (region 0)
    for _ in 0..N_SENSORY {
        arena.spawn_neuron(REGION_SENSORY, true, false).expect("spawn sensory");
    }
    // 256 associative (region 1); first SEED_COUNT are pacemakers
    for i in 0..N_ASSOCIATIVE {
        arena
            .spawn_neuron(REGION_ASSOCIATIVE, true, i < SEED_COUNT as u32)
            .expect("spawn associative");
    }
    // 32 homeostatic (region 2)
    for _ in 0..N_HOMEOSTATIC {
        arena.spawn_neuron(REGION_HOMEOSTATIC, true, false).expect("spawn homeo");
    }
    // 32 action (region 3)
    for _ in 0..N_ACTION {
        arena.spawn_neuron(REGION_ACTION, true, false).expect("spawn action");
    }
    assert_eq!(arena.active_count(), N_NEURONS as usize);

    // 2048 random synapses, excitatory weights, 200..2000 us delays.
    let mut added = 0usize;
    let mut guard = 0u32;
    while added < N_SYNAPSES && guard < 100_000 {
        guard += 1;
        let from = rng.gen_range(0..N_NEURONS);
        let to = rng.gen_range(0..N_NEURONS);
        if from == to {
            continue;
        }
        let w = rng.gen_range(0.05f32..0.5);
        let delay = rng.gen_range(200u32..2_000);
        if slabs.add_synapse(from, to, w, delay).is_some() {
            added += 1;
        }
    }
    assert_eq!(added, N_SYNAPSES, "topology must place all {N_SYNAPSES} synapses");
}

/// Percentile of a sorted slice using the spec formula `idx = (len * p) / 100`.
fn percentile_us(sorted: &[u64], p: u64) -> u64 {
    let idx = ((sorted.len() as u64 * p) / 100).min(sorted.len() as u64 - 1) as usize;
    sorted[idx]
}

// ---------------------------------------------------------------------------
// Test 1 — struct sizes, predicted heap footprint, zero-heap spawn.
// ---------------------------------------------------------------------------
#[test]
fn baseline_struct_sizes_and_memory_footprint() {
    let arena_size = std::mem::size_of::<NeuronArena>();
    let slab_size = std::mem::size_of::<SynapseSlabAllocator>();
    let action_size = std::mem::size_of::<ActionSelection>();
    let dmn_size = std::mem::size_of::<EpisodicBuffer>();
    let bus_size = std::mem::size_of::<NeuromodulatorBus>();

    // Predicted pre-allocated heap bytes (spec §3):
    //  - NeuronArena: 7 f32 + 2 u64 + 1 u8 + spike_count u64 per neuron,
    //    3 bitmask words per 64 neurons, plus the free-list Vec<u32>.
    let words = NEURON_CAPACITY / 64;
    let arena_heap = NEURON_CAPACITY * (7 * 4 + 2 * 8 + 1 + 8) + 3 * words * 8 + NEURON_CAPACITY * 4;
    //  - SynapseSlabAllocator: 6 f32 + 1 bool + 2 u32 adjacency links per
    //    slot, two NEURON_CAPACITY-wide adjacency heads, plus the free list.
    let slab_heap = DEFAULT_SYNAPSE_CAPACITY * (6 * 4 + 1 + 2 * 4)
        + 2 * NEURON_CAPACITY * 4
        + DEFAULT_SYNAPSE_CAPACITY * 4;
    //  - ActionSelection is a pure stack struct (0 heap).
    //  - EpisodicBuffer is a fixed [EpisodicTrace; 4096] array (0 heap).
    //  - NeuromodulatorBus is scalar state (0 heap).

    println!("=== Phase 18 baseline struct sizes (HEAD 8de16f3) ===");
    println!("NeuronArena:          size_of = {arena_size} B, predicted heap = {arena_heap} B ({:.2} MB)", arena_heap as f64 / 1e6);
    println!("SynapseSlabAllocator: size_of = {slab_size} B, predicted heap = {slab_heap} B ({:.2} MB) @ cap {DEFAULT_SYNAPSE_CAPACITY}", slab_heap as f64 / 1e6);
    println!("ActionSelection:      size_of = {action_size} B, heap = 0 B");
    println!("EpisodicBuffer:       size_of = {dmn_size} B, heap = 0 B");
    println!("NeuromodulatorBus:    size_of = {bus_size} B, heap = 0 B");

    // ActionSelection must remain a small stack-only structure.
    assert!(
        action_size < 512,
        "ActionSelection must stay < 512 bytes, got {action_size}"
    );

    // Zero-heap spawn check: spawning neurons must not grow any backing Vec.
    let mut arena = NeuronArena::new(64);
    let v_cap_before = arena.v.capacity();
    let mask_cap_before = arena.active_mask.capacity();
    let theta_cap_before = arena.theta.capacity();
    let region_cap_before = arena.region_id.capacity();

    for _ in 0..1_000 {
        arena
            .spawn_neuron(REGION_SENSORY, true, false)
            .expect("spawn under capacity");
    }
    assert_eq!(arena.active_count(), 1_000);
    assert_eq!(arena.v.capacity(), v_cap_before, "NeuronArena.v must not realloc on spawn");
    assert_eq!(arena.active_mask.capacity(), mask_cap_before, "active_mask must not realloc on spawn");
    assert_eq!(arena.theta.capacity(), theta_cap_before, "theta must not realloc on spawn");
    assert_eq!(arena.region_id.capacity(), region_cap_before, "region_id must not realloc on spawn");
    println!("zero-heap spawn OK: 1000 neurons spawned, all Vec capacities unchanged");
}

// ---------------------------------------------------------------------------
// Test 2 — SNN tick latency / firing rate / active synapses.
// ---------------------------------------------------------------------------
#[test]
fn baseline_snn_tick_latency_firing_rate_and_active_synapses() {
    let mut rng = StdRng::seed_from_u64(2026);
    let mut arena = NeuronArena::new(64);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    build_topology(&mut arena, &mut slabs, &mut rng);

    let alif = EventDrivenAlif::default();
    let mut pm = EndogenousPacemaker::new(42);
    let mut bus = NeuromodulatorBus::default();
    // Event queue + per-synapse activity flags are allocated ONCE, outside
    // the hot loop; the tick loop itself performs zero heap allocations.
    let mut queue = EventQueue::new(4096);
    let mut active_flags: Vec<bool> = vec![false; DEFAULT_SYNAPSE_CAPACITY];

    let mut latencies_us: Vec<u64> = Vec::with_capacity(N_TICKS);
    let mut total_spikes: u64 = 0;
    let mut unique_active_synapses: u64 = 0;
    let mut t_us: u64 = 0;

    for tick in 0..N_TICKS {
        let t0 = Instant::now();

        // 1) Endogenous pacemaker seed waves (spindle band).
        let (next_t, _is_sleep) = pm.next_event();
        if next_t <= t_us {
            let _seeded = pm.seed_wave(&mut arena, &alif, t_us, 8.0);
            pm.advance(t_us);
        }

        // 2) Sensory injection: rotating sensory drive, strong enough to
        //    cross the adaptive threshold of fresh neurons (sigma_gain
        //    clamps fresh neurons to theta ~= 10).
        let inj_id = (tick as u32 * 7) % N_SENSORY;
        let drive = 12.0 + rng.gen_range(0.0f32..2.0);
        if let Some(release) = alif.on_event(&mut arena, inj_id, t_us, drive) {
            total_spikes += 1;
            propagate_spikes(&arena, &slabs, &mut queue, &mut active_flags, inj_id, t_us, release, &mut unique_active_synapses);
        }

        // 3) Drain the event queue (delayed spike propagation).
        while let Some(ev) = queue.pop() {
            if let Some(release) = alif.on_event(&mut arena, ev.neuron, ev.t_us, ev.drive) {
                total_spikes += 1;
                propagate_spikes(&arena, &slabs, &mut queue, &mut active_flags, ev.neuron, ev.t_us, release, &mut unique_active_synapses);
            }
        }

        // 4) Neuromodulator decay for this tick.
        bus.tick_decoupled(DT_US as f32 / 1_000.0);

        let elapsed = t0.elapsed();
        latencies_us.push(elapsed.as_micros() as u64);
        t_us += DT_US;
    }

    latencies_us.sort_unstable();
    let p50 = percentile_us(&latencies_us, 50);
    let p95 = percentile_us(&latencies_us, 95);
    let p99 = percentile_us(&latencies_us, 99);

    // Firing rate: total spikes / (neurons * window seconds).
    let window_s = (N_TICKS as f64) * (DT_US as f64 / 1e6);
    let firing_rate_hz = total_spikes as f64 / (N_NEURONS as f64 * window_s);

    println!("=== Phase 18 baseline SNN tick metrics (HEAD 8de16f3) ===");
    println!("topology: {N_NEURONS} neurons / {N_SYNAPSES} synapses, {N_TICKS} ticks @ {DT_US} us");
    println!("tick latency: p50 = {p50} us, p95 = {p95} us, p99 = {p99} us");
    println!("total spikes = {total_spikes}, firing rate = {firing_rate_hz:.4} Hz/neuron");
    println!("unique active synapses = {unique_active_synapses} / {N_SYNAPSES}");

    assert!(p99 <= 10_000, "p99 tick latency must be <= 10_000 us, got {p99}");
    assert!(firing_rate_hz > 0.0, "network must produce spikes (firing rate > 0)");
    assert!(unique_active_synapses > 0, "at least one synapse must carry activity");
}

/// Walk the outgoing adjacency list of `neuron` and enqueue delayed postsynaptic
/// events. Mirrors the daemon's spike-propagation loop (fan-out capped, zero heap).
#[allow(clippy::too_many_arguments)]
fn propagate_spikes(
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    queue: &mut EventQueue,
    active_flags: &mut [bool],
    neuron: u32,
    t_us: u64,
    release: f32,
    unique_active_synapses: &mut u64,
) {
    let sign = if arena.is_inhibitory(neuron) { -0.60 } else { 1.0 };
    let mut s_cur = slabs.first_out[neuron as usize];
    let mut fan = 0u32;
    while s_cur != SYNAPSE_NONE && fan < MAX_FAN_OUT {
        let s = s_cur as usize;
        s_cur = slabs.next_out[s];
        fan += 1;
        if !active_flags[s] {
            active_flags[s] = true;
            *unique_active_synapses += 1;
        }
        let drive_post = sign * release * slabs.weights[s] * 10.0;
        let tgt = slabs.targets[s];
        let _ = queue.push(Event {
            t_us: t_us + slabs.delays_us[s] as u64,
            class: EventClass::Control,
            source: EventSource::Internal,
            neuron: tgt,
            drive: drive_post,
        });
    }
}

// ---------------------------------------------------------------------------
// Test 3 — KRTLCHK5 roundtrip fidelity.
// ---------------------------------------------------------------------------
#[test]
fn baseline_krtlchk5_roundtrip_intact() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut arena = NeuronArena::new(64);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    // Populate: 100 neurons, 500 synapses, bus levels, DMN traces.
    let mut ids: Vec<u32> = Vec::with_capacity(100);
    for i in 0..100u32 {
        let region = match i % 4 {
            0 => REGION_SENSORY,
            1 => REGION_ASSOCIATIVE,
            2 => REGION_HOMEOSTATIC,
            _ => REGION_ACTION,
        };
        ids.push(arena.spawn_neuron(region, true, false).expect("spawn"));
    }
    for _ in 0..500 {
        let from = ids[rng.gen_range(0..ids.len())];
        let to = ids[rng.gen_range(0..ids.len())];
        if from == to {
            continue;
        }
        let _ = slabs.add_synapse(from, to, rng.gen_range(0.05f32..0.5), rng.gen_range(200u32..2_000));
    }
    for i in 0..100usize {
        arena.v[i] = rng.gen_range(-1.0f32..1.0);
        arena.t_last[i] = rng.gen_range(0..1_000);
        arena.spike_count[i] = rng.gen_range(0..50);
    }
    bus.dopamine = 0.42;
    bus.noradrenaline = 0.13;
    bus.acetylcholine = 0.77;
    bus.serotonin = 0.05;
    bus.hawkes_lambda = 0.33;
    for i in 0..5u64 {
        let mut tr = EpisodicTrace::new(1_000 * i, 0.25 + 0.1 * i as f32);
        for _ in 0..8 {
            tr.push_node(rng.gen_range(0..100));
        }
        dmn.push(tr);
    }

    // Cognitive state: fresh defaults on both sides.
    let contingency = ContingencyTracker::new();
    let lexicon = SensoryLexicon::new();
    let chunker = FeatureChunker::new();
    let rules = RuleTable::new();
    let tags = SynapticTagRing::new();
    let action_sel = ActionSelection::default();
    let metacog = MetacognitiveMonitor::new();
    let astro = AstrocyteGate::new();
    let epistemic = EpistemicPredictionEngine::new(2_000_000);
    let continuity = DaemonContinuityState::default();

    let state = ContinuityStateRef {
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
            epistemic_engine: &epistemic,
        },
        continuity: &continuity,
        urchin: None,
    };

    let path = std::env::temp_dir().join(format!("kartol_phase18_baseline_{}.krtlchk5", std::process::id()));
    let t_us = 123_456_789u64;
    save_checkpoint_v5_atomic(&path, t_us, &arena, &slabs, &bus, &dmn, state, None, None)
        .expect("save v5 checkpoint");
    assert!(path.exists(), "checkpoint file must exist after save");

    // Load into fresh structures.
    let mut arena2 = NeuronArena::new(64);
    let mut slabs2 = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut contingency2 = ContingencyTracker::new();
    let mut lexicon2 = SensoryLexicon::new();
    let mut chunker2 = FeatureChunker::new();
    let mut rules2 = RuleTable::new();
    let mut tags2 = SynapticTagRing::new();
    let mut action_sel2 = ActionSelection::default();
    let mut metacog2 = MetacognitiveMonitor::new();
    let mut astro2 = AstrocyteGate::new();
    let mut epistemic2 = EpistemicPredictionEngine::new(2_000_000);
    let mut continuity2 = DaemonContinuityState::default();
    let mut targets = V5ResumeTargets::default();

    let state2 = ContinuityStateMut {
        ext: ExtendedCognitiveMut {
            cog: CognitiveStateMut {
                contingency: &mut contingency2,
                lexicon: &mut lexicon2,
                chunker: &mut chunker2,
                rules: &mut rules2,
                tags: &mut tags2,
                action_selection: &mut action_sel2,
            },
            metacog: &mut metacog2,
            astro: &mut astro2,
            epistemic_engine: &mut epistemic2,
        },
        continuity: &mut continuity2,
        urchin: None,
    };

    let loaded_t = load_checkpoint_v5(&path, &mut arena2, &mut slabs2, &mut bus2, &mut dmn2, state2, &mut targets)
        .expect("load v5 checkpoint");
    assert_eq!(loaded_t, t_us, "restored timestamp must match");

    // Neuron fidelity.
    assert_eq!(arena2.active_count(), arena.active_count(), "active neuron count must match");
    for i in 0..100usize {
        assert_eq!(arena2.region_id[i], arena.region_id[i], "region_id[{i}] must match");
        assert_eq!(arena2.v[i], arena.v[i], "v[{i}] must match");
        assert_eq!(arena2.t_last[i], arena.t_last[i], "t_last[{i}] must match");
        assert_eq!(arena2.spike_count[i], arena.spike_count[i], "spike_count[{i}] must match");
    }

    // Synapse fidelity.
    let mut alive_count = 0usize;
    for s in 0..DEFAULT_SYNAPSE_CAPACITY {
        if slabs.alive[s] {
            alive_count += 1;
            assert_eq!(slabs2.sources[s], slabs.sources[s], "synapse source[{s}]");
            assert_eq!(slabs2.targets[s], slabs.targets[s], "synapse target[{s}]");
            assert_eq!(slabs2.weights[s], slabs.weights[s], "synapse weight[{s}]");
            assert_eq!(slabs2.delays_us[s], slabs.delays_us[s], "synapse delay[{s}]");
        }
    }
    assert!(alive_count > 0, "checkpoint must contain synapses");

    // Neuromodulator bus fidelity.
    assert_eq!(bus2.dopamine, bus.dopamine);
    assert_eq!(bus2.noradrenaline, bus.noradrenaline);
    assert_eq!(bus2.acetylcholine, bus.acetylcholine);
    assert_eq!(bus2.serotonin, bus.serotonin);
    assert_eq!(bus2.hawkes_lambda, bus.hawkes_lambda);

    // DMN buffer fidelity.
    assert_eq!(dmn2.len(), dmn.len(), "episodic buffer length must match");
    for i in 0..dmn.len() {
        let a = dmn.get(i).expect("trace present");
        let b = dmn2.get(i).expect("trace present after load");
        assert_eq!(a.t_us, b.t_us, "trace {i} t_us");
        assert_eq!(a.reward, b.reward, "trace {i} reward");
        assert_eq!(a.n_nodes, b.n_nodes, "trace {i} n_nodes");
        assert_eq!(a.nodes, b.nodes, "trace {i} nodes");
    }

    println!("KRTLCHK5 roundtrip OK: {} neurons, {} synapses, {} traces restored exactly", arena2.active_count(), alive_count, dmn2.len());

    // Cleanup.
    let _ = std::fs::remove_file(&path);
}