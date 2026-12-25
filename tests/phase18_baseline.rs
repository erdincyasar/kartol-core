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
//! Phase 18 Step 1B adds three code-level audit locks:
//!
//! 4. `audit_neuromodulator_decoupled_decay_and_boundary1` — independent
//!    per-channel time constants under `tick_decoupled`, Hawkes O(1)
//!    density, Welford count cap, and Boundary 1 (governor braking never
//!    touches `bus.serotonin`).
//! 5. `audit_dmn_replay_and_four_locks` — `run_dmn_replay_step` +
//!    `consolidate_replay_into_rules` four-lock behaviour (consumed-once,
//!    recurrence, refuted-rule protection, no external evidence mutation).
//! 6. `audit_eligibility_vec_and_three_factor_astrocyte_gate` —
//!    `SynapseSlabAllocator.eligibility` read/write via intrusive
//!    O(degree) chains, `ThreeFactorStdp::apply_astrocyte_gated` soft
//!    bound + metaplasticity lock, and `AstrocyteGate` floor 0.15.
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
use kartol_core::dmn::episodic_replay::{
    consolidate_replay_into_rules, run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace,
    MAX_LINKS, REPLAY_MIN_DOPAMINE, REPLAY_MIN_QUIET_WINDOWS, REPLAY_MIN_SOURCE_CONF_Q8,
};
use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::{EndogenousPacemaker, SEED_COUNT};
use kartol_core::persistence::{
    load_checkpoint_v5, save_checkpoint_v5_atomic, CognitiveStateMut, CognitiveStateRef,
    ContinuityStateMut, ContinuityStateRef, DaemonContinuityState, ExtendedCognitiveMut,
    ExtendedCognitiveRef, V5ResumeTargets,
};
use kartol_core::plasticity::{AstrocyteGate, ThreeFactorStdp};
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
// ===========================================================================
// Phase 18 Step 1B — code-level audit locks (DMN, neuromodulators,
// eligibility + astrocyte-gated three-factor STDP). Pure public-API calls,
// zero heap in hot paths, 0 MB VRAM, no `SELF_*` labels.
// ===========================================================================

/// Audit 1: independent per-channel decay time constants under
/// `tick_decoupled` (DA = 1.5 s, NE = 3.0 s, ACh = 5.0 s, 5-HT = 20.0 s),
/// O(1) Hawkes density, Welford count cap, and Boundary 1 isolation:
/// `HardwareGovernor::update` braking must NEVER touch `bus.serotonin`.
#[test]
fn audit_neuromodulator_decoupled_decay_and_boundary1() {
    let mut bus = NeuromodulatorBus::default();
    bus.dopamine = 1.0;
    bus.noradrenaline = 1.0;
    bus.acetylcholine = 1.0;
    bus.serotonin = 1.0;

    // dt = 1_500 ms: DA relaxes by exactly e^-1, NE by e^-0.5, ACh by
    // e^-0.3, 5-HT by e^-0.075 (1e-3 tolerance per spec).
    bus.tick_decoupled(1_500.0);
    let tol = 1e-3;
    assert!(
        (bus.dopamine - (-1.0f32).exp()).abs() < tol,
        "dopamine after 1.5 s must be ~e^-1, got {}",
        bus.dopamine
    );
    assert!(
        (bus.noradrenaline - (-0.5f32).exp()).abs() < tol,
        "noradrenaline after 1.5 s must be ~e^-0.5, got {}",
        bus.noradrenaline
    );
    assert!(
        (bus.acetylcholine - (-0.3f32).exp()).abs() < tol,
        "acetylcholine after 1.5 s must be ~e^-0.3, got {}",
        bus.acetylcholine
    );
    assert!(
        (bus.serotonin - (-0.075f32).exp()).abs() < tol,
        "serotonin after 1.5 s must be ~e^-0.075, got {}",
        bus.serotonin
    );

    // Hawkes O(1) incremental density: first event at t=0 leaves accum=1,
    // lambda = base + beta * accum = 0.1 + 0.5 * 1 = 0.6.
    bus.hawkes_event(0);
    assert!(
        (bus.hawkes_lambda - 0.6).abs() < 1e-6,
        "hawkes_lambda after first event must be 0.6, got {}",
        bus.hawkes_lambda
    );
    // A second event 100 ms later: accum decays by e^(-alpha*dt) then +1.
    bus.hawkes_event(100_000);
    let expect_accum = (-0.01f32 * 100.0).exp() + 1.0; // alpha = 0.01 per ms
    let expect_lambda = 0.1 + 0.5 * expect_accum;
    assert!(
        (bus.hawkes_lambda - expect_lambda).abs() < 1e-4,
        "hawkes_lambda after decayed second event must be ~{expect_lambda}, got {}",
        bus.hawkes_lambda
    );

    // Welford count cap: after far more than WELFORD_COUNT_CAP (1024)
    // constant samples the estimator must still respond to a shift
    // (s_m2 decayed per sample keeps variance alive; z-score stays finite).
    for _ in 0..5_000 {
        let z = bus.surprise_zscore(1.0);
        assert!(z.is_finite(), "Welford z-score must stay finite");
    }
    let z_shift = bus.surprise_zscore(50.0);
    assert!(z_shift.is_finite() && z_shift > 1.0, "capped Welford must still register a regime shift, got {z_shift}");

    // Boundary 1: HardwareGovernor::update must never consult or mutate
    // the neuromodulator bus. Braking the governor with severe CPU/RAM/GPU
    // overload leaves bus.serotonin bit-identical.
    let ser_before = bus.serotonin;
    let mut gov = HardwareGovernor::default();
    let throttle = gov.update(0.99, 0.99, 0.99); // far above every limit
    assert_eq!(gov.state, SafetyMachine::Braked, "governor must brake under overload");
    assert!((throttle - 0.1).abs() < 1e-6, "braked throttle must be 0.1, got {throttle}");
    assert_eq!(
        bus.serotonin, ser_before,
        "Boundary 1 violated: governor braking changed bus.serotonin"
    );
    // Repeated updates while braked stay isolated from the bus as well.
    for _ in 0..10 {
        let _ = gov.update(0.95, 0.95, 0.95);
    }
    assert_eq!(bus.serotonin, ser_before, "Boundary 1 violated under sustained braking");

    println!(
        "Neuromodulator audit OK: DA/NE/ACh/5-HT decay e^-1/e^-0.5/e^-0.3/e^-0.075 within 1e-3; \
         Hawkes lambda={:.4}; Welford cap responsive (z_shift={:.2}); Boundary 1 intact (serotonin={:.6} untouched by Braked governor)",
        bus.hawkes_lambda, z_shift, bus.serotonin
    );
}

/// Audit 2: DMN replay + the four Phase 8 consolidation locks.
/// Lock 1: only `replay_count == 0` traces consolidate, and consolidated
/// traces are never re-consolidated. Lock 2: the transition needs >= 2
/// DISTINCT timestamps. Lock 3: a refuted rule blocks the tick and the
/// traces stay unconsumed. Lock 4: external `obs_count` / `success_count`
/// are never mutated by replay consolidation.
#[test]
fn audit_dmn_replay_and_four_locks() {
    // --- run_dmn_replay_step: shared intermediate node bridges first->last.
    let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut t1 = EpisodicTrace::new(1_000_000, 0.9);
    t1.push_node(10); // first
    t1.push_node(77); // shared intermediate
    t1.push_node(20);
    let mut t2 = EpisodicTrace::new(2_000_000, 0.8);
    t2.push_node(30);
    t2.push_node(77); // shared intermediate
    t2.push_node(40); // last
    buf.push(t1);
    buf.push(t2);

    let mut links: [AssocLink; MAX_LINKS] = [AssocLink::default(); MAX_LINKS];
    let mut hypo = [0.0f32; 128];
    let n_links = run_dmn_replay_step(&buf, &mut links, &mut hypo);
    assert_eq!(n_links, 1, "one associative link expected for the shared node 77");
    assert_eq!(links[0].from, 10);
    assert_eq!(links[0].to, 40);
    assert!(links[0].strength > 0.0, "link strength must be positive");
    assert!(
        hypo[77] > 0.0,
        "hypothesis vector must accumulate evidence on the shared node, got {}",
        hypo[77]
    );

    // --- Lock 2 (recurrence): a single-shot transition must NOT consolidate.
    let mut single = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut s1 = EpisodicTrace::new(500, 0.9);
    s1.push_node(1);
    s1.push_node(2);
    single.push(s1);
    let mut rules = RuleTable::new();
    assert_eq!(
        consolidate_replay_into_rules(&mut single, &mut rules, 2, 1_000),
        0,
        "single-shot transition must be blocked by Lock 2"
    );
    assert_eq!(rules.len, 0);
    // Below the quiet-window threshold nothing consolidates either.
    let mut pair_buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    push_replay_trace(&mut pair_buf, 1_000, 5, 6);
    push_replay_trace(&mut pair_buf, 2_000, 5, 6);
    assert_eq!(
        consolidate_replay_into_rules(&mut pair_buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS - 1, 1_000),
        0,
        "consolidation below REPLAY_MIN_QUIET_WINDOWS must be a no-op"
    );
    assert_eq!(rules.len, 0);

    // --- Locks 1 + 2 + 4: two DISTINCT eligible traces of the same pair
    // (5 -> 6) consolidate exactly once; replay_count increments on both;
    // external evidence (obs_count / success_count) stays untouched.
    assert_eq!(
        consolidate_replay_into_rules(&mut pair_buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, 3_000),
        1,
        "recurring pair (5->6) across 2 distinct timestamps must consolidate once"
    );
    assert_eq!(rules.len, 1);
    assert_eq!(pair_buf.get(0).expect("trace 0").replay_count, 1, "Lock 1: trace 0 consumed");
    assert_eq!(pair_buf.get(1).expect("trace 1").replay_count, 1, "Lock 1: trace 1 consumed");
    let r = &rules.rules[0];
    assert_eq!(r.obs_count, 0, "Lock 4: replay must never mutate external obs_count");
    assert_eq!(r.success_count, 0, "Lock 4: replay must never mutate external success_count");
    assert!(
        (r.confidence() - 0.5).abs() < 1e-6,
        "Lock 4: confidence stays pure external Laplace (0+1)/(0+2) = 0.5, got {}",
        r.confidence()
    );
    // Lock 1: consumed traces are never re-consolidated.
    assert_eq!(
        consolidate_replay_into_rules(&mut pair_buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, 4_000),
        0,
        "Lock 1: consumed traces must never consolidate again"
    );

    // --- Lock 3 (refutation): a Refuted rule blocks the tick and the
    // eligible traces stay unconsumed (retry next window).
    let mut refuted_rules = RuleTable::new();
    for i in 0..6 {
        refuted_rules.record_outcome(9, 11, false, 10_000 + i as u64);
    }
    assert_eq!(
        refuted_rules.rules[0].status,
        kartol_core::cognition::epistemic_bridge::RuleStatus::Refuted,
        "six contradicting external observations must refute rule (9->11)"
    );
    let mut refuted_buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    push_replay_trace(&mut refuted_buf, 5_000, 9, 11);
    push_replay_trace(&mut refuted_buf, 6_000, 9, 11);
    assert_eq!(
        consolidate_replay_into_rules(&mut refuted_buf, &mut refuted_rules, REPLAY_MIN_QUIET_WINDOWS, 7_000),
        0,
        "Lock 3: refuted rule must block replay consolidation"
    );
    assert_eq!(refuted_rules.rules[0].replay_support, 0, "Lock 3: replay_support must stay 0");
    assert_eq!(refuted_buf.get(0).expect("trace 0").replay_count, 0, "Lock 3: blocked traces stay unconsumed");
    assert_eq!(refuted_buf.get(1).expect("trace 1").replay_count, 0, "Lock 3: blocked traces stay unconsumed");

    // --- Reward / confidence gates: sub-threshold reward or low source
    // confidence never becomes a consolidation candidate.
    let mut low_reward = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut lr1 = EpisodicTrace::new(1_000, REPLAY_MIN_DOPAMINE); // not > threshold
    lr1.push_node(7);
    lr1.push_node(8);
    let mut lr2 = EpisodicTrace::new(2_000, REPLAY_MIN_DOPAMINE);
    lr2.push_node(7);
    lr2.push_node(8);
    low_reward.push(lr1);
    low_reward.push(lr2);
    assert_eq!(
        consolidate_replay_into_rules(&mut low_reward, &mut rules, REPLAY_MIN_QUIET_WINDOWS, 8_000),
        0,
        "reward must be strictly > REPLAY_MIN_DOPAMINE"
    );

    println!(
        "DMN audit OK: replay link 10->40 (strength {:.4}, hypo[77]={:.4}); \
         Lock 1 consumed-once, Lock 2 recurrence, Lock 3 refuted-rule block, \
         Lock 4 obs_count=0/success_count=0 untouched",
        links[0].strength, hypo[77]
    );
}

/// Push one replay-eligible trace (`reward > REPLAY_MIN_DOPAMINE`,
/// `source_conf_q8` above the Q8 gate) with transition `a -> b`.
fn push_replay_trace(buf: &mut EpisodicBuffer, t_us: u64, a: u32, b: u32) {
    let mut tr = EpisodicTrace::new(t_us, 0.9);
    tr.push_node(a);
    tr.push_node(b);
    assert!(tr.source_conf_q8 >= REPLAY_MIN_SOURCE_CONF_Q8);
    buf.push(tr);
}

/// Audit 3: `SynapseSlabAllocator.eligibility` read/write through the
/// intrusive O(degree) `source_eligibility` / `target_eligibility` chains,
/// `ThreeFactorStdp::apply_astrocyte_gated` soft bound + metaplasticity
/// lock, and the `AstrocyteGate::plasticity_gate` floor of 0.15.
#[test]
fn audit_eligibility_vec_and_three_factor_astrocyte_gate() {
    let mut arena = NeuronArena::new(NEURON_CAPACITY);
    // A pacemaker seed plus a handful of ordinary neurons.
    let pm = arena.spawn_neuron(REGION_ASSOCIATIVE, true, true).expect("pacemaker spawn");
    for _ in 0..8 {
        arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).expect("neuron spawn");
    }
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);

    // --- eligibility read/write: add_synapse zeroes it, direct writes are
    // summed over the intrusive chains in O(degree).
    let s0 = slabs.add_synapse(pm, 1, 0.5, 1_000).expect("synapse 0");
    let s1 = slabs.add_synapse(pm, 2, 0.5, 1_000).expect("synapse 1");
    let s2 = slabs.add_synapse(3, 1, 0.5, 1_000).expect("synapse 2");
    assert_eq!(slabs.eligibility[s0 as usize], 0.0, "add_synapse must zero eligibility");

    slabs.eligibility[s0 as usize] = 0.25;
    slabs.eligibility[s1 as usize] = 0.50;
    slabs.eligibility[s2 as usize] = 0.125;

    // source_eligibility(pm) = 0.25 + 0.50 (outgoing chain of pm).
    assert!(
        (slabs.source_eligibility(pm) - 0.75).abs() < 1e-6,
        "source_eligibility must sum the outgoing chain, got {}",
        slabs.source_eligibility(pm)
    );
    // target_eligibility(1) = 0.25 (s0) + 0.125 (s2) (incoming chain of 1).
    assert!(
        (slabs.target_eligibility(1) - 0.375).abs() < 1e-6,
        "target_eligibility must sum the incoming chain, got {}",
        slabs.target_eligibility(1)
    );
    // Freeing a slot removes it from both sums (unlink keeps chains exact).
    slabs.remove_synapse(s2 as usize);
    assert!(
        (slabs.target_eligibility(1) - 0.25).abs() < 1e-6,
        "freed slot must leave the eligibility sum, got {}",
        slabs.target_eligibility(1)
    );

    // --- AstrocyteGate: fresh gate = 1.0; 25 spikes saturate the trace at
    // 1.0 and the gate hits its 0.15 floor; decay restores plasticity.
    let astro = AstrocyteGate::new();
    assert_eq!(astro.plasticity_gate(1), 1.0, "quiet neuron keeps full plasticity");
    let mut hot = AstrocyteGate::new();
    for _ in 0..25 {
        hot.on_spike(1); // 25 * 0.04 = 1.0 saturating trace
    }
    assert!(
        (hot.astrocyte_trace(1) - 1.0).abs() < 1e-6,
        "astrocytic trace must saturate at 1.0, got {}",
        hot.astrocyte_trace(1)
    );
    assert!(
        (hot.plasticity_gate(1) - 0.15).abs() < 1e-6,
        "plasticity_gate floor must be 0.15, got {}",
        hot.plasticity_gate(1)
    );
    // Slow decay (tau = 30 s): 30 s halves-ish the trace, gate relaxes above floor.
    hot.decay_all(30_000.0);
    let relaxed = hot.plasticity_gate(1);
    assert!(
        relaxed > 0.15 && relaxed < 1.0,
        "gate must relax between floor and 1.0 after decay, got {relaxed}"
    );

    // --- apply_astrocyte_gated: soft bound caps weight at w_max (20.0),
    // meaningful updates add the metaplasticity lock BEFORE relaxation,
    // and the astro gate scales the update down toward the floor.
    let stdp = ThreeFactorStdp::default();
    let syn = s0; // pm -> 1, w = 0.5
    // Push the weight near the soft bound, then attempt a large potentiation.
    slabs.weights[syn as usize] = stdp.w_max - 0.001;
    slabs.metaplasticity[syn as usize] = 0.0;
    stdp.apply_astrocyte_gated(&mut slabs, syn, 0.0, 1.0, 0.0, 3.0, 1.0);
    assert!(
        slabs.weights[syn as usize] <= stdp.w_max,
        "soft bound must cap weight at w_max = {}, got {}",
        stdp.w_max,
        slabs.weights[syn as usize]
    );
    // dt_ms = 0 keeps the relaxation factor at exp(0) = 1, so a meaningful
    // update (|dw| > 0.002) leaves the lock at exactly +0.08.
    slabs.metaplasticity[syn as usize] = 0.0;
    slabs.weights[syn as usize] = 1.0;
    stdp.apply_astrocyte_gated(&mut slabs, syn, 0.0, 1.0, 0.0, 3.0, 1.0);
    assert!(
        (slabs.metaplasticity[syn as usize] - 0.08).abs() < 1e-6,
        "meaningful update must add mu += 0.08 before relaxation, got {}",
        slabs.metaplasticity[syn as usize]
    );
    // The astro gate scales dw: with gate 0.15 the same update moves the
    // weight by ~0.15x of the ungated delta (metaplasticity & importance reset
    // so Phase 18 Step 3C importance protection does not confound the ratio).
    slabs.metaplasticity[syn as usize] = 0.0;
    slabs.importance[syn as usize] = 0.0;
    slabs.weights[syn as usize] = 1.0;
    let w_before = slabs.weights[syn as usize];
    stdp.apply_astrocyte_gated(&mut slabs, syn, 0.0, 1.0, 0.0, 3.0, 1.0);
    let dw_full = slabs.weights[syn as usize] - w_before;
    slabs.metaplasticity[syn as usize] = 0.0;
    slabs.importance[syn as usize] = 0.0;
    slabs.weights[syn as usize] = 1.0;
    stdp.apply_astrocyte_gated(&mut slabs, syn, 0.0, 1.0, 0.0, 3.0, 0.15);
    let dw_gated = slabs.weights[syn as usize] - 1.0;
    assert!(
        dw_full > 0.0 && dw_gated > 0.0 && (dw_gated / dw_full - 0.15).abs() < 1e-4,
        "astro gate 0.15 must scale dw by ~0.15x (full={dw_full}, gated={dw_gated})"
    );
    // Slow exponential unlock: mu relaxes by exp(-dt / tau_mu) per apply.
    slabs.metaplasticity[syn as usize] = 0.5;
    slabs.weights[syn as usize] = 1.0;
    stdp.apply_astrocyte_gated(&mut slabs, syn, stdp.tau_mu_ms, 0.0, 0.0, 0.0, 1.0);
    // e_ij = 0 -> dw = 0 -> no lock added; mu relaxes by exactly 1/e.
    assert!(
        (slabs.metaplasticity[syn as usize] - 0.5 * (-1.0f32).exp()).abs() < 1e-6,
        "metaplasticity must relax by exp(-dt/tau_mu), got {}",
        slabs.metaplasticity[syn as usize]
    );

    println!(
        "Eligibility + 3-factor audit OK: source/target sums O(degree) exact (0.75/0.375/0.25); \
         gate floor 0.15 confirmed; soft bound w <= {}; mu lock +0.08 then exp(-dt/tau) unlock; \
         astro scaling verified (full dw={dw_full:.6}, gated dw={dw_gated:.6})",
        stdp.w_max
    );
}

/// Phase 18.1 — End-to-end Python exporter -> Rust loader binary cross-parity:
/// runs `split_dataset.py`, `train_world_model_distill.py --dry-run`, and
/// `train_reward_critic.py --dry-run`, then loads ALL THREE generated binaries
/// (`student_weights.bin`, `critic_weights.bin`, `calibration_bins.bin`) with
/// Rust's `load_student_weights_bin`, `load_critic_weights_bin`, and
/// `load_calibration_bins_bin`, proving exact FNV-1a and matrix shape parity.
#[test]
fn python_rust_a100_binary_cross_parity() {
    use std::fs;
    use std::process::Command;

    use kartol_core::cognition::{
        load_calibration_bins_bin, load_critic_weights_bin, load_student_weights_bin, WorldModel,
        WM_ACTION_DIM, WM_EVENT_DIM,
    };

    let tmp = std::env::temp_dir().join(format!("kartol_py_rs_parity_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");

    // 1) Synthetic JSONL event stream -> shared leakage-free split manifest.
    let events_path = tmp.join("events.jsonl");
    let mut lines = String::new();
    for i in 0..60 {
        lines.push_str(&format!(
            "{{\"project_id\":\"proj_{}\",\"source\":\"s_{}\",\"text\":\"event {} payload\"}}\n",
            i % 10,
            i % 10,
            i
        ));
    }
    fs::write(&events_path, lines).expect("write events.jsonl");

    let split_dir = tmp.join("split");
    let st = Command::new("python3")
        .args([
            "tools/training/split_dataset.py",
            "--events",
            events_path.to_str().unwrap(),
            "--out-dir",
            split_dir.to_str().unwrap(),
        ])
        .status()
        .expect("spawn split_dataset.py");
    assert!(st.success(), "split_dataset.py failed");
    let manifest = split_dir.join("split_manifest.json");

    // 2) Run Eğitim 2 (--dry-run) -> student_weights.bin (KWMST01).
    let wm_dir = tmp.join("wm_out");
    let st = Command::new("python3")
        .args([
            "tools/training/train_world_model_distill.py",
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            wm_dir.to_str().unwrap(),
            "--dry-run",
        ])
        .status()
        .expect("spawn train_world_model_distill.py");
    assert!(st.success(), "train_world_model_distill.py --dry-run failed");

    // 2b) Run Eğitim 1 (--dry-run) -> embeddings_1024d_int8.bin (KEMB1024).
    let emb_dir = tmp.join("emb_out");
    let st = Command::new("python3")
        .args([
            "tools/training/train_embedding_qwen3.py",
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            emb_dir.to_str().unwrap(),
            "--dry-run",
        ])
        .status()
        .expect("spawn train_embedding_qwen3.py");
    assert!(st.success(), "train_embedding_qwen3.py --dry-run failed");

    // 3) Run Eğitim 3 (--dry-run) -> critic_weights.bin (KCRIT01) + calibration_bins.bin (KCALB01).
    let cr_dir = tmp.join("critic_out");
    let st = Command::new("python3")
        .args([
            "tools/training/train_reward_critic.py",
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            cr_dir.to_str().unwrap(),
            "--dry-run",
        ])
        .status()
        .expect("spawn train_reward_critic.py");
    assert!(st.success(), "train_reward_critic.py --dry-run failed");

    // 4) Load ALL FOUR Python-produced binaries into Rust (KEMB1024 -> KHNSW, KWMST01, KCRIT01, KCALB01)!
    let hnsw_idx = kartol_core::cognition::HnswInt8Index::build_from_kemb1024(
        &emb_dir.join("embeddings_1024d_int8.bin"),
        42,
        None,
        |_, _| {},
    )
    .expect("Rust must build HnswInt8Index directly from Python-exported KEMB1024");
    assert!(!hnsw_idx.is_empty(), "KEMB1024 HNSW index must be non-empty");
    let khnsw_path = tmp.join("knowledge_1024d.khnsw");
    hnsw_idx.save_atomic(&khnsw_path).expect("save KHNSW");
    let reloaded_hnsw = kartol_core::cognition::HnswInt8Index::load_from_file(&khnsw_path)
        .expect("reload KHNSW");
    assert_eq!(reloaded_hnsw.len(), hnsw_idx.len());

    let mut wm = WorldModel::new(99);
    let mut slabs = SynapseSlabAllocator::new(4_096);
    load_student_weights_bin(&wm_dir.join("student_weights.bin"), &mut wm, &mut slabs)
        .expect("Rust must load Python-exported KWMST01 student_weights.bin");
    let pred = wm.step_and_predict(&[0.25f32; WM_EVENT_DIM], &[0.1f32; WM_ACTION_DIM]);
    assert!(pred.iter().all(|v| v.is_finite()));
    assert!(slabs.alive_count > 0, "sparse synapse packets must populate slabs");

    let critic = load_critic_weights_bin(&cr_dir.join("critic_weights.bin"))
        .expect("Rust must load Python-exported KCRIT01 critic_weights.bin");
    let q_vals = critic.predict_action_values(&[0.1f32; 512]);
    assert!(q_vals.iter().all(|v| v.is_finite()));

    let calib = load_calibration_bins_bin(&cr_dir.join("calibration_bins.bin"))
        .expect("Rust must load Python-exported KCALB01 calibration_bins.bin");
    let p_lo = calib.calibrate(0.1);
    let p_hi = calib.calibrate(0.9);
    assert!(
        (0.0..=1.0).contains(&p_lo) && (0.0..=1.0).contains(&p_hi) && p_hi >= p_lo,
        "calibrated probabilities must be monotonic in [0, 1] (lo={p_lo}, hi={p_hi})"
    );

    let _ = fs::remove_dir_all(&tmp);
    println!("Python->Rust A100 binary cross-parity OK (KWMST01 + KCRIT01 + KCALB01)");
}
