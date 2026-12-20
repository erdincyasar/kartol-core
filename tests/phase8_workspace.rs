//! Phase 8 — Step 2B workspace tests (offline, zero `llama-server` dependency).
//!
//! Locks the three Step 2B behavioral gates:
//! 1. Channel provenance + WTA competition: simultaneous 4-channel submission
//!    ignites the exact strongest channel with a positive margin, and losing
//!    slots are laterally suppressed.
//! 2. Social priority: a `PeerEntered`-level `Social` salience (1.35) cleanly
//!    beats background `DmnReplay` salience (0.24).
//! 3. Experimental `AgentCapabilityModel` behavioral gate (L3/L4): a 200-step
//!    deterministic multi-action regime with a mid-run shift tracks changing
//!    success rates, keeps `mean_error` below 0.20 in both regimes, allocates
//!    zero heap per step, and holds per-step p99 < 1000 µs.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use kartol_core::cognition::{
    AgentCapabilityModel, SpikingGlobalWorkspace, WorkspaceChannel,
};

// ---------------------------------------------------------------------------
// Per-thread counting global allocator: proves the capability-model loop is
// zero-heap *on the measuring thread*, immune to harness-thread noise.
// Const-initialized, non-Drop thread-locals: no lazy init, no destructor,
// hence safe to touch from inside `GlobalAlloc`.
// ---------------------------------------------------------------------------

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn thread_alloc_count() -> usize {
    THREAD_ALLOCS.with(|c| c.get())
}

/// Serializes the tests in this file so allocator deltas and timings are not
/// polluted by concurrent test threads.
fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Gate 1 — channel provenance + WTA competition.
// ---------------------------------------------------------------------------

#[test]
fn workspace_channel_provenance_and_wta_competition() {
    let _guard = test_lock();
    let mut ws = SpikingGlobalWorkspace::new();

    // Provenance: each channel maps to its own slot and identity string.
    assert_eq!(WorkspaceChannel::Social.as_str(), "social");
    assert_eq!(WorkspaceChannel::EpistemicTransition.as_str(), "epistemic_transition");
    assert_eq!(WorkspaceChannel::OmissionSweep.as_str(), "omission_sweep");
    assert_eq!(WorkspaceChannel::DmnReplay.as_str(), "dmn_replay");

    // Simultaneous submission across all 4 channels.
    ws.submit(WorkspaceChannel::Social, 0.5);
    ws.submit(WorkspaceChannel::EpistemicTransition, 1.3);
    ws.submit(WorkspaceChannel::OmissionSweep, 0.9);
    ws.submit(WorkspaceChannel::DmnReplay, 0.2);

    let focus = ws.compete_and_broadcast();

    // Exact winning channel provenance.
    assert_eq!(focus.winner, WorkspaceChannel::EpistemicTransition);
    assert!(focus.active, "salience 1.3 must clear the ignition threshold");
    assert!((focus.salience - 1.3).abs() < 1e-6);
    // Positive margin: winner minus second place (0.9).
    assert!(focus.margin > 0.0);
    assert!((focus.margin - 0.4).abs() < 1e-6);

    // Lateral suppression of losing slots (inhibition 0.35, decay 0.90):
    // winner keeps 1.3 * 0.90; losers get s * 0.65 * 0.90 = s * 0.585.
    let slots = ws.slots();
    assert!((slots[1] - 1.3 * 0.90).abs() < 1e-6, "winner not suppressed");
    assert!(
        (slots[0] - 0.5 * 0.585).abs() < 1e-6,
        "Social slot must be laterally suppressed"
    );
    assert!(
        (slots[2] - 0.9 * 0.585).abs() < 1e-6,
        "OmissionSweep slot must be laterally suppressed"
    );
    assert!(
        (slots[3] - 0.2 * 0.585).abs() < 1e-6,
        "DmnReplay slot must be laterally suppressed"
    );
    // Every losing slot ends strictly below the winner slot.
    for &loser in [slots[0], slots[2], slots[3]].iter() {
        assert!(loser < slots[1]);
    }
    assert_eq!(ws.last_focus().winner, WorkspaceChannel::EpistemicTransition);

    // Provenance round-trip: a lone submission wins on its own channel.
    ws.clear();
    ws.submit(WorkspaceChannel::DmnReplay, 0.5);
    let focus = ws.compete_and_broadcast();
    assert_eq!(focus.winner, WorkspaceChannel::DmnReplay);
}

// ---------------------------------------------------------------------------
// Gate 2 — social priority over weak background replay.
// ---------------------------------------------------------------------------

#[test]
fn workspace_social_priority_beats_weak_dmn_replay() {
    let _guard = test_lock();
    let mut ws = SpikingGlobalWorkspace::new();

    // PeerEntered-level social initiative vs background DMN replay salience.
    ws.submit(WorkspaceChannel::Social, 1.35);
    ws.submit(WorkspaceChannel::DmnReplay, 0.24);

    let focus = ws.compete_and_broadcast();
    assert_eq!(focus.winner, WorkspaceChannel::Social);
    assert!(focus.active);
    assert!((focus.salience - 1.35).abs() < 1e-6);
    assert!((focus.margin - 1.11).abs() < 1e-6, "margin = 1.35 - 0.24");

    let slots = ws.slots();
    // Social keeps dominance: 1.35 * 0.90 = 1.215.
    assert!((slots[0] - 1.35 * 0.90).abs() < 1e-6);
    // Weak replay is suppressed and decays far below: 0.24 * 0.585.
    assert!((slots[3] - 0.24 * 0.585).abs() < 1e-6);
    assert!(slots[3] < slots[0]);
}

// ---------------------------------------------------------------------------
// Gate 3 — experimental AgentCapabilityModel behavioral gate (L3/L4).
// ---------------------------------------------------------------------------

#[test]
fn agent_capability_model_behavioral_gate_l3() {
    let _guard = test_lock();
    let mut model = AgentCapabilityModel::new();

    // 200 deterministic steps over 4 action slots (action = step % 4).
    // Regime A (steps 0..99): per-slot outcome success rates [1.0, 0.0, 1.0, 0.0].
    // Regime B (steps 100..199): rates fully inverted [0.0, 1.0, 0.0, 1.0].
    let rates_a = [1.0f32, 0.0, 1.0, 0.0];

    // Warm-up pass: flush any one-time std lazy initialization so the measured
    // loop below sees a perfectly quiet allocator.
    {
        let mut warm = AgentCapabilityModel::new();
        for step in 0..200usize {
            let slot = step % 4;
            let rate = if step < 100 { rates_a[slot] } else { 1.0 - rates_a[slot] };
            warm.observe_outcome(slot, rate);
            std::hint::black_box(&warm);
        }
    }

    let mut step_us = [0f64; 200];
    let mut mean_error_a = 0.0f32;
    let mut pred_a = [0.0f32; 4];
    let mut pred_mid = [0.0f32; 4];

    let heap_before = thread_alloc_count();
    for step in 0..200usize {
        let t0 = Instant::now();
        let slot = step % 4;
        let rate = if step < 100 {
            rates_a[slot]
        } else {
            1.0 - rates_a[slot]
        };
        // Deterministic outcome: rate 1.0 always succeeds, 0.0 never does.
        let _trial_error = model.observe_outcome(slot, rate);

        if step == 99 {
            mean_error_a = model.mean_error();
            for i in 0..4 {
                pred_a[i] = model.predict_success(i);
            }
        }
        if step == 124 {
            for i in 0..4 {
                pred_mid[i] = model.predict_success(i);
            }
        }
        step_us[step] = t0.elapsed().as_secs_f64() * 1.0e6;
    }
    let heap_during = thread_alloc_count();
    assert_eq!(
        heap_during, heap_before,
        "capability-model loop must be zero-heap"
    );

    // L4: per-step duration p99 well below 1000 µs.
    step_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99_us = step_us[(200 * 99) / 100];
    assert!(p99_us < 1000.0, "per-step p99 {} µs must stay < 1000 µs", p99_us);

    // Regime A tracking (after 25 observations/slot): predictions converge to
    // the true per-slot success rates.
    assert!(pred_a[0] > 0.95 && pred_a[2] > 0.95, "slot 0/2 must learn rate 1.0: {pred_a:?}");
    assert!(pred_a[1] < 0.05 && pred_a[3] < 0.05, "slot 1/3 must learn rate 0.0: {pred_a:?}");
    // Behavioral gate: mean action-outcome error below 0.20 in regime A.
    assert!(mean_error_a < 0.20, "regime A mean_error {mean_error_a} must be < 0.20");

    // Mid-run regime-shift responsiveness: 24 steps after the flip at step
    // 100 the inverted rates are already tracking.
    assert!(pred_mid[0] < 0.5 && pred_mid[1] > 0.5, "regime shift must reverse predictions mid-run: {pred_mid:?}");

    // Regime B fully tracked after convergence.
    assert!(model.predict_success(0) < 0.05 && model.predict_success(2) < 0.05);
    assert!(model.predict_success(1) > 0.95 && model.predict_success(3) > 0.95);
    // Behavioral gate: mean action-outcome error below 0.20 in regime B too.
    assert!(model.mean_error() < 0.20, "regime B mean_error {} must be < 0.20", model.mean_error());
}