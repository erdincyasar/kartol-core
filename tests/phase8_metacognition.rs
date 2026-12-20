//! Phase 8 — Step 4B metacognition tests (offline, zero `llama-server` dependency).
//!
//! Locks the three Step 4B behavioral gates:
//! 1. Calibration accuracy (L1): the monitor's fixed-bin ECE cleanly separates
//!    a calibrated predictor (conf ≈ 0.5 with fair outcomes) from an
//!    overconfident one (conf 0.95 vs actual 0.10).
//! 2. Zero heap + latency (L3/L4): a 1000-step `observe_prediction` +
//!    `observe_action_outcome` + `calibration_state` loop allocates zero heap
//!    on the measuring thread and holds per-step p99 < 1000 µs.
//! 3. Label contract: `WorkspaceChannel::as_str` and the formatted
//!    calibration/state tags stay strictly neutral — zero `SELF_*` labels.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use kartol_core::cognition::{MetacognitiveMonitor, WorkspaceChannel};

// ---------------------------------------------------------------------------
// Per-thread counting global allocator: proves the metacognitive loop is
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
// Gate 1 — calibration accuracy distinguishes calibrated vs overconfident.
// ---------------------------------------------------------------------------

#[test]
fn metacognitive_calibration_distinguishes_calibrated_vs_overconfident() {
    let _guard = test_lock();

    // Calibrated predictor: conf 0.5 against a fair coin (deterministic
    // alternation), all inside the [0.4..0.6) bin -> avg_conf ≈ avg_acc.
    let mut calibrated = MetacognitiveMonitor::new();
    for i in 0..100 {
        let outcome = if i % 2 == 0 { 0.0 } else { 1.0 };
        calibrated.observe_prediction(0.5, outcome);
    }
    let cal_state = calibrated.calibration_state();
    assert_eq!(cal_state.samples, 100);
    assert!(
        cal_state.ece < 0.01,
        "calibrated ECE {} must stay near zero",
        cal_state.ece
    );

    // Overconfident predictor: always conf 0.95 while the actual outcome is
    // 0.10 -> single bin with |avg_conf - avg_acc| = 0.85.
    let mut overconfident = MetacognitiveMonitor::new();
    for _ in 0..100 {
        overconfident.observe_prediction(0.95, 0.10);
    }
    let oc_state = overconfident.calibration_state();
    assert_eq!(oc_state.samples, 100);
    assert!(
        oc_state.ece > 0.70,
        "overconfident ECE {} must be high",
        oc_state.ece
    );

    // The monitor cleanly separates the two regimes.
    assert!(
        oc_state.ece > 50.0 * cal_state.ece,
        "ECE separation violated: calibrated {} vs overconfident {}",
        cal_state.ece,
        oc_state.ece
    );
    // Brier score reflects the same ordering ((0.95-0.10)^2 = 0.7225 vs 0.25).
    assert!(oc_state.brier_ema > cal_state.brier_ema);
}

// ---------------------------------------------------------------------------
// Gate 2 — zero heap and p99 latency (L3/L4).
// ---------------------------------------------------------------------------

#[test]
fn metacognitive_monitor_zero_heap_and_p99_under_1ms() {
    let _guard = test_lock();

    // Warm-up pass: flush any one-time std lazy initialization so the measured
    // loop below sees a perfectly quiet allocator.
    {
        let mut warm = MetacognitiveMonitor::new();
        for step in 0..1000usize {
            let conf = 0.5;
            let outcome = if step % 3 == 0 { 0.0 } else { 1.0 };
            warm.observe_prediction(conf, outcome);
            warm.observe_action_outcome(step % 4, outcome);
            std::hint::black_box(warm.calibration_state());
        }
    }

    let mut step_us = [0f64; 1000];
    let mut monitor = MetacognitiveMonitor::new();

    let heap_before = thread_alloc_count();
    for step in 0..1000usize {
        let t0 = Instant::now();
        let conf = 0.5;
        let outcome = if step % 3 == 0 { 0.0 } else { 1.0 };
        // Full observational hot path: prediction calibration, action-outcome
        // tracking, and the O(5) calibration snapshot.
        monitor.observe_prediction(conf, outcome);
        monitor.observe_action_outcome(step % 4, outcome);
        let snap = std::hint::black_box(monitor.calibration_state());
        std::hint::black_box(&snap);
        step_us[step] = t0.elapsed().as_secs_f64() * 1.0e6;
    }
    let heap_during = thread_alloc_count();
    assert_eq!(heap_during, heap_before, "metacognitive loop must be zero-heap");

    // L4: per-step duration p99 well below 1000 µs.
    step_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99_us = step_us[(1000 * 99) / 100];
    assert!(p99_us < 1000.0, "per-step p99 {} µs must stay < 1000 µs", p99_us);

    // The loop actually accumulated observations (not optimized away).
    let state = monitor.calibration_state();
    assert_eq!(state.samples, 1000);
    assert!(state.ece <= 1.0 && state.brier_ema <= 1.0);
}

// ---------------------------------------------------------------------------
// Gate 3 — label contract: zero `SELF_*` labels anywhere in state tags.
// ---------------------------------------------------------------------------

#[test]
fn phase8_label_contract_has_no_self_prefix() {
    let _guard = test_lock();

    // Every workspace channel identity string stays strictly neutral.
    for channel in [
        WorkspaceChannel::Social,
        WorkspaceChannel::EpistemicTransition,
        WorkspaceChannel::OmissionSweep,
        WorkspaceChannel::DmnReplay,
    ] {
        let label = channel.as_str();
        assert!(
            !label.contains("SELF_") && !label.contains("self_"),
            "workspace channel label '{}' must not carry a self prefix",
            label
        );
    }

    // Formatted calibration/state tags (the exact strings the daemon appends
    // to telemetry and JSONL) stay strictly neutral too.
    let mut monitor = MetacognitiveMonitor::new();
    monitor.observe_prediction(0.5, 1.0);
    monitor.observe_action_outcome(0, 1.0);
    let state = monitor.calibration_state();

    let tags = format!(
        "CALIBRATION_STATE=ece:{:.2}/brier:{:.2}/n:{},ACTION_OUTCOME_ERROR={:.2}|{:?}",
        state.ece, state.brier_ema, state.samples, state.action_outcome_error, state
    );
    assert!(
        !tags.contains("SELF_") && !tags.contains("self_"),
        "telemetry tags must not carry a self prefix: {}",
        tags
    );
}