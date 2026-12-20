//! Phase 8 — Step 3B category-B ablation gate (offline, no `llama-server`).
//!
//! Implements the finalized 4-group (`G0`–`G3`) × 3-phase deterministic
//! ablation protocol over the Phase 8 Step 3A sleep-replay consolidation
//! path (`consolidate_replay_into_rules`), across multiple seeds:
//!
//! - **Phase 1 (Learn Task A):** external `A1 -> A2` observations
//!   (`obs_count = 5`, `success_count = 3` → Laplace base `4/7 ≈ 0.571`) plus
//!   corroborating high-confidence episodic traces (`reward = 0.70`,
//!   `source_conf_q8 = 220`, distinct `t_us`).
//! - **Phase 2 (Noise + Task B interference):** a one-shot high-dopamine
//!   noise trace `N1 -> N2` (`reward = 0.50`, single trace only), an
//!   externally `Refuted` rule `R1 -> R2`, and competing `B1 -> B2` traces.
//! - **Phase 3 (Quiet window, `quiet_windows >= REPLAY_MIN_QUIET_WINDOWS`):**
//!   - `G0 (Control)`: replay OFF.
//!   - `G1 (Naive)`: `rules.record_outcome` for every trace with
//!     `reward > REPLAY_MIN_DOPAMINE` — no locks; demonstrates the
//!     confabulation risk from one-shot noise.
//!   - `G2 (Guarded)`: `consolidate_replay_into_rules` with all four locks
//!     active, bounded by `MAX_REPLAY_PER_WINDOW`.
//!   - `G3 (Sham)`: same call/budget as `G2`, but operating on a
//!     seed-shuffled dummy remap of the node ids (non-matching indices).
//!
//! Plus a zero-heap / L4 timing gate on `consolidate_replay_into_rules`
//! (per-call p99 < 1000 µs, zero allocations on the measuring thread).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use kartol_core::cognition::{RuleProvenance, RuleStatus, RuleTable, TransitionRule};
use kartol_core::dmn::episodic_replay::{
    consolidate_replay_into_rules, EpisodicBuffer, EpisodicTrace, MAX_REPLAY_PER_WINDOW,
    REPLAY_MIN_DOPAMINE, REPLAY_MIN_QUIET_WINDOWS,
};

// ---------------------------------------------------------------------------
// Per-thread counting global allocator (same pattern as phase8_workspace):
// proves the consolidation path is zero-heap on the measuring thread.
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
// Deterministic scenario substrate.
// ---------------------------------------------------------------------------

/// Feature ids used by the 3-phase scenario.
const A1: u32 = 10;
const A2: u32 = 11;
const N1: u32 = 20;
const N2: u32 = 21;
const R1: u32 = 30;
const R2: u32 = 31;
const B1: u32 = 40;
const B2: u32 = 41;
/// Dummy region for the G3 sham remap (never collides with real ids).
const DUMMY_BASE: u32 = 1000;

const SEEDS: [u64; 3] = [0x5EED_0001, 0x5EED_0002, 0x5EED_0003];

/// Minimal deterministic splitmix64 PRNG (no external crates in tests).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    /// Control — replay OFF.
    G0Control,
    /// Naive — unguarded `record_outcome` for every rewarding trace.
    G1Naive,
    /// Guarded — full four-lock consolidation path.
    G2Guarded,
    /// Sham — same call/budget as G2 on shuffled non-matching dummy indices.
    G3Sham,
}

fn make_trace(t_us: u64, a: u32, b: u32, reward: f32) -> EpisodicTrace {
    let mut tr = EpisodicTrace::new(t_us, reward);
    tr.push_node(a);
    tr.push_node(b);
    tr.source_conf_q8 = 220;
    tr
}

/// Builds the shared 3-phase scenario state for one seed: the episodic buffer
/// plus the rule table already carrying Phase 1 external evidence and the
/// Phase 2 externally-refuted rule. Returns `(buffer, rules, now_us)`.
fn build_scenario(seed: u64) -> (EpisodicBuffer, RuleTable, u64) {
    let mut rng = Rng(seed);
    let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut rules = RuleTable::new();

    // Phase 1 (Learn Task A): external A1 -> A2 observations, obs = 5,
    // success = 3 → pure Laplace base (3+1)/(5+2) = 4/7 ≈ 0.571, leaving
    // headroom under the 0.70 replay ceiling for measurable G2 lift.
    let outcomes = [true, false, true, true, false];
    for (i, &m) in outcomes.iter().enumerate() {
        rules.record_outcome(A1 as u16, A2 as u16, m, 1_000 + i as u64);
    }
    // Corroborating high-confidence traces (distinct t_us, reward 0.70).
    let n_a = 3 + rng.below(3); // 3..=5 traces
    for i in 0..n_a {
        let t = 1_000_000 + i * 1_000 + rng.below(999);
        buf.push(make_trace(t, A1, A2, 0.70));
    }

    // Phase 2 (Noise + Task B interference): one-shot high-dopamine noise.
    let t_noise = 10_000_000 + rng.below(1_000);
    buf.push(make_trace(t_noise, N1, N2, 0.50));

    // Externally refuted rule R1 -> R2 (8 failures → conf 1/10 ≤ 0.30).
    for i in 0..8u64 {
        rules.record_outcome(R1 as u16, R2 as u16, false, 20_000_000 + i);
    }
    // Two eligible R1 -> R2 traces so the guarded path actually attempts
    // Lock 3 (refutation) instead of trivially skipping the pair.
    for i in 0..2u64 {
        buf.push(make_trace(30_000_000 + i * 1_000, R1, R2, 0.70));
    }

    // Competing B1 -> B2 transitions (1..=3 distinct traces).
    let n_b = 1 + rng.below(3);
    for i in 0..n_b {
        let t = 40_000_000 + i * 1_000 + rng.below(999);
        buf.push(make_trace(t, B1, B2, 0.70));
    }

    (buf, rules, 50_000_000)
}

/// Fisher–Yates shuffle of the real node ids into the dummy region (G3 sham).
fn shuffle_dummy_map(seed: u64) -> [u32; 8] {
    let mut rng = Rng(seed ^ 0x5A4D_1234_A7E9);
    let mut ids = [A1, A2, N1, N2, R1, R2, B1, B2];
    let n = ids.len();
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        ids.swap(i, j);
    }
    ids
}

fn dummy_id(node: u32, map: &[u32; 8]) -> u32 {
    map.iter().position(|&n| n == node).map_or(node, |i| DUMMY_BASE + i as u32)
}

/// Runs the Phase 3 group treatment and reports the resulting rule states.
struct GroupOutcome {
    task_a: Option<TransitionRule>,
    noise: Option<TransitionRule>,
    refuted: Option<TransitionRule>,
    /// Number of consolidation operations performed in Phase 3.
    ops: usize,
}

fn find_rule(rules: &RuleTable, pre: u16, post: u16) -> Option<TransitionRule> {
    for i in 0..rules.len {
        if rules.rules[i].pre_feature == pre && rules.rules[i].post_feature == post {
            return Some(rules.rules[i]);
        }
    }
    None
}

fn run_group(group: Group, seed: u64) -> GroupOutcome {
    let (mut buf, mut rules, now_us) = build_scenario(seed);
    let mut ops = 0usize;
    match group {
        Group::G0Control => {}
        Group::G1Naive => {
            // No locks: every rewarding trace becomes external evidence.
            for i in 0..buf.len() {
                let Some(tr) = buf.get(i) else { continue };
                if tr.reward > REPLAY_MIN_DOPAMINE {
                    if let (Some(a), Some(b)) = (tr.first(), tr.last()) {
                        rules.record_outcome(a as u16, b as u16, true, tr.t_us);
                    }
                }
            }
        }
        Group::G2Guarded => {
            ops = consolidate_replay_into_rules(&mut buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, now_us);
        }
        Group::G3Sham => {
            // Same call and budget as G2, but on shuffled non-matching dummy
            // indices: consolidation runs, yet no real rule gains support.
            let map = shuffle_dummy_map(seed);
            let mut sbuf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
            for i in 0..buf.len() {
                let Some(tr) = buf.get(i) else { continue };
                let mut st = tr;
                for k in 0..st.n_nodes as usize {
                    st.nodes[k] = dummy_id(st.nodes[k], &map);
                }
                sbuf.push(st);
            }
            ops = consolidate_replay_into_rules(&mut sbuf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, now_us);
        }
    }
    GroupOutcome {
        task_a: find_rule(&rules, A1 as u16, A2 as u16),
        noise: find_rule(&rules, N1 as u16, N2 as u16),
        refuted: find_rule(&rules, R1 as u16, R2 as u16),
        ops,
    }
}

// ---------------------------------------------------------------------------
// Gate 1 — the 4-group × 3-phase ablation across all seeds.
// ---------------------------------------------------------------------------

#[test]
fn phase8_g0_g3_replay_ablation_gate() {
    let _guard = test_lock();
    println!("seed | group | taskA_eff | noise_rule | refuted_ok | ops");
    for &seed in SEEDS.iter() {
        let g0 = run_group(Group::G0Control, seed);
        let g1 = run_group(Group::G1Naive, seed);
        let g2 = run_group(Group::G2Guarded, seed);
        let g3 = run_group(Group::G3Sham, seed);

        let eff = |o: &GroupOutcome| o.task_a.map(|r| r.effective_confidence()).unwrap_or(0.0);
        println!(
            "{seed:#010x} | G0 | {:.4} | {:?} | - | {}",
            eff(&g0),
            g0.noise.map(|r| r.effective_confidence()),
            g0.ops
        );
        println!(
            "{seed:#010x} | G1 | {:.4} | {:?} | - | {}",
            eff(&g1),
            g1.noise.map(|r| r.effective_confidence()),
            g1.ops
        );
        println!(
            "{seed:#010x} | G2 | {:.4} | {:?} | {} | {}",
            eff(&g2),
            g2.noise.map(|r| r.effective_confidence()),
            g2.refuted
                .map(|r| r.status == RuleStatus::Refuted && r.effective_confidence() == 0.0)
                .unwrap_or(false),
            g2.ops
        );
        println!(
            "{seed:#010x} | G3 | {:.4} | {:?} | - | {}",
            eff(&g3),
            g3.noise.map(|r| r.effective_confidence()),
            g3.ops
        );

        // G1 (naive) must confabulate from the one-shot noise N1 -> N2:
        // this proves the unguarded risk is real.
        let noise = g1.noise.expect("G1 naive path must create the noise rule N1->N2");
        assert!(
            noise.success_count >= 1,
            "G1 confabulation must be driven by the single noise trace: {noise:?}"
        );

        // G2 (guarded): zero confabulation — N1 -> N2 either absent, or below
        // the ceiling and never Verified.
        if let Some(n) = g2.noise {
            assert!(
                n.effective_confidence() < 0.70 && n.status != RuleStatus::Verified,
                "G2 must not confabulate from one-shot noise: {n:?}"
            );
        }

        // G2: zero Refuted violations — R1 -> R2 stays Refuted at 0.0 and
        // replay never touched its (already zero) support.
        let r = g2.refuted.expect("R1->R2 rule must exist after Phase 2");
        assert_eq!(r.status, RuleStatus::Refuted, "refuted rule must stay Refuted");
        assert_eq!(r.effective_confidence(), 0.0, "refuted effective confidence must be 0.0");
        assert_eq!(r.replay_support, 0, "refuted rule must never gain replay support");

        // G2 budget: bounded by MAX_REPLAY_PER_WINDOW.
        assert!(
            g2.ops <= MAX_REPLAY_PER_WINDOW,
            "G2 ops {} must respect MAX_REPLAY_PER_WINDOW = {MAX_REPLAY_PER_WINDOW}",
            g2.ops
        );

        // Task A lift: guarded replay raises effective confidence strictly
        // above both control and sham, under the 0.70 ceiling.
        let ta0 = g0.task_a.expect("Task A rule must exist (G0)");
        let ta2 = g2.task_a.expect("Task A rule must exist (G2)");
        let ta3 = g3.task_a.expect("Task A rule must exist (G3)");
        assert!((ta0.confidence() - 4.0 / 7.0).abs() < 1e-6, "Phase 1 base must be 4/7: {ta0:?}");
        assert!(
            ta2.effective_confidence() > ta0.effective_confidence(),
            "G2 Task A ({}) must exceed G0 ({})",
            ta2.effective_confidence(),
            ta0.effective_confidence()
        );
        assert!(
            ta2.effective_confidence() > ta3.effective_confidence(),
            "G2 Task A ({}) must exceed G3 sham ({})",
            ta2.effective_confidence(),
            ta3.effective_confidence()
        );
        assert!(ta2.effective_confidence() <= 0.70, "replay ceiling 0.70 must hold");

        // Lock 4: external evidence and provenance stay honest.
        assert_eq!(ta2.obs_count, 5, "replay must not mutate obs_count");
        assert_eq!(ta2.success_count, 3, "replay must not mutate success_count");
        assert!(ta2.replay_support >= 1, "G2 Task A must carry replay support");
        assert_eq!(ta2.provenance, RuleProvenance::Hybrid, "external + replay => Hybrid");
        // G0/G3 receive no replay support at all.
        assert_eq!(ta0.replay_support, 0);
        assert_eq!(ta3.replay_support, 0);
    }
}

// ---------------------------------------------------------------------------
// Gate 2 — zero-heap + L4 timing on consolidate_replay_into_rules.
// ---------------------------------------------------------------------------

fn reset_replay_counts(buf: &mut EpisodicBuffer) {
    for i in 0..buf.len() {
        if let Some(tr) = buf.get_mut(i) {
            tr.replay_count = 0;
        }
    }
}

#[test]
fn consolidate_replay_zero_heap_and_p99_under_1ms() {
    let _guard = test_lock();

    // Full-scale buffer built OUTSIDE the measured region (construction-time
    // allocation only, mirroring the pre-allocated hot-loop substrate).
    let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut rng = Rng(0xC0FF_EE01);
    for i in 0..2_048u64 {
        // Distinct t_us: stride 1000 with jitter < 999 guarantees uniqueness.
        let t = 1_000_000 + i * 1_000 + rng.below(999);
        buf.push(make_trace(t, A1, A2, 0.70));
    }
    // Blocked paths still exercised on every call: one-shot noise (Lock 2)
    // and the externally refuted pair (Lock 3).
    buf.push(make_trace(9_000_000_000, N1, N2, 0.50));
    buf.push(make_trace(9_100_000_000, R1, R2, 0.70));
    buf.push(make_trace(9_200_000_000, R1, R2, 0.70));
    let mut rules = RuleTable::new();
    for i in 0..8u64 {
        rules.record_outcome(R1 as u16, R2 as u16, false, i);
    }

    // Warm-up: flush one-time lazy init so the measured loop sees a quiet
    // allocator; also settles the rule table (no growth during measurement).
    for k in 0..16u64 {
        consolidate_replay_into_rules(&mut buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, k);
        reset_replay_counts(&mut buf);
    }

    const N: usize = 64;
    let mut us = [0f64; N];
    let heap_before = thread_alloc_count();
    for k in 0..N {
        let t0 = Instant::now();
        let n = consolidate_replay_into_rules(
            std::hint::black_box(&mut buf),
            std::hint::black_box(&mut rules),
            REPLAY_MIN_QUIET_WINDOWS,
            9_500_000_000 + k as u64,
        );
        us[k] = t0.elapsed().as_secs_f64() * 1.0e6;
        std::hint::black_box(n);
        reset_replay_counts(&mut buf);
    }
    let heap_during = thread_alloc_count();
    assert_eq!(
        heap_during, heap_before,
        "consolidate_replay_into_rules must be zero-heap"
    );

    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99_us = us[(N * 99) / 100];
    assert!(p99_us < 1_000.0, "consolidation p99 {p99_us} µs must stay < 1000 µs");
    println!("consolidate_replay_into_rules: p99 = {p99_us:.2} µs over {N} calls");
}