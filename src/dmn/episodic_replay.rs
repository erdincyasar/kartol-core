//! DMN episodic replay: a fixed-capacity ring buffer of episodic traces and
//! an associative replay step that merges past events sharing common
//! intermediate nodes into an associative hypothesis vector.
//!
//! Phase 8 Step 3A adds the four-lock sleep-replay consolidation path
//! (`consolidate_replay_into_rules`) that feeds replay support into the
//! CLARION RER `RuleTable` without ever mutating external evidence.

use crate::arena::neuron_arena::NeuronArena;
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::epistemic_bridge::{FeatureChunker, RuleTable};

/// Maximum nodes recorded per episode.
pub const TRACE_NODES: usize = 8;
/// Maximum links produced per replay step (fixed, no allocation).
pub const MAX_LINKS: usize = 64;

/// Phase 8 Step 3A — minimum trace reward (dopamine) to be replay-eligible.
pub const REPLAY_MIN_DOPAMINE: f32 = 0.35;
/// Phase 8 Step 3A — minimum source confidence in Q8 (~0.60) to be
/// replay-eligible.
pub const REPLAY_MIN_SOURCE_CONF_Q8: u8 = 153;
/// Phase 8 Step 3A — minimum number of quiet windows before consolidation.
pub const REPLAY_MIN_QUIET_WINDOWS: u32 = 2;
/// Phase 8 Step 3A — maximum consolidated pairs per consolidation window.
pub const MAX_REPLAY_PER_WINDOW: usize = 2;
/// Phase 18 Step 3C — capacity of the prioritized sleep-replay index
/// buffer. The daemon pre-allocates one fixed `Vec<usize>` of this size
/// once and reuses it for every consolidation window (zero heap in the
/// replay hot path).
pub const REPLAY_PAIR_BUFFER: usize = 1024;

/// One episodic trace: an ordered node sequence with an optional reward.
#[derive(Clone, Copy, Debug)]
pub struct EpisodicTrace {
    pub t_us: u64,
    pub nodes: [u32; TRACE_NODES],
    pub n_nodes: u8,
    pub reward: f32,
    /// Phase 8 Step 3A — source confidence in Q8 (~0.80 when built via
    /// `new`); replay-eligible only at or above `REPLAY_MIN_SOURCE_CONF_Q8`.
    pub source_conf_q8: u8,
    /// Phase 8 Step 3A — number of consolidation windows that already
    /// consumed this trace (Lock 1: never re-consolidate).
    pub replay_count: u8,
    /// Phase 18 Step 3C — novelty score of the episode (0.0 = fully
    /// familiar). Feeds [`replay_priority`]; runtime-only, NOT part of the
    /// KRTLCHK binary layout (restored traces start at 0.0).
    pub novelty: f32,
    /// Phase 18 Step 3C — prediction error observed during the episode.
    /// Runtime-only; NOT part of the KRTLCHK binary layout.
    pub prediction_error: f32,
    /// Phase 18 Step 3C — aggregate synaptic importance `F_ij` gathered
    /// along the episode's node chain. Runtime-only; NOT part of the
    /// KRTLCHK binary layout.
    pub importance: f32,
    /// Phase 18 Step 3C — correction signal (how much the episode forced a
    /// belief revision). Runtime-only; NOT part of the KRTLCHK binary layout.
    pub correction: f32,
}

impl EpisodicTrace {
    pub fn new(t_us: u64, reward: f32) -> Self {
        EpisodicTrace {
            t_us,
            nodes: [0; TRACE_NODES],
            n_nodes: 0,
            reward,
            source_conf_q8: 204,
            replay_count: 0,
            // Phase 18 Step 3C: prioritized-replay signals start neutral.
            novelty: 0.0,
            prediction_error: 0.0,
            importance: 0.0,
            correction: 0.0,
        }
    }

    #[inline]
    pub fn push_node(&mut self, node: u32) {
        if (self.n_nodes as usize) < TRACE_NODES {
            self.nodes[self.n_nodes as usize] = node;
            self.n_nodes += 1;
        }
    }

    #[inline]
    pub fn first(&self) -> Option<u32> {
        (self.n_nodes > 0).then_some(self.nodes[0])
    }

    #[inline]
    pub fn last(&self) -> Option<u32> {
        // NOTE: `then_some` evaluates its argument eagerly — with n_nodes == 0
        // the `n_nodes - 1` would wrap to 255 in release mode and index OOB.
        // Use the lazy `then` so the index expression is only evaluated when
        // the trace is non-empty.
        (self.n_nodes > 0).then(|| self.nodes[(self.n_nodes - 1) as usize])
    }
}

/// Fixed-capacity ring buffer. Pre-allocated at construction; `push` overwrites
/// the oldest slot when full (zero heap allocation afterwards).
pub struct RingBuffer<T, const N: usize> {
    buf: Vec<T>,
    len: usize,
    head: usize,
}

impl<T: Copy, const N: usize> RingBuffer<T, N> {
    pub fn new(fill: T) -> Self {
        RingBuffer {
            buf: vec![fill; N],
            len: 0,
            head: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if self.len < N {
            self.buf[self.len] = item;
            self.len += 1;
        } else {
            self.buf[self.head] = item;
            self.head = (self.head + 1) % N;
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Logical index (0 = oldest when full).
    #[inline]
    pub fn get(&self, i: usize) -> Option<T> {
        if i >= self.len {
            return None;
        }
        let phys = if self.len < N {
            i
        } else {
            (self.head + i) % N
        };
        Some(self.buf[phys])
    }

    /// Mutable logical index (0 = oldest when full). Zero heap allocation.
    #[inline]
    pub fn get_mut(&mut self, i: usize) -> Option<&mut T> {
        if i >= self.len {
            return None;
        }
        let phys = if self.len < N {
            i
        } else {
            (self.head + i) % N
        };
        Some(&mut self.buf[phys])
    }
}

impl RingBuffer<EpisodicTrace, 4096> {
    /// Phase 16 Step 1B — when a feature slot is evicted and reused for a
    /// different feature, the node ID stops meaning the same thing. Clear
    /// every buffered trace that references `fid` as a node so replay never
    /// stitches together episodes from two different features.
    pub fn invalidate_feature_node(&mut self, fid: u16) {
        let target = fid as u32;
        for i in 0..self.len {
            if let Some(tr) = self.get_mut(i) {
                if tr.nodes[..tr.n_nodes as usize].contains(&target) {
                    tr.nodes = [0; TRACE_NODES];
                    tr.n_nodes = 0;
                }
            }
        }
    }

    /// Causal Counterfactual Replay: retroactively raise `correction` on recent
    /// traces inside `window_us` when a delayed refutation or timeout arrives,
    /// so the next sleep-consolidation pass prioritizes reviewing them (zero heap).
    pub fn boost_recent_correction(&mut self, now_us: u64, window_us: u64, delta: f32) -> usize {
        if delta <= 0.0 || self.len == 0 {
            return 0;
        }
        let mut updated = 0usize;
        for i in (0..self.len).rev() {
            if let Some(tr) = self.get_mut(i) {
                if now_us.saturating_sub(tr.t_us) > window_us {
                    break;
                }
                tr.correction = (tr.correction + delta).clamp(0.0, 1.0);
                updated += 1;
            }
        }
        updated
    }
}

/// Causal Counterfactual Replay modulation for one selected trace (zero heap).
///
/// Returns `(weight_scale, counterfactual_regret)`:
/// - `weight_scale` in `[0.35, 1.0]`: dampens blind reinforcement of traces
///   carrying high `correction` so mistakes are not over-consolidated.
/// - `counterfactual_regret` in `[0.0, 1.0]`: non-zero when `correction` or
///   `prediction_error` signals that an alternative exploratory policy should
///   gain counterfactual credit during sleep replay.
#[inline]
pub fn counterfactual_replay_credit(tr: &EpisodicTrace) -> (f32, f32) {
    let corr = tr.correction.clamp(0.0, 1.0);
    let pe = tr.prediction_error.clamp(0.0, 1.0);
    let weight_scale = (1.0 - 0.65 * corr).clamp(0.35, 1.0);
    let regret = (0.60 * corr + 0.40 * pe).clamp(0.0, 1.0);
    (weight_scale, regret)
}

/// Pure zero-heap computation of the 4 prioritized-replay signals for a live
/// `EpisodicTrace`: `(novelty, prediction_error, importance, correction)`.
#[inline]
pub fn compute_trace_priority_signals(
    surprise_z: f32,
    pred_err: f32,
    importance_sum: f32,
    importance_cnt: usize,
    action_outcome_err: f32,
    violated: bool,
) -> (f32, f32, f32, f32) {
    let novelty = (surprise_z.abs() / 5.0).clamp(0.0, 1.0);
    let prediction_error = pred_err.clamp(0.0, 1.0);
    let importance = if importance_cnt > 0 {
        (importance_sum / importance_cnt as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let correction = (action_outcome_err.max(0.0) + if violated { 0.35 } else { 0.0 }).clamp(0.0, 1.0);
    (novelty, prediction_error, importance, correction)
}

/// DMN ring buffer over episodic traces (spec capacity: 4096).
pub type EpisodicBuffer = RingBuffer<EpisodicTrace, 4096>;

/// Phase 18 Step 3C — weighting vector of the prioritized replay score
/// `P(e) = l_novelty*Novelty + l_pe*PE + l_importance*F_ij + l_correction*Correction`.
#[derive(Clone, Copy, Debug)]
pub struct ReplayPriorityWeights {
    pub l_novelty: f32,
    pub l_pe: f32,
    pub l_importance: f32,
    pub l_correction: f32,
}

impl Default for ReplayPriorityWeights {
    fn default() -> Self {
        ReplayPriorityWeights {
            l_novelty: 0.25,
            l_pe: 0.35,
            l_importance: 0.25,
            l_correction: 0.15,
        }
    }
}

/// Phase 18 Step 3C — prioritized replay score of one trace (zero heap).
/// Higher means the trace deserves sleep replay sooner.
#[inline]
pub fn replay_priority(tr: &EpisodicTrace, w: ReplayPriorityWeights) -> f32 {
    w.l_novelty * tr.novelty
        + w.l_pe * tr.prediction_error
        + w.l_importance * tr.importance
        + w.l_correction * tr.correction
}

#[inline]
fn replay_priority_at(buf: &EpisodicBuffer, idx: usize, w: ReplayPriorityWeights) -> f32 {
    match buf.get(idx) {
        Some(tr) => replay_priority(&tr, w),
        None => f32::NEG_INFINITY,
    }
}

/// Phase 18 Step 3C — select the top-priority traces of `buf` for sleep
/// replay (zero heap): writes the logical indices of the `k =
/// min(buf.len(), out_indices.len())` highest-priority traces, in
/// descending priority order, into the caller's fixed slice (capacity
/// [`REPLAY_PAIR_BUFFER`]) and returns `k`. Insertion-sorted top-k over
/// the whole buffer via its `get` accessor; cold path (sleep
/// consolidation), so the O(n*k) scan is acceptable and no allocation ever
/// happens.
pub fn select_top_priority_traces(
    buf: &EpisodicBuffer,
    w: ReplayPriorityWeights,
    out_indices: &mut [usize],
) -> usize {
    let k = out_indices.len().min(buf.len());
    if k == 0 {
        return 0;
    }
    let total = buf.len();
    for c in 0..total {
        let p = replay_priority_at(buf, c, w);
        // Ranked candidates held in out_indices[0..r] before this insert.
        let r = c.min(k);
        // Insertion point for `c` among the already-ranked candidates.
        let mut j = r;
        while j > 0 && replay_priority_at(buf, out_indices[j - 1], w) < p {
            j -= 1;
        }
        if j == r && r == k {
            // Candidate is lower priority than the entire ranked list:
            // evict it without touching the slice.
            continue;
        }
        // Shift candidates at j..r one slot right; when the slice is full
        // (r == k) the write to slot k is skipped, evicting the
        // lowest-priority candidate.
        let mut t = r;
        while t > j {
            if t < k {
                out_indices[t] = out_indices[t - 1];
            }
            t -= 1;
        }
        out_indices[j] = c;
    }
    k
}

/// Phase 18 Step 3C — sleep-replay learning rate: the online three-factor
/// `eta` scaled by `scale`, clamped to `[0.05, 0.20]` so replay never
/// exceeds a gentle fraction of the online rate (zero heap).
#[inline]
pub fn replay_learning_rate(online_eta: f32, scale: f32) -> f32 {
    scale.clamp(0.05, 0.20) * online_eta
}

/// One associative link produced by a replay step.
#[derive(Clone, Copy, Debug, Default)]
pub struct AssocLink {
    pub from: u32,
    pub to: u32,
    pub strength: f32,
}

/// Phase 11 Step 2A — DMN-guided synaptogenesis: turn high-salience
/// transitive `AssocLink`s discovered during quiet/sleep DMN replay into
/// **real new physical synapses** inside the associative region (anchor
/// range `80..320`) via set-semantics `rewire_synapses` (duplicate
/// `(src, dst)` pairs are never created). Zero heap allocation; returns
/// the number of sprouted bridges (capped at `max_sprouts`).
pub fn apply_dmn_synaptogenesis(
    arena: &NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    chunker: &FeatureChunker,
    links: &[AssocLink],
    n_links: usize,
    max_sprouts: usize,
) -> usize {
    let mut sprouted = 0;
    for i in 0..n_links.min(links.len()) {
        if sprouted >= max_sprouts {
            break;
        }
        if links[i].strength < 0.20 {
            continue;
        }
        // Map the abstract link endpoints onto active associative anchor
        // neurons: prefer the lived FeatureChunker co-activation hash, else
        // a deterministic modulo fallback into the 80..320 anchor range.
        let src = match chunker.get(links[i].from as u16) {
            Some(ch_a) if ch_a.co_count > 0 => {
                80 + ((ch_a.n_a.wrapping_mul(7).wrapping_add(ch_a.n_b)) % 240)
            }
            _ => 80 + (links[i].from % 240),
        };
        let dst = match chunker.get(links[i].to as u16) {
            Some(ch_b) if ch_b.co_count > 0 => {
                80 + ((ch_b.n_b.wrapping_mul(11).wrapping_add(ch_b.n_a)) % 240)
            }
            _ => 80 + (links[i].to % 240),
        };
        if src != dst && arena.is_active(src) && arena.is_active(dst) {
            if slabs.rewire_synapses(src, dst, 0.45, 1_500).is_some() {
                sprouted += 1;
            }
        }
    }
    sprouted
}

/// DMN replay step: merge past events sharing a common intermediate node and
/// fill (a) a fixed `links` array of associative hypotheses and (b) a
/// hypothesis vector `hypo` indexed by neuron id (evidence accumulated on
/// shared intermediate nodes). Returns the number of links written. Zero
/// heap allocation.
pub fn run_dmn_replay_step(
    buf: &EpisodicBuffer,
    links: &mut [AssocLink; MAX_LINKS],
    hypo: &mut [f32],
) -> usize {
    for k in 0..links.len() {
        links[k] = AssocLink::default();
    }
    for j in 0..hypo.len() {
        hypo[j] = 0.0;
    }
    let mut n_links = 0;
    let n = buf.len();
    for i in 0..n {
        let Some(ti) = buf.get(i) else { continue };
        if ti.n_nodes < 2 {
            continue;
        }
        for k in (i + 1)..n {
            if n_links >= MAX_LINKS {
                return n_links;
            }
            let Some(tj) = buf.get(k) else { continue };
            if tj.n_nodes < 2 {
                continue;
            }
            // Common intermediate node check: any non-start node of `ti`
            // matching any non-end node of `tj` bridges `ti.first() -> tj.last()`.
            let shared = (1..ti.n_nodes as usize).any(|a| {
                (0..tj.n_nodes as usize - 1).any(|b| ti.nodes[a] == tj.nodes[b])
            });
            if !shared {
                continue;
            }
            let (Some(from), Some(to)) = (ti.first(), tj.last()) else {
                continue;
            };
            if from == to {
                continue;
            }
            let strength = (ti.reward.abs() + tj.reward.abs() + 0.5)
                / ((ti.t_us.abs_diff(tj.t_us) as f32 / 1_000_000.0) + 1.0);
            links[n_links] = AssocLink { from, to, strength };
            n_links += 1;
            // Hypothesis vector: evidence on every shared intermediate node.
            for a in 1..ti.n_nodes as usize {
                if (0..tj.n_nodes as usize - 1).any(|b| ti.nodes[a] == tj.nodes[b]) {
                    let node = ti.nodes[a] as usize;
                    if node < hypo.len() {
                        hypo[node] += strength;
                    }
                }
            }
        }
    }
    n_links
}
/// Phase 8 Step 3A — sleep-replay consolidation into the CLARION RER
/// `RuleTable`. Zero heap allocation: fixed arrays only, O(n * MAX_CAND)
/// scan over the episodic buffer (cold path, called only from quiet windows).
///
/// Enforces the four finalized Phase 8 locks:
/// - **Lock 1 (Consumed-once):** only traces with `replay_count == 0` are
///   eligible; every consolidated trace has its `replay_count` incremented so
///   it is never re-consolidated.
/// - **Lock 2 (Recurrence):** the exact `(a, b)` transition must appear in at
///   least 2 DISTINCT traces (distinct `t_us`) among eligible traces.
/// - **Lock 3 (Refutation & Contradiction):** delegated to
///   `RuleTable::record_replay_support` — a refuted exact rule or an
///   externally verified rival blocks the tick.
/// - **Lock 4 (Separated Ceiling & No External Mutation):** delegated to
///   `RuleTable::record_replay_support` — `obs_count`, `success_count`, and
///   `RuleStatus::Verified` are never touched; `confidence()` stays pure
///   external Laplace.
pub fn consolidate_replay_into_rules(
    buf: &mut EpisodicBuffer,
    rules: &mut RuleTable,
    quiet_windows: u32,
    now_us: u64,
) -> usize {
    if quiet_windows < REPLAY_MIN_QUIET_WINDOWS {
        return 0;
    }
    // Fixed candidate-pair set (no heap).
    const MAX_CAND: usize = 64;
    let mut pairs: [(u32, u32); MAX_CAND] = [(0, 0); MAX_CAND];
    let mut n_pairs = 0usize;
    let n = buf.len();

    // Collect eligible first -> last transitions (Lock 1 gates).
    for i in 0..n {
        let Some(tr) = buf.get(i) else { continue };
        if tr.replay_count > 0 {
            continue; // Lock 1: already consumed.
        }
        if !(tr.reward > REPLAY_MIN_DOPAMINE) {
            continue;
        }
        if tr.source_conf_q8 < REPLAY_MIN_SOURCE_CONF_Q8 {
            continue;
        }
        let (Some(a), Some(b)) = (tr.first(), tr.last()) else {
            continue;
        };
        if a == b {
            continue;
        }
        if n_pairs < MAX_CAND && !(0..n_pairs).any(|k| pairs[k] == (a, b)) {
            pairs[n_pairs] = (a, b);
            n_pairs += 1;
        }
    }

    let mut consolidated = 0usize;
    for p in 0..n_pairs {
        if consolidated >= MAX_REPLAY_PER_WINDOW {
            break;
        }
        // Lock 2: count DISTINCT timestamps among eligible traces of this pair.
        let mut distinct_t: [u64; 16] = [0; 16];
        let mut n_distinct = 0usize;
        for i in 0..n {
            let Some(tr) = buf.get(i) else { continue };
            if tr.replay_count > 0 {
                continue;
            }
            if !(tr.reward > REPLAY_MIN_DOPAMINE) || tr.source_conf_q8 < REPLAY_MIN_SOURCE_CONF_Q8 {
                continue;
            }
            let (Some(a), Some(b)) = (tr.first(), tr.last()) else {
                continue;
            };
            if a == b || (a, b) != pairs[p] {
                continue;
            }
            if n_distinct < distinct_t.len() && !(0..n_distinct).any(|k| distinct_t[k] == tr.t_us) {
                distinct_t[n_distinct] = tr.t_us;
                n_distinct += 1;
            }
        }
        if n_distinct < 2 {
            continue; // Lock 2: single-shot transition, no recurrence.
        }
        // Locks 3 & 4 enforced inside record_replay_support.
        if !rules.record_replay_support(pairs[p].0 as u16, pairs[p].1 as u16, now_us) {
            continue;
        }
        // Lock 1: consume every eligible trace of this pair.
        for i in 0..n {
            let Some(tr) = buf.get_mut(i) else { continue };
            if tr.replay_count > 0 {
                continue;
            }
            if !(tr.reward > REPLAY_MIN_DOPAMINE) || tr.source_conf_q8 < REPLAY_MIN_SOURCE_CONF_Q8 {
                continue;
            }
            let (Some(a), Some(b)) = (tr.first(), tr.last()) else {
                continue;
            };
            if a == b || (a, b) != pairs[p] {
                continue;
            }
            tr.replay_count = tr.replay_count.saturating_add(1);
        }
        consolidated += 1;
    }
    consolidated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::epistemic_bridge::RuleStatus;

    fn trace(t_us: u64, a: u32, b: u32, reward: f32) -> EpisodicTrace {
        let mut tr = EpisodicTrace::new(t_us, reward);
        tr.push_node(a);
        tr.push_node(b);
        tr
    }

    fn push_eligible(buf: &mut EpisodicBuffer, t_us: u64, a: u32, b: u32) {
        let mut tr = trace(t_us, a, b, 0.9);
        tr.source_conf_q8 = 204;
        buf.push(tr);
    }

    #[test]
    fn consolidation_requires_quiet_windows() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        push_eligible(&mut buf, 100, 1, 2);
        push_eligible(&mut buf, 200, 1, 2);
        let mut rules = RuleTable::new();
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 0, 500), 0);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 1, 500), 0);
        assert_eq!(rules.len, 0);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 1);
        assert_eq!(rules.len, 1);
    }

    #[test]
    fn lock1_low_source_confidence_blocked() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut t1 = trace(100, 1, 2, 0.9);
        t1.source_conf_q8 = REPLAY_MIN_SOURCE_CONF_Q8 - 1;
        let mut t2 = trace(200, 1, 2, 0.9);
        t2.source_conf_q8 = REPLAY_MIN_SOURCE_CONF_Q8 - 1;
        buf.push(t1);
        buf.push(t2);
        let mut rules = RuleTable::new();
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 0);
        assert_eq!(rules.len, 0);
    }

    #[test]
    fn lock1_low_reward_blocked_and_consumed_once() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        buf.push(trace(100, 1, 2, REPLAY_MIN_DOPAMINE)); // not > threshold
        buf.push(trace(200, 1, 2, REPLAY_MIN_DOPAMINE));
        let mut rules = RuleTable::new();
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 0);
        assert_eq!(rules.len, 0);

        // Two distinct eligible traces consolidate once; a third identical
        // trace at the same t_us does not count as recurrence, and consumed
        // traces are never re-consolidated (Lock 1).
        push_eligible(&mut buf, 300, 5, 6);
        push_eligible(&mut buf, 400, 5, 6);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 1);
        assert_eq!(buf.get(2).unwrap().replay_count, 1);
        assert_eq!(buf.get(3).unwrap().replay_count, 1);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 600), 0);
    }

    #[test]
    fn lock2_single_shot_trace_blocked() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        push_eligible(&mut buf, 100, 1, 2); // only one distinct t_us
        let mut rules = RuleTable::new();
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 0);
        assert_eq!(rules.len, 0);
        // Duplicate timestamp is NOT recurrence (same trace, same t_us).
        let mut dup = trace(100, 1, 2, 0.9);
        dup.source_conf_q8 = 204;
        buf.push(dup);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 600), 0);
        assert_eq!(rules.len, 0);
    }

    #[test]
    fn lock3_refuted_rule_untouched() {
        let mut rules = RuleTable::new();
        // Drive rule (1 -> 2) to Refuted via external observations.
        for i in 0..6 {
            rules.record_outcome(1, 2, false, 1_000 + i as u64);
        }
        assert_eq!(rules.rules[0].status, RuleStatus::Refuted);
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        push_eligible(&mut buf, 100, 1, 2);
        push_eligible(&mut buf, 200, 1, 2);
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 500), 0);
        assert_eq!(rules.rules[0].replay_support, 0);
        // Lock 1: blocked traces stay unconsumed (retry next window).
        assert_eq!(buf.get(0).unwrap().replay_count, 0);
    }

    #[test]
    fn lock4_no_external_mutation_and_capped_effective_confidence() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        for i in 0..8 {
            push_eligible(&mut buf, 100 * (i as u64 + 1), 3, 4);
        }
        let mut rules = RuleTable::new();
        // MAX_REPLAY_PER_WINDOW caps consolidation at 2 pairs per call.
        assert_eq!(consolidate_replay_into_rules(&mut buf, &mut rules, 2, 9_000), 1);
        assert_eq!(rules.len, 1);
        let r = &rules.rules[0];
        // Lock 4: external evidence untouched; replay-only provenance.
        assert_eq!(r.obs_count, 0);
        assert_eq!(r.success_count, 0);
        assert_eq!(r.status, RuleStatus::Observational);
        assert_eq!(r.replay_support, 1);
        assert_eq!(r.provenance, crate::cognition::epistemic_bridge::RuleProvenance::ReplayCandidate);
        // Confidence stays pure Laplace ((0+1)/(0+2) = 0.5, never replay-inflated);
        // effective confidence is capped <= 0.70.
        assert!((r.confidence() - 0.5).abs() < 1e-6);
        for s in 0..=6u16 {
            let mut rr = *r;
            rr.replay_support = s;
            assert!(rr.effective_confidence() <= 0.70);
            assert!(rr.effective_confidence() >= rr.confidence());
        }
    }

    #[test]
    fn matched_false_reverts_replay_support_in_o1() {
        let mut rules = RuleTable::new();
        assert!(rules.record_replay_support(1, 2, 100));
        assert_eq!(rules.rules[0].replay_support, 1);
        // External observation matching the replay candidate promotes it.
        rules.record_outcome(1, 2, true, 200);
        assert_eq!(rules.rules[0].provenance, crate::cognition::epistemic_bridge::RuleProvenance::Hybrid);
        assert_eq!(rules.rules[0].replay_support, 1);
        // First contradicting external observation reverts support to 0 (O(1)).
        rules.record_outcome(1, 2, false, 300);
        assert_eq!(rules.rules[0].replay_support, 0);
        assert_eq!(rules.rules[0].effective_confidence(), rules.rules[0].confidence());
    }
    #[test]
    fn prioritized_dmn_replay_1024_buffer_ranks_and_clamps_eta() {
        // Phase 18 Step 3C: the 1024-pair replay buffer selects the
        // highest-priority traces in descending order (zero heap) and the
        // replay learning rate is clamped to [0.05, 0.20] * online eta.
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        for i in 0..1500u64 {
            let mut tr = trace(i, 1 + (i % 7) as u32, 100 + (i % 5) as u32, 0.9);
            tr.novelty = (i % 13) as f32 / 13.0;
            tr.prediction_error = (i % 7) as f32 / 7.0;
            tr.importance = (i % 11) as f32 / 11.0;
            tr.correction = (i % 3) as f32 / 3.0;
            buf.push(tr);
        }
        assert_eq!(buf.len(), 1500);

        let w = ReplayPriorityWeights::default();
        let mut idx = vec![usize::MAX; REPLAY_PAIR_BUFFER];
        let n = select_top_priority_traces(&buf, w, &mut idx);
        assert_eq!(n, REPLAY_PAIR_BUFFER); // 1024 of 1500 selected

        // Descending priority order over unique, valid indices.
        let mut prev = f32::INFINITY;
        for k in 0..n {
            assert!(idx[k] < buf.len());
            let p = replay_priority(&buf.get(idx[k]).expect("valid index"), w);
            assert!(p <= prev + 1e-6, "priority order broken at {k}");
            prev = p;
        }
        // The globally highest-priority trace ranks first.
        let mut best_p = f32::NEG_INFINITY;
        for i in 0..buf.len() {
            best_p = best_p.max(replay_priority(&buf.get(i).expect("valid"), w));
        }
        let first_p = replay_priority(&buf.get(idx[0]).expect("valid"), w);
        assert!((first_p - best_p).abs() < 1e-6);

        // Replay eta clamped to [0.05, 0.20] * online eta.
        assert!((replay_learning_rate(0.01, 0.10) - 0.001).abs() < 1e-9);
        assert!((replay_learning_rate(0.01, 0.001) - 0.0005).abs() < 1e-9); // clamped to 0.05
        assert!((replay_learning_rate(0.01, 1.0) - 0.002).abs() < 1e-9); // clamped to 0.20
    }

    #[test]
    fn boost_recent_correction_only_updates_within_window() {
        let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut old = EpisodicTrace::new(10_000_000, 0.2);
        old.correction = 0.1;
        buf.push(old);

        let recent1 = EpisodicTrace::new(45_000_000, 0.2);
        let recent2 = EpisodicTrace::new(55_000_000, 0.2);
        buf.push(recent1);
        buf.push(recent2);

        let updated = buf.boost_recent_correction(60_000_000, 20_000_000, 0.45);
        assert_eq!(updated, 2);
        assert!((buf.get(0).unwrap().correction - 0.1).abs() < 1e-6);
        assert!((buf.get(1).unwrap().correction - 0.45).abs() < 1e-6);
        assert!((buf.get(2).unwrap().correction - 0.45).abs() < 1e-6);
    }

    #[test]
    fn counterfactual_replay_credit_scales_with_correction_and_pe() {
        let neutral = EpisodicTrace::new(100, 0.5);
        let (w0, r0) = counterfactual_replay_credit(&neutral);
        assert!((w0 - 1.0).abs() < 1e-6);
        assert!((r0 - 0.0).abs() < 1e-6);

        let mut errored = EpisodicTrace::new(100, 0.5);
        errored.correction = 0.8;
        errored.prediction_error = 0.7;
        let (w1, r1) = counterfactual_replay_credit(&errored);
        assert!(w1 < 0.6 && w1 >= 0.35);
        assert!(r1 > 0.7);
    }
}
