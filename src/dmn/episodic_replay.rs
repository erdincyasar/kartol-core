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
        (self.n_nodes > 0).then_some(self.nodes[(self.n_nodes - 1) as usize])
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
}

/// DMN ring buffer over episodic traces (spec capacity: 4096).
pub type EpisodicBuffer = RingBuffer<EpisodicTrace, 4096>;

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
}