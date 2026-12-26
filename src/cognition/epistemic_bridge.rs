//! Cognitive epistemic bridge: BECCA-inspired incremental feature chunking,
//! CLARION RER explicit rule extraction/refinement, Synaptic Tagging & Capture
//! (STC) for delayed credit assignment, and bounded cold-path JSON grounding.

use std::fmt::Write as _;

use crate::action::basal_ganglia::{ActionCore, ActionSelection, N_CONTEXTS};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::contingency::{ContingencyTracker, SensoryLexicon, LEXICON_SLOTS};
use crate::plasticity::stdp_three_factor::ThreeFactorStdp;

pub const MAX_FEATURES: usize = 128;
pub const MAX_RULES: usize = 128;
pub const STC_CAPACITY: usize = 256;
pub const MAX_TAG_SYNAPSES: usize = 16;
pub const MAX_PACKET_BYTES: usize = 8192;

/// Phase 18 Step 3B: episodic re-binding factor applied to delayed external
/// credits arriving via `event_id`. Kept at the 0.25 floor so a 30s+ late
/// reward still binds a weakened but strictly non-zero credit.
pub const DELAYED_CREDIT_REBIND_FACTOR: f32 = 0.25;

/// One incrementally discovered sensory co-activation chunk (BECCA-inspired).
#[derive(Clone, Copy, Debug, Default)]
pub struct FeatureChunk {
    pub id: u16,
    pub n_a: u32,
    pub n_b: u32,
    pub co_count: u32,
    pub promoted: bool,
}

/// Zero-heap incremental feature chunker over fixed `MAX_FEATURES` slots.
pub struct FeatureChunker {
    pub chunks: [FeatureChunk; MAX_FEATURES],
    pub len: usize,
    /// Phase 16 Step 1B: per-slot generation counter for feature IDs. Bumped
    /// whenever a slot is reused by eviction so stale `u16` IDs held by the
    /// `RuleTable`, `EpisodicBuffer`, or daemon feature-chain variables can be
    /// detected as aliases. `0` is reserved as invalid/unset.
    pub generation: [u16; MAX_FEATURES],
    /// Phase 16 Step 1B: total number of slot evictions (observability).
    pub evicted_count: u64,
    last_neuron: Option<u32>,
    last_t_us: u64,
}

impl Default for FeatureChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureChunker {
    pub fn new() -> Self {
        FeatureChunker {
            chunks: [FeatureChunk::default(); MAX_FEATURES],
            len: 0,
            generation: [1; MAX_FEATURES],
            evicted_count: 0,
            last_neuron: None,
            last_t_us: 0,
        }
    }

    /// Observe a sensory spike; pairs occurring within `window_us` form/reinforce
    /// a `FeatureChunk`, returning `Some(id)` once `co_count >= promote_at`.
    /// Thin wrapper over [`observe_spike_with_protection`](Self::observe_spike_with_protection)
    /// with an empty protection mask (kept so zero existing callers break).
    pub fn observe_sensory_spike(
        &mut self,
        neuron: u32,
        t_us: u64,
        window_us: u64,
        promote_at: u32,
    ) -> Option<u16> {
        self.observe_spike_with_protection(neuron, t_us, window_us, promote_at, 0)
            .0
            .map(|(id, _)| id)
    }

    /// Phase 16 Step 1B: generation-aware spike observation with eviction
    /// protection. Returns `(promoted_id_and_generation, evicted_slot_id)`.
    ///
    /// Eviction priority when saturated:
    /// 1. Weakest unpromoted slot (`!promoted`, lowest `co_count`).
    /// 2. If all promoted: weakest promoted slot NOT set in `protected_mask`
    ///    (bit `i` of the mask protects feature ID `i`).
    /// 3. If all 128 slots are protected: weakest promoted slot overall, so
    ///    the chunker never deadlocks.
    ///
    /// On eviction the victim slot's generation is bumped (`wrapping_add(1)`,
    /// floored at `1`) and `evicted_count` incremented, so downstream holders
    /// of the old `u16` ID can detect the aliasing.
    pub fn observe_spike_with_protection(
        &mut self,
        neuron: u32,
        t_us: u64,
        window_us: u64,
        promote_at: u32,
        protected_mask: u128,
    ) -> (Option<(u16, u16)>, Option<u16>) {
        let mut promoted_id = None;
        let mut evicted_slot = None;
        if let Some(prev) = self.last_neuron {
            if prev != neuron && t_us.saturating_sub(self.last_t_us) <= window_us {
                let mut found = None;
                for i in 0..self.len {
                    if self.chunks[i].n_a == prev && self.chunks[i].n_b == neuron {
                        found = Some(i);
                        break;
                    }
                }
                let idx = if let Some(i) = found {
                    i
                } else if self.len < MAX_FEATURES {
                    let i = self.len;
                    self.chunks[i] = FeatureChunk {
                        id: i as u16,
                        n_a: prev,
                        n_b: neuron,
                        co_count: 0,
                        promoted: false,
                    };
                    self.len += 1;
                    i
                } else {
                    // Saturated: eviction priority 1 — weakest unpromoted slot.
                    let mut victim = usize::MAX;
                    let mut best = u32::MAX;
                    for i in 0..self.len {
                        if !self.chunks[i].promoted && self.chunks[i].co_count < best {
                            best = self.chunks[i].co_count;
                            victim = i;
                        }
                    }
                    if victim == usize::MAX {
                        // Priority 2 — weakest promoted slot NOT protected.
                        for i in 0..self.len {
                            let protected = (protected_mask >> i) & 1 != 0;
                            if !protected && self.chunks[i].co_count < best {
                                best = self.chunks[i].co_count;
                                victim = i;
                            }
                        }
                    }
                    if victim == usize::MAX {
                        // Priority 3 — all protected: weakest promoted overall
                        // so the chunker never deadlocks.
                        for (i, ch) in self.chunks.iter().enumerate().take(self.len) {
                            if ch.co_count < best {
                                best = ch.co_count;
                                victim = i;
                            }
                        }
                    }
                    // Generation integrity: bump the victim slot's generation
                    // and count the eviction for observability.
                    self.generation[victim] = self.generation[victim].wrapping_add(1).max(1);
                    self.evicted_count = self.evicted_count.wrapping_add(1);
                    evicted_slot = Some(victim as u16);
                    self.chunks[victim] = FeatureChunk {
                        id: victim as u16,
                        n_a: prev,
                        n_b: neuron,
                        co_count: 0,
                        promoted: false,
                    };
                    victim
                };
                if idx < self.len {
                    let c = &mut self.chunks[idx];
                    c.co_count = c.co_count.saturating_add(1);
                    if c.co_count >= promote_at {
                        c.promoted = true;
                        let id = c.id;
                        promoted_id = Some((id, self.generation[id as usize]));
                    }
                }
            }
        }
        self.last_neuron = Some(neuron);
        self.last_t_us = t_us;
        (promoted_id, evicted_slot)
    }

    /// Phase 16 Step 1B: current generation of feature slot `id`; returns `0`
    /// (invalid/unset) if out of bounds.
    #[inline]
    pub fn generation_of(&self, id: u16) -> u16 {
        if (id as usize) < MAX_FEATURES {
            self.generation[id as usize]
        } else {
            0
        }
    }

    #[inline]
    pub fn get(&self, id: u16) -> Option<&FeatureChunk> {
        let idx = id as usize;
        // Lazy `then`: `then_some` evaluates its argument eagerly, which would
        // index `chunks[idx]` even when `idx >= self.len` and panic (release
        // mode, observed: len 128, index 129). Same class as the
        // episodic_replay `last()` fix.
        (idx < self.len).then(|| &self.chunks[idx])
    }
}

/// Epistemic maturity of an explicit transition rule (CLARION RER-inspired).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RuleStatus {
    #[default]
    Observational,
    Verified,
    Refuted,
}

/// Phase 8 Step 3A provenance of a transition rule: where its evidence comes
/// from. Replay never mints `External` evidence; it can only create
/// `ReplayCandidate` rules or reinforce existing ones into `Hybrid`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RuleProvenance {
    #[default]
    External = 0,
    ReplayCandidate = 1,
    Hybrid = 2,
}

/// Explicit bottom-up symbolic transition rule extracted from subsymbolic co-activations.
#[derive(Clone, Copy, Debug, Default)]
pub struct TransitionRule {
    pub id: u16,
    pub pre_feature: u16,
    pub post_feature: u16,
    pub obs_count: u32,
    pub success_count: u32,
    pub status: RuleStatus,
    pub last_t_us: u64,
    /// Phase 8 Step 3A: sleep-replay support counter; incremented ONLY by
    /// sleep replay (`record_replay_support`), reset to 0 on the first
    /// contradicting external observation (`record_outcome(matched: false)`).
    pub replay_support: u16,
    /// Phase 8 Step 3A: evidence provenance (external observation vs replay).
    pub provenance: RuleProvenance,
}

impl TransitionRule {
    /// Laplace-smoothed confidence in `[0.0, 1.0]` — pure external evidence.
    #[inline]
    pub fn confidence(&self) -> f32 {
        (self.success_count + 1) as f32 / (self.obs_count + 2) as f32
    }

    /// Phase 8 Step 3A: confidence ceiling for replay-augmented rules.
    /// Refuted rules collapse to `0.0`; otherwise replay support adds at most
    /// `+0.20` (capped at 4 support ticks) and the result never exceeds the
    /// hard ceiling `0.70` nor drops below the pure external base.
    #[inline]
    pub fn effective_confidence(&self) -> f32 {
        if self.status == RuleStatus::Refuted {
            return 0.0;
        }
        let base = self.confidence();
        if self.replay_support == 0 {
            return base;
        }
        let bonus = 0.05 * (self.replay_support.min(4) as f32);
        (base + bonus).min(0.70).max(base)
    }
}

/// Zero-heap explicit rule table (`MAX_RULES = 128`).
pub struct RuleTable {
    pub rules: [TransitionRule; MAX_RULES],
    pub len: usize,
}

impl Default for RuleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RuleTable {
    pub fn new() -> Self {
        RuleTable {
            rules: [TransitionRule::default(); MAX_RULES],
            len: 0,
        }
    }

    /// Record a transition observation `(pre_feature -> post_feature)` and refine its status.
    pub fn record_outcome(
        &mut self,
        pre_feature: u16,
        post_feature: u16,
        matched: bool,
        t_us: u64,
    ) -> u16 {
        let mut found = None;
        for i in 0..self.len {
            if self.rules[i].pre_feature == pre_feature
                && self.rules[i].post_feature == post_feature
            {
                found = Some(i);
                break;
            }
        }
        let idx = if let Some(i) = found {
            i
        } else if self.len < MAX_RULES {
            let i = self.len;
            self.rules[i] = TransitionRule {
                id: i as u16,
                pre_feature,
                post_feature,
                obs_count: 0,
                success_count: 0,
                status: RuleStatus::Observational,
                last_t_us: t_us,
                replay_support: 0,
                provenance: RuleProvenance::External,
            };
            self.len += 1;
            i
        } else {
            // Evict the oldest rule slot if table is saturated.
            let mut oldest = 0usize;
            for i in 1..self.len {
                if self.rules[i].last_t_us < self.rules[oldest].last_t_us {
                    oldest = i;
                }
            }
            self.rules[oldest] = TransitionRule {
                id: oldest as u16,
                pre_feature,
                post_feature,
                obs_count: 0,
                success_count: 0,
                status: RuleStatus::Observational,
                last_t_us: t_us,
                replay_support: 0,
                provenance: RuleProvenance::External,
            };
            oldest
        };

        let r = &mut self.rules[idx];
        r.obs_count = r.obs_count.saturating_add(1);
        if matched {
            r.success_count = r.success_count.saturating_add(1);
            if r.provenance == RuleProvenance::ReplayCandidate {
                r.provenance = RuleProvenance::Hybrid;
            }
        } else {
            // Phase 8 Step 3A: O(1) revert of replay support on the first
            // contradicting external observation.
            r.replay_support = 0;
        }
        r.last_t_us = t_us;
        let conf = r.confidence();
        if r.obs_count >= 6 {
            if conf >= 0.75 {
                r.status = RuleStatus::Verified;
            } else if conf <= 0.30 {
                r.status = RuleStatus::Refuted;
            }
        }
        r.id
    }

    /// Phase 8 Step 3A: record one sleep-replay support tick for the
    /// transition `(pre_feature -> post_feature)`. Zero heap allocation.
    ///
    /// Enforces **Lock 3 (Refutation & Contradiction)**: a `Refuted` exact
    /// rule, or any externally verified rival rule for the same
    /// `pre_feature` (`obs_count >= 3 && confidence() >= 0.70`), blocks the
    /// replay tick with `false`.
    ///
    /// Enforces **Lock 4 (Separated Ceiling & No External Mutation)**:
    /// never touches `obs_count`, `success_count`, or `RuleStatus::Verified`;
    /// it only increments `replay_support` (promoting `External` provenance
    /// to `Hybrid`) or inserts a fresh `ReplayCandidate` rule when the table
    /// has room.
    pub fn record_replay_support(
        &mut self,
        pre_feature: u16,
        post_feature: u16,
        t_us: u64,
    ) -> bool {
        let mut exact = None;
        for i in 0..self.len {
            if self.rules[i].pre_feature == pre_feature
                && self.rules[i].post_feature == post_feature
            {
                exact = Some(i);
                break;
            }
        }
        // Lock 3: refuted exact rule blocks replay support.
        if let Some(i) = exact {
            if self.rules[i].status == RuleStatus::Refuted {
                return false;
            }
        }
        // Lock 3: an externally verified rival post-feature blocks replay.
        for i in 0..self.len {
            let r = &self.rules[i];
            if r.pre_feature == pre_feature
                && r.post_feature != post_feature
                && r.obs_count >= 3
                && r.confidence() >= 0.70
            {
                return false;
            }
        }
        // Lock 4: never mutate obs_count / success_count / Verified status.
        if let Some(i) = exact {
            let r = &mut self.rules[i];
            r.replay_support = r.replay_support.saturating_add(1);
            if r.provenance == RuleProvenance::External {
                r.provenance = RuleProvenance::Hybrid;
            }
            r.last_t_us = t_us;
            return true;
        }
        if self.len < MAX_RULES {
            let i = self.len;
            self.rules[i] = TransitionRule {
                id: i as u16,
                pre_feature,
                post_feature,
                obs_count: 0,
                success_count: 0,
                status: RuleStatus::Observational,
                last_t_us: t_us,
                replay_support: 1,
                provenance: RuleProvenance::ReplayCandidate,
            };
            self.len += 1;
            return true;
        }
        false
    }

    /// Phase 16 Step 1B: bitmask of feature IDs (`< 128`) referenced as
    /// `pre_feature` or `post_feature` by any `Verified` rule. Used to protect
    /// verified-feature chunks from eviction in
    /// [`FeatureChunker::observe_spike_with_protection`]. Zero heap.
    pub fn verified_feature_mask(&self) -> u128 {
        let mut mask = 0u128;
        for r in self.rules[..self.len].iter() {
            if r.status == RuleStatus::Verified {
                if (r.pre_feature as usize) < MAX_FEATURES {
                    mask |= 1u128 << r.pre_feature;
                }
                if (r.post_feature as usize) < MAX_FEATURES {
                    mask |= 1u128 << r.post_feature;
                }
            }
        }
        mask
    }

    /// Phase 16 Step 1B: invalidate a feature ID by compact-removing (in
    /// place, zero heap) every rule whose `pre_feature` or `post_feature`
    /// equals `fid`; returns the number of rules removed. Guarantees a reused
    /// chunker slot ID never matches old rule meaning.
    pub fn invalidate_feature(&mut self, fid: u16) -> usize {
        let mut removed = 0usize;
        let mut w = 0usize;
        for r in 0..self.len {
            let rule = self.rules[r];
            if rule.pre_feature == fid || rule.post_feature == fid {
                removed += 1;
            } else {
                self.rules[w] = rule;
                w += 1;
            }
        }
        for slot in self.rules[w..self.len].iter_mut() {
            *slot = TransitionRule::default();
        }
        self.len = w;
        removed
    }

    /// Phase 16 Step 1B: serialize the `KRTLCHK5` provenance extension —
    /// for every slot `0..MAX_RULES`: `replay_support: u16` (LE) +
    /// `provenance: u8`. Fixed `MAX_RULES * 3` bytes; cold path only.
    /// `encode_binary`/`decode_binary` stay byte-for-byte unchanged so
    /// `KRTLCHK2`/`v3`/`v4` remain compatible.
    pub fn encode_provenance_ext(&self, out: &mut Vec<u8>) {
        for r in self.rules.iter() {
            put_u16(out, r.replay_support);
            put_u8(out, r.provenance as u8);
        }
    }

    /// Phase 16 Step 1B: deserialize the `KRTLCHK5` provenance extension and
    /// restore `replay_support` / `provenance` on `self.rules`.
    pub fn decode_provenance_ext(
        &mut self,
        bytes: &[u8],
        cursor: &mut usize,
    ) -> Result<(), &'static str> {
        for r in self.rules.iter_mut() {
            r.replay_support = get_u16(bytes, cursor)?;
            let tag = get_u8(bytes, cursor)?;
            r.provenance = match tag {
                0 => RuleProvenance::External,
                1 => RuleProvenance::ReplayCandidate,
                2 => RuleProvenance::Hybrid,
                _ => return Err("invalid enum tag"),
            };
        }
        Ok(())
    }
}

/// Frozen synaptic/contextual tag for delayed distal credit assignment (STC).
#[derive(Clone, Copy, Debug)]
pub struct SynapticTag {
    pub tag_id: u64,
    pub t_us: u64,
    pub action: ActionCore,
    pub ctx_features: [f32; N_CONTEXTS],
    pub synapses: [u32; MAX_TAG_SYNAPSES],
    pub n_synapses: u8,
    pub rule_id: Option<u16>,
    pub active: bool,
}

impl Default for SynapticTag {
    fn default() -> Self {
        SynapticTag {
            tag_id: 0,
            t_us: 0,
            action: ActionCore::N_OBSERVE,
            ctx_features: [0.0; N_CONTEXTS],
            synapses: [0; MAX_TAG_SYNAPSES],
            n_synapses: 0,
            rule_id: None,
            active: false,
        }
    }
}

/// Phase 18 Step 3B: runtime-only event tag for `event_id`-keyed delayed
/// credit assignment (30s+ external rewards). Fixed-size array only
/// (zero-heap) and NEVER serialized — the `KRTLCHK2..5` binary layout of
/// [`SynapticTagRing`] stays byte-identical.
#[derive(Clone, Copy, Debug)]
struct EventTag {
    event_id: u64,
    t_us: u64,
    synapses: [u32; MAX_TAG_SYNAPSES],
    n_synapses: u8,
    active: bool,
}

impl Default for EventTag {
    fn default() -> Self {
        EventTag {
            event_id: 0,
            t_us: 0,
            synapses: [0; MAX_TAG_SYNAPSES],
            n_synapses: 0,
            active: false,
        }
    }
}

/// Fixed-capacity ring buffer of synaptic tags bridging millisecond SNN activity
/// to multi-second/minute outcomes.
pub struct SynapticTagRing {
    tags: [SynapticTag; STC_CAPACITY],
    head: usize,
    next_id: u64,
    /// Phase 18 Step 3B: fixed-capacity `event_id` index (runtime-only,
    /// never serialized — keeps the `KRTLCHK2..5` layout intact).
    events: [EventTag; STC_CAPACITY],
    event_head: usize,
}

impl Default for SynapticTagRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SynapticTagRing {
    pub fn new() -> Self {
        SynapticTagRing {
            tags: [SynapticTag::default(); STC_CAPACITY],
            head: 0,
            next_id: 1,
            events: [EventTag::default(); STC_CAPACITY],
            event_head: 0,
        }
    }

    /// Capture active synapses and context into a frozen tag slot (zero heap).
    pub fn tag_episode(
        &mut self,
        t_us: u64,
        action: ActionCore,
        ctx_features: [f32; N_CONTEXTS],
        synapses: &[u32],
        rule_id: Option<u16>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);

        let mut buf = [0u32; MAX_TAG_SYNAPSES];
        let count = synapses.len().min(MAX_TAG_SYNAPSES);
        buf[..count].copy_from_slice(&synapses[..count]);

        self.tags[self.head] = SynapticTag {
            tag_id: id,
            t_us,
            action,
            ctx_features,
            synapses: buf,
            n_synapses: count as u8,
            rule_id,
            active: true,
        };
        self.head = (self.head + 1) % STC_CAPACITY;
        id
    }

    /// Apply delayed prediction-error credit `rpe_delta` exclusively to the
    /// synapses and contextual D1/D2 trace captured by `tag_id`.
    pub fn apply_delayed_credit(
        &mut self,
        tag_id: u64,
        rpe_delta: f32,
        stdp: &ThreeFactorStdp,
        slabs: &mut SynapseSlabAllocator,
        bg: &mut ActionSelection,
    ) -> bool {
        let mut found = None;
        for i in 0..STC_CAPACITY {
            if self.tags[i].active && self.tags[i].tag_id == tag_id {
                found = Some(i);
                break;
            }
        }
        let Some(idx) = found else {
            return false;
        };

        let tag = self.tags[idx];
        self.tags[idx].active = false;

        let dopamine = rpe_delta.max(0.0);
        let noradrenaline = (-rpe_delta).max(0.0) / stdp.beta.max(0.01);
        for k in 0..(tag.n_synapses as usize) {
            let syn = tag.synapses[k];
            if (syn as usize) < slabs.capacity && slabs.alive[syn as usize] {
                stdp.apply(slabs, syn, 50.0, dopamine, noradrenaline, 5.0);
            }
        }
        bg.reinforce_context(tag.ctx_features, tag.action, rpe_delta, 0.15);
        true
    }

    /// Phase 18 Step 3B: index `synapses` under an external `event_id` for
    /// delayed credit assignment (zero heap, fixed ring slot). Returns the
    /// ring slot the event was written to.
    pub fn tag_event(&mut self, event_id: u64, now_us: u64, synapses: &[u32]) -> u32 {
        let slot = self.event_head as u32;
        let mut buf = [0u32; MAX_TAG_SYNAPSES];
        let count = synapses.len().min(MAX_TAG_SYNAPSES);
        buf[..count].copy_from_slice(&synapses[..count]);
        self.events[self.event_head] = EventTag {
            event_id,
            t_us: now_us,
            synapses: buf,
            n_synapses: count as u8,
            active: true,
        };
        self.event_head = (self.event_head + 1) % STC_CAPACITY;
        slot
    }

    /// Phase 18 Step 3B: timestamp (µs) at which `event_id` was tagged;
    /// `None` if the event is unknown or already consumed. Zero-heap lookup.
    pub fn event_timestamp(&self, event_id: u64) -> Option<u64> {
        for i in 0..STC_CAPACITY {
            if self.events[i].active && self.events[i].event_id == event_id {
                return Some(self.events[i].t_us);
            }
        }
        None
    }

    /// Phase 18 Step 3B: bind a delayed external reward/validation (which
    /// may arrive 30s+ after the tagged episode) to the synapses indexed by
    /// `event_id`. The credit is attenuated by the episodic re-binding
    /// factor [`DELAYED_CREDIT_REBIND_FACTOR`] (>= 0.25, so even very old
    /// events bind a weakened but strictly non-zero credit) and applied
    /// through the soft-bounded three-factor update (zero heap). Returns
    /// the number of alive synapses credited; unknown or already-consumed
    /// event ids credit nothing.
    pub fn apply_delayed_credit_by_event_id(
        &mut self,
        event_id: u64,
        reward: f32,
        stdp: &ThreeFactorStdp,
        slabs: &mut SynapseSlabAllocator,
    ) -> usize {
        let mut found = None;
        for i in 0..STC_CAPACITY {
            if self.events[i].active && self.events[i].event_id == event_id {
                found = Some(i);
                break;
            }
        }
        let Some(idx) = found else {
            return 0;
        };
        let tag = self.events[idx];
        self.events[idx].active = false;

        let factor = DELAYED_CREDIT_REBIND_FACTOR;
        let dopamine = (reward * factor).max(0.0);
        let noradrenaline = (-reward * factor).max(0.0) / stdp.beta.max(0.01);
        let e_ij = reward * factor;
        let mut credited = 0usize;
        for k in 0..(tag.n_synapses as usize) {
            let syn = tag.synapses[k];
            if (syn as usize) < slabs.capacity && slabs.alive[syn as usize] {
                stdp.apply(slabs, syn, 50.0, dopamine, noradrenaline, e_ij);
                credited += 1;
            }
        }
        credited
    }
}

fn push_json_escaped(out: &mut String, raw: &str) {
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn feature_symbols<'a>(chunker: &FeatureChunker, lexicon: &'a SensoryLexicon, fid: u16) -> (&'a str, &'a str) {
    if let Some(ch) = chunker.get(fid) {
        let sa = lexicon.label_str((ch.n_a as usize) % LEXICON_SLOTS);
        let sb = lexicon.label_str((ch.n_b as usize) % LEXICON_SLOTS);
        (sa, sb)
    } else {
        ("", "")
    }
}

/// Cold-path bounded JSON briefing (`<= 8192` bytes) grounding subsymbolic
/// contingencies and CLARION RER rules into human-readable symbol context.
pub fn format_epistemic_packet_json(
    t_us: u64,
    surprise_z: f32,
    lexicon: &SensoryLexicon,
    tracker: &ContingencyTracker,
    chunker: &FeatureChunker,
    rules: &RuleTable,
) -> String {
    let mut out = String::with_capacity(2048);
    let _ = write!(
        out,
        "{{\"t_us\":{},\"surprise_z\":{:.3},\"social_channels\":[",
        t_us, surprise_z
    );

    let mut first_ch = true;
    for ch in 0..LEXICON_SLOTS {
        let p = tracker.profile(ch);
        if p.agency_score > 0.35 {
            let label = lexicon.label_str(ch);
            let est = 128 + label.len();
            if out.len() + est >= MAX_PACKET_BYTES - 128 {
                break;
            }
            if !first_ch {
                out.push(',');
            }
            first_ch = false;
            let _ = write!(out, "{{\"ch\":{},\"label\":\"", ch);
            push_json_escaped(&mut out, label);
            let _ = write!(
                out,
                "\",\"agency\":{:.3},\"vocal_c\":{:.3}}}",
                p.agency_score, p.vocal_contingency
            );
        }
    }

    out.push_str("],\"rules\":[");
    let mut first_r = true;
    for i in 0..rules.len {
        let r = &rules.rules[i];
        let (a1, a2) = feature_symbols(chunker, lexicon, r.pre_feature);
        let (b1, b2) = feature_symbols(chunker, lexicon, r.post_feature);
        let status_str = match r.status {
            RuleStatus::Observational => "Observational",
            RuleStatus::Verified => "Verified",
            RuleStatus::Refuted => "Refuted",
        };
        let est = 160 + a1.len() + a2.len() + b1.len() + b2.len();
        if out.len() + est >= MAX_PACKET_BYTES - 8 {
            break;
        }
        if !first_r {
            out.push(',');
        }
        first_r = false;
        let _ = write!(out, "{{\"id\":{},\"pre\":[\"", r.id);
        push_json_escaped(&mut out, a1);
        out.push_str("\",\"");
        push_json_escaped(&mut out, a2);
        out.push_str("\"],\"post\":[\"");
        push_json_escaped(&mut out, b1);
        out.push_str("\",\"");
        push_json_escaped(&mut out, b2);
        let _ = write!(
            out,
            "\"],\"conf\":{:.3},\"obs\":{},\"status\":\"{}\"}}",
            r.confidence(),
            r.obs_count,
            status_str
        );
    }

    out.push_str("]}");
    debug_assert!(out.len() <= MAX_PACKET_BYTES);
    out
}

// ---------------------------------------------------------------------------
// KRTLCHK2 step 2: pure-Rust little-endian binary codecs (cold path only;
// same style as cognition::contingency). No external crates.
// ---------------------------------------------------------------------------

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bool(out: &mut Vec<u8>, v: bool) {
    out.push(if v { 1u8 } else { 0u8 });
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn get_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, &'static str> {
    if *cur + 1 > bytes.len() {
        return Err("truncated");
    }
    let v = bytes[*cur];
    *cur += 1;
    Ok(v)
}

fn get_u16(bytes: &[u8], cur: &mut usize) -> Result<u16, &'static str> {
    if *cur + 2 > bytes.len() {
        return Err("truncated");
    }
    let mut b = [0u8; 2];
    b.copy_from_slice(&bytes[*cur..*cur + 2]);
    *cur += 2;
    Ok(u16::from_le_bytes(b))
}

fn get_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, &'static str> {
    if *cur + 4 > bytes.len() {
        return Err("truncated");
    }
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[*cur..*cur + 4]);
    *cur += 4;
    Ok(u32::from_le_bytes(b))
}

fn get_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, &'static str> {
    if *cur + 8 > bytes.len() {
        return Err("truncated");
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(u64::from_le_bytes(b))
}

fn get_bool(bytes: &[u8], cur: &mut usize) -> Result<bool, &'static str> {
    Ok(get_u8(bytes, cur)? != 0)
}

fn get_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, &'static str> {
    Ok(f32::from_bits(get_u32(bytes, cur)?))
}

fn get_rule_status(bytes: &[u8], cur: &mut usize) -> Result<RuleStatus, &'static str> {
    match get_u8(bytes, cur)? {
        0 => Ok(RuleStatus::Observational),
        1 => Ok(RuleStatus::Verified),
        2 => Ok(RuleStatus::Refuted),
        _ => Err("invalid enum tag"),
    }
}

fn get_action_core(bytes: &[u8], cur: &mut usize) -> Result<ActionCore, &'static str> {
    match get_u8(bytes, cur)? {
        0 => Ok(ActionCore::N_OBSERVE),
        1 => Ok(ActionCore::N_EXPLORE),
        2 => Ok(ActionCore::N_CONSOLIDATE),
        3 => Ok(ActionCore::N_SUMMON_LLM),
        _ => Err("invalid enum tag"),
    }
}

fn put_action_core(out: &mut Vec<u8>, v: ActionCore) {
    put_u8(out, v as u8);
}

fn put_rule_status(out: &mut Vec<u8>, v: RuleStatus) {
    let tag = match v {
        RuleStatus::Observational => 0u8,
        RuleStatus::Verified => 1,
        RuleStatus::Refuted => 2,
    };
    put_u8(out, tag);
}

impl FeatureChunker {
    /// Serialize chunks + meta in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for c in self.chunks.iter() {
            put_u16(out, c.id);
            put_u32(out, c.n_a);
            put_u32(out, c.n_b);
            put_u32(out, c.co_count);
            put_bool(out, c.promoted);
        }
        put_u64(out, self.len as u64);
        match self.last_neuron {
            Some(n) => {
                put_u8(out, 1);
                put_u32(out, n);
            }
            None => put_u8(out, 0),
        }
        put_u64(out, self.last_t_us);
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut f = FeatureChunker::new();
        for c in f.chunks.iter_mut() {
            c.id = get_u16(bytes, cursor)?;
            c.n_a = get_u32(bytes, cursor)?;
            c.n_b = get_u32(bytes, cursor)?;
            c.co_count = get_u32(bytes, cursor)?;
            c.promoted = get_bool(bytes, cursor)?;
        }
        let len = get_u64(bytes, cursor)?;
        if len > MAX_FEATURES as u64 {
            return Err("truncated");
        }
        f.len = len as usize;
        match get_u8(bytes, cursor)? {
            0 => f.last_neuron = None,
            1 => f.last_neuron = Some(get_u32(bytes, cursor)?),
            _ => return Err("invalid enum tag"),
        }
        f.last_t_us = get_u64(bytes, cursor)?;
        Ok(f)
    }
}

impl RuleTable {
    /// Serialize rules + len in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for r in self.rules.iter() {
            put_u16(out, r.id);
            put_u16(out, r.pre_feature);
            put_u16(out, r.post_feature);
            put_u32(out, r.obs_count);
            put_u32(out, r.success_count);
            put_rule_status(out, r.status);
            put_u64(out, r.last_t_us);
        }
        put_u64(out, self.len as u64);
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut t = RuleTable::new();
        for r in t.rules.iter_mut() {
            r.id = get_u16(bytes, cursor)?;
            r.pre_feature = get_u16(bytes, cursor)?;
            r.post_feature = get_u16(bytes, cursor)?;
            r.obs_count = get_u32(bytes, cursor)?;
            r.success_count = get_u32(bytes, cursor)?;
            r.status = get_rule_status(bytes, cursor)?;
            r.last_t_us = get_u64(bytes, cursor)?;
        }
        let len = get_u64(bytes, cursor)?;
        if len > MAX_RULES as u64 {
            return Err("truncated");
        }
        t.len = len as usize;
        Ok(t)
    }
}

impl SynapticTagRing {
    /// Serialize tags + ring meta in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for t in self.tags.iter() {
            put_u64(out, t.tag_id);
            put_u64(out, t.t_us);
            put_action_core(out, t.action);
            for &x in t.ctx_features.iter() {
                put_f32(out, x);
            }
            for &s in t.synapses.iter() {
                put_u32(out, s);
            }
            put_u8(out, t.n_synapses);
            match t.rule_id {
                Some(id) => {
                    put_u8(out, 1);
                    put_u16(out, id);
                }
                None => put_u8(out, 0),
            }
            put_bool(out, t.active);
        }
        put_u64(out, self.head as u64);
        put_u64(out, self.next_id);
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut r = SynapticTagRing::new();
        for t in r.tags.iter_mut() {
            t.tag_id = get_u64(bytes, cursor)?;
            t.t_us = get_u64(bytes, cursor)?;
            t.action = get_action_core(bytes, cursor)?;
            for x in t.ctx_features.iter_mut() {
                *x = get_f32(bytes, cursor)?;
            }
            for s in t.synapses.iter_mut() {
                *s = get_u32(bytes, cursor)?;
            }
            t.n_synapses = get_u8(bytes, cursor)?;
            if t.n_synapses as usize > MAX_TAG_SYNAPSES {
                return Err("truncated");
            }
            match get_u8(bytes, cursor)? {
                0 => t.rule_id = None,
                1 => t.rule_id = Some(get_u16(bytes, cursor)?),
                _ => return Err("invalid enum tag"),
            }
            t.active = get_bool(bytes, cursor)?;
        }
        let head = get_u64(bytes, cursor)?;
        if head >= STC_CAPACITY as u64 {
            return Err("truncated");
        }
        r.head = head as usize;
        r.next_id = get_u64(bytes, cursor)?;
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_chunker_saturation_pruning() {
        let mut fc = FeatureChunker::new();
        let mut t = 1_000u64;
        // Strong pair (1000 -> 1001) promoted early.
        for _ in 0..5 {
            fc.observe_sensory_spike(1000, t, 500, 3);
            t += 10;
            fc.observe_sensory_spike(1001, t, 500, 3);
            t += 10_000; // break window so pairs don't chain
        }
        assert!(fc.chunks[0].promoted && fc.chunks[0].co_count >= 3);
        // >140 distinct weak pairs.
        for k in 0..150u32 {
            fc.observe_sensory_spike(2 * k, t, 500, 3);
            t += 10;
            fc.observe_sensory_spike(2 * k + 1, t, 500, 3);
            t += 10_000;
        }
        assert_eq!(fc.len, MAX_FEATURES);
        let strong = fc.chunks.iter().find(|c| c.n_a == 1000 && c.n_b == 1001).expect("kept");
        assert!(strong.promoted && strong.co_count >= 3);
        // Newest weak pair present (eviction admitted it).
        assert!(fc.chunks.iter().any(|c| c.n_a == 298 && c.n_b == 299));
        for (i, c) in fc.chunks.iter().enumerate() {
            assert_eq!(c.id as usize, i);
        }
        let mut buf = Vec::new();
        fc.encode_binary(&mut buf);
        let mut cur = 0usize;
        let fc2 = FeatureChunker::decode_binary(&buf, &mut cur).expect("decode");
        assert_eq!(fc2.len, fc.len);
        for i in 0..fc.len {
            assert_eq!(fc2.chunks[i].n_a, fc.chunks[i].n_a);
            assert_eq!(fc2.chunks[i].co_count, fc.chunks[i].co_count);
            assert_eq!(fc2.chunks[i].promoted, fc.chunks[i].promoted);
        }
    }

    #[test]
    fn test_epistemic_bridge_binary_roundtrip() {
        // FeatureChunker with real chunk data.
        let mut fc = FeatureChunker::new();
        let mut t = 100u64;
        for n in [7u32, 9, 7, 11, 9] {
            fc.observe_sensory_spike(n, t, 500, 2);
            t += 100;
        }
        let mut buf = Vec::new();
        fc.encode_binary(&mut buf);
        let mut cur = 0usize;
        let fc2 = FeatureChunker::decode_binary(&buf, &mut cur).expect("decode chunker");
        assert_eq!(cur, buf.len());
        assert_eq!(fc.len, fc2.len);
        assert_eq!(fc.last_neuron, fc2.last_neuron);
        assert_eq!(fc.last_t_us, fc2.last_t_us);
        for i in 0..fc.len {
            assert_eq!(fc.chunks[i].id, fc2.chunks[i].id);
            assert_eq!(fc.chunks[i].n_a, fc2.chunks[i].n_a);
            assert_eq!(fc.chunks[i].n_b, fc2.chunks[i].n_b);
            assert_eq!(fc.chunks[i].co_count, fc2.chunks[i].co_count);
            assert_eq!(fc.chunks[i].promoted, fc2.chunks[i].promoted);
        }
        let mut cur = 0usize;
        assert!(FeatureChunker::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());

        // RuleTable with real rules.
        let mut rt = RuleTable::new();
        for i in 0..8u16 {
            rt.record_outcome(i, i + 1, i % 2 == 0, 1_000 + u64::from(i));
        }
        let mut buf = Vec::new();
        rt.encode_binary(&mut buf);
        let mut cur = 0usize;
        let rt2 = RuleTable::decode_binary(&buf, &mut cur).expect("decode rules");
        assert_eq!(cur, buf.len());
        assert_eq!(rt.len, rt2.len);
        for i in 0..rt.len {
            assert_eq!(rt.rules[i].id, rt2.rules[i].id);
            assert_eq!(rt.rules[i].pre_feature, rt2.rules[i].pre_feature);
            assert_eq!(rt.rules[i].post_feature, rt2.rules[i].post_feature);
            assert_eq!(rt.rules[i].obs_count, rt2.rules[i].obs_count);
            assert_eq!(rt.rules[i].success_count, rt2.rules[i].success_count);
            assert_eq!(rt.rules[i].status, rt2.rules[i].status);
            assert_eq!(rt.rules[i].last_t_us, rt2.rules[i].last_t_us);
        }
        let mut cur = 0usize;
        assert!(RuleTable::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());

        // SynapticTagRing with real tags.
        let mut ring = SynapticTagRing::new();
        ring.tag_episode(
            5_000,
            ActionCore::N_EXPLORE,
            [0.1, 0.9, 0.0, 0.5],
            &[1, 2, 3],
            Some(4),
        );
        ring.tag_episode(6_000, ActionCore::N_OBSERVE, [0.0; N_CONTEXTS], &[], None);
        let mut buf = Vec::new();
        ring.encode_binary(&mut buf);
        let mut cur = 0usize;
        let ring2 = SynapticTagRing::decode_binary(&buf, &mut cur).expect("decode ring");
        assert_eq!(cur, buf.len());
        assert_eq!(ring.head, ring2.head);
        assert_eq!(ring.next_id, ring2.next_id);
        for i in 0..STC_CAPACITY {
            let (a, b) = (&ring.tags[i], &ring2.tags[i]);
            assert_eq!(a.tag_id, b.tag_id);
            assert_eq!(a.t_us, b.t_us);
            assert_eq!(a.action, b.action);
            for j in 0..N_CONTEXTS {
                assert_eq!(a.ctx_features[j].to_bits(), b.ctx_features[j].to_bits());
            }
            assert_eq!(a.synapses, b.synapses);
            assert_eq!(a.n_synapses, b.n_synapses);
            assert_eq!(a.rule_id, b.rule_id);
            assert_eq!(a.active, b.active);
        }
        let mut cur = 0usize;
        assert!(SynapticTagRing::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());
    }

    #[test]
    fn feature_chunker_all_promoted_eviction_bumps_generation_and_invalidates_rules() {
        let mut fc = FeatureChunker::new();
        // Fill all 128 slots as promoted: distinct neuron pairs, each pair
        // observed twice within the window so co_count reaches promote_at.
        let mut t = 1_000u64;
        for k in 0..MAX_FEATURES as u32 {
            fc.observe_sensory_spike(2 * k, t, 500, 2);
            t += 10;
            fc.observe_sensory_spike(2 * k + 1, t, 500, 2);
            t += 10_000; // break the window so pairs never chain
            fc.observe_sensory_spike(2 * k, t, 500, 2);
            t += 10;
            fc.observe_sensory_spike(2 * k + 1, t, 500, 2);
            t += 10_000;
        }
        assert_eq!(fc.len, MAX_FEATURES);
        assert!(fc.chunks.iter().all(|c| c.promoted));
        assert_eq!(fc.evicted_count, 0);
        assert!(fc.generation.iter().all(|&g| g == 1));

        // A Verified rule protects feature IDs 5 and 6.
        let mut rules = RuleTable::new();
        rules.record_outcome(5, 6, true, 1);
        rules.record_outcome(5, 6, true, 2);
        rules.record_outcome(5, 6, true, 3);
        rules.record_outcome(5, 6, true, 4);
        rules.record_outcome(5, 6, true, 5);
        rules.record_outcome(5, 6, true, 6);
        assert_eq!(rules.rules[0].status, RuleStatus::Verified);
        let mask = rules.verified_feature_mask();
        assert_ne!(mask & (1 << 5), 0);
        assert_ne!(mask & (1 << 6), 0);

        // Force eviction with the verified mask: the weakest promoted slot is
        // NOT protected, so it gets evicted (no deadlock) and its generation
        // bumps from 1 to 2.
        let weakest = fc.chunks[..fc.len]
            .iter()
            .enumerate()
            .min_by_key(|&(_, c)| c.co_count)
            .unwrap()
            .0;
        assert_eq!(mask >> weakest & 1, 0);
        // Eviction requires an in-window pair: the loop ended 10_000us after
        // the last spike, so step back inside the 500us window.
        let t_in = t - 10_000 + 100;
        let (_, evicted) = fc.observe_spike_with_protection(9_000, t_in, 500, 2, mask);
        assert_eq!(evicted, Some(weakest as u16));
        assert_eq!(fc.generation[weakest], 2);
        assert_eq!(fc.evicted_count, 1);
        // Reused slot no longer carries the old meaning.
        assert!(!fc.chunks[weakest].promoted);

        // Invalidating the evicted feature clears every old rule referencing
        // it, so the reused ID never matches old meaning.
        rules.record_outcome(weakest as u16, 7, true, 7);
        let removed = rules.invalidate_feature(weakest as u16);
        assert!(removed >= 1);
        assert!(rules
            .rules[..rules.len]
            .iter()
            .all(|r| r.pre_feature != weakest as u16 && r.post_feature != weakest as u16));

        // All-protected mask: priority 3 kicks in (weakest promoted overall),
        // still no deadlock.
        let all: u128 = if MAX_FEATURES >= 128 {
            u128::MAX
        } else {
            (1u128 << MAX_FEATURES) - 1
        };
        let (_, evicted2) = fc.observe_spike_with_protection(9_500, t_in + 200, 500, 2, all);
        assert!(evicted2.is_some());
        assert_eq!(fc.evicted_count, 2);
    }

    #[test]
    fn rule_table_provenance_ext_roundtrip_preserves_effective_confidence() {
        let mut rules = RuleTable::new();
        // External rule with evidence.
        rules.record_outcome(1, 2, true, 10);
        rules.record_outcome(1, 2, true, 20);
        rules.record_outcome(1, 2, false, 30);
        // ReplayCandidate rule via replay support.
        assert!(rules.record_replay_support(3, 4, 40));
        assert_eq!(rules.rules[1].provenance, RuleProvenance::ReplayCandidate);
        // Hybrid rule: replay support then external confirmation.
        assert!(rules.record_replay_support(5, 6, 50));
        rules.record_outcome(5, 6, true, 60);
        assert_eq!(rules.rules[2].provenance, RuleProvenance::Hybrid);

        let mut buf = Vec::new();
        rules.encode_binary(&mut buf);
        let base_len = buf.len();
        rules.encode_provenance_ext(&mut buf);
        assert_eq!(buf.len() - base_len, MAX_RULES * 3);

        let mut cur = 0usize;
        let mut decoded = RuleTable::decode_binary(&buf, &mut cur).expect("decode binary");
        decoded.decode_provenance_ext(&buf, &mut cur).expect("decode ext");
        assert_eq!(cur, buf.len());

        for i in 0..rules.len {
            assert_eq!(decoded.rules[i].replay_support, rules.rules[i].replay_support);
            assert_eq!(decoded.rules[i].provenance, rules.rules[i].provenance);
            assert_eq!(
                decoded.rules[i].effective_confidence().to_bits(),
                rules.rules[i].effective_confidence().to_bits()
            );
        }
        // Empty slots round-trip too.
        for rule in decoded.rules.iter().skip(rules.len) {
            assert_eq!(rule.replay_support, 0);
            assert_eq!(rule.provenance, RuleProvenance::External);
        }
        // Truncated extension is rejected.
        let mut cur = 0usize;
        let mut tmp = RuleTable::decode_binary(&buf, &mut cur).expect("decode binary");
        assert!(tmp
            .decode_provenance_ext(&buf[..buf.len() - 1], &mut cur)
            .is_err());
    }

    /// Phase 18 Step 3B: a reward arriving far beyond the eligibility window
    /// (here 45s) still binds to the tagged synapses via `event_id`, with the
    /// episodic re-binding factor keeping the credit attenuated but non-zero.
    #[test]
    fn delayed_reward_after_45s_binds_via_event_id() {
        let stdp = ThreeFactorStdp::default();
        let mut slabs = SynapseSlabAllocator::new(64);
        let s0 = slabs.add_synapse(1, 2, 1.0, 0).expect("slot s0");
        let s1 = slabs.add_synapse(2, 3, 1.0, 0).expect("slot s1");

        let mut ring = SynapticTagRing::new();
        // Episode tagged at t = 0; reward arrives 45s later.
        let tag_t0_us = 0u64;
        ring.tag_event(42, tag_t0_us, &[s0, s1]);
        assert_eq!(ring.event_timestamp(42), Some(tag_t0_us));

        let credited = ring.apply_delayed_credit_by_event_id(42, 0.8, &stdp, &mut slabs);
        assert_eq!(credited, 2);
        // Attenuated (factor 0.25) but strictly non-zero credit -> both
        // synapses strengthened above their initial weight.
        assert!(slabs.weights[s0 as usize] > 1.0);
        assert!(slabs.weights[s1 as usize] > 1.0);
        // The credit must stay attenuated: bounded by the re-binding factor.
        assert!(slabs.weights[s0 as usize] <= 1.0 + 0.25 + 1e-6);
        assert!(slabs.weights[s1 as usize] <= 1.0 + 0.25 + 1e-6);

        // Second delivery of the same event id credits nothing (consumed).
        assert_eq!(ring.apply_delayed_credit_by_event_id(42, 0.8, &stdp, &mut slabs), 0);
        // Unknown event id credits nothing.
        assert_eq!(ring.apply_delayed_credit_by_event_id(43, 0.8, &stdp, &mut slabs), 0);
        // Consumed events no longer expose a timestamp.
        assert_eq!(ring.event_timestamp(42), None);
    }
}
