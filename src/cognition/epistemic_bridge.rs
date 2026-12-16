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
            last_neuron: None,
            last_t_us: 0,
        }
    }

    /// Observe a sensory spike; pairs occurring within `window_us` form/reinforce
    /// a `FeatureChunk`, returning `Some(id)` once `co_count >= promote_at`.
    pub fn observe_sensory_spike(
        &mut self,
        neuron: u32,
        t_us: u64,
        window_us: u64,
        promote_at: u32,
    ) -> Option<u16> {
        let mut promoted_id = None;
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
                    usize::MAX
                };
                if idx < self.len {
                    let c = &mut self.chunks[idx];
                    c.co_count = c.co_count.saturating_add(1);
                    if c.co_count >= promote_at {
                        c.promoted = true;
                        promoted_id = Some(c.id);
                    }
                }
            }
        }
        self.last_neuron = Some(neuron);
        self.last_t_us = t_us;
        promoted_id
    }

    #[inline]
    pub fn get(&self, id: u16) -> Option<&FeatureChunk> {
        let idx = id as usize;
        (idx < self.len).then_some(&self.chunks[idx])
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
}

impl TransitionRule {
    /// Laplace-smoothed confidence in `[0.0, 1.0]`.
    #[inline]
    pub fn confidence(&self) -> f32 {
        (self.success_count + 1) as f32 / (self.obs_count + 2) as f32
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
            };
            oldest
        };

        let r = &mut self.rules[idx];
        r.obs_count = r.obs_count.saturating_add(1);
        if matched {
            r.success_count = r.success_count.saturating_add(1);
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

/// Fixed-capacity ring buffer of synaptic tags bridging millisecond SNN activity
/// to multi-second/minute outcomes.
pub struct SynapticTagRing {
    tags: [SynapticTag; STC_CAPACITY],
    head: usize,
    next_id: u64,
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
