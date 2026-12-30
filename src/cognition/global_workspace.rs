//! Phase 8 Step 2A — Zero-heap Spiking Global Workspace.
//!
//! A fixed 4-slot Winner-Take-All competitive global access layer
//! (`WORKSPACE_FOCUS`), a zero-heap snapshot of instant cognitive state
//! (`INTERNAL_STATE`), and a lightweight experimental (Category B)
//! action-outcome tracker (`AGENT_CAPABILITY_MODEL`).
//!
//! Phase 18 Step 2A adds `GlobalWorkspaceV2`: a maximum-capacity zero-heap
//! workspace with `GW_CAPACITY = 64` slots, a `GW_FEATURES = 512` shared
//! feature space, temperature-controlled softmax competition, and an
//! acetylcholine-modulated ignition threshold.
//!
//! Everything here is `Clone + Copy`, fixed-size arrays only: no `Vec`, no
//! `String`, no heap allocation on the hot loop. All operations are O(1).

/// Cognitive broadcast channel competing for global workspace access.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WorkspaceChannel {
    #[default]
    Social = 0,
    EpistemicTransition = 1,
    OmissionSweep = 2,
    DmnReplay = 3,
    /// Phase 20 Step 1B: Dorsal/foveal visual perception salience channel.
    VisualPerception = 4,
}

impl WorkspaceChannel {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkspaceChannel::Social => "social",
            WorkspaceChannel::EpistemicTransition => "epistemic_transition",
            WorkspaceChannel::OmissionSweep => "omission_sweep",
            WorkspaceChannel::DmnReplay => "dmn_replay",
            WorkspaceChannel::VisualPerception => "visual_perception",
        }
    }
}

/// Instant snapshot of the WTA competition result.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkspaceFocus {
    /// Winning channel of the last competition.
    pub winner: WorkspaceChannel,
    /// Salience of the winning slot at ignition time.
    pub salience: f32,
    /// Winning salience minus second-highest salience (competition clarity).
    pub margin: f32,
    /// `true` when the winning salience reached the ignition threshold.
    pub active: bool,
}

/// Phase 16 Step 2A: zero-heap content-carrying broadcast derived from the
/// WTA focus. Unlike the channel-only [`WorkspaceFocus`], a broadcast also
/// carries WHICH feature the winning channel is about (id + generation for
/// staleness validation), the epistemic prediction error behind it, and a
/// small TTL (in cognitive cycles) so top-down feedback decays instead of
/// sticking. `Copy` + fixed-size: safe for the daemon hot loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkspaceBroadcast {
    /// Winning channel of the source competition.
    pub active: bool,
    /// Winning channel (same semantics as [`WorkspaceFocus::winner`]).
    pub channel: WorkspaceChannel,
    /// Salience of the winning slot at ignition time.
    pub salience: f32,
    /// Feature the broadcast is about, when the winning channel names one.
    pub feature_id: Option<u16>,
    /// `FeatureChunker` generation of `feature_id` at broadcast time; a
    /// mismatch against `generation_of(fid)` means the feature was reset
    /// and the content pointer must NOT be trusted.
    pub feature_gen: u16,
    /// Epistemic prediction error carried with the broadcast content.
    pub prediction_error: f32,
    /// Remaining lifetime in cognitive cycles (saturating; 0 = expired).
    pub ttl_cycles: u8,
}

impl WorkspaceBroadcast {
    /// `true` while the broadcast still carries live content.
    pub fn is_live(&self) -> bool {
        self.active && self.ttl_cycles > 0
    }

    /// Saturating TTL decrement per cognitive cycle; expires at zero.
    pub fn tick_ttl(&mut self) {
        self.ttl_cycles = self.ttl_cycles.saturating_sub(1);
        if self.ttl_cycles == 0 {
            self.active = false;
        }
    }
}

/// Fixed 4-slot Winner-Take-All competitive global access layer.
///
/// Each cognitive channel submits salience; [`SpikingGlobalWorkspace::compete_and_broadcast`]
/// ignites the strongest channel above [`SpikingGlobalWorkspace::ignition_threshold`],
/// laterally suppresses the losers, and decays every slot per cycle.
#[derive(Clone, Copy, Debug)]
pub struct SpikingGlobalWorkspace {
    /// Salience per channel, indexed by `WorkspaceChannel as usize` (0..=4).
    slots: [f32; 5],
    /// Lateral suppression applied to losing slots after broadcast.
    inhibition: f32,
    /// Per-cycle multiplicative decay applied to all slots.
    decay: f32,
    /// Minimum winning salience for `active = true`.
    ignition_threshold: f32,
    last_focus: WorkspaceFocus,
}

impl Default for SpikingGlobalWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl SpikingGlobalWorkspace {
    pub fn new() -> Self {
        Self {
            slots: [0.0; 5],
            inhibition: 0.35,
            decay: 0.90,
            ignition_threshold: 0.15,
            last_focus: WorkspaceFocus::default(),
        }
    }

    /// Submit salience for a channel (clamped to `[0.0, 2.2]` by accumulation).
    pub fn submit(&mut self, ch: WorkspaceChannel, salience: f32) {
        self.slots[ch as usize] = (self.slots[ch as usize] + salience.max(0.0)).min(2.2);
    }

    /// Run one WTA competition cycle: ignite the winner (if above threshold),
    /// laterally suppress losing slots, then decay all slots. O(1), zero-heap.
    pub fn compete_and_broadcast(&mut self) -> WorkspaceFocus {
        let mut winner_idx = 0usize;
        let mut max = f32::MIN;
        let mut second = f32::MIN;
        for (i, &s) in self.slots.iter().enumerate() {
            if s > max {
                second = max;
                max = s;
                winner_idx = i;
            } else if s > second {
                second = s;
            }
        }

        let active = max >= self.ignition_threshold;
        let focus = WorkspaceFocus {
            winner: channel_from_index(winner_idx),
            salience: max,
            margin: (max - second).max(0.0),
            active,
        };
        self.last_focus = focus;

        if active {
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if i != winner_idx {
                    *slot *= 1.0 - self.inhibition;
                }
            }
        }
        for slot in self.slots.iter_mut() {
            *slot *= self.decay;
        }
        focus
    }

    pub fn last_focus(&self) -> WorkspaceFocus {
        self.last_focus
    }

    /// Phase 16 Step 2A: derive a content-carrying [`WorkspaceBroadcast`]
    /// from the current WTA focus. O(1), zero-heap: the caller supplies the
    /// feature pointer / prediction error; the channel, salience and
    /// ignition flag come from `last_focus` (set by the most recent
    /// [`SpikingGlobalWorkspace::compete_and_broadcast`]).
    pub fn broadcast(
        &self,
        feature_id: Option<u16>,
        feature_gen: u16,
        prediction_error: f32,
        ttl_cycles: u8,
    ) -> WorkspaceBroadcast {
        WorkspaceBroadcast {
            active: self.last_focus.active,
            channel: self.last_focus.winner,
            salience: self.last_focus.salience,
            feature_id,
            feature_gen,
            prediction_error,
            ttl_cycles,
        }
    }

    pub fn slots(&self) -> [f32; 4] {
        [self.slots[0], self.slots[1], self.slots[2], self.slots[3]]
    }

    pub fn visual_slot(&self) -> f32 {
        self.slots[WorkspaceChannel::VisualPerception as usize]
    }

    pub fn clear(&mut self) {
        self.slots = [0.0; 5];
        self.last_focus = WorkspaceFocus::default();
    }
}

/// Map a slot index back to its channel.
fn channel_from_index(idx: usize) -> WorkspaceChannel {
    match idx {
        0 => WorkspaceChannel::Social,
        1 => WorkspaceChannel::EpistemicTransition,
        2 => WorkspaceChannel::OmissionSweep,
        3 => WorkspaceChannel::DmnReplay,
        _ => WorkspaceChannel::VisualPerception,
    }
}

/// Zero-heap snapshot of instant cognitive state (`INTERNAL_STATE`).
#[derive(Clone, Copy, Debug, Default)]
pub struct InternalStateSummary {
    pub dopamine: f32,
    pub noradrenaline: f32,
    pub acetylcholine: f32,
    pub serotonin: f32,
    pub surprise_z: f32,
    pub epistemic_err: f32,
    pub focus: WorkspaceFocus,
}

impl InternalStateSummary {
    pub fn from_live(
        bus: &crate::modulator::NeuromodulatorBus,
        surprise_z: f32,
        epistemic_err: f32,
        focus: WorkspaceFocus,
    ) -> Self {
        Self {
            dopamine: bus.dopamine,
            noradrenaline: bus.noradrenaline,
            acetylcholine: bus.acetylcholine,
            serotonin: bus.serotonin,
            surprise_z,
            epistemic_err,
            focus,
        }
    }
}

/// Experimental (Category B) minimal behavioral self-prediction of action
/// outcomes (`AGENT_CAPABILITY_MODEL`): per-`ActionCore`-slot EMA of predicted
/// outcome success plus an EMA of absolute action-outcome error. Fixed arrays
/// only, zero heap.
#[derive(Clone, Copy, Debug)]
pub struct AgentCapabilityModel {
    /// EMA of predicted outcome success per action slot, in `[0.0, 1.0]`.
    predicted: [f32; 4],
    /// Number of observations recorded per action slot.
    counts: [u32; 4],
    /// EMA learning rate.
    alpha: f32,
    /// EMA of absolute action-outcome error.
    mean_error: f32,
    /// Phase 16 Step 2A: number of ambiguous/unattributed cycles where an
    /// action-outcome update was intentionally suppressed (causal attribution
    /// returned `None`). Deliberately NOT part of the `KRTLCHK3` binary
    /// layout: it is a runtime honesty counter, not persisted model state.
    pub suppressed_updates: u64,
}

impl Default for AgentCapabilityModel {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentCapabilityModel {
    pub fn new() -> Self {
        Self {
            predicted: [0.5; 4],
            counts: [0; 4],
            alpha: 0.2,
            mean_error: 0.0,
            suppressed_updates: 0,
        }
    }

    /// Current predicted outcome success for an action slot.
    pub fn predict_success(&self, action_idx: usize) -> f32 {
        self.predicted[action_idx % 4]
    }

    /// Record an observed outcome; updates the per-slot EMA and the mean-error
    /// EMA, returning the absolute `action_outcome_error` for this trial.
    pub fn observe_outcome(&mut self, action_idx: usize, actual_success: f32) -> f32 {
        let idx = action_idx % 4;
        let actual = actual_success.clamp(0.0, 1.0);
        let predicted = self.predicted[idx];
        let error = (actual - predicted).abs();

        self.predicted[idx] = (predicted + self.alpha * (actual - predicted)).clamp(0.0, 1.0);
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.mean_error += self.alpha * (error - self.mean_error);
        error
    }

    /// Phase 14 Step 1B: serialize the capability state in fixed
    /// little-endian layout (cold path only, `KRTLCHK3` checkpoint):
    /// `predicted[4]`, `counts[4]`, `alpha`, `mean_error` (40 bytes).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for &v in self.predicted.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in self.counts.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.alpha.to_le_bytes());
        out.extend_from_slice(&self.mean_error.to_le_bytes());
    }

    /// Phase 14 Step 1B: deserialize from `bytes` starting at `cursor`;
    /// `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        const LEN: usize = 4 * 4 + 4 * 4 + 4 + 4;
        if *cursor + LEN > bytes.len() {
            return Err("truncated");
        }
        let mut m = AgentCapabilityModel::new();
        for p in m.predicted.iter_mut() {
            *p = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        for c in m.counts.iter_mut() {
            *c = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        m.alpha = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        m.mean_error = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        Ok(m)
    }

    /// EMA of absolute action-outcome error across all trials.
    pub fn mean_error(&self) -> f32 {
        self.mean_error
    }

    /// Phase 16 Step 2A: record one intentionally suppressed action-outcome
    /// update (quiet cycle, ambiguous tension delta, ...). Never fakes a
    /// `1.0`; purely a counter of skipped causal attributions.
    pub fn record_suppressed(&mut self) {
        self.suppressed_updates = self.suppressed_updates.saturating_add(1);
    }
}

// ---------------------------------------------------------------------------
// Phase 18 Step 2A — Maximum-capacity zero-heap GlobalWorkspaceV2.
// ---------------------------------------------------------------------------

/// Number of competitive workspace slots (`[WorkspaceItem; 64]`).
pub const GW_CAPACITY: usize = 64;

/// Dimensionality of the shared broadcast feature space.
pub const GW_FEATURES: usize = 512;

/// Cognitive source of a workspace item.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WorkspaceSource {
    #[default]
    Sensory,
    WorldModel,
    SelfModel,
    Episodic,
    Social,
    Internal,
}

/// One candidate content of the global workspace: a `GW_FEATURES`-dimensional
/// feature vector plus the scalar evidence used by the softmax competition.
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceItem {
    pub active: bool,
    pub source: WorkspaceSource,
    pub salience: f32,
    pub novelty: f32,
    pub prediction_error: f32,
    pub confidence: f32,
    pub timestamp_us: u64,
    pub features: [f32; GW_FEATURES],
}

impl Default for WorkspaceItem {
    fn default() -> Self {
        Self {
            active: false,
            source: WorkspaceSource::default(),
            salience: 0.0,
            novelty: 0.0,
            prediction_error: 0.0,
            confidence: 0.0,
            timestamp_us: 0,
            features: [0.0; GW_FEATURES],
        }
    }
}

/// Phase 18 Step 2A — maximum-capacity, zero-heap global workspace.
///
/// The `GW_CAPACITY` slots and the `GW_FEATURES` broadcast vector are
/// allocated once at construction (`Box<[WorkspaceItem; GW_CAPACITY]>`);
/// `submit_item` and `compete_and_broadcast` never allocate. Ignition is
/// gated by the ACh-modulated threshold
/// `theta_gw(t) = theta_0 * (1 - kappa * ACh(t))`, floored at `0.05`.
pub struct GlobalWorkspaceV2 {
    pub items: Box<[WorkspaceItem; GW_CAPACITY]>,
    pub broadcast_state: [f32; GW_FEATURES],
    pub theta_0: f32,
    pub kappa: f32,
    pub temperature: f32,
    pub last_winner_idx: Option<usize>,
    pub last_broadcast_prob: f32,
    pub broadcast_count: u64,
    pub cycle_count: u64,
    /// Consecutive cycles each slot has remained active with `salience > 0.01`.
    pub reverberation_cycles: [u64; GW_CAPACITY],
}

impl Default for GlobalWorkspaceV2 {
    fn default() -> Self {
        Self {
            // One-time setup allocation only (~134 KiB); the hot loop is zero-heap.
            items: Box::new(core::array::from_fn(|_| WorkspaceItem::default())),
            broadcast_state: [0.0; GW_FEATURES],
            theta_0: 0.25,
            kappa: 0.50,
            temperature: 0.35,
            last_winner_idx: None,
            last_broadcast_prob: 0.0,
            broadcast_count: 0,
            cycle_count: 0,
            reverberation_cycles: [0; GW_CAPACITY],
        }
    }
}

impl GlobalWorkspaceV2 {
    /// Construct the workspace (single upfront allocation, zero heap afterwards).
    pub fn new() -> Self {
        Self::default()
    }

    /// ACh-modulated ignition threshold, floored at `0.05`:
    /// `theta_gw = theta_0 * (1 - kappa * ACh.clamp(0, 1))`.
    pub fn effective_threshold(&self, ach: f32) -> f32 {
        (self.theta_0 * (1.0 - self.kappa * ach.clamp(0.0, 1.0))).max(0.05)
    }

    /// Submit one candidate item. Writes into the first free slot; when all
    /// `GW_CAPACITY` slots are occupied the lowest-salience slot is evicted.
    /// Zero heap allocation. Returns the slot index that received the item.
    pub fn submit_item(&mut self, item: WorkspaceItem) -> usize {
        for (i, slot) in self.items.iter().enumerate() {
            if !slot.active {
                self.items[i] = item;
                self.reverberation_cycles[i] = 0;
                return i;
            }
        }
        // Full: evict the weakest slot (lowest salience), zero heap.
        let mut weakest = 0usize;
        let mut weakest_salience = f32::INFINITY;
        for (i, slot) in self.items.iter().enumerate() {
            if slot.salience < weakest_salience {
                weakest_salience = slot.salience;
                weakest = i;
            }
        }
        self.items[weakest] = item;
        self.reverberation_cycles[weakest] = 0;
        weakest
    }

    /// One competition cycle: softmax-weighted winner-take-all over the
    /// active items with an ACh-modulated ignition threshold. On ignition
    /// (`best_score >= effective_threshold`) the normalized feature mixture
    /// is written into `broadcast_state`, losers are laterally inhibited
    /// (`salience *= 0.65`) and every active slot decays by `0.90`. Below
    /// threshold the broadcast vector decays by `0.85` and `None` is
    /// returned. Zero heap allocation.
    pub fn compete_and_broadcast(&mut self, ach: f32) -> Option<usize> {
        self.cycle_count += 1;

        // Numerically stable softmax weights over active items.
        let temperature = self.temperature.max(0.05);
        let mut scores = [0.0f32; GW_CAPACITY];
        let mut weights = [0.0f32; GW_CAPACITY];
        let mut max_score = f32::NEG_INFINITY;
        let mut best_idx: Option<usize> = None;
        for (i, item) in self.items.iter().enumerate() {
            if !item.active {
                continue;
            }
            let score =
                item.salience + 0.35 * item.prediction_error.abs() + 0.20 * item.novelty;
            scores[i] = score;
            if score > max_score {
                max_score = score;
                best_idx = Some(i);
            }
        }

        let Some(best_idx) = best_idx else {
            // No candidates: broadcast simply decays.
            for v in self.broadcast_state.iter_mut() {
                *v *= 0.85;
            }
            return None;
        };

        let mut sum = 0.0f32;
        for (i, item) in self.items.iter().enumerate() {
            if item.active {
                weights[i] = ((scores[i] - max_score) / temperature).exp();
                sum += weights[i];
            }
        }
        for w in weights.iter_mut() {
            *w /= sum;
        }

        if scores[best_idx] < self.effective_threshold(ach) {
            // Sub-threshold: no ignition, broadcast decays.
            for v in self.broadcast_state.iter_mut() {
                *v *= 0.85;
            }
            return None;
        }

        // Ignition: probability-weighted feature mixture becomes the broadcast.
        for k in 0..GW_FEATURES {
            let mut acc = 0.0f32;
            for (i, item) in self.items.iter().enumerate() {
                if item.active {
                    acc += weights[i] * item.features[k];
                }
            }
            self.broadcast_state[k] = acc;
        }
        self.broadcast_count += 1;
        self.last_winner_idx = Some(best_idx);
        self.last_broadcast_prob = weights[best_idx];

        // Update per-slot reverberation counters (zero-heap, real cycle counts).
        for (i, item) in self.items.iter().enumerate() {
            if item.active && item.salience > 0.01 {
                self.reverberation_cycles[i] = self.reverberation_cycles[i].saturating_add(1);
            } else {
                self.reverberation_cycles[i] = 0;
            }
        }

        // Lateral inhibition on losers, uniform decay on all active slots.
        for (i, item) in self.items.iter_mut().enumerate() {
            if !item.active {
                continue;
            }
            if i != best_idx {
                item.salience *= 0.65;
            }
            item.salience *= 0.90;
        }
        Some(best_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wta_selects_highest_salience_and_suppresses_losers() {
        let mut ws = SpikingGlobalWorkspace::new();
        ws.submit(WorkspaceChannel::Social, 0.5);
        ws.submit(WorkspaceChannel::EpistemicTransition, 0.9);
        ws.submit(WorkspaceChannel::OmissionSweep, 0.2);

        let focus = ws.compete_and_broadcast();
        assert!(focus.active);
        assert_eq!(focus.winner, WorkspaceChannel::EpistemicTransition);
        assert!((focus.salience - 0.9).abs() < 1e-6);
        // margin = 0.9 - 0.5 = 0.4
        assert!((focus.margin - 0.4).abs() < 1e-6);

        let slots = ws.slots();
        // Winner: 0.9 * decay(0.90) = 0.81 (winner is not suppressed).
        assert!((slots[1] - 0.81).abs() < 1e-6);
        // Losers: s * (1 - inhibition 0.35) * decay 0.90 = s * 0.585.
        assert!((slots[0] - 0.5 * 0.585).abs() < 1e-6);
        assert!((slots[2] - 0.2 * 0.585).abs() < 1e-6);
        assert_eq!(ws.last_focus().winner, WorkspaceChannel::EpistemicTransition);

        ws.clear();
        assert_eq!(ws.slots(), [0.0; 4]);
    }

    #[test]
    fn wta_stays_inactive_below_ignition_threshold() {
        let mut ws = SpikingGlobalWorkspace::new();
        ws.submit(WorkspaceChannel::DmnReplay, 0.10); // < 0.15 threshold

        let focus = ws.compete_and_broadcast();
        assert!(!focus.active);

        // No ignition: no suppression, only per-cycle decay (0.10 * 0.90).
        let slots = ws.slots();
        assert!((slots[3] - 0.09).abs() < 1e-6);
        assert!((slots[0..3].iter().fold(0.0, |a, &s| a + s)).abs() < 1e-6);
        assert!(!ws.last_focus().active);
    }

    #[test]
    fn agent_capability_model_reduces_action_outcome_error_on_stationary_regime() {
        let mut model = AgentCapabilityModel::new();
        let actual = 0.7f32; // stationary regime
        let mut errors = [0.0f32; 30];

        for slot in &mut errors {
            *slot = model.observe_outcome(2, actual);
        }

        // Strictly decreasing action-outcome error over the 30 deterministic
        // trials: EMA prediction converges monotonically toward the fixed outcome.
        for pair in errors.windows(2) {
            assert!(pair[1] < pair[0], "error must strictly decrease: {:?} vs {:?}", pair[0], pair[1]);
        }
        assert!(errors[29] < errors[0]);
        // mean_error EMA tracks the shrinking error and stays below its first value.
        assert!(model.mean_error() < errors[0]);
        // Predicted success moved toward the stationary outcome.
        assert!(model.predict_success(2) > 0.5);
        assert!(model.predict_success(2) < actual);
    }

    #[test]
    fn workspace_broadcast_carries_feature_generation_and_expires_after_ttl() {
        let mut ws = SpikingGlobalWorkspace::new();
        ws.submit(WorkspaceChannel::EpistemicTransition, 0.9);
        let focus = ws.compete_and_broadcast();
        assert!(focus.active);

        // Content pointer: feature id + generation + prediction error all ride
        // along with the channel and salience; TTL of 3 starts live.
        let mut bc = ws.broadcast(Some(7), 4, 0.25, 3);
        assert!(bc.is_live());
        assert_eq!(bc.channel, WorkspaceChannel::EpistemicTransition);
        assert!((bc.salience - 0.9).abs() < 1e-6);
        assert_eq!(bc.feature_id, Some(7));
        assert_eq!(bc.feature_gen, 4);
        assert!((bc.prediction_error - 0.25).abs() < 1e-6);

        // Live for exactly ttl_cycles ticks, then expires (active = false).
        bc.tick_ttl();
        assert!(bc.is_live());
        assert_eq!(bc.ttl_cycles, 2);
        bc.tick_ttl();
        assert!(bc.is_live());
        assert_eq!(bc.ttl_cycles, 1);
        bc.tick_ttl();
        assert!(!bc.is_live());
        assert_eq!(bc.ttl_cycles, 0);
        // Further ticks saturate at zero and never resurrect the broadcast.
        bc.tick_ttl();
        assert!(!bc.is_live());
        assert_eq!(bc.ttl_cycles, 0);

        // A default (never-ignited) broadcast is not live either.
        assert!(!WorkspaceBroadcast::default().is_live());
    }

    // --- Phase 18 Step 2A: GlobalWorkspaceV2 -------------------------------

    #[test]
    fn gw_v2_ach_lowers_ignition_threshold_and_enables_broadcast() {
        let mut gw = GlobalWorkspaceV2::default();
        let item = WorkspaceItem {
            active: true,
            source: WorkspaceSource::Sensory,
            salience: 0.18,
            ..Default::default()
        };
        gw.submit_item(item);

        // ach = 0.0: theta_gw = 0.25 * (1 - 0) = 0.25 > score 0.18 -> no ignition.
        assert_eq!(gw.compete_and_broadcast(0.0), None);
        assert_eq!(gw.broadcast_count, 0);
        assert_eq!(gw.last_winner_idx, None);

        // ach = 0.8: theta_gw = 0.25 * (1 - 0.5 * 0.8) = 0.15 <= 0.18 -> ignition.
        assert!((gw.effective_threshold(0.8) - 0.15).abs() < 1e-6);
        assert_eq!(gw.compete_and_broadcast(0.8), Some(0));
        assert_eq!(gw.broadcast_count, 1);
        assert_eq!(gw.last_winner_idx, Some(0));
        assert!(gw.last_broadcast_prob > 0.0);
    }

    #[test]
    fn gw_v2_64_slots_512d_softmax_competition_zero_heap() {
        let mut gw = GlobalWorkspaceV2::default();

        // Dominant item with a structured 512D feature vector.
        let mut dominant = WorkspaceItem {
            active: true,
            source: WorkspaceSource::WorldModel,
            salience: 0.90,
            novelty: 0.50,
            ..Default::default()
        };
        for (k, f) in dominant.features.iter_mut().enumerate() {
            *f = ((k * 37 % 23) as f32 - 11.0) / 11.0;
        }
        gw.submit_item(dominant);

        // Fill the remaining 63 slots with weak, near-orthogonal noise items.
        for i in 1..GW_CAPACITY {
            let mut weak = WorkspaceItem {
                active: true,
                source: WorkspaceSource::Sensory,
                salience: 0.10,
                ..Default::default()
            };
            for (k, f) in weak.features.iter_mut().enumerate() {
                *f = (((i * 61 + k * 17) % 29) as f32 - 14.0) * 0.001;
            }
            gw.submit_item(weak);
        }

        // 65th submission evicts the weakest slot (zero heap); the dominant
        // item in slot 0 must survive.
        let extra = WorkspaceItem {
            active: true,
            salience: 0.02,
            ..Default::default()
        };
        let slot = gw.submit_item(extra);
        assert_eq!(slot, 1, "eviction must target the lowest-salience slot");
        assert!((gw.items[0].salience - 0.90).abs() < 1e-6, "dominant item must survive eviction");

        let winner = gw.compete_and_broadcast(0.5);
        assert_eq!(winner, Some(0), "dominant item must win the 64-way competition");

        // Cosine similarity between the broadcast state and the dominant
        // item's 512D feature vector must exceed 0.85.
        let dot: f32 = gw
            .broadcast_state
            .iter()
            .zip(dominant.features.iter())
            .map(|(a, b)| a * b)
            .sum();
        let norm_b: f32 = gw.broadcast_state.iter().map(|a| a * a).sum::<f32>().sqrt();
        let norm_d: f32 = dominant.features.iter().map(|a| a * a).sum::<f32>().sqrt();
        let cos = dot / (norm_b * norm_d);
        assert!(cos > 0.85, "broadcast cosine similarity must exceed 0.85, got {cos}");
    }

    #[test]
    fn gw_v2_broadcast_rate_exceeds_95_percent_under_salient_stream() {
        let mut gw = GlobalWorkspaceV2::default();
        for t in 0..100u64 {
            let event = WorkspaceItem {
                active: true,
                source: WorkspaceSource::Sensory,
                salience: 0.50, // theta_gw(0.5) = 0.1875 -> always ignites
                timestamp_us: t * 10_000,
                ..Default::default()
            };
            gw.submit_item(event);
            gw.compete_and_broadcast(0.5);
        }
        let rate = gw.broadcast_count as f64 / gw.cycle_count as f64;
        assert!(rate >= 0.95, "broadcast rate must be >= 0.95, got {rate}");
        assert_eq!(gw.broadcast_count, 100);
        assert_eq!(gw.cycle_count, 100);
    }
}
// ---------------------------------------------------------------------------
// Phase 18 Step 2B — Causal Impact Metric (Zero-Heap).
// ---------------------------------------------------------------------------

/// Lightweight causal impact tracker: measures whether the broadcast actually
/// changed downstream behavior. Zero-heap, fixed-size arrays only.
#[derive(Clone, Copy, Debug)]
pub struct CausalImpactTracker {
    /// EMA of prediction error before broadcast (baseline expectation).
    pub pre_broadcast_error_ema: f32,
    /// EMA of prediction error after broadcast (actual outcome).
    pub post_broadcast_error_ema: f32,
    /// Cumulative causal delta: sum of (pre - post) over all broadcasts.
    pub cumulative_impact: f32,
    /// Number of observed broadcasts for normalization.
    pub broadcast_count: u64,
    /// EMA smoothing factor (alpha = 0.15).
    pub alpha: f32,
}

impl Default for CausalImpactTracker {
    fn default() -> Self {
        Self {
            pre_broadcast_error_ema: 0.0,
            post_broadcast_error_ema: 0.0,
            cumulative_impact: 0.0,
            broadcast_count: 0,
            alpha: 0.15,
        }
    }
}

impl CausalImpactTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the pre-broadcast prediction error (baseline).
    pub fn record_pre_broadcast(&mut self, error: f32) {
        self.pre_broadcast_error_ema =
            self.alpha * error + (1.0 - self.alpha) * self.pre_broadcast_error_ema;
    }

    /// Record the post-broadcast prediction error and compute causal delta.
    /// Returns the instantaneous impact (pre - post). Positive means the
    /// broadcast reduced prediction error (helpful); negative means it
    /// increased error (harmful or misleading).
    pub fn record_post_broadcast(&mut self, error: f32) -> f32 {
        self.post_broadcast_error_ema =
            self.alpha * error + (1.0 - self.alpha) * self.post_broadcast_error_ema;

        // Causal delta: how much did the broadcast change the expected outcome?
        let impact = self.pre_broadcast_error_ema - self.post_broadcast_error_ema;
        self.cumulative_impact += impact;
        self.broadcast_count += 1;

        impact
    }

    /// Average causal impact per broadcast (normalized).
    pub fn mean_impact(&self) -> f32 {
        if self.broadcast_count == 0 {
            return 0.0;
        }
        self.cumulative_impact / self.broadcast_count as f32
    }

    /// Reset all accumulated state (e.g., after a regime change).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}
// Phase 18 Step 9 — Consciousness Metrics for GlobalWorkspaceV2.
// Adds integration score, per-slot reverberation duration, and conscious access
// flag to measure sustained broadcast access in the global workspace.

/// Extension trait for Phase 18 Step 9 consciousness metrics.
pub trait ConsciousnessMetrics {
    /// Fraction of active workspace slots contributing after broadcast.
    fn mean_integration_score(&self) -> f64;

    /// Consecutive active cycles for a specific slot (`salience > 0.01`).
    fn reverberation_duration(&self, slot_idx: usize) -> u64;

    /// Conscious access flag: high salience + sustained reverberation (`> 10`).
    fn is_conscious_access(&self, slot_idx: usize) -> bool;

    /// Maximum reverberation across all active slots.
    fn max_reverberation(&self) -> u64;
}

impl ConsciousnessMetrics for GlobalWorkspaceV2 {
    fn mean_integration_score(&self) -> f64 {
        // Calculate integration score: how many items contributed to broadcast?
        if self.broadcast_count == 0 {
            return 0.0;
        }
        let active_count = self.items.iter().filter(|item| item.active).count();
        (active_count as f64) / (GW_CAPACITY as f64)
    }

    fn reverberation_duration(&self, slot_idx: usize) -> u64 {
        if let Some(item) = self.items.get(slot_idx) {
            if item.active && item.salience > 0.01 {
                return self.reverberation_cycles[slot_idx];
            }
        }
        0
    }

    fn is_conscious_access(&self, slot_idx: usize) -> bool {
        if let Some(item) = self.items.get(slot_idx) {
            let rev_dur = self.reverberation_duration(slot_idx);
            // Thresholds: high salience + sustained reverberation
            return item.salience > 0.3 && rev_dur > 10;
        }
        false
    }

    fn max_reverberation(&self) -> u64 {
        self.items
            .iter()
            .enumerate()
            .filter(|(_, item)| item.active && item.salience > 0.01)
            .map(|(i, _)| self.reverberation_cycles[i])
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod phase18_metrics_tests {
    use super::*;

    #[test]
    fn causal_impact_tracker_measures_broadcast_helpfulness() {
        let mut tracker = CausalImpactTracker::new();
        tracker.record_pre_broadcast(0.8);
        tracker.record_pre_broadcast(0.75);
        let impact1 = tracker.record_post_broadcast(0.6);
        assert!(impact1 > 0.0, "broadcast should have positive impact");

        tracker.reset();
        tracker.record_pre_broadcast(0.5);
        let impact2 = tracker.record_post_broadcast(0.7);
        assert!(impact2 < 0.0, "harmful broadcast should have negative impact");
        assert!(tracker.mean_impact() < 0.0);
    }

    #[test]
    fn causal_impact_tracker_reset_clears_state() {
        let mut tracker = CausalImpactTracker::new();
        tracker.record_pre_broadcast(1.0);
        tracker.record_post_broadcast(0.5);
        assert!(tracker.broadcast_count > 0);

        tracker.reset();
        assert_eq!(tracker.broadcast_count, 0);
        assert_eq!(tracker.cumulative_impact, 0.0);
    }

    #[test]
    fn consciousness_metrics_track_real_per_slot_reverberation() {
        let mut gw = GlobalWorkspaceV2::new();
        let slot_a = gw.submit_item(WorkspaceItem {
            active: true,
            source: WorkspaceSource::Sensory,
            salience: 1.5,
            novelty: 0.4,
            prediction_error: 0.3,
            confidence: 0.8,
            timestamp_us: 1,
            features: [0.25; GW_FEATURES],
        });
        // Run 12 ignition cycles refreshing slot_a salience so it stays > 0.3.
        for _ in 0..12 {
            gw.items[slot_a].salience = 1.0;
            assert!(gw.compete_and_broadcast(0.5).is_some());
        }
        assert_eq!(gw.reverberation_duration(slot_a), 12);
        assert!(gw.is_conscious_access(slot_a));
        assert_eq!(gw.max_reverberation(), 12);

        // Freshly submitted slot_b must start at 0 reverberation (not cycle_count / 2!).
        let slot_b = gw.submit_item(WorkspaceItem {
            active: true,
            source: WorkspaceSource::WorldModel,
            salience: 0.8,
            novelty: 0.2,
            prediction_error: 0.2,
            confidence: 0.7,
            timestamp_us: 2,
            features: [0.1; GW_FEATURES],
        });
        assert_eq!(gw.reverberation_duration(slot_b), 0);
        assert!(!gw.is_conscious_access(slot_b));
        assert!(gw.mean_integration_score() > 0.0);
    }
}
