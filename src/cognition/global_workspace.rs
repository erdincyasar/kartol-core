//! Phase 8 Step 2A — Zero-heap Spiking Global Workspace.
//!
//! A fixed 4-slot Winner-Take-All competitive global access layer
//! (`WORKSPACE_FOCUS`), a zero-heap snapshot of instant cognitive state
//! (`INTERNAL_STATE`), and a lightweight experimental (Category B)
//! action-outcome tracker (`AGENT_CAPABILITY_MODEL`).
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
}

impl WorkspaceChannel {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkspaceChannel::Social => "social",
            WorkspaceChannel::EpistemicTransition => "epistemic_transition",
            WorkspaceChannel::OmissionSweep => "omission_sweep",
            WorkspaceChannel::DmnReplay => "dmn_replay",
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

/// Fixed 4-slot Winner-Take-All competitive global access layer.
///
/// Each cognitive channel submits salience; [`SpikingGlobalWorkspace::compete_and_broadcast`]
/// ignites the strongest channel above [`SpikingGlobalWorkspace::ignition_threshold`],
/// laterally suppresses the losers, and decays every slot per cycle.
#[derive(Clone, Copy, Debug)]
pub struct SpikingGlobalWorkspace {
    /// Salience per channel, indexed by `WorkspaceChannel as usize`.
    slots: [f32; 4],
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
            slots: [0.0; 4],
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

    pub fn slots(&self) -> [f32; 4] {
        self.slots
    }

    pub fn clear(&mut self) {
        self.slots = [0.0; 4];
        self.last_focus = WorkspaceFocus::default();
    }
}

/// Map a slot index back to its channel.
fn channel_from_index(idx: usize) -> WorkspaceChannel {
    match idx {
        0 => WorkspaceChannel::Social,
        1 => WorkspaceChannel::EpistemicTransition,
        2 => WorkspaceChannel::OmissionSweep,
        _ => WorkspaceChannel::DmnReplay,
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

        for trial in 0..30 {
            errors[trial] = model.observe_outcome(2, actual);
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
}