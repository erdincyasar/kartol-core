//! Phase 8 Step 4A: zero-heap metacognition.
//!
//! [`MetacognitiveMonitor`] composes the existing `AgentCapabilityModel`
//! (`AGENT_CAPABILITY_MODEL`, from [`crate::cognition::global_workspace`]) with
//! fixed-bin confidence calibration (`CALIBRATION_STATE`): a 5-bin Expected
//! Calibration Error (ECE) tracker plus a Brier-score EMA, and action-outcome
//! error tracking (`ACTION_OUTCOME_ERROR`).
//!
//! Strictly observational and lightweight: no blocking gates, no policy
//! restrictions, `#[derive(Clone, Copy)]`, fixed-size arrays only, zero heap
//! allocations on the hot path. Every method is O(1) (or O(5) over the fixed
//! calibration bins).

use crate::cognition::global_workspace::AgentCapabilityModel;

/// Number of fixed confidence bins for `CALIBRATION_STATE`:
/// `[0.0..0.2)`, `[0.2..0.4)`, `[0.4..0.6)`, `[0.6..0.8)`, `[0.8..1.0]`.
pub const CALIBRATION_BINS: usize = 5;

/// EMA learning rate for the Brier score and for the action-outcome error.
const EMA_ALPHA: f32 = 0.15;

/// Snapshot of the calibration state (`CALIBRATION_STATE`), O(5) over the
/// fixed bins. Purely observational.
#[derive(Clone, Copy, Debug, Default)]
pub struct CalibrationState {
    /// Expected Calibration Error in `[0.0, 1.0]`:
    /// `sum_b (n_b / N) * |avg_conf_b - avg_acc_b|` over the fixed bins.
    pub ece: f32,
    /// EMA of the squared error `(predicted_conf - actual_outcome)^2`
    /// (Brier score), in `[0.0, 1.0]`.
    pub brier_ema: f32,
    /// EMA of `|actual_success - predicted_success|` from the
    /// `AGENT_CAPABILITY_MODEL`, in `[0.0, 1.0]`.
    pub action_outcome_error: f32,
    /// Total number of calibration observations recorded.
    pub samples: u32,
}

/// Lean, zero-heap metacognitive monitor composing the
/// `AGENT_CAPABILITY_MODEL` with fixed-bin confidence calibration
/// (`CALIBRATION_STATE`) and `ACTION_OUTCOME_ERROR` tracking.
#[derive(Clone, Copy, Debug)]
pub struct MetacognitiveMonitor {
    /// Number of observations per confidence bin.
    bin_counts: [u32; CALIBRATION_BINS],
    /// Sum of predicted confidences per bin.
    bin_conf_sum: [f32; CALIBRATION_BINS],
    /// Sum of actual outcomes per bin.
    bin_acc_sum: [f32; CALIBRATION_BINS],
    /// EMA of the Brier score `(predicted_conf - actual_outcome)^2`.
    brier_ema: f32,
    /// Total calibration observations recorded.
    total_samples: u32,
    /// Per-trial `ACTION_OUTCOME_ERROR` from the most recent
    /// `observe_action_outcome` call.
    last_action_outcome_error: f32,
    /// Composed behavioral capability model (action-outcome self-prediction).
    pub capability: AgentCapabilityModel,
}

impl Default for MetacognitiveMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl MetacognitiveMonitor {
    pub fn new() -> Self {
        Self {
            bin_counts: [0; CALIBRATION_BINS],
            bin_conf_sum: [0.0; CALIBRATION_BINS],
            bin_acc_sum: [0.0; CALIBRATION_BINS],
            brier_ema: 0.0,
            total_samples: 0,
            last_action_outcome_error: 0.0,
            capability: AgentCapabilityModel::new(),
        }
    }

    /// Record one prediction/calibration observation. Both inputs are clamped
    /// to `[0.0, 1.0]`; `predicted_conf` selects the fixed bin, the Brier EMA
    /// is updated with `alpha = 0.15`, and `total_samples` is incremented.
    /// O(5) over the fixed bins, zero heap.
    pub fn observe_prediction(&mut self, predicted_conf: f32, actual_outcome: f32) {
        let conf = predicted_conf.clamp(0.0, 1.0);
        let outcome = actual_outcome.clamp(0.0, 1.0);

        // Map confidence into a fixed bin; 1.0 belongs to the last bin.
        let mut bin = (conf * CALIBRATION_BINS as f32) as usize;
        if bin >= CALIBRATION_BINS {
            bin = CALIBRATION_BINS - 1;
        }

        self.bin_counts[bin] = self.bin_counts[bin].saturating_add(1);
        self.bin_conf_sum[bin] += conf;
        self.bin_acc_sum[bin] += outcome;

        let brier = (conf - outcome) * (conf - outcome);
        self.brier_ema += EMA_ALPHA * (brier - self.brier_ema);

        self.total_samples = self.total_samples.saturating_add(1);
    }

    /// Record an observed action outcome for slot `action_idx` on the
    /// composed `AGENT_CAPABILITY_MODEL`; returns and stores this trial's
    /// `ACTION_OUTCOME_ERROR`. O(1), zero heap.
    pub fn observe_action_outcome(&mut self, action_idx: usize, actual_success: f32) -> f32 {
        let error = self.capability.observe_outcome(action_idx, actual_success);
        self.last_action_outcome_error = error;
        error
    }

    /// Snapshot of `CALIBRATION_STATE`: ECE over the fixed bins (0.0 when no
    /// samples), the Brier EMA, the capability model's action-outcome error
    /// EMA, and the sample count. O(5), zero heap.
    pub fn calibration_state(&self) -> CalibrationState {
        let n = self.total_samples;
        let ece = if n == 0 {
            0.0
        } else {
            let total = n as f32;
            let mut ece = 0.0f32;
            for b in 0..CALIBRATION_BINS {
                let count = self.bin_counts[b];
                if count == 0 {
                    continue;
                }
                let avg_conf = self.bin_conf_sum[b] / count as f32;
                let avg_acc = self.bin_acc_sum[b] / count as f32;
                ece += (count as f32 / total) * (avg_conf - avg_acc).abs();
            }
            ece
        };

        CalibrationState {
            ece,
            brier_ema: self.brier_ema,
            action_outcome_error: self.capability.mean_error(),
            samples: self.total_samples,
        }
    }

    /// Per-trial `ACTION_OUTCOME_ERROR` from the most recent
    /// `observe_action_outcome` call.
    pub fn last_action_outcome_error(&self) -> f32 {
        self.last_action_outcome_error
    }

    /// Phase 14 Step 1B: serialize the full calibration state plus the
    /// nested [`AgentCapabilityModel`] in fixed little-endian layout
    /// (cold path only, `KRTLCHK3` checkpoint): `bin_counts[5]`,
    /// `bin_conf_sum[5]`, `bin_acc_sum[5]`, `brier_ema`, `total_samples`,
    /// `last_action_outcome_error`, then the capability payload.
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for &v in self.bin_counts.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in self.bin_conf_sum.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in self.bin_acc_sum.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.brier_ema.to_le_bytes());
        out.extend_from_slice(&self.total_samples.to_le_bytes());
        out.extend_from_slice(&self.last_action_outcome_error.to_le_bytes());
        self.capability.encode_binary(out);
    }

    /// Phase 14 Step 1B: deserialize from `bytes` starting at `cursor`;
    /// `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        // Capability payload is a fixed 40 bytes (see its own codec).
        const CAP_LEN: usize = 40;
        const LEN: usize = CALIBRATION_BINS * 4 * 3 + 4 + 4 + 4 + CAP_LEN;
        if *cursor + LEN > bytes.len() {
            return Err("truncated");
        }
        let mut m = MetacognitiveMonitor::new();
        for b in m.bin_counts.iter_mut() {
            *b = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        for b in m.bin_conf_sum.iter_mut() {
            *b = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        for b in m.bin_acc_sum.iter_mut() {
            *b = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        m.brier_ema = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        m.total_samples = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        m.last_action_outcome_error =
            f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        m.capability = AgentCapabilityModel::decode_binary(bytes, cursor)?;
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn well_calibrated_predictions_have_low_ece_and_brier() {
        let mut monitor = MetacognitiveMonitor::new();

        // Perfectly sharp yet calibrated: predict 0.5 and let the outcome be
        // a fair coin (deterministic alternation), all inside bin [0.4..0.6).
        for i in 0..100 {
            let outcome = if i % 2 == 0 { 0.0 } else { 1.0 };
            monitor.observe_prediction(0.5, outcome);
        }

        let state = monitor.calibration_state();
        assert_eq!(state.samples, 100);
        // avg_conf = avg_acc = 0.5 in the single occupied bin -> ECE ~ 0.
        assert!(state.ece < 0.01, "ece was {}", state.ece);
        // Brier score converges to (0.5 - outcome)^2 = 0.25.
        assert!((state.brier_ema - 0.25).abs() < 0.01, "brier was {}", state.brier_ema);

        // Empty monitor reports a clean zero state.
        let empty = MetacognitiveMonitor::new().calibration_state();
        assert_eq!(empty.ece, 0.0);
        assert_eq!(empty.samples, 0);
        assert_eq!(empty.action_outcome_error, 0.0);
    }

    #[test]
    fn overconfident_predictions_produce_high_ece() {
        let mut monitor = MetacognitiveMonitor::new();

        // Always predict 0.95 while the actual outcome is 0.10: single bin
        // [0.8..1.0] with |avg_conf - avg_acc| = 0.85 -> ece = 0.85.
        for _ in 0..50 {
            monitor.observe_prediction(0.95, 0.10);
        }

        let state = monitor.calibration_state();
        assert_eq!(state.samples, 50);
        assert!(state.ece > 0.70, "ece was {}", state.ece);
        // Brier score converges to (0.95 - 0.10)^2 = 0.7225.
        assert!(state.brier_ema > 0.60, "brier was {}", state.brier_ema);
    }

    #[test]
    fn action_outcome_error_tracks_regime_shift() {
        let mut monitor = MetacognitiveMonitor::new();

        // Phase 1: stationary regime at actual_success = 0.9. The capability
        // model converges to predicting 0.9, so the error EMA decays.
        for _ in 0..40 {
            monitor.observe_action_outcome(1, 0.9);
        }
        let stationary = monitor.calibration_state().action_outcome_error;
        assert!(stationary < 0.05, "stationary error was {}", stationary);

        // Phase 2: sudden regime flip to actual_success = 0.1. The stale
        // prediction (~0.9) is badly wrong -> large per-trial error and the
        // EMA rises sharply.
        let shift_error = monitor.observe_action_outcome(1, 0.1);
        assert!(shift_error > 0.75, "shift error was {}", shift_error);
        assert!((monitor.last_action_outcome_error() - shift_error).abs() < 1e-6);

        // Phase 3: settle back into the new regime (0.1). The error EMA
        // converges back down as predictions catch up.
        let mut errors = [0.0f32; 40];
        for i in 0..40 {
            errors[i] = monitor.observe_action_outcome(1, 0.1);
        }
        let settled = monitor.calibration_state().action_outcome_error;
        assert!(settled < 0.05, "settled error was {}", settled);
        // Per-trial error at the end of convergence is small too.
        assert!(errors[39] < 0.05, "final trial error was {}", errors[39]);
    }
}