//! Phase 20 — Step 4A (`u-20-4-a`): Zero-heap `VisualLatentPredictor` (JEPA / PCL iSTDP).
//!
//! Predicts next-step foveal visual embedding `z_hat_(t+1)` in latent space from
//! `(z_t, action_t)` so lighting/shadow changes do not cause pixel-space false alarms,
//! while unexpected object identity changes spike `e_latent = 1 - cosine(z_actual, z_hat)`.

pub const VISUAL_EMB_DIM: usize = 384;
pub const VISUAL_LATENT_DIM: usize = 128;
pub const VISUAL_ACTION_DIM: usize = 8;

/// Result of one latent prediction + online update step (zero heap).
#[derive(Clone, Copy, Debug, Default)]
pub struct VisualLatentError {
    /// Cosine prediction error `1.0 - cos(z_actual, z_hat)` in `[0.0, 2.0]`.
    pub e_latent: f32,
    /// PCL iSTDP-suppressed effective surprise (`0.0..=1.0`).
    pub suppressed_surprise: f32,
}

/// Pre-allocated zero-heap 2-layer latent predictor (`384 -> 128 -> 384` + 8D ego-motion/gaze).
pub struct VisualLatentPredictor {
    /// Encoder projection `W_enc: 128 x 384` (row-major).
    w_enc: Box<[f32; VISUAL_LATENT_DIM * VISUAL_EMB_DIM]>,
    /// Action modulation `W_act: 128 x 8` (row-major).
    w_act: Box<[f32; VISUAL_LATENT_DIM * VISUAL_ACTION_DIM]>,
    /// Decoder readout `W_dec: 384 x 128` (row-major).
    w_dec: Box<[f32; VISUAL_EMB_DIM * VISUAL_LATENT_DIM]>,
    /// Current latent hidden state `h_t` (128D).
    h_state: [f32; VISUAL_LATENT_DIM],
    /// Last predicted embedding `z_hat` (384D).
    last_pred: [f32; VISUAL_EMB_DIM],
    /// Exponential moving baseline of `e_latent` for PCL iSTDP suppression.
    pub error_ema: f32,
    has_pred: bool,
}

impl VisualLatentPredictor {
    /// Construct deterministically from `seed` with one-time preallocation.
    pub fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            (u - 0.5) * 0.08
        };

        let mut w_enc = vec![0.0f32; VISUAL_LATENT_DIM * VISUAL_EMB_DIM].into_boxed_slice();
        let mut w_act = vec![0.0f32; VISUAL_LATENT_DIM * VISUAL_ACTION_DIM].into_boxed_slice();
        let mut w_dec = vec![0.0f32; VISUAL_EMB_DIM * VISUAL_LATENT_DIM].into_boxed_slice();

        for v in w_enc.iter_mut() {
            *v = next_f();
        }
        // Weak identity-like residual diagonal so initial predictions preserve subspace geometry.
        for i in 0..VISUAL_LATENT_DIM {
            w_enc[i * VISUAL_EMB_DIM + i] += 0.25;
            w_dec[i * VISUAL_LATENT_DIM + i] += 0.25;
        }
        for v in w_act.iter_mut() {
            *v = next_f();
        }
        for v in w_dec.iter_mut() {
            *v = next_f();
        }

        let w_enc_arr: Box<[f32; VISUAL_LATENT_DIM * VISUAL_EMB_DIM]> =
            w_enc.try_into().expect("exact w_enc size");
        let w_act_arr: Box<[f32; VISUAL_LATENT_DIM * VISUAL_ACTION_DIM]> =
            w_act.try_into().expect("exact w_act size");
        let w_dec_arr: Box<[f32; VISUAL_EMB_DIM * VISUAL_LATENT_DIM]> =
            w_dec.try_into().expect("exact w_dec size");

        Self {
            w_enc: w_enc_arr,
            w_act: w_act_arr,
            w_dec: w_dec_arr,
            h_state: [0.0; VISUAL_LATENT_DIM],
            last_pred: [0.0; VISUAL_EMB_DIM],
            error_ema: 0.25,
            has_pred: false,
        }
    }

    /// Predict next embedding `z_hat_(t+1)` from `(z_t, action_t)` with zero heap.
    pub fn predict(&mut self, z_t: &[f32; VISUAL_EMB_DIM], action: &[f32; VISUAL_ACTION_DIM]) -> &[f32; VISUAL_EMB_DIM] {
        for i in 0..VISUAL_LATENT_DIM {
            let mut sum = 0.0f32;
            let row_e = i * VISUAL_EMB_DIM;
            for (j, &zv) in z_t.iter().enumerate() {
                sum += self.w_enc[row_e + j] * zv;
            }
            let row_a = i * VISUAL_ACTION_DIM;
            for (k, &av) in action.iter().enumerate() {
                sum += self.w_act[row_a + k] * av;
            }
            // Leaky-integrator latent state with tanh nonlinearity.
            self.h_state[i] = 0.65 * self.h_state[i] + 0.35 * sum.tanh();
        }

        let mut norm_sq = 0.0f32;
        for (o, pred_slot) in self.last_pred.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            let row_d = o * VISUAL_LATENT_DIM;
            for (i, &hv) in self.h_state.iter().enumerate() {
                acc += self.w_dec[row_d + i] * hv;
            }
            let val = acc;
            *pred_slot = val;
            norm_sq += val * val;
        }
        let inv_n = 1.0 / (norm_sq.sqrt() + 1e-6);
        for v in self.last_pred.iter_mut() {
            *v *= inv_n;
        }
        self.has_pred = true;
        &self.last_pred
    }

    /// Compare actual embedding `z_next` against `last_pred`, update readout online with
    /// clamped Hebbian/delta rule + variance collapse guard, and return latent error. Zero heap.
    pub fn observe_and_update(
        &mut self,
        z_next: &[f32; VISUAL_EMB_DIM],
        lr: f32,
    ) -> VisualLatentError {
        if !self.has_pred {
            return VisualLatentError::default();
        }
        let mut dot = 0.0f32;
        let mut n_act = 0.0f32;
        let mut n_pred = 0.0f32;
        for i in 0..VISUAL_EMB_DIM {
            dot += z_next[i] * self.last_pred[i];
            n_act += z_next[i] * z_next[i];
            n_pred += self.last_pred[i] * self.last_pred[i];
        }
        let cos = (dot / ((n_act.sqrt() * n_pred.sqrt()) + 1e-6)).clamp(-1.0, 1.0);
        let e_latent = (1.0 - cos).clamp(0.0, 2.0);

        // Online clipped readout update + mild weight decay (VICReg-inspired anti-collapse).
        let eff_lr = lr.clamp(0.0, 0.5);
        for (o, &target) in z_next.iter().enumerate() {
            let err = (target - self.last_pred[o]).clamp(-1.5, 1.5);
            let row_d = o * VISUAL_LATENT_DIM;
            for (i, &hv) in self.h_state.iter().enumerate() {
                let w = self.w_dec[row_d + i] * 0.9999 + eff_lr * err * hv;
                self.w_dec[row_d + i] = w.clamp(-4.0, 4.0);
            }
        }

        // PCL iSTDP surprise suppression: predictable baseline error is suppressed.
        let excess = (e_latent - self.error_ema * 0.85).max(0.0);
        self.error_ema = self.error_ema * 0.92 + e_latent * 0.08;
        let suppressed_surprise = (excess * 1.5).clamp(0.0, 1.0);

        VisualLatentError {
            e_latent,
            suppressed_surprise,
        }
    }

    /// Combined multi-cue object error `E = alpha*e_latent + beta*e_reproj + gamma*e_temporal`.
    pub fn combined_object_error(e_latent: f32, e_reproj_norm: f32, e_temporal: f32) -> f32 {
        (0.55 * e_latent + 0.25 * e_reproj_norm + 0.20 * e_temporal).clamp(0.0, 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_unit_vec(seed: u64) -> [f32; VISUAL_EMB_DIM] {
        let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut v = [0.0f32; VISUAL_EMB_DIM];
        let mut norm_sq = 0.0f32;
        for slot in v.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = (((s >> 32) as u32) as f32) / (u32::MAX as f32) - 0.5;
            *slot = x;
            norm_sq += x * x;
        }
        let inv = 1.0 / (norm_sq.sqrt() + 1e-6);
        for slot in v.iter_mut() {
            *slot *= inv;
        }
        v
    }

    #[test]
    fn visual_latent_predictor_reduces_error_and_spikes_on_unexpected_object() {
        let mut pred = VisualLatentPredictor::new(77);
        let obj_a = make_unit_vec(101);
        let obj_a_next = make_unit_vec(202);
        let obj_b = make_unit_vec(999);
        let act = [0.25, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let _ = pred.predict(&obj_a, &act);
        let first_err = pred.observe_and_update(&obj_a_next, 0.25).e_latent;

        let mut adapted_err = first_err;
        for _ in 0..80 {
            let _ = pred.predict(&obj_a, &act);
            adapted_err = pred.observe_and_update(&obj_a_next, 0.25).e_latent;
        }
        assert!(
            adapted_err < first_err * 0.6,
            "expected >=40% latent error reduction: first={first_err}, adapted={adapted_err}"
        );

        let _ = pred.predict(&obj_a, &act);
        let spike_err = pred.observe_and_update(&obj_b, 0.25).e_latent;
        assert!(
            spike_err > adapted_err * 3.0,
            "expected >=3x latent error spike on unexpected object: adapted={adapted_err}, spike={spike_err}"
        );
    }
}
