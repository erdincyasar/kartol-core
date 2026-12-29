//! Zero-heap maximum-capacity `WorldModel` (Phase 18 Step 2B).
//!
//! Predicts the **next event** instead of passively recording the world:
//!
//! - `WM_LATENT_DIM = 512` latent state vector `z_t ∈ R^512`
//! - `WM_EVENT_DIM = 256` event representation `o_t ∈ R^256`
//! - `WM_ACTION_DIM = 64` action representation `a_t ∈ R^64`
//! - Deterministic transition `h_t = tanh(U_z (V_z z_t) + W_o o_t + W_a a_t + b_z)`
//!   with gated latent update `z_{t+1} = (1 − α) z_t + α h_t`, `α = 0.35`
//! - Next-event readout `ô_{t+1} = W_out z_{t+1} + b_out` and prediction
//!   error `e_t = o_{t+1} − ô_{t+1}` with `MSE = (1/256) Σ e_t[i]²`
//! - Online (clipped) readout update plus a pure-Rust little-endian binary
//!   codec (`encode_binary` / `decode_binary`)
//!
//! **Zero-heap hot loop.** Every weight matrix (`v_z: 64×512`, `u_z: 512×64`,
//! `w_o: 512×256`, `w_a: 512×64`, `w_out: 256×512`, ~1.4 MiB total) is
//! preallocated once inside [`WorldModel::new`]; `step_and_predict` and
//! `observe_next_and_update` perform zero heap allocations. The rank-`64`
//! factorized transition keeps the working set L2/L3-cache friendly.
//!
//! Dependencies: `std` + `rand_chacha` only (no new crates, 0 MB VRAM,
//! no self-prefixed labels).

use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Latent state dimension `z_t ∈ R^512`.
pub const WM_LATENT_DIM: usize = 512;
/// Event representation dimension `o_t ∈ R^256`.
pub const WM_EVENT_DIM: usize = 256;
/// Action representation dimension `a_t ∈ R^64`.
pub const WM_ACTION_DIM: usize = 64;
/// Rank of the factorized transition matrices (`V_z`, `U_z`).
pub const WM_RANK: usize = 64;

/// Gated latent-update mixing coefficient: `z_{t+1} = (1 − α) z_t + α h_t`.
const WM_GATE_ALPHA: f32 = 0.35;
/// Default eligibility trace decay factor `λ ∈ [0.9, 0.99]`.
const WM_TRACE_DECAY: f32 = 0.95;
/// Clamp bound on accumulated eligibility traces to prevent runaway growth.
const WM_TRACE_CLAMP: f32 = 10.0;
/// Relative learning rate scale for online transition weight updates (`U_z`, `V_z`).
const WM_TRANSITION_LR_SCALE: f32 = 0.05;
/// Weight clamp bound for online transition updates (`U_z`, `V_z`).
const WM_TRANSITION_WEIGHT_CLAMP: f32 = 2.0;
/// Little-endian binary codec magic header.
const WM_BINARY_MAGIC: &[u8; 8] = b"KRTLWM01";
/// Total floats serialized by [`WorldModel::encode_binary`].
const WM_ENCODED_FLOATS: usize = WM_LATENT_DIM // z
    + WM_LATENT_DIM // b_z
    + WM_RANK * WM_LATENT_DIM // v_z
    + WM_LATENT_DIM * WM_RANK // u_z
    + WM_LATENT_DIM * WM_EVENT_DIM // w_o
    + WM_LATENT_DIM * WM_ACTION_DIM // w_a
    + WM_EVENT_DIM * WM_LATENT_DIM // w_out
    + WM_EVENT_DIM; // b_out

/// Prediction-error report returned by [`WorldModel::observe_next_and_update`].
#[derive(Debug, Clone, Copy)]
pub struct WorldModelError {
    /// Mean squared error `(1/256) Σ e_t[i]²` over the event dimension.
    pub mse: f32,
    /// Euclidean norm `‖e_t‖₂` of the residual.
    pub l2_norm: f32,
    /// Per-dimension residual `e_t = o_{t+1} − ô_{t+1}`.
    pub residual: [f32; WM_EVENT_DIM],
}

/// Maximum-capacity zero-heap world model with deterministic transition,
/// next-event readout, online readout updates and a binary codec.
pub struct WorldModel {
    /// Current latent state `z_t`.
    z: [f32; WM_LATENT_DIM],
    /// Rank projection `V_z: 64×512` (row-major).
    v_z: Box<[f32; WM_RANK * WM_LATENT_DIM]>,
    /// Rank lift `U_z: 512×64` (row-major).
    u_z: Box<[f32; WM_LATENT_DIM * WM_RANK]>,
    /// Event input `W_o: 512×256` (row-major).
    w_o: Box<[f32; WM_LATENT_DIM * WM_EVENT_DIM]>,
    /// Action input `W_a: 512×64` (row-major).
    w_a: Box<[f32; WM_LATENT_DIM * WM_ACTION_DIM]>,
    /// Next-event readout `W_out: 256×512` (row-major).
    w_out: Box<[f32; WM_EVENT_DIM * WM_LATENT_DIM]>,
    /// Transition bias `b_z`.
    b_z: [f32; WM_LATENT_DIM],
    /// Readout bias `b_out`.
    b_out: [f32; WM_EVENT_DIM],
    /// Scratch buffer for the rank projection `V_z z_t`.
    rank_scratch: [f32; WM_RANK],
    /// Scratch buffer for the hidden state `h_t`.
    hidden_scratch: [f32; WM_LATENT_DIM],
    /// Pre-update latent state `z_t` captured before the gated update
    /// `z_{t+1} = (1 − α) z_t + α h_t` (pre-synaptic input to `V_z`).
    prev_z: [f32; WM_LATENT_DIM],
    /// Eligibility trace for rank lift `U_z: 512×64` (row-major).
    eligibility_u_z: Box<[f32; WM_LATENT_DIM * WM_RANK]>,
    /// Eligibility trace for rank projection `V_z: 64×512` (row-major).
    eligibility_v_z: Box<[f32; WM_RANK * WM_LATENT_DIM]>,
    /// Phase 19 Step 2: W_o eligibility traces for event projection learning.
    eligibility_w_o: Box<[f32; WM_LATENT_DIM * WM_EVENT_DIM]>,

    /// Phase 19 Step 2: W_a eligibility traces for action projection learning.
    eligibility_w_a: Box<[f32; WM_LATENT_DIM * WM_ACTION_DIM]>,

    /// Decay factor `λ` for eligibility traces.
    trace_decay: f32,
    /// Prediction produced by the most recent [`WorldModel::step_and_predict`].
    last_pred: [f32; WM_EVENT_DIM],
    /// Deterministic PRNG, used only during construction.
    rng: ChaCha8Rng,
}

/// Allocate a zero-initialized heap array directly without a large stack copy.
fn zeroed_box<const N: usize>() -> Box<[f32; N]> {
    vec![0.0f32; N]
        .into_boxed_slice()
        .try_into()
        .expect("vec length matches const N")
}

/// Fill `dst` with deterministic uniforms in `[-scale, +scale]`.
fn fill_uniform(rng: &mut ChaCha8Rng, dst: &mut [f32], scale: f32) {
    for slot in dst.iter_mut() {
        *slot = ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale;
    }
}

/// Deserialize `n` little-endian `f32`s starting at `*off`, advancing `*off`.
fn take_floats(bytes: &[u8], off: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let end = match off.checked_add(n * 4) {
        Some(e) if e <= bytes.len() => e,
        _ => return Err(format!("truncated buffer: need {} bytes at offset {}", n * 4, *off)),
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&bytes[*off + i * 4..*off + i * 4 + 4]);
        out.push(f32::from_le_bytes(buf));
    }
    *off = end;
    Ok(out)
}

/// AVX2-friendly 4-way unrolled dot product (slice lengths must match).
#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for k in 0..chunks {
        let i = k * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

impl WorldModel {
    /// Construct the model with one-time preallocation (~1.4 MiB of weights)
    /// and deterministic Xavier-style uniform initialization from `seed`.
    pub fn new(seed: u64) -> Self {
        let rng = ChaCha8Rng::seed_from_u64(seed);
        let mut wm = Self {
            z: [0.0; WM_LATENT_DIM],
            v_z: Box::new([0.0; WM_RANK * WM_LATENT_DIM]),
            u_z: Box::new([0.0; WM_LATENT_DIM * WM_RANK]),
            w_o: Box::new([0.0; WM_LATENT_DIM * WM_EVENT_DIM]),
            w_a: Box::new([0.0; WM_LATENT_DIM * WM_ACTION_DIM]),
            w_out: Box::new([0.0; WM_EVENT_DIM * WM_LATENT_DIM]),
            b_z: [0.0; WM_LATENT_DIM],
            b_out: [0.0; WM_EVENT_DIM],
            rank_scratch: [0.0; WM_RANK],
            hidden_scratch: [0.0; WM_LATENT_DIM],
            prev_z: [0.0; WM_LATENT_DIM],
            eligibility_u_z: zeroed_box(),
            eligibility_v_z: zeroed_box(),
            eligibility_w_o: zeroed_box(),
            eligibility_w_a: zeroed_box(),
            trace_decay: WM_TRACE_DECAY,
            last_pred: [0.0; WM_EVENT_DIM],
            rng,
        };
        let scale_vz = 1.0 / (WM_LATENT_DIM as f32).sqrt();
        let scale_uz = 1.0 / (WM_RANK as f32).sqrt();
        let scale_wo = 1.0 / (WM_EVENT_DIM as f32).sqrt();
        let scale_wa = 1.0 / (WM_ACTION_DIM as f32).sqrt();
        let scale_wout = 1.0 / (WM_LATENT_DIM as f32).sqrt();
        fill_uniform(&mut wm.rng, &mut wm.v_z[..], scale_vz);
        fill_uniform(&mut wm.rng, &mut wm.u_z[..], scale_uz);
        fill_uniform(&mut wm.rng, &mut wm.w_o[..], scale_wo);
        fill_uniform(&mut wm.rng, &mut wm.w_a[..], scale_wa);
        fill_uniform(&mut wm.rng, &mut wm.w_out[..], scale_wout);
        wm
    }

    /// Deterministic transition + next-event prediction.
    ///
    /// `h_t = tanh(U_z (V_z z_t) + W_o o_t + W_a a_t + b_z)`, then the gated
    /// latent update `z_{t+1} = (1 − α) z_t + α h_t` and the readout
    /// `ô_{t+1} = W_out z_{t+1} + b_out`. Zero heap allocation.
    pub fn step_and_predict(
        &mut self,
        obs: &[f32; WM_EVENT_DIM],
        action: &[f32; WM_ACTION_DIM],
    ) -> [f32; WM_EVENT_DIM] {
        // Capture pre-update latent state z_t for V_z eligibility trace.
        self.prev_z = self.z;

        // Rank projection: r = V_z z_t.
        for r in 0..WM_RANK {
            let row = &self.v_z[r * WM_LATENT_DIM..(r + 1) * WM_LATENT_DIM];
            self.rank_scratch[r] = dot_f32_unrolled(row, &self.z);
        }
        // Hidden state: h_t = tanh(U_z r + W_o o_t + W_a a_t + b_z).
        for i in 0..WM_LATENT_DIM {
            let row_u = &self.u_z[i * WM_RANK..(i + 1) * WM_RANK];
            let row_o = &self.w_o[i * WM_EVENT_DIM..(i + 1) * WM_EVENT_DIM];
            let row_a = &self.w_a[i * WM_ACTION_DIM..(i + 1) * WM_ACTION_DIM];
            let acc = self.b_z[i]
                + dot_f32_unrolled(row_u, &self.rank_scratch)
                + dot_f32_unrolled(row_o, obs)
                + dot_f32_unrolled(row_a, action);
            self.hidden_scratch[i] = acc.tanh();
        }
        // Gated latent update: z_{t+1} = (1 − α) z_t + α h_t.
        for i in 0..WM_LATENT_DIM {
            self.z[i] = (1.0 - WM_GATE_ALPHA) * self.z[i] + WM_GATE_ALPHA * self.hidden_scratch[i];
        }

        // Eligibility trace decay + accumulation (zero-heap, e-prop style).
        // U_z[i, r] sensitivity: ∂z_{t+1}[i] / ∂U_z[i, r] = α (1 − h_t[i]²) r_t[r].
        let decay = self.trace_decay;
        for i in 0..WM_LATENT_DIM {
            let h = self.hidden_scratch[i];
            let post_deriv = WM_GATE_ALPHA * (1.0 - h * h);
            let row = &mut self.eligibility_u_z[i * WM_RANK..(i + 1) * WM_RANK];
            for r in 0..WM_RANK {
                row[r] = (row[r] * decay + post_deriv * self.rank_scratch[r])
                    .clamp(-WM_TRACE_CLAMP, WM_TRACE_CLAMP);
            }
        }
        // V_z[r, j] sensitivity: ∂r_t[r] / ∂V_z[r, j] = z_t[j] (prev_z),
        // damped by positive rank-saturation factor 1 / (1 + r_t[r]²) to
        // preserve gradient sign while bounding saturated rank channels.
        for r in 0..WM_RANK {
            let r_val = self.rank_scratch[r];
            let rank_gain = WM_GATE_ALPHA / (1.0 + r_val * r_val);
            let row = &mut self.eligibility_v_z[r * WM_LATENT_DIM..(r + 1) * WM_LATENT_DIM];
            for j in 0..WM_LATENT_DIM {
                row[j] = (row[j] * decay + rank_gain * self.prev_z[j])
                    .clamp(-WM_TRACE_CLAMP, WM_TRACE_CLAMP);
            }
        }
        // Phase 19 Step 2: W_o[i, j] sensitivity: ∂h_t[i] / ∂W_o[i, j] = obs[j] * (1 - h_t[i]²).
        for i in 0..WM_LATENT_DIM {
            let h = self.hidden_scratch[i];
            let post_deriv = WM_GATE_ALPHA * (1.0 - h * h);
            let row = &mut self.eligibility_w_o[i * WM_EVENT_DIM..(i + 1) * WM_EVENT_DIM];
            for j in 0..WM_EVENT_DIM {
                row[j] = (row[j] * decay + post_deriv * obs[j])
                    .clamp(-WM_TRACE_CLAMP, WM_TRACE_CLAMP);
            }
        }

        // Phase 19 Step 2: W_a[i, j] sensitivity: ∂h_t[i] / ∂W_a[i, j] = action[j] * (1 - h_t[i]²).
        for i in 0..WM_LATENT_DIM {
            let h = self.hidden_scratch[i];
            let post_deriv = WM_GATE_ALPHA * (1.0 - h * h);
            let row = &mut self.eligibility_w_a[i * WM_ACTION_DIM..(i + 1) * WM_ACTION_DIM];
            for j in 0..WM_ACTION_DIM {
                row[j] = (row[j] * decay + post_deriv * action[j])
                    .clamp(-WM_TRACE_CLAMP, WM_TRACE_CLAMP);
            }
        }
        // Next-event readout: ô_{t+1} = W_out z_{t+1} + b_out.
        let mut pred = [0.0f32; WM_EVENT_DIM];
        for i in 0..WM_EVENT_DIM {
            let row = &self.w_out[i * WM_LATENT_DIM..(i + 1) * WM_LATENT_DIM];
            pred[i] = self.b_out[i] + dot_f32_unrolled(row, &self.z);
        }
        self.last_pred = pred;
        pred
    }

    /// Score the prediction of the previous [`WorldModel::step_and_predict`]
    /// call against the actually observed next event and apply:
    /// 1. Online clipped readout update (`W_out`, clamped to `[-4, 4]`),
    /// 2. Phase 3 e-prop transition learning: backproject the readout residual
    ///    through `W_out^T` onto latent space (`delta_z`) and `U_z^T` onto rank
    ///    space (`delta_r`), then update `U_z` and `V_z` via their eligibility
    ///    traces at `0.05 * lr`, clamped to `[-2.0, 2.0]`.
    /// Zero heap allocation.
    pub fn observe_next_and_update(
        &mut self,
        actual_next: &[f32; WM_EVENT_DIM],
        lr: f32,
    ) -> WorldModelError {
        let mut residual = [0.0f32; WM_EVENT_DIM];
        let mut sq_sum = 0.0f32;
        for i in 0..WM_EVENT_DIM {
            let e = actual_next[i] - self.last_pred[i];
            residual[i] = e;
            sq_sum += e * e;
        }
        if lr > 0.0 {
            // 1. Backproject clipped readout residual to latent space (pre-update W_out).
            let mut delta_z = [0.0f32; WM_LATENT_DIM];
            for i in 0..WM_EVENT_DIM {
                let e = residual[i].clamp(-2.0, 2.0);
                let row = &self.w_out[i * WM_LATENT_DIM..(i + 1) * WM_LATENT_DIM];
                for j in 0..WM_LATENT_DIM {
                    delta_z[j] += row[j] * e;
                }
            }
            let inv_ev = 1.0 / WM_EVENT_DIM as f32;
            for dz in delta_z.iter_mut() {
                *dz = (*dz * inv_ev).clamp(-1.0, 1.0);
            }

            // 2. Project latent error into rank-64 space (pre-update U_z) for V_z credit.
            let mut delta_r = [0.0f32; WM_RANK];
            for i in 0..WM_LATENT_DIM {
                let dz = delta_z[i];
                let u_row = &self.u_z[i * WM_RANK..(i + 1) * WM_RANK];
                for r in 0..WM_RANK {
                    delta_r[r] += u_row[r] * dz;
                }
            }
            let inv_lat = 1.0 / WM_LATENT_DIM as f32;
            for dr in delta_r.iter_mut() {
                *dr = (*dr * inv_lat).clamp(-1.0, 1.0);
            }

            // 3. Online readout update (clipped).
            for i in 0..WM_EVENT_DIM {
                let gain = lr * residual[i].clamp(-2.0, 2.0);
                let row = &mut self.w_out[i * WM_LATENT_DIM..(i + 1) * WM_LATENT_DIM];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = (*slot + gain * self.z[j]).clamp(-4.0, 4.0);
                }
            }

            // 4. Phase 3 online transition update via eligibility traces (clipped).
            let lr_trans = WM_TRANSITION_LR_SCALE * lr;
            for i in 0..WM_LATENT_DIM {
                let gain = lr_trans * delta_z[i];
                let u_row = &mut self.u_z[i * WM_RANK..(i + 1) * WM_RANK];
                let e_row = &self.eligibility_u_z[i * WM_RANK..(i + 1) * WM_RANK];
                for r in 0..WM_RANK {
                    u_row[r] = (u_row[r] + gain * e_row[r])
                        .clamp(-WM_TRANSITION_WEIGHT_CLAMP, WM_TRANSITION_WEIGHT_CLAMP);
                }
            }
            for r in 0..WM_RANK {
                let gain = lr_trans * delta_r[r];
                let v_row = &mut self.v_z[r * WM_LATENT_DIM..(r + 1) * WM_LATENT_DIM];
                let e_row = &self.eligibility_v_z[r * WM_LATENT_DIM..(r + 1) * WM_LATENT_DIM];
                for j in 0..WM_LATENT_DIM {
                    v_row[j] = (v_row[j] + gain * e_row[j])
                        .clamp(-WM_TRANSITION_WEIGHT_CLAMP, WM_TRANSITION_WEIGHT_CLAMP);
                }
            }
            // Phase 19 Step 3: online W_o and W_a updates via eligibility traces (clipped).
            for i in 0..WM_LATENT_DIM {
                let gain = lr_trans * delta_z[i];
                let wo_row = &mut self.w_o[i * WM_EVENT_DIM..(i + 1) * WM_EVENT_DIM];
                let eo_row = &self.eligibility_w_o[i * WM_EVENT_DIM..(i + 1) * WM_EVENT_DIM];
                for j in 0..WM_EVENT_DIM {
                    wo_row[j] = (wo_row[j] + gain * eo_row[j])
                        .clamp(-WM_TRANSITION_WEIGHT_CLAMP, WM_TRANSITION_WEIGHT_CLAMP);
                }
                let wa_row = &mut self.w_a[i * WM_ACTION_DIM..(i + 1) * WM_ACTION_DIM];
                let ea_row = &self.eligibility_w_a[i * WM_ACTION_DIM..(i + 1) * WM_ACTION_DIM];
                for j in 0..WM_ACTION_DIM {
                    wa_row[j] = (wa_row[j] + gain * ea_row[j])
                        .clamp(-WM_TRANSITION_WEIGHT_CLAMP, WM_TRANSITION_WEIGHT_CLAMP);
                }
            }
        }
        WorldModelError {
            mse: sq_sum / WM_EVENT_DIM as f32,
            l2_norm: sq_sum.sqrt(),
            residual,
        }
    }

    /// Current latent state `z_t` (read-only view).
    pub fn latent_state(&self) -> &[f32; WM_LATENT_DIM] {
        &self.z
    }

    /// Persistence-forecast baseline MSE: predicting `next = prev`.
    pub fn persistence_mse(prev: &[f32; WM_EVENT_DIM], next: &[f32; WM_EVENT_DIM]) -> f32 {
        let mut acc = 0.0f32;
        for i in 0..WM_EVENT_DIM {
            let d = next[i] - prev[i];
            acc += d * d;
        }
        acc / WM_EVENT_DIM as f32
    }

    /// Load distilled readout parameters (`w_out` flat `256×512`, then
    /// `b_out`). Returns `false` on shape mismatch; `true` on success.
    pub fn load_distilled_params(&mut self, w_out: &[f32], b_out: &[f32]) -> bool {
        if w_out.len() != WM_EVENT_DIM * WM_LATENT_DIM || b_out.len() != WM_EVENT_DIM {
            return false;
        }
        self.w_out.copy_from_slice(w_out);
        self.b_out.copy_from_slice(b_out);
        self.prev_z.fill(0.0);
        self.eligibility_u_z.fill(0.0);
        self.eligibility_v_z.fill(0.0);
        self.eligibility_w_o.fill(0.0);
        self.eligibility_w_a.fill(0.0);
        true
    }

    /// Load ALL seven A100-distilled transition + readout matrices in exact
    /// row-major layout (`v_z: 64×512`, `u_z: 512×64`, `w_o: 512×256`,
    /// `w_a: 512×64`, `b_z: 512`, `w_out: 256×512`, `b_out: 256`).
    /// Validates every shape before mutating any field.
    #[allow(clippy::too_many_arguments)]
    pub fn load_full_distilled(
        &mut self,
        v_z: &[f32],
        u_z: &[f32],
        w_o: &[f32],
        w_a: &[f32],
        b_z: &[f32],
        w_out: &[f32],
        b_out: &[f32],
    ) -> bool {
        if v_z.len() != WM_RANK * WM_LATENT_DIM
            || u_z.len() != WM_LATENT_DIM * WM_RANK
            || w_o.len() != WM_LATENT_DIM * WM_EVENT_DIM
            || w_a.len() != WM_LATENT_DIM * WM_ACTION_DIM
            || b_z.len() != WM_LATENT_DIM
            || w_out.len() != WM_EVENT_DIM * WM_LATENT_DIM
            || b_out.len() != WM_EVENT_DIM
        {
            return false;
        }
        self.v_z.copy_from_slice(v_z);
        self.u_z.copy_from_slice(u_z);
        self.w_o.copy_from_slice(w_o);
        self.w_a.copy_from_slice(w_a);
        self.b_z.copy_from_slice(b_z);
        self.w_out.copy_from_slice(w_out);
        self.b_out.copy_from_slice(b_out);
        self.prev_z.fill(0.0);
        self.eligibility_u_z.fill(0.0);
        self.eligibility_v_z.fill(0.0);
        self.eligibility_w_o.fill(0.0);
        self.eligibility_w_a.fill(0.0);
        true
    }

    /// Serialize the full model state to a little-endian binary buffer
    /// (magic `KRTLWM01` header + fixed-order floats).
    pub fn encode_binary(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(WM_BINARY_MAGIC.len() + WM_ENCODED_FLOATS * 4);
        buf.extend_from_slice(WM_BINARY_MAGIC);
        let chunks: [&[f32]; 8] = [
            &self.z,
            &self.b_z,
            &self.v_z[..],
            &self.u_z[..],
            &self.w_o[..],
            &self.w_a[..],
            &self.w_out[..],
            &self.b_out,
        ];
        for chunk in chunks {
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf
    }

    /// Deserialize a buffer produced by [`WorldModel::encode_binary`].
    /// Returns `Err` on a bad magic header or a truncated/oversized buffer.
    pub fn decode_binary(bytes: &[u8]) -> Result<WorldModel, String> {
        if bytes.len() < WM_BINARY_MAGIC.len() || &bytes[..WM_BINARY_MAGIC.len()] != WM_BINARY_MAGIC
        {
            return Err("invalid WorldModel binary magic header".to_string());
        }
        if bytes.len() != WM_BINARY_MAGIC.len() + WM_ENCODED_FLOATS * 4 {
            return Err(format!(
                "unexpected WorldModel buffer length: expected {}, got {}",
                WM_BINARY_MAGIC.len() + WM_ENCODED_FLOATS * 4,
                bytes.len()
            ));
        }
        let mut off = WM_BINARY_MAGIC.len();
        let z = take_floats(bytes, &mut off, WM_LATENT_DIM)?;
        let b_z = take_floats(bytes, &mut off, WM_LATENT_DIM)?;
        let v_z = take_floats(bytes, &mut off, WM_RANK * WM_LATENT_DIM)?;
        let u_z = take_floats(bytes, &mut off, WM_LATENT_DIM * WM_RANK)?;
        let w_o = take_floats(bytes, &mut off, WM_LATENT_DIM * WM_EVENT_DIM)?;
        let w_a = take_floats(bytes, &mut off, WM_LATENT_DIM * WM_ACTION_DIM)?;
        let w_out = take_floats(bytes, &mut off, WM_EVENT_DIM * WM_LATENT_DIM)?;
        let b_out = take_floats(bytes, &mut off, WM_EVENT_DIM)?;
        Ok(WorldModel {
            z: z.try_into().expect("z length validated by take_floats"),
            b_z: b_z.try_into().expect("b_z length validated by take_floats"),
            v_z: v_z
                .into_boxed_slice()
                .try_into()
                .expect("v_z length validated by take_floats"),
            u_z: u_z
                .into_boxed_slice()
                .try_into()
                .expect("u_z length validated by take_floats"),
            w_o: w_o
                .into_boxed_slice()
                .try_into()
                .expect("w_o length validated by take_floats"),
            w_a: w_a
                .into_boxed_slice()
                .try_into()
                .expect("w_a length validated by take_floats"),
            w_out: w_out
                .into_boxed_slice()
                .try_into()
                .expect("w_out length validated by take_floats"),
            b_out: b_out
                .try_into()
                .expect("b_out length validated by take_floats"),
            rank_scratch: [0.0; WM_RANK],
            hidden_scratch: [0.0; WM_LATENT_DIM],
            prev_z: [0.0; WM_LATENT_DIM],
            eligibility_u_z: zeroed_box(),
            eligibility_v_z: zeroed_box(),
            eligibility_w_o: zeroed_box(),
            eligibility_w_a: zeroed_box(),
            trace_decay: WM_TRACE_DECAY,
            last_pred: [0.0; WM_EVENT_DIM],
            rng: ChaCha8Rng::seed_from_u64(0),
        })
    }

    /// Compute cognitive uncertainty based on prediction error and model confidence.
    /// Returns a value in [0, 1] where higher values indicate greater uncertainty.
    pub fn compute_uncertainty(&self) -> f32 {
        // Estimate MSE from residual norm if available, otherwise use trace-based heuristic
        // Since we don't store last_pred_mse, we'll compute a proxy from eligibility traces
        
        // Confidence factor: how much the model has learned recently
        // If eligibility traces are large, we're in a high-learning phase (higher uncertainty)
        let trace_norm: f32 = self.eligibility_u_z.iter()
            .chain(self.eligibility_v_z.iter())
            .map(|x| x.abs())
            .sum::<f32>() / ((WM_LATENT_DIM * WM_RANK + WM_RANK * WM_LATENT_DIM) as f32);
        
        // Normalize trace norm to [0, 1] range (typical values ~0.1-0.5)
        let learning_phase = (trace_norm * 2.0).min(1.0);
        
        // For now, uncertainty is primarily driven by learning phase
        // In future iterations, we could add actual MSE tracking
        learning_phase.clamp(0.0, 1.0)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 4-state 256D periodic event sequence: state `k` has a
    /// `1.0` at every index `i` with `i % 4 == k`.
    fn periodic_states() -> [[f32; WM_EVENT_DIM]; 4] {
        let mut states = [[0.0f32; WM_EVENT_DIM]; 4];
        for (k, state) in states.iter_mut().enumerate() {
            for (i, slot) in state.iter_mut().enumerate() {
                if i % 4 == k {
                    *slot = 1.0;
                }
            }
        }
        states
    }

    /// One-hot action identifying the current state index.
    fn periodic_action(k: usize) -> [f32; WM_ACTION_DIM] {
        let mut a = [0.0f32; WM_ACTION_DIM];
        a[k] = 1.0;
        a
    }

    #[test]
    fn world_model_512d_beats_persistence_baseline_on_periodic_sequence() {
        let states = periodic_states();
        let mut wm = WorldModel::new(0x182B);
        let lr = 0.1f32;
        // 250 online-learning steps over the 4-state periodic sequence.
        for step in 0..250 {
            let k = step % 4;
            wm.step_and_predict(&states[k], &periodic_action(k));
            wm.observe_next_and_update(&states[(k + 1) % 4], lr);
        }
        // Evaluation: two full cycles without updates; score the second cycle.
        let mut model_sq = 0.0f32;
        for cycle in 0..2 {
            for k in 0..4 {
                let pred = wm.step_and_predict(&states[k], &periodic_action(k));
                if cycle == 1 {
                    let next = &states[(k + 1) % 4];
                    for i in 0..WM_EVENT_DIM {
                        let d = next[i] - pred[i];
                        model_sq += d * d;
                    }
                }
            }
        }
        let model_mse = model_sq / (4 * WM_EVENT_DIM) as f32;
        let persistence = WorldModel::persistence_mse(&states[3], &states[0]);
        println!("model_mse={model_mse:.6} persistence_mse={persistence:.6}");
        assert!(
            model_mse < persistence * 0.70,
            "WorldModel MSE {model_mse:.6} must beat persistence baseline \
             {persistence:.6} by at least 30% (KCC-GATE-2 targets >= 15%)"
        );
    }

    #[test]
    fn world_model_prediction_error_spikes_on_unexpected_transition() {
        let states = periodic_states();
        let mut wm = WorldModel::new(7);
        for step in 0..200 {
            let k = step % 4;
            wm.step_and_predict(&states[k], &periodic_action(k));
            wm.observe_next_and_update(&states[(k + 1) % 4], 0.1);
        }
        // Baseline: error on the *expected* next event (no weight update).
        let k = 200 % 4;
        wm.step_and_predict(&states[k], &periodic_action(k));
        let baseline = wm.observe_next_and_update(&states[(k + 1) % 4], 0.0);
        // Unexpected event: high-amplitude alternating burst, far off-manifold.
        let mut surprise = [0.0f32; WM_EVENT_DIM];
        for (i, slot) in surprise.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 5.0 } else { -5.0 };
        }
        let spike = wm.observe_next_and_update(&surprise, 0.0);
        println!("baseline_mse={:.6} spike_mse={:.6}", baseline.mse, spike.mse);
        assert!(
            spike.mse >= 3.0 * baseline.mse,
            "prediction error must spike >= 3x on unexpected transition \
             (baseline {:?}, spike {:?})",
            baseline.mse,
            spike.mse
        );
    }

    #[test]
    fn world_model_binary_roundtrip_bit_exact() {
        let states = periodic_states();
        let mut wm = WorldModel::new(99);
        for step in 0..40 {
            let k = step % 4;
            wm.step_and_predict(&states[k], &periodic_action(k));
            wm.observe_next_and_update(&states[(k + 1) % 4], 0.05);
        }
        let bytes = wm.encode_binary();
        let mut decoded = WorldModel::decode_binary(&bytes).expect("full buffer must decode");
        let obs = states[2];
        let action = periodic_action(2);
        let before = wm.step_and_predict(&obs, &action);
        let after = decoded.step_and_predict(&obs, &action);
        assert_eq!(before, after, "roundtrip prediction must be bit-exact");
        assert!(
            WorldModel::decode_binary(&bytes[..bytes.len() - 1]).is_err(),
            "truncated buffer must fail to decode"
        );
    }

    #[test]
    fn world_model_eligibility_traces_accumulate_and_decay() {
        let states = periodic_states();
        let mut wm = WorldModel::new(0xE116);
        assert!(wm.eligibility_u_z.iter().all(|&v| v == 0.0));
        assert!(wm.eligibility_v_z.iter().all(|&v| v == 0.0));

        // Step 0 starts from z = 0, so rank_scratch and prev_z are 0;
        // step 1+ has non-zero z_t and r_t, populating both traces.
        for step in 0..16 {
            let k = step % 4;
            wm.step_and_predict(&states[k], &periodic_action(k));
        }

        let u_norm: f32 = wm.eligibility_u_z.iter().map(|v| v * v).sum::<f32>().sqrt();
        let v_norm: f32 = wm.eligibility_v_z.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(u_norm > 1e-3, "eligibility_u_z must accumulate (norm={u_norm})");
        assert!(v_norm > 1e-3, "eligibility_v_z must accumulate (norm={v_norm})");
        assert!(
            wm.eligibility_u_z
                .iter()
                .all(|&v| v.is_finite() && v.abs() <= WM_TRACE_CLAMP),
            "eligibility_u_z must stay finite and within ±WM_TRACE_CLAMP"
        );
        assert!(
            wm.eligibility_v_z
                .iter()
                .all(|&v| v.is_finite() && v.abs() <= WM_TRACE_CLAMP),
            "eligibility_v_z must stay finite and within ±WM_TRACE_CLAMP"
        );

        // Zeroing latent state and inputs must cause traces to decay strictly.
        wm.z.fill(0.0);
        let zero_obs = [0.0f32; WM_EVENT_DIM];
        let zero_act = [0.0f32; WM_ACTION_DIM];
        wm.step_and_predict(&zero_obs, &zero_act);
        let u_norm_after: f32 = wm.eligibility_u_z.iter().map(|v| v * v).sum::<f32>().sqrt();
        let v_norm_after: f32 = wm.eligibility_v_z.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (u_norm_after - u_norm * WM_TRACE_DECAY).abs() < 1e-3,
            "eligibility_u_z should decay by trace_decay ({u_norm} -> {u_norm_after})"
        );
        assert!(
            (v_norm_after - v_norm * WM_TRACE_DECAY).abs() < 1e-3,
            "eligibility_v_z should decay by trace_decay ({v_norm} -> {v_norm_after})"
        );
    }

    #[test]
    fn world_model_phase3_updates_transition_weights_and_stays_bounded() {
        let states = periodic_states();
        let mut wm = WorldModel::new(0x5A3E);
        let u_before: Vec<f32> = wm.u_z.iter().copied().collect();
        let v_before: Vec<f32> = wm.v_z.iter().copied().collect();
        let wo_before: Vec<f32> = wm.w_o.iter().copied().collect();
        let wa_before: Vec<f32> = wm.w_a.iter().copied().collect();

        // lr = 0.0 must leave transition weights bit-exact unchanged.
        wm.step_and_predict(&states[0], &periodic_action(0));
        wm.observe_next_and_update(&states[1], 0.0);
        assert_eq!(wm.u_z.as_slice(), u_before.as_slice());
        assert_eq!(wm.v_z.as_slice(), v_before.as_slice());
        assert_eq!(wm.w_o.as_slice(), wo_before.as_slice());
        assert_eq!(wm.w_a.as_slice(), wa_before.as_slice());

        // Online updates with lr > 0 must adapt U_z, V_z, W_o, W_a within [-2, 2].
        for step in 0..40 {
            let k = step % 4;
            wm.step_and_predict(&states[k], &periodic_action(k));
            wm.observe_next_and_update(&states[(k + 1) % 4], 0.05);
        }
        let u_diff: f32 = wm
            .u_z
            .iter()
            .zip(u_before.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let v_diff: f32 = wm
            .v_z
            .iter()
            .zip(v_before.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let wo_diff: f32 = wm
            .w_o
            .iter()
            .zip(wo_before.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let wa_diff: f32 = wm
            .w_a
            .iter()
            .zip(wa_before.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(u_diff > 1e-4, "U_z must adapt via eligibility traces (u_diff={u_diff})");
        assert!(v_diff > 1e-4, "V_z must adapt via eligibility traces (v_diff={v_diff})");
        assert!(wo_diff > 1e-4, "W_o must adapt via eligibility traces (wo_diff={wo_diff})");
        assert!(wa_diff > 1e-4, "W_a must adapt via eligibility traces (wa_diff={wa_diff})");
        assert!(wm
            .u_z
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= WM_TRANSITION_WEIGHT_CLAMP));
        assert!(wm
            .v_z
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= WM_TRANSITION_WEIGHT_CLAMP));
        assert!(wm
            .w_o
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= WM_TRANSITION_WEIGHT_CLAMP));
        assert!(wm
            .w_a
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= WM_TRANSITION_WEIGHT_CLAMP));
    }
}