//! Phase 9 Step 3A — standalone zero-heap URCHIN-style sequence prediction organ.
//!
//! [`SequencePredictionOrgan`] is an optional, self-contained cognitive organ:
//! 128 LIF neurons split by Dale's Law (~80% excitatory / ~20% inhibitory),
//! a Dale-signed lateral weight matrix with multi-step lateral settling, and
//! a small linear decoder to the vocabulary. It runs event-driven serial CPU
//! inference with **zero heap allocations inside [`step_token`](SequencePredictionOrgan::step_token)**:
//! all membrane / spike / settling buffers are fixed-size stack arrays
//! `[f32; URCHIN_NEURONS]`; heap (`Vec`) is used ONLY at construction/load.
//!
//! Weights persist in the little-endian binary `URCN1` format
//! ([`save_urcn1`](SequencePredictionOrgan::save_urcn1) /
//! [`load_urcn1`](SequencePredictionOrgan::load_urcn1)).
//!
//! This organ is deliberately standalone: it does NOT touch the existing
//! ALIF [`NeuronArena`](crate::arena::neuron_arena::NeuronArena) pool.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

/// Number of LIF neurons in the organ.
pub const URCHIN_NEURONS: usize = 128;
/// Neurons `0..URCHIN_EXCITATORY` are excitatory (~80% Dale's Law);
/// columns `URCHIN_EXCITATORY..URCHIN_NEURONS` of the lateral matrix are inhibitory.
pub const URCHIN_EXCITATORY: usize = 102;
/// Default number of lateral settling steps per token.
pub const URCHIN_SETTLE_STEPS: usize = 8;
/// Magic header of the `URCN1` binary weight format.
pub const URCN1_MAGIC: [u8; 8] = *b"URCN1\0\0\0";
/// Byte length of the fixed `URCN1` header: 8 magic + 3 `u32` + 4 `f32`.
pub const URCN1_HEADER_LEN: usize = URCN1_MAGIC.len() + 3 * 4 + 4 * 4;

/// ln(2), used to center softplus so that zero input yields zero drive.
const LN2: f32 = std::f32::consts::LN_2;

/// Result of one [`SequencePredictionOrgan::step_token`] call.
#[derive(Clone, Copy, Debug, Default)]
pub struct SequencePrediction {
    /// Arg-max decoded next token id.
    pub predicted_token: u32,
    /// Softmax probability of the predicted token, in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Number of neurons that spiked in the final settling step.
    pub spike_count: u32,
    /// `1.0 - prob(token_id)` under the PREVIOUS step's decoder output, i.e.
    /// how surprised the organ was by the token that actually arrived;
    /// `0.0` on the first token after construction / `reset_state`.
    pub prediction_error: f32,
}

/// Standalone zero-heap URCHIN-style sequence prediction organ.
///
/// Heap fields (`embed`, `w_dec`, `b_dec`) are loaded once at construction or
/// via [`load_urcn1`](Self::load_urcn1) and never touched in `step_token`.
pub struct SequencePredictionOrgan {
    // --- Loaded once (heap allowed ONLY here) ---
    /// Vocabulary size of the decoder.
    pub vocab_size: usize,
    /// Input embeddings, row-major `vocab_size * URCHIN_NEURONS`.
    pub embed: Vec<f32>,
    /// Dale-signed lateral matrix stored COLUMN-MAJOR (source neuron j's
    /// outgoing weights are contiguous): flat `URCHIN_NEURONS * URCHIN_NEURONS`,
    /// `w_lat[j * URCHIN_NEURONS + i]` = weight from neuron `j` onto neuron `i`.
    /// Columns `0..URCHIN_EXCITATORY` are `>= 0.0`,
    /// columns `URCHIN_EXCITATORY..URCHIN_NEURONS` are `<= 0.0`.
    pub w_lat: [f32; URCHIN_NEURONS * URCHIN_NEURONS],
    /// Decoder weights, row-major `vocab_size * URCHIN_NEURONS`.
    pub w_dec: Vec<f32>,
    /// Decoder biases, `vocab_size`.
    pub b_dec: Vec<f32>,
    /// Input gain applied to embeddings.
    pub alpha_exc: f32,
    /// Membrane / adaptation leak per settling step.
    pub alpha_ref: f32,
    /// Spike threshold (Heaviside: `v_exc - v_res >= v_th`).
    pub v_th: f32,
    /// Adaptation-potential increment applied on every spike (`w_reset`).
    pub w_reset: f32,
    /// Lateral settling steps per token.
    pub settle_steps: usize,

    // --- Runtime state (stack / fixed arrays, zero heap) ---
    /// Excitatory-side membrane potentials.
    v_exc: [f32; URCHIN_NEURONS],
    /// Reset / adaptation potentials (refractory-like).
    v_res: [f32; URCHIN_NEURONS],
    /// Spike flags of the current settling step.
    spikes: [u8; URCHIN_NEURONS],
    /// Token predicted by the previous `step_token` call, if any.
    pub last_predicted: Option<u32>,
    /// Membrane potentials after the previous `step_token` (decoder input
    /// that produced the previous prediction).
    prev_v_exc: [f32; URCHIN_NEURONS],
    /// Whether `prev_v_exc` holds a valid previous state.
    has_prev: bool,
    /// Softmax max-logit / sum-exp of the previous decode (two-pass cache),
    /// so the prediction error needs only one extra dot product.
    prev_max_logit: f32,
    prev_sum_exp: f32,
}

impl Default for SequencePredictionOrgan {
    fn default() -> Self {
        Self::new_small_deterministic(64, 0x17C91)
    }
}

impl SequencePredictionOrgan {
    /// Build a small, deterministic, Dale-obeying organ for unit tests and
    /// smoke checks. No randomness source beyond the seeded LCG.
    pub fn new_small_deterministic(vocab_size: usize, seed: u64) -> Self {
        let mut rng = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Symmetric value in [-0.5, 0.5)
            (((rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5
        };

        let mut embed = vec![0.0f32; vocab_size * URCHIN_NEURONS];
        for x in embed.iter_mut() {
            *x = next();
        }
        let mut w_lat = [0.0f32; URCHIN_NEURONS * URCHIN_NEURONS];
        for j in 0..URCHIN_NEURONS {
            for i in 0..URCHIN_NEURONS {
                if i == j {
                    continue; // no self-connectivity
                }
                let magnitude = next() * 0.01;
                w_lat[j * URCHIN_NEURONS + i] = if j < URCHIN_EXCITATORY {
                    magnitude.max(0.0) // excitatory columns: >= 0.0
                } else {
                    magnitude.min(0.0) // inhibitory columns: <= 0.0
                };
            }
        }
        let mut w_dec = vec![0.0f32; vocab_size * URCHIN_NEURONS];
        for x in w_dec.iter_mut() {
            *x = next() * 0.1;
        }
        let b_dec = vec![0.0f32; vocab_size];

        Self {
            vocab_size,
            embed,
            w_lat,
            w_dec,
            b_dec,
            alpha_exc: 0.5,
            alpha_ref: 0.9,
            v_th: 1.0,
            w_reset: 0.1,
            settle_steps: URCHIN_SETTLE_STEPS,
            v_exc: [0.0; URCHIN_NEURONS],
            v_res: [0.0; URCHIN_NEURONS],
            spikes: [0; URCHIN_NEURONS],
            last_predicted: None,
            prev_v_exc: [0.0; URCHIN_NEURONS],
            has_prev: false,
            prev_max_logit: 0.0,
            prev_sum_exp: 0.0,
        }
    }

    /// Clamp the lateral matrix so Dale's Law holds strictly:
    /// columns `0..URCHIN_EXCITATORY` become `>= 0.0`,
    /// columns `URCHIN_EXCITATORY..URCHIN_NEURONS` become `<= 0.0`.
    pub fn enforce_dale_law(&mut self) {
        for j in 0..URCHIN_NEURONS {
            let col = &mut self.w_lat[j * URCHIN_NEURONS..(j + 1) * URCHIN_NEURONS];
            if j < URCHIN_EXCITATORY {
                for w in col.iter_mut() {
                    if *w < 0.0 {
                        *w = 0.0;
                    }
                }
            } else {
                for w in col.iter_mut() {
                    if *w > 0.0 {
                        *w = 0.0;
                    }
                }
            }
        }
    }

    /// Clear all runtime state (membranes, adaptation, spikes, history).
    pub fn reset_state(&mut self) {
        self.v_exc = [0.0; URCHIN_NEURONS];
        self.v_res = [0.0; URCHIN_NEURONS];
        self.spikes = [0; URCHIN_NEURONS];
        self.last_predicted = None;
        self.prev_v_exc = [0.0; URCHIN_NEURONS];
        self.has_prev = false;
        self.prev_max_logit = 0.0;
        self.prev_sum_exp = 0.0;
    }

    /// Probability of `token` under the previous decode, reusing the cached
    /// two-pass softmax max/sum over `prev_v_exc`. Zero heap.
    #[inline]
    fn prev_softmax_prob(&self, token: usize) -> f32 {
        if self.prev_sum_exp <= 0.0 {
            return 0.0;
        }
        let row = &self.w_dec[token * URCHIN_NEURONS..(token + 1) * URCHIN_NEURONS];
        let mut logit = self.b_dec[token];
        for (w, vi) in row.iter().zip(self.prev_v_exc.iter()) {
            logit += w * *vi;
        }
        (logit - self.prev_max_logit).exp() / self.prev_sum_exp
    }

    /// Event-driven serial CPU inference for one token.
    ///
    /// **Zero heap**: the input drive, lateral accumulation and decode all
    /// run on fixed-size stack arrays; the softmax confidence uses a
    /// two-pass max/sum over `vocab_size` without allocating any `Vec`.
    ///
    /// Dynamics per settling step:
    /// - drive is injected once per token: `alpha_exc * softplus(embed[i]) - LN2`
    ///   (softplus centered at zero, clamped for numerical stability);
    /// - lateral current accumulates ONLY from active spikes (`spikes[j] != 0`)
    ///   through the Dale-signed matrix `w_lat`;
    /// - `v_exc[i] = alpha_ref * v_exc[i] + drive[i] + lateral[i]`;
    /// - `v_res[i] = alpha_ref * v_res[i]`, plus `w_reset` when neuron `i` fires;
    /// - Heaviside spike: `v_exc[i] - v_res[i] >= v_th` → `v_exc[i] -= v_th`.
    pub fn step_token(&mut self, token_id: u32) -> SequencePrediction {
        let tok = token_id as usize;
        if tok >= self.vocab_size {
            return SequencePrediction::default();
        }

        // Real prediction error of the PREVIOUS step's forecast against the
        // token that actually arrived: 1 - softmax(prev_logits)[token_id].
        let prediction_error = if self.has_prev {
            let p_actual = self.prev_softmax_prob(tok.min(self.vocab_size - 1));
            (1.0 - p_actual).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Input drive (stack array, computed once per token).
        let mut drive = [0.0f32; URCHIN_NEURONS];
        let base = tok * URCHIN_NEURONS;
        for i in 0..URCHIN_NEURONS {
            drive[i] = self.alpha_exc * softplus_centered(self.embed[base + i]);
        }

        // Multi-step lateral settling (event-driven serial loop).
        let mut lat = [0.0f32; URCHIN_NEURONS];
        for _ in 0..self.settle_steps {
            // Lateral accumulation: skip zero spikes, only active ones contribute.
            // w_lat is column-major, so each active source neuron's outgoing
            // weights are one contiguous block (cache-friendly, no strided loads).
            lat.fill(0.0);
            for j in 0..URCHIN_NEURONS {
                if self.spikes[j] != 0 {
                    let col = &self.w_lat[j * URCHIN_NEURONS..(j + 1) * URCHIN_NEURONS];
                    for (li, w) in lat.iter_mut().zip(col.iter()) {
                        // Spikes are binary (0/1), so the weight IS the contribution.
                        *li += *w;
                    }
                }
            }
            // Membrane update + Heaviside spike (fused, bounds-check-free).
            for ((((vr, ve), d), l), s) in self
                .v_res
                .iter_mut()
                .zip(self.v_exc.iter_mut())
                .zip(drive.iter())
                .zip(lat.iter())
                .zip(self.spikes.iter_mut())
            {
                *vr *= self.alpha_ref;
                *ve = self.alpha_ref * *ve + *d + *l;
                if *ve - *vr >= self.v_th {
                    *s = 1;
                    *ve -= self.v_th;
                    *vr += self.w_reset;
                } else {
                    *s = 0;
                }
            }
        }

        // Decode: argmax + softmax confidence over vocab_size, two-pass, no Vec.
        // Logits are recomputed per pass (stack-only, no logit buffer).
        let mut best = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        for ((v, &b), wrow) in self
            .b_dec
            .iter()
            .enumerate()
            .zip(self.w_dec.chunks(URCHIN_NEURONS))
        {
            let mut logit = b;
            for (w, vi) in wrow.iter().zip(self.v_exc.iter()) {
                logit += w * *vi;
            }
            if logit > best_logit {
                best_logit = logit;
                best = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for (b, wrow) in self.b_dec.iter().zip(self.w_dec.chunks(URCHIN_NEURONS)) {
            let mut logit = *b;
            for (w, vi) in wrow.iter().zip(self.v_exc.iter()) {
                logit += w * *vi;
            }
            sum_exp += (logit - best_logit).exp();
        }
        let confidence = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        let spike_count = self.spikes.iter().map(|&s| s as u32).sum();

        self.last_predicted = Some(best as u32);
        self.prev_v_exc = self.v_exc;
        self.has_prev = true;
        self.prev_max_logit = best_logit;
        self.prev_sum_exp = sum_exp;
        SequencePrediction {
            predicted_token: best as u32,
            confidence,
            spike_count,
            prediction_error,
        }
    }

    /// Phase 16 Step 1B — FNV-1a fingerprint of the full model surface
    /// (dimensions, hyperparameters, and every weight). Cold path only:
    /// the heap buffer here is fine because it runs at checkpoint save/load
    /// time, never inside `step_token`. A checkpoint whose stored fingerprint
    /// differs from a freshly loaded organ's fingerprint must not resume the
    /// runtime state — the organ has changed shape or meaning.
    pub fn model_fingerprint(&self) -> u64 {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&URCN1_MAGIC);
        buf.extend_from_slice(&1u32.to_le_bytes()); // fingerprint version
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&(URCHIN_NEURONS as u32).to_le_bytes());
        buf.extend_from_slice(&(self.settle_steps as u32).to_le_bytes());
        buf.extend_from_slice(&self.alpha_exc.to_le_bytes());
        buf.extend_from_slice(&self.alpha_ref.to_le_bytes());
        buf.extend_from_slice(&self.v_th.to_le_bytes());
        buf.extend_from_slice(&self.w_reset.to_le_bytes());
        for x in self.embed.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.w_lat.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.w_dec.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.b_dec.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        crate::persistence::fnv1a_64(&buf)
    }

    /// Write the organ weights to `path` in the little-endian `URCN1` format.
    pub fn save_urcn1(&self, path: &Path) -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        let mut buf: Vec<u8> = Vec::with_capacity(urcn1_len(self.vocab_size));
        buf.extend_from_slice(&URCN1_MAGIC);
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&(URCHIN_NEURONS as u32).to_le_bytes());
        buf.extend_from_slice(&(self.settle_steps as u32).to_le_bytes());
        buf.extend_from_slice(&self.alpha_exc.to_le_bytes());
        buf.extend_from_slice(&self.alpha_ref.to_le_bytes());
        buf.extend_from_slice(&self.v_th.to_le_bytes());
        buf.extend_from_slice(&self.w_reset.to_le_bytes());
        for x in self.w_lat.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.embed.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.w_dec.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.b_dec.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        file.write_all(&buf)?;
        file.flush()
    }

    /// Load an organ from a `URCN1` file. Validates magic, neuron count and
    /// buffer lengths; heap allocation happens only here (never in `step_token`).
    pub fn load_urcn1(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        if buf.len() < URCN1_HEADER_LEN || buf[..URCN1_MAGIC.len()] != URCN1_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad URCN1 magic"));
        }
        // Read cursor starts right after the validated magic header.
        let mut o = URCN1_MAGIC.len();
        let read_u32 = |o: &mut usize| -> io::Result<u32> {
            if *o + 4 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated URCN1"));
            }
            let mut b = [0u8; 4];
            b.copy_from_slice(&buf[*o..*o + 4]);
            *o += 4;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32 = |o: &mut usize| -> io::Result<f32> { Ok(f32::from_bits(read_u32(o)?)) };
        let vocab_size = read_u32(&mut o)? as usize;
        let n_neurons = read_u32(&mut o)? as usize;
        let settle_steps = read_u32(&mut o)? as usize;
        if n_neurons != URCHIN_NEURONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "URCN1 neuron count mismatch",
            ));
        }
        if vocab_size == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty vocabulary"));
        }
        let alpha_exc = read_f32(&mut o)?;
        let alpha_ref = read_f32(&mut o)?;
        let v_th = read_f32(&mut o)?;
        let w_reset = read_f32(&mut o)?;

        if buf.len() < urcn1_len(vocab_size) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated URCN1 weight block",
            ));
        }
        let read_f32_slice = |o: &mut usize, n: usize| -> io::Result<Vec<f32>> {
            let mut out = vec![0.0f32; n];
            for x in out.iter_mut() {
                *x = read_f32(o)?;
            }
            Ok(out)
        };
        let mut w_lat = [0.0f32; URCHIN_NEURONS * URCHIN_NEURONS];
        for x in w_lat.iter_mut() {
            *x = read_f32(&mut o)?;
        }
        let embed = read_f32_slice(&mut o, vocab_size * URCHIN_NEURONS)?;
        let w_dec = read_f32_slice(&mut o, vocab_size * URCHIN_NEURONS)?;
        let b_dec = read_f32_slice(&mut o, vocab_size)?;

        Ok(Self {
            vocab_size,
            embed,
            w_lat,
            w_dec,
            b_dec,
            alpha_exc,
            alpha_ref,
            v_th,
            w_reset,
            settle_steps: if settle_steps == 0 { URCHIN_SETTLE_STEPS } else { settle_steps },
            v_exc: [0.0; URCHIN_NEURONS],
            v_res: [0.0; URCHIN_NEURONS],
            spikes: [0; URCHIN_NEURONS],
            last_predicted: None,
            prev_v_exc: [0.0; URCHIN_NEURONS],
            has_prev: false,
            prev_max_logit: 0.0,
            prev_sum_exp: 0.0,
        })
    }

    /// Fixed byte size of [`Self::encode_runtime_state`] output (~1.7 KiB).
    pub const RUNTIME_STATE_BYTES: usize =
        URCHIN_NEURONS * 4 // v_exc
        + URCHIN_NEURONS * 4 // v_res
        + URCHIN_NEURONS // spikes
        + 1 + 4 // last_predicted (tag + u32)
        + URCHIN_NEURONS * 4 // prev_v_exc
        + 1 // has_prev
        + 4 // prev_max_logit
        + 4; // prev_sum_exp

    /// Cold-path serialization of runtime membrane/softmax state for `KRTLCHK4`
    /// checkpoints (strictly separate from `URCN1` weight files).
    pub fn encode_runtime_state(&self, out: &mut Vec<u8>) {
        for &v in self.v_exc.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in self.v_res.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.spikes);
        match self.last_predicted {
            Some(t) => {
                out.push(1);
                out.extend_from_slice(&t.to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for &v in self.prev_v_exc.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(u8::from(self.has_prev));
        out.extend_from_slice(&self.prev_max_logit.to_le_bytes());
        out.extend_from_slice(&self.prev_sum_exp.to_le_bytes());
    }

    /// Cold-path deserialization of runtime membrane/softmax state from `bytes`
    /// starting at `cursor`.
    pub fn decode_runtime_state(
        &mut self,
        bytes: &[u8],
        cursor: &mut usize,
    ) -> Result<(), &'static str> {
        if *cursor + Self::RUNTIME_STATE_BYTES > bytes.len() {
            return Err("truncated");
        }
        for v in self.v_exc.iter_mut() {
            *v = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        for v in self.v_res.iter_mut() {
            *v = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        self.spikes.copy_from_slice(&bytes[*cursor..*cursor + URCHIN_NEURONS]);
        *cursor += URCHIN_NEURONS;
        let tag = bytes[*cursor];
        *cursor += 1;
        let val = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        self.last_predicted = if tag != 0 { Some(val) } else { None };
        for v in self.prev_v_exc.iter_mut() {
            *v = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
        }
        self.has_prev = bytes[*cursor] != 0;
        *cursor += 1;
        self.prev_max_logit = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        self.prev_sum_exp = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        Ok(())
    }
}

/// Expected `URCN1` file size for a given vocabulary.
fn urcn1_len(vocab_size: usize) -> usize {
    URCN1_HEADER_LEN + (URCHIN_NEURONS * URCHIN_NEURONS + vocab_size * URCHIN_NEURONS * 2 + vocab_size) * 4
}

/// Softplus `ln(1 + exp(x))` centered so that `softplus_centered(0) = 0`,
/// clamped for numerical stability (no overflow, no NaN for extreme inputs).
#[inline]
fn softplus_centered(x: f32) -> f32 {
    if x > 20.0 {
        x - LN2
    } else if x < -20.0 {
        -LN2 // ln(1 + e^x) ≈ 0 for very negative x
    } else {
        (1.0f32 + x.exp()).ln() - LN2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dale_law_signs_are_strictly_enforced() {
        let mut organ = SequencePredictionOrgan::new_small_deterministic(32, 12345);
        // Corrupt some weights to prove enforce_dale_law actually clamps.
        // w_lat is column-major: index j * URCHIN_NEURONS + i.
        organ.w_lat[0] = -1.0; // excitatory column 0 must become >= 0
        organ.w_lat[URCHIN_EXCITATORY * URCHIN_NEURONS] = 1.0; // inhibitory column must become <= 0
        organ.enforce_dale_law();
        for j in 0..URCHIN_NEURONS {
            for i in 0..URCHIN_NEURONS {
                let w = organ.w_lat[j * URCHIN_NEURONS + i];
                if j < URCHIN_EXCITATORY {
                    assert!(w >= 0.0, "excitatory column {j} row {i} negative: {w}");
                } else {
                    assert!(w <= 0.0, "inhibitory column {j} row {i} positive: {w}");
                }
            }
        }
        // A freshly built organ already obeys Dale's Law.
        let fresh = SequencePredictionOrgan::new_small_deterministic(32, 777);
        for j in 0..URCHIN_NEURONS {
            for i in 0..URCHIN_NEURONS {
                let w = fresh.w_lat[j * URCHIN_NEURONS + i];
                assert!((j < URCHIN_EXCITATORY && w >= 0.0) || (j >= URCHIN_EXCITATORY && w <= 0.0));
            }
        }
    }

    #[test]
    fn urcn1_binary_roundtrip_matches_exact_inference() {
        let path = std::env::temp_dir().join("urcn1_roundtrip_test.bin");
        let organ = SequencePredictionOrgan::new_small_deterministic(64, 0xBEEF);
        organ.save_urcn1(&path).expect("save URCN1");

        let loaded = SequencePredictionOrgan::load_urcn1(&path).expect("load URCN1");
        assert_eq!(loaded.vocab_size, organ.vocab_size);
        assert_eq!(loaded.settle_steps, organ.settle_steps);
        assert_eq!(loaded.alpha_exc, organ.alpha_exc);
        assert_eq!(loaded.alpha_ref, organ.alpha_ref);
        assert_eq!(loaded.v_th, organ.v_th);
        assert_eq!(loaded.w_reset, organ.w_reset);
        assert_eq!(loaded.w_lat, organ.w_lat);
        assert_eq!(loaded.embed, organ.embed);
        assert_eq!(loaded.w_dec, organ.w_dec);
        assert_eq!(loaded.b_dec, organ.b_dec);

        // Exact inference match on a fixed token sequence from a clean state.
        let seq = [3u32, 17, 1, 63, 8, 8, 40, 2];
        let mut a = SequencePredictionOrgan::new_small_deterministic(64, 0xBEEF);
        let mut b = SequencePredictionOrgan::load_urcn1(&path).expect("reload");
        for &t in seq.iter() {
            let pa = a.step_token(t);
            let pb = b.step_token(t);
            assert_eq!(pa.predicted_token, pb.predicted_token);
            assert_eq!(pa.confidence.to_bits(), pb.confidence.to_bits());
            assert_eq!(pa.spike_count, pb.spike_count);
            assert_eq!(pa.prediction_error.to_bits(), pb.prediction_error.to_bits());
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn step_token_is_deterministic_and_fast() {
        // Determinism: reset + replay yields bit-identical predictions.
        let mut organ = SequencePredictionOrgan::new_small_deterministic(512, 4242);
        let seq: Vec<u32> = (0..64u32).map(|i| (i * 7 + 3) % 512).collect();
        let mut first = Vec::with_capacity(seq.len());
        for &t in seq.iter() {
            first.push(organ.step_token(t));
        }
        organ.reset_state();
        for (k, &t) in seq.iter().enumerate() {
            let p = organ.step_token(t);
            assert_eq!(p.predicted_token, first[k].predicted_token, "step {k}");
            assert_eq!(p.confidence.to_bits(), first[k].confidence.to_bits(), "step {k}");
            assert_eq!(p.spike_count, first[k].spike_count, "step {k}");
        }

        // Speed: p99 < 1_000 us per token step at vocab_size = 512.
        let mut durations = Vec::with_capacity(256);
        for _ in 0..4 {
            organ.reset_state();
            for &t in seq.iter() {
                let start = std::time::Instant::now();
                let _ = organ.step_token(t);
                durations.push(start.elapsed().as_micros() as f64);
            }
        }
        durations.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p99 = durations[(durations.len() as f64 * 0.99) as usize];
        assert!(p99 < 1_000.0, "p99 step latency {p99} us exceeds 1_000 us budget");
    }

    #[test]
    fn step_token_reports_nonzero_prediction_error_after_first_token() {
        let mut organ = SequencePredictionOrgan::new_small_deterministic(64, 0x5EED);
        let seq = [5u32, 12, 40, 3, 3, 61, 0, 27];
        let first = organ.step_token(seq[0]);
        assert_eq!(first.prediction_error, 0.0);
        for &t in seq[1..].iter() {
            let prev = organ.v_exc;
            // Independent reference: materialize logits (test-only heap).
            let logits: Vec<f32> = (0..organ.vocab_size)
                .map(|k| {
                    organ.b_dec[k]
                        + (0..URCHIN_NEURONS)
                            .map(|i| organ.w_dec[k * URCHIN_NEURONS + i] * prev[i])
                            .sum::<f32>()
                })
                .collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = logits.iter().map(|l| (l - m).exp()).sum();
            let expected = 1.0 - (logits[t as usize] - m).exp() / z;
            let p = organ.step_token(t);
            assert!(p.prediction_error > 0.0 && p.prediction_error <= 1.0, "{}", p.prediction_error);
            assert!((p.prediction_error - expected).abs() < 1e-5, "{} vs {expected}", p.prediction_error);
        }
        organ.reset_state();
        assert_eq!(organ.step_token(seq[0]).prediction_error, 0.0);
    }

    #[test]
    fn load_urcn1_rejects_bad_magic_and_truncation() {
        let dir = std::env::temp_dir();
        let good = dir.join("urcn1_reject_good.bin");
        SequencePredictionOrgan::new_small_deterministic(16, 9).save_urcn1(&good).unwrap();
        let bytes = std::fs::read(&good).unwrap();
        assert_eq!(bytes.len(), urcn1_len(16));
        // Must match tools/urchin/export_urcn1.py struct "<8sIIIffff".
        assert_eq!(URCN1_HEADER_LEN, 36);

        let bad = dir.join("urcn1_reject_bad.bin");
        let mut corrupt = bytes.clone();
        corrupt[0] = b'X';
        std::fs::write(&bad, &corrupt).unwrap();
        let e = SequencePredictionOrgan::load_urcn1(&bad).err().expect("bad magic");
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);

        std::fs::write(&bad, &bytes[..URCN1_HEADER_LEN - 1]).unwrap();
        assert!(SequencePredictionOrgan::load_urcn1(&bad).is_err());

        std::fs::write(&bad, &bytes[..bytes.len() - 1]).unwrap();
        let e = SequencePredictionOrgan::load_urcn1(&bad).err().expect("truncated");
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);

        let _ = std::fs::remove_file(&good);
        let _ = std::fs::remove_file(&bad);
    }

    #[test]
    fn softplus_is_stable_for_extreme_inputs() {
        assert!(softplus_centered(1e30).is_finite());
        assert!(softplus_centered(-1e30).is_finite());
        assert_eq!(softplus_centered(0.0), 0.0);
    }

    #[test]
    fn urchin_runtime_state_roundtrip_preserves_sequence_predictions() {
        let mut a = SequencePredictionOrgan::new_small_deterministic(32, 0xBEEF);
        let mut b = SequencePredictionOrgan::new_small_deterministic(32, 0xBEEF);
        for tok in [1u32, 2, 3, 4, 5] {
            let _ = a.step_token(tok);
        }
        let mut buf = Vec::new();
        a.encode_runtime_state(&mut buf);
        assert_eq!(buf.len(), SequencePredictionOrgan::RUNTIME_STATE_BYTES);

        let mut cursor = 0usize;
        b.decode_runtime_state(&buf, &mut cursor).unwrap();
        assert_eq!(cursor, buf.len());

        for tok in [6u32, 7, 8, 9, 10] {
            let pa = a.step_token(tok);
            let pb = b.step_token(tok);
            assert_eq!(pa.predicted_token, pb.predicted_token);
            assert_eq!(pa.confidence.to_bits(), pb.confidence.to_bits());
            assert_eq!(pa.prediction_error.to_bits(), pb.prediction_error.to_bits());
            assert_eq!(pa.spike_count, pb.spike_count);
        }
    }
}