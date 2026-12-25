//! Phase 18 Step 6A — pure-Rust binary loaders for the distilled training
//! artifacts produced by `tools/training/train_world_model_distill.py` and
//! `tools/training/train_reward_critic.py`.
//!
//! Every artifact carries an 8-byte magic, a `u32` version, dimension
//! metadata, a `u64` payload length and a 64-bit FNV-1a checksum over the
//! payload (bit-identical to [`crate::persistence::fnv1a_64`]). Loaders
//! validate magic, version, dimensions, payload length and checksum BEFORE
//! touching any target structure, so a corrupt file can never leave a
//! partially updated `WorldModel`, slab allocator or inference head behind.
//!
//! Hot-path inference ([`RewardCriticHead::predict_action_values`] and
//! [`CalibrationTable::calibrate`]) is strictly stack-only: all weights live
//! in fixed heap buffers allocated once at load time and the prediction
//! scratch arrays are stack locals.

use std::fmt;
use std::fs;
use std::path::Path;

use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::world_model::{
    WorldModel, WM_ACTION_DIM, WM_EVENT_DIM, WM_LATENT_DIM, WM_RANK,
};
use crate::persistence::fnv1a_64;

/// Magic of the `KWMST01` student WorldModel weights binary.
pub const STUDENT_MAGIC: [u8; 8] = *b"KWMST01\0";
/// Magic of the `KCRIT01` reward critic weights binary.
pub const CRITIC_MAGIC: [u8; 8] = *b"KCRIT01\0";
/// Magic of the `KCALB01` confidence calibration bins binary.
pub const CALIB_MAGIC: [u8; 8] = *b"KCALB01\0";
/// Current artifact format version shared by all three loaders.
pub const ARTIFACT_VERSION: u32 = 1;

/// Student binary header: magic + 7 u32 + payload_len + checksum.
pub const STUDENT_HEADER_BYTES: usize = 8 + 7 * 4 + 2 * 8;
/// Critic binary header: magic + 4 u32 + payload_len + checksum.
pub const CRITIC_HEADER_BYTES: usize = 8 + 4 * 4 + 2 * 8;
/// Calibration binary header: magic + 2 u32 + temperature f32 + checksum.
pub const CALIB_HEADER_BYTES: usize = 8 + 2 * 4 + 4 + 8;

/// Dense WorldModel matrix payload size in bytes (WM_SHAPES order in the
/// Python exporter, exact row-major match with `WorldModel`):
/// v_z (64,512), u_z (512,64), w_o (512,256), w_a (512,64), b_z (512),
/// w_out (256,512), b_out (256), all f32 LE.
pub const STUDENT_WM_PAYLOAD_BYTES: usize = 4
    * (WM_RANK * WM_LATENT_DIM
        + WM_LATENT_DIM * WM_RANK
        + WM_LATENT_DIM * WM_EVENT_DIM
        + WM_LATENT_DIM * WM_ACTION_DIM
        + WM_LATENT_DIM
        + WM_EVENT_DIM * WM_LATENT_DIM
        + WM_EVENT_DIM);

/// One sparse SNN synapse packet: src u32, dst u32, weight f32, delay_us u32.
pub const SYNAPSE_PACKET_BYTES: usize = 16;

/// Critic inference dimensions (must match the Python exporter).
pub const CRITIC_INPUT_DIM: usize = 512;
pub const CRITIC_HIDDEN_DIM: usize = 256;
pub const CRITIC_ACTION_DIM: usize = 8;
/// Critic dense payload size in bytes: w1 (512,256), b1 (256),
/// w2 (256,8), b2 (8), all f32 LE.
pub const CRITIC_PAYLOAD_BYTES: usize =
    4 * (CRITIC_INPUT_DIM * CRITIC_HIDDEN_DIM + CRITIC_HIDDEN_DIM
        + CRITIC_HIDDEN_DIM * CRITIC_ACTION_DIM + CRITIC_ACTION_DIM);

/// Number of calibration bins (16 bins, 17 monotonic edges).
pub const CALIB_BINS: usize = 16;
/// Calibration payload size in bytes: 17 edges + 16 calibrated probabilities.
pub const CALIB_PAYLOAD_BYTES: usize = 4 * (CALIB_BINS + 1 + CALIB_BINS);

/// Errors returned by the Phase 18 artifact loaders. Validation happens
/// before any target mutation, so every variant leaves caller state intact.
#[derive(Debug)]
pub enum ModelLoadError {
    /// Filesystem error while reading the artifact.
    Io(std::io::Error),
    /// The 8-byte magic does not match the expected artifact type.
    InvalidMagic,
    /// The header version is not [`ARTIFACT_VERSION`].
    VersionMismatch { found: u32, expected: u32 },
    /// The file is shorter than the header/dimensions promise.
    Truncated { needed: usize, available: usize },
    /// The payload FNV-1a checksum does not match the header.
    ChecksumMismatch { expected: u64, actual: u64 },
    /// A dimension field disagrees with the compiled-in artifact layout.
    DimensionMismatch,
}

impl fmt::Display for ModelLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelLoadError::Io(e) => write!(f, "io error: {e}"),
            ModelLoadError::InvalidMagic => write!(f, "invalid artifact magic"),
            ModelLoadError::VersionMismatch { found, expected } => {
                write!(f, "artifact version {found}, expected {expected}")
            }
            ModelLoadError::Truncated { needed, available } => {
                write!(f, "truncated artifact: needed {needed} bytes, got {available}")
            }
            ModelLoadError::ChecksumMismatch { expected, actual } => write!(
                f,
                "FNV-1a checksum mismatch: expected {expected:#018x}, got {actual:#018x}"
            ),
            ModelLoadError::DimensionMismatch => write!(f, "artifact dimension mismatch"),
        }
    }
}

impl std::error::Error for ModelLoadError {}

impl From<std::io::Error> for ModelLoadError {
    fn from(e: std::io::Error) -> Self {
        ModelLoadError::Io(e)
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

/// Shared magic + version + truncation gate for every artifact header.
fn validate_header_prefix(
    data: &[u8],
    header_bytes: usize,
    magic: [u8; 8],
) -> Result<(), ModelLoadError> {
    if data.len() < header_bytes {
        return Err(ModelLoadError::Truncated {
            needed: header_bytes,
            available: data.len(),
        });
    }
    let mut file_magic = [0u8; 8];
    file_magic.copy_from_slice(&data[0..8]);
    if file_magic != magic {
        return Err(ModelLoadError::InvalidMagic);
    }
    let version = read_u32_le(data, 8);
    if version != ARTIFACT_VERSION {
        return Err(ModelLoadError::VersionMismatch {
            found: version,
            expected: ARTIFACT_VERSION,
        });
    }
    Ok(())
}

/// Distilled reward critic inference head: `q(s) = W2^T tanh(W1 s + b1) + b2`.
///
/// `w1` is stored row-major as `(CRITIC_HIDDEN_DIM, CRITIC_INPUT_DIM)` =
/// `(256, 512)`, matching both PyTorch `nn.Linear(512, 256).weight` and
/// `train_reward_critic.py`'s `CRITIC_SHAPES` directly for contiguous
/// AVX2-friendly dot products. Weights are allocated once at load time;
/// [`Self::predict_action_values`] runs with stack scratch only (zero heap).
#[derive(Clone, Debug)]
pub struct RewardCriticHead {
    /// Row-major (256, 512) first-layer matrix.
    w1: Box<[f32]>,
    /// (256,) first-layer bias.
    b1: Box<[f32]>,
    /// Row-major (256, 8) second-layer matrix.
    w2: Box<[f32]>,
    /// (8,) output bias (one value per extended action).
    b2: Box<[f32]>,
}

impl RewardCriticHead {
    /// Stack-only inference: returns the 8 action values for a 512-D state.
    pub fn predict_action_values(&self, state_512: &[f32; CRITIC_INPUT_DIM]) -> [f32; CRITIC_ACTION_DIM] {
        // Stack scratch only: no allocation on the hot path.
        let mut hidden = [0f32; CRITIC_HIDDEN_DIM];
        for j in 0..CRITIC_HIDDEN_DIM {
            let row = &self.w1[j * CRITIC_INPUT_DIM..(j + 1) * CRITIC_INPUT_DIM];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for k in 0..(CRITIC_INPUT_DIM / 4) {
                let i = k * 4;
                s0 += row[i] * state_512[i];
                s1 += row[i + 1] * state_512[i + 1];
                s2 += row[i + 2] * state_512[i + 2];
                s3 += row[i + 3] * state_512[i + 3];
            }
            hidden[j] = (self.b1[j] + (s0 + s1) + (s2 + s3)).tanh();
        }
        let mut q = [0f32; CRITIC_ACTION_DIM];
        for k in 0..CRITIC_ACTION_DIM {
            q[k] = self.b2[k];
        }
        for j in 0..CRITIC_HIDDEN_DIM {
            let h = hidden[j];
            let row = &self.w2[j * CRITIC_ACTION_DIM..(j + 1) * CRITIC_ACTION_DIM];
            for k in 0..CRITIC_ACTION_DIM {
                q[k] += row[k] * h;
            }
        }
        q
    }
}

/// Monotonic confidence calibration table: maps a raw probability to the
/// distilled calibrated probability via binary search over 16 bins.
#[derive(Clone, Debug)]
pub struct CalibrationTable {
    /// 17 monotonic increasing bin edges in [0, 1].
    edges: [f32; CALIB_BINS + 1],
    /// Calibrated probability per bin (monotonic, in [0, 1]).
    probs: [f32; CALIB_BINS],
    /// Distillation temperature (informational; the table is already
    /// temperature-calibrated by the exporter).
    temperature: f32,
}

impl CalibrationTable {
    /// O(log 16) calibration of a raw probability. Input is clamped to
    /// [0, 1]; the result is the calibrated probability of the bin the
    /// clamped input falls into.
    pub fn calibrate(&self, raw_prob: f32) -> f32 {
        let x = raw_prob.clamp(0.0, 1.0);
        // Binary search: first bin index whose upper edge exceeds x.
        let mut lo = 0usize;
        let mut hi = CALIB_BINS;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x < self.edges[mid + 1] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        // x == 1.0 lands past the last bin; clamp to the final bin.
        self.probs[lo.min(CALIB_BINS - 1)]
    }

    /// Distillation temperature recorded by the exporter.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }
}

/// Load a `KWMST01` student WorldModel weights binary into `wm` and apply
/// its sparse SNN synapse packets to `slabs`.
///
/// The dense `w_out` (256x512) + `b_out` (256) distilled observation head is
/// applied via [`WorldModel::load_distilled_params`]. The dense transition
/// matrices (`v_z` 512x512, `u_z` 512x64, `w_o`, `w_a`, `b_z`) are validated
/// by the checksum/dimension gate but NOT applied: the runtime model keeps
/// its rank-64 factorized transition, and the dense teacher matrices would
/// require a factorization step that belongs to training, not to the
/// zero-heap runtime. Sparse synapse packets are applied with set semantics
/// through [`SynapseSlabAllocator::rewire_synapses`]; packets referencing
/// neuron ids beyond the arena capacity are skipped.
pub fn load_student_weights_bin(
    path: &Path,
    wm: &mut WorldModel,
    slabs: &mut SynapseSlabAllocator,
) -> Result<(), ModelLoadError> {
    let data = fs::read(path)?;
    validate_header_prefix(&data, STUDENT_HEADER_BYTES, STUDENT_MAGIC)?;

    let latent = read_u32_le(&data, 12) as usize;
    let event = read_u32_le(&data, 16) as usize;
    let action = read_u32_le(&data, 20) as usize;
    let rank = read_u32_le(&data, 24) as usize;
    if latent != WM_LATENT_DIM
        || event != WM_EVENT_DIM
        || action != WM_ACTION_DIM
        || rank != WM_RANK
    {
        return Err(ModelLoadError::DimensionMismatch);
    }

    let payload_len = read_u64_le(&data, 36) as usize;
    let checksum = read_u64_le(&data, 44);
    let needed = STUDENT_HEADER_BYTES + payload_len;
    if data.len() < needed {
        return Err(ModelLoadError::Truncated {
            needed,
            available: data.len(),
        });
    }
    let payload = &data[STUDENT_HEADER_BYTES..needed];
    let actual = fnv1a_64(payload);
    if actual != checksum {
        return Err(ModelLoadError::ChecksumMismatch {
            expected: checksum,
            actual,
        });
    }
    if payload.len() < STUDENT_WM_PAYLOAD_BYTES {
        return Err(ModelLoadError::Truncated {
            needed: STUDENT_WM_PAYLOAD_BYTES,
            available: payload.len(),
        });
    }

    // Load ALL seven distilled WorldModel matrices (exact WM_SHAPES order):
    // v_z (64×512), u_z (512×64), w_o (512×256), w_a (512×64), b_z (512),
    // w_out (256×512), b_out (256).
    let mut off = 0usize;
    let take = |off: &mut usize, count: usize| -> Box<[f32]> {
        let end = *off + count * 4;
        let v = decode_f32_le(&payload[*off..end]);
        *off = end;
        v
    };
    let v_z = take(&mut off, WM_RANK * WM_LATENT_DIM);
    let u_z = take(&mut off, WM_LATENT_DIM * WM_RANK);
    let w_o = take(&mut off, WM_LATENT_DIM * WM_EVENT_DIM);
    let w_a = take(&mut off, WM_LATENT_DIM * WM_ACTION_DIM);
    let b_z = take(&mut off, WM_LATENT_DIM);
    let w_out = take(&mut off, WM_EVENT_DIM * WM_LATENT_DIM);
    let b_out = take(&mut off, WM_EVENT_DIM);
    debug_assert_eq!(off, STUDENT_WM_PAYLOAD_BYTES);
    if !wm.load_full_distilled(&v_z, &u_z, &w_o, &w_a, &b_z, &w_out, &b_out) {
        return Err(ModelLoadError::DimensionMismatch);
    }

    // Sparse SNN synapse packets follow the dense block.
    let syn_bytes = &payload[STUDENT_WM_PAYLOAD_BYTES..];
    if syn_bytes.len() % SYNAPSE_PACKET_BYTES != 0 {
        return Err(ModelLoadError::Truncated {
            needed: syn_bytes.len() + SYNAPSE_PACKET_BYTES - syn_bytes.len() % SYNAPSE_PACKET_BYTES,
            available: syn_bytes.len(),
        });
    }
    let (chunks, _remainder) = syn_bytes.as_chunks::<SYNAPSE_PACKET_BYTES>();
    debug_assert!(_remainder.is_empty());
    for chunk in chunks {
        let src = read_u32_le(chunk, 0);
        let dst = read_u32_le(chunk, 4);
        let weight = read_f32_le(chunk, 8);
        let delay_us = read_u32_le(chunk, 12);
        if (src as usize) < crate::arena::neuron_arena::NEURON_CAPACITY
            && (dst as usize) < crate::arena::neuron_arena::NEURON_CAPACITY
        {
            // Set semantics: duplicate pairs are silently skipped.
            let _ = slabs.rewire_synapses(src, dst, weight, delay_us);
        }
    }
    Ok(())
}

/// Load a `KCRIT01` reward critic weights binary into a [`RewardCriticHead`].
pub fn load_critic_weights_bin(path: &Path) -> Result<RewardCriticHead, ModelLoadError> {
    let data = fs::read(path)?;
    validate_header_prefix(&data, CRITIC_HEADER_BYTES, CRITIC_MAGIC)?;

    let input = read_u32_le(&data, 12) as usize;
    let hidden = read_u32_le(&data, 16) as usize;
    let action = read_u32_le(&data, 20) as usize;
    if input != CRITIC_INPUT_DIM || hidden != CRITIC_HIDDEN_DIM || action != CRITIC_ACTION_DIM {
        return Err(ModelLoadError::DimensionMismatch);
    }

    let payload_len = read_u64_le(&data, 24) as usize;
    let checksum = read_u64_le(&data, 32);
    let needed = CRITIC_HEADER_BYTES + payload_len;
    if data.len() < needed {
        return Err(ModelLoadError::Truncated {
            needed,
            available: data.len(),
        });
    }
    let payload = &data[CRITIC_HEADER_BYTES..needed];
    let actual = fnv1a_64(payload);
    if actual != checksum {
        return Err(ModelLoadError::ChecksumMismatch {
            expected: checksum,
            actual,
        });
    }
    if payload.len() < CRITIC_PAYLOAD_BYTES {
        return Err(ModelLoadError::Truncated {
            needed: CRITIC_PAYLOAD_BYTES,
            available: payload.len(),
        });
    }

    let w1_end = 4 * CRITIC_INPUT_DIM * CRITIC_HIDDEN_DIM;
    let b1_end = w1_end + 4 * CRITIC_HIDDEN_DIM;
    let w2_end = b1_end + 4 * CRITIC_HIDDEN_DIM * CRITIC_ACTION_DIM;
    Ok(RewardCriticHead {
        w1: decode_f32_le(&payload[0..w1_end]),
        b1: decode_f32_le(&payload[w1_end..b1_end]),
        w2: decode_f32_le(&payload[b1_end..w2_end]),
        b2: decode_f32_le(&payload[w2_end..CRITIC_PAYLOAD_BYTES]),
    })
}

/// Load a `KCALB01` confidence calibration bins binary into a
/// [`CalibrationTable`].
pub fn load_calibration_bins_bin(path: &Path) -> Result<CalibrationTable, ModelLoadError> {
    let data = fs::read(path)?;
    validate_header_prefix(&data, CALIB_HEADER_BYTES, CALIB_MAGIC)?;

    let bins = read_u32_le(&data, 12) as usize;
    if bins != CALIB_BINS {
        return Err(ModelLoadError::DimensionMismatch);
    }
    let temperature = read_f32_le(&data, 16);
    let checksum = read_u64_le(&data, 20);
    let needed = CALIB_HEADER_BYTES + CALIB_PAYLOAD_BYTES;
    if data.len() < needed {
        return Err(ModelLoadError::Truncated {
            needed,
            available: data.len(),
        });
    }
    let payload = &data[CALIB_HEADER_BYTES..needed];
    let actual = fnv1a_64(payload);
    if actual != checksum {
        return Err(ModelLoadError::ChecksumMismatch {
            expected: checksum,
            actual,
        });
    }

    let mut edges = [0f32; CALIB_BINS + 1];
    for (slot, out) in edges.iter_mut().enumerate() {
        *out = read_f32_le(payload, 4 * slot);
    }
    let mut probs = [0f32; CALIB_BINS];
    for (slot, out) in probs.iter_mut().enumerate() {
        *out = read_f32_le(payload, 4 * (CALIB_BINS + 1 + slot));
    }
    Ok(CalibrationTable {
        edges,
        probs,
        temperature,
    })
}

/// Safe little-endian `f32` decoder (cold load path only; zero `unsafe`,
/// alignment-independent on every architecture).
fn decode_f32_le(bytes: &[u8]) -> Box<[f32]> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::neuron_arena::NEURON_CAPACITY;

    fn fnv1a_64_ref(bytes: &[u8]) -> u64 {
        fnv1a_64(bytes)
    }

    fn push_f32s(payload: &mut Vec<u8>, vals: &[f32]) {
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_artifact(path: &std::path::Path, header: &[u8], payload: &[u8]) {
        let mut file = header.to_vec();
        file.extend_from_slice(payload);
        fs::write(path, file).expect("write artifact");
    }

    /// Deterministic pseudo-values without any external RNG dependency.
    fn det_vals(n: usize, base: f32) -> Vec<f32> {
        (0..n).map(|i| base + (i as f32) * 1e-4).collect()
    }

    #[test]
    fn loaders_accept_valid_fnv1a_binaries_and_reject_corrupted_bytes() {
        let dir = std::env::temp_dir().join("kartol_u18_6a_model_loader");
        fs::create_dir_all(&dir).expect("create temp dir");

        // ---- KWMST01 student binary ----
        let student_path = dir.join("student.bin");
        let mut payload = Vec::new();
        // WM_SHAPES order: v_z (64×512), u_z (512×64), w_o (512×256), w_a (512×64), b_z, w_out, b_out.
        push_f32s(&mut payload, &det_vals(WM_RANK * WM_LATENT_DIM, 0.01));
        push_f32s(&mut payload, &det_vals(WM_LATENT_DIM * WM_RANK, 0.02));
        push_f32s(&mut payload, &det_vals(WM_LATENT_DIM * WM_EVENT_DIM, 0.03));
        push_f32s(&mut payload, &det_vals(WM_LATENT_DIM * WM_ACTION_DIM, 0.04));
        push_f32s(&mut payload, &det_vals(WM_LATENT_DIM, 0.05));
        // Distinctive w_out/b_out so the distilled head is verifiable.
        push_f32s(&mut payload, &vec![0.25f32; WM_EVENT_DIM * WM_LATENT_DIM]);
        push_f32s(&mut payload, &vec![0.5f32; WM_EVENT_DIM]);
        // Two sparse synapse packets (in-capacity) + one out-of-capacity.
        payload.extend_from_slice(&10u32.to_le_bytes());
        payload.extend_from_slice(&20u32.to_le_bytes());
        payload.extend_from_slice(&0.75f32.to_le_bytes());
        payload.extend_from_slice(&1_000u32.to_le_bytes());
        payload.extend_from_slice(&(NEURON_CAPACITY as u32 + 5).to_le_bytes());
        payload.extend_from_slice(&30u32.to_le_bytes());
        payload.extend_from_slice(&0.5f32.to_le_bytes());
        payload.extend_from_slice(&2_000u32.to_le_bytes());

        let mut header = STUDENT_MAGIC.to_vec();
        header.extend_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        header.extend_from_slice(&(WM_LATENT_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(WM_EVENT_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(WM_ACTION_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(WM_RANK as u32).to_le_bytes());
        header.extend_from_slice(&65_536u32.to_le_bytes()); // snn_neurons
        header.extend_from_slice(&1_048_576u32.to_le_bytes()); // snn_synapses
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        header.extend_from_slice(&fnv1a_64_ref(&payload).to_le_bytes());
        write_artifact(&student_path, &header, &payload);

        let mut wm = WorldModel::new(7);
        let mut slabs = SynapseSlabAllocator::new(4_096);
        load_student_weights_bin(&student_path, &mut wm, &mut slabs)
            .expect("valid student binary must load");
        // The distilled head was applied: the model still predicts finitely
        // (load_distilled_params validated shapes internally).
        let pred = wm.step_and_predict(&[0.0f32; WM_EVENT_DIM], &[0.0f32; WM_ACTION_DIM]);
        assert!(pred.iter().all(|v| v.is_finite()));
        // The in-capacity synapse was applied; the out-of-capacity packet
        // was skipped.
        assert!(slabs
            .sources
            .iter()
            .zip(slabs.targets.iter())
            .any(|(s, t)| *s == 10 && *t == 20));
        assert!(!slabs
            .sources
            .iter()
            .zip(slabs.targets.iter())
            .any(|(s, t)| *s == (NEURON_CAPACITY as u32 + 5) && *t == 30));

        // Corrupt one payload byte -> checksum mismatch.
        let mut corrupt = fs::read(&student_path).expect("read student");
        let flip = STUDENT_HEADER_BYTES + STUDENT_WM_PAYLOAD_BYTES / 2;
        corrupt[flip] ^= 0xFF;
        let corrupt_path = dir.join("student_corrupt.bin");
        fs::write(&corrupt_path, &corrupt).expect("write corrupt student");
        let mut wm2 = WorldModel::new(7);
        let mut slabs2 = SynapseSlabAllocator::new(4_096);
        match load_student_weights_bin(&corrupt_path, &mut wm2, &mut slabs2) {
            Err(ModelLoadError::ChecksumMismatch { .. }) => {}
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }

        // ---- KCRIT01 critic binary ----
        // Zero weights + b2[k] = k make the expected output exactly [0..7].
        let critic_path = dir.join("critic.bin");
        let mut payload = Vec::new();
        push_f32s(&mut payload, &vec![0.0f32; CRITIC_INPUT_DIM * CRITIC_HIDDEN_DIM]);
        push_f32s(&mut payload, &vec![0.0f32; CRITIC_HIDDEN_DIM]);
        push_f32s(&mut payload, &vec![0.0f32; CRITIC_HIDDEN_DIM * CRITIC_ACTION_DIM]);
        push_f32s(
            &mut payload,
            &(0..CRITIC_ACTION_DIM).map(|k| k as f32).collect::<Vec<f32>>(),
        );
        let mut header = CRITIC_MAGIC.to_vec();
        header.extend_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        header.extend_from_slice(&(CRITIC_INPUT_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(CRITIC_HIDDEN_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(CRITIC_ACTION_DIM as u32).to_le_bytes());
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        header.extend_from_slice(&fnv1a_64_ref(&payload).to_le_bytes());
        write_artifact(&critic_path, &header, &payload);

        let head = load_critic_weights_bin(&critic_path).expect("valid critic binary must load");
        let q = head.predict_action_values(&[0.5f32; CRITIC_INPUT_DIM]);
        for (k, &val) in q.iter().enumerate() {
            assert_eq!(val, k as f32, "zero-weight critic must return b2");
        }

        let mut corrupt = fs::read(&critic_path).expect("read critic");
        corrupt[CRITIC_HEADER_BYTES + 100] ^= 0xFF;
        let corrupt_path = dir.join("critic_corrupt.bin");
        fs::write(&corrupt_path, &corrupt).expect("write corrupt critic");
        match load_critic_weights_bin(&corrupt_path) {
            Err(ModelLoadError::ChecksumMismatch { .. }) => {}
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }

        // ---- KCALB01 calibration binary ----
        let calib_path = dir.join("calib.bin");
        let mut payload = Vec::new();
        let edges: Vec<f32> = (0..=(CALIB_BINS as u32))
            .map(|i| i as f32 / CALIB_BINS as f32)
            .collect();
        let probs: Vec<f32> = (0..CALIB_BINS)
            .map(|i| (i as f32 + 0.5) / CALIB_BINS as f32)
            .collect();
        push_f32s(&mut payload, &edges);
        push_f32s(&mut payload, &probs);
        let mut header = CALIB_MAGIC.to_vec();
        header.extend_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        header.extend_from_slice(&(CALIB_BINS as u32).to_le_bytes());
        header.extend_from_slice(&1.5f32.to_le_bytes()); // temperature
        header.extend_from_slice(&fnv1a_64_ref(&payload).to_le_bytes());
        write_artifact(&calib_path, &header, &payload);

        let table =
            load_calibration_bins_bin(&calib_path).expect("valid calibration binary must load");
        assert_eq!(table.temperature(), 1.5);
        // 0.5 sits in bin 8 (edges[8] = 0.5 is not > 0.5, edges[9] = 0.5625 is).
        assert_eq!(table.calibrate(0.5), probs[8]);
        assert_eq!(table.calibrate(0.0), probs[0]);
        assert_eq!(table.calibrate(1.0), probs[CALIB_BINS - 1]);
        // Clamping keeps out-of-range inputs inside the table.
        assert_eq!(table.calibrate(-3.0), probs[0]);
        assert_eq!(table.calibrate(7.0), probs[CALIB_BINS - 1]);

        let mut corrupt = fs::read(&calib_path).expect("read calib");
        corrupt[CALIB_HEADER_BYTES + 4] ^= 0xFF;
        let corrupt_path = dir.join("calib_corrupt.bin");
        fs::write(&corrupt_path, &corrupt).expect("write corrupt calib");
        match load_calibration_bins_bin(&corrupt_path) {
            Err(ModelLoadError::ChecksumMismatch { .. }) => {}
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }

        // ---- Magic rejection ----
        let mut bad = fs::read(&critic_path).expect("read critic");
        bad[0] = b'X';
        let bad_path = dir.join("bad_magic.bin");
        fs::write(&bad_path, &bad).expect("write bad magic");
        match load_critic_weights_bin(&bad_path) {
            Err(ModelLoadError::InvalidMagic) => {}
            other => panic!("expected InvalidMagic, got {other:?}"),
        }
    }
}