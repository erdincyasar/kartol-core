//! Atomic binary checkpointing and crash recovery for `kartol-core`.
//!
//! Pure-Rust little-endian binary format with 64-bit FNV-1a integrity
//! verification (`b"KRTLCHK1"`). Writes go to `<path>.tmp`, call `sync_all()`,
//! and atomically `rename()` over `<path>`. Loads validate magic, version,
//! length, and checksum BEFORE mutating any target structure.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::arena::neuron_arena::{NeuronArena, NEURON_CAPACITY};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace, TRACE_NODES};
use crate::modulator::NeuromodulatorBus;

pub const CHECKPOINT_MAGIC: [u8; 8] = *b"KRTLCHK1";
pub const CHECKPOINT_VERSION: u32 = 1;
const HEADER_SIZE: usize = 8 + 4 + 8 + 8 + 8; // 36 bytes

/// Binary checkpoint header (little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub t_us: u64,
    pub payload_len: u64,
    pub checksum: u64,
}

/// Borrowed view of the canonical core state to serialize.
pub struct CheckpointState<'a> {
    pub t_us: u64,
    pub arena: &'a NeuronArena,
    pub slabs: &'a SynapseSlabAllocator,
    pub bus: &'a NeuromodulatorBus,
    pub dmn: &'a EpisodicBuffer,
}

/// Errors returned by [`load_checkpoint`].
#[derive(Debug)]
pub enum CheckpointError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    Truncated,
    ChecksumMismatch { expected: u64, actual: u64 },
    CapacityMismatch { expected: usize, found: usize },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointError::Io(e) => write!(f, "checkpoint I/O error: {}", e),
            CheckpointError::InvalidMagic => write!(f, "invalid checkpoint magic bytes"),
            CheckpointError::UnsupportedVersion(v) => {
                write!(f, "unsupported checkpoint format version: {}", v)
            }
            CheckpointError::Truncated => write!(f, "checkpoint file is truncated"),
            CheckpointError::ChecksumMismatch { expected, actual } => write!(
                f,
                "checkpoint checksum mismatch (expected {:#018x}, got {:#018x})",
                expected, actual
            ),
            CheckpointError::CapacityMismatch { expected, found } => write!(
                f,
                "checkpoint capacity mismatch (expected {}, found {})",
                expected, found
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<io::Error> for CheckpointError {
    fn from(e: io::Error) -> Self {
        CheckpointError::Io(e)
    }
}

/// 64-bit FNV-1a checksum over raw payload bytes.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Atomically save `state` to `path` via `<path>.tmp` + `sync_all()` + `rename()`.
pub fn save_checkpoint_atomic(path: &Path, state: &CheckpointState<'_>) -> io::Result<()> {
    let mut payload = Vec::with_capacity(4 * 1024 * 1024);

    // 1) NeuronArena
    write_u64(&mut payload, NEURON_CAPACITY as u64);
    write_u64(&mut payload, state.arena.partition_size as u64);
    write_u64_slice(&mut payload, &state.arena.active_mask);
    write_u64_slice(&mut payload, &state.arena.mature_mask);
    write_u64_slice(&mut payload, &state.arena.pacemaker_mask);
    write_f32_slice(&mut payload, &state.arena.v);
    write_f32_slice(&mut payload, &state.arena.theta);
    write_f32_slice(&mut payload, &state.arena.s_trace);
    write_f32_slice(&mut payload, &state.arena.x_resource);
    write_f32_slice(&mut payload, &state.arena.sigma_est);
    write_f32_slice(&mut payload, &state.arena.pre_trace);
    write_f32_slice(&mut payload, &state.arena.post_trace);
    write_u64_slice(&mut payload, &state.arena.t_last);
    write_u64_slice(&mut payload, &state.arena.t_spike);
    payload.extend_from_slice(&state.arena.region_id);
    write_u64_slice(&mut payload, &state.arena.spike_count);

    // 2) SynapseSlabAllocator
    write_u64(&mut payload, state.slabs.capacity as u64);
    write_u32_slice(&mut payload, &state.slabs.sources);
    write_u32_slice(&mut payload, &state.slabs.targets);
    write_f32_slice(&mut payload, &state.slabs.weights);
    write_f32_slice(&mut payload, &state.slabs.eligibility);
    write_f32_slice(&mut payload, &state.slabs.metaplasticity);
    write_u32_slice(&mut payload, &state.slabs.delays_us);
    for &b in &state.slabs.alive {
        payload.push(b as u8);
    }

    // 3) NeuromodulatorBus
    write_f32(&mut payload, state.bus.dopamine);
    write_f32(&mut payload, state.bus.noradrenaline);
    write_f32(&mut payload, state.bus.acetylcholine);
    write_f32(&mut payload, state.bus.serotonin);
    write_f32(&mut payload, state.bus.hawkes_base);
    write_f32(&mut payload, state.bus.hawkes_alpha);
    write_f32(&mut payload, state.bus.hawkes_beta);
    write_f32(&mut payload, state.bus.hawkes_lambda);
    let (accum, last_ev, s_count, s_mean, s_m2) = state.bus.snapshot_internal();
    write_f32(&mut payload, accum);
    write_u64(&mut payload, last_ev);
    write_f64(&mut payload, s_count);
    write_f64(&mut payload, s_mean);
    write_f64(&mut payload, s_m2);

    // 4) EpisodicBuffer (logical order 0..len)
    let dmn_len = state.dmn.len();
    write_u64(&mut payload, dmn_len as u64);
    for i in 0..dmn_len {
        let tr = state.dmn.get(i).unwrap();
        write_u64(&mut payload, tr.t_us);
        for &n in &tr.nodes {
            write_u32(&mut payload, n);
        }
        payload.push(tr.n_nodes);
        write_f32(&mut payload, tr.reward);
    }

    let header = CheckpointHeader {
        magic: CHECKPOINT_MAGIC,
        version: CHECKPOINT_VERSION,
        t_us: state.t_us,
        payload_len: payload.len() as u64,
        checksum: fnv1a_64(&payload),
    };

    let tmp_path = tmp_path_for(path);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&header.magic)?;
        f.write_all(&header.version.to_le_bytes())?;
        f.write_all(&header.t_us.to_le_bytes())?;
        f.write_all(&header.payload_len.to_le_bytes())?;
        f.write_all(&header.checksum.to_le_bytes())?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Validate and restore a binary checkpoint into pre-allocated core structs.
/// Returns the saved simulation timestamp `t_us`. On any validation error,
/// target structs are left completely untouched.
pub fn load_checkpoint(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    if data.len() < HEADER_SIZE {
        return Err(CheckpointError::Truncated);
    }

    let mut magic = [0u8; 8];
    magic.copy_from_slice(&data[0..8]);
    if magic != CHECKPOINT_MAGIC {
        return Err(CheckpointError::InvalidMagic);
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if version != CHECKPOINT_VERSION {
        return Err(CheckpointError::UnsupportedVersion(version));
    }
    let t_us = u64::from_le_bytes(data[12..20].try_into().unwrap());
    let payload_len = u64::from_le_bytes(data[20..28].try_into().unwrap()) as usize;
    let expected_checksum = u64::from_le_bytes(data[28..36].try_into().unwrap());

    if data.len() != HEADER_SIZE + payload_len {
        return Err(CheckpointError::Truncated);
    }
    let payload = &data[HEADER_SIZE..];
    let actual_checksum = fnv1a_64(payload);
    if actual_checksum != expected_checksum {
        return Err(CheckpointError::ChecksumMismatch {
            expected: expected_checksum,
            actual: actual_checksum,
        });
    }

    // Pre-check capacities before mutating any target struct.
    let mut cur = Cursor::new(payload);
    let saved_neurons = cur.read_u64()? as usize;
    if saved_neurons != NEURON_CAPACITY {
        return Err(CheckpointError::CapacityMismatch {
            expected: NEURON_CAPACITY,
            found: saved_neurons,
        });
    }
    let _saved_part = cur.read_u64()?;
    let words = NEURON_CAPACITY / 64;

    // 1) Restore NeuronArena
    cur.read_u64_slice(&mut arena.active_mask[..words])?;
    cur.read_u64_slice(&mut arena.mature_mask[..words])?;
    cur.read_u64_slice(&mut arena.pacemaker_mask[..words])?;
    cur.read_f32_slice(&mut arena.v)?;
    cur.read_f32_slice(&mut arena.theta)?;
    cur.read_f32_slice(&mut arena.s_trace)?;
    cur.read_f32_slice(&mut arena.x_resource)?;
    cur.read_f32_slice(&mut arena.sigma_est)?;
    cur.read_f32_slice(&mut arena.pre_trace)?;
    cur.read_f32_slice(&mut arena.post_trace)?;
    cur.read_u64_slice(&mut arena.t_last)?;
    cur.read_u64_slice(&mut arena.t_spike)?;
    cur.read_bytes(&mut arena.region_id)?;
    cur.read_u64_slice(&mut arena.spike_count)?;
    arena.rebuild_free_list_and_count();

    // 2) Restore SynapseSlabAllocator
    let saved_slab_cap = cur.read_u64()? as usize;
    if saved_slab_cap != slabs.capacity {
        return Err(CheckpointError::CapacityMismatch {
            expected: slabs.capacity,
            found: saved_slab_cap,
        });
    }
    cur.read_u32_slice(&mut slabs.sources)?;
    cur.read_u32_slice(&mut slabs.targets)?;
    cur.read_f32_slice(&mut slabs.weights)?;
    cur.read_f32_slice(&mut slabs.eligibility)?;
    cur.read_f32_slice(&mut slabs.metaplasticity)?;
    cur.read_u32_slice(&mut slabs.delays_us)?;
    for s in 0..slabs.capacity {
        slabs.alive[s] = cur.read_u8()? != 0;
    }
    slabs.rebuild_free_slots_and_count();

    // 3) Restore NeuromodulatorBus
    bus.dopamine = cur.read_f32()?;
    bus.noradrenaline = cur.read_f32()?;
    bus.acetylcholine = cur.read_f32()?;
    bus.serotonin = cur.read_f32()?;
    bus.hawkes_base = cur.read_f32()?;
    bus.hawkes_alpha = cur.read_f32()?;
    bus.hawkes_beta = cur.read_f32()?;
    bus.hawkes_lambda = cur.read_f32()?;
    let accum = cur.read_f32()?;
    let last_ev = cur.read_u64()?;
    let s_count = cur.read_f64()?;
    let s_mean = cur.read_f64()?;
    let s_m2 = cur.read_f64()?;
    bus.restore_internal(accum, last_ev, s_count, s_mean, s_m2);

    // 4) Restore EpisodicBuffer
    let dmn_len = cur.read_u64()? as usize;
    dmn.clear();
    for _ in 0..dmn_len {
        let tr_t = cur.read_u64()?;
        let mut nodes = [0u32; TRACE_NODES];
        for n in &mut nodes {
            *n = cur.read_u32()?;
        }
        let n_nodes = cur.read_u8()?;
        let reward = cur.read_f32()?;
        dmn.push(EpisodicTrace {
            t_us: tr_t,
            nodes,
            n_nodes,
            reward,
        });
    }

    Ok(t_us)
}

// ---- Little-endian encoding/decoding helpers ----

#[inline]
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn write_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_u32_slice(out: &mut Vec<u8>, s: &[u32]) {
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn write_u64_slice(out: &mut Vec<u8>, s: &[u64]) {
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn write_f32_slice(out: &mut Vec<u8>, s: &[f32]) {
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], CheckpointError> {
        if self.pos + n > self.buf.len() {
            return Err(CheckpointError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, CheckpointError> {
        Ok(self.take(1)?[0])
    }
    fn read_u32(&mut self) -> Result<u32, CheckpointError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, CheckpointError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, CheckpointError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, CheckpointError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), CheckpointError> {
        let src = self.take(dst.len())?;
        dst.copy_from_slice(src);
        Ok(())
    }
    fn read_u32_slice(&mut self, dst: &mut [u32]) -> Result<(), CheckpointError> {
        for v in dst.iter_mut() {
            *v = self.read_u32()?;
        }
        Ok(())
    }
    fn read_u64_slice(&mut self, dst: &mut [u64]) -> Result<(), CheckpointError> {
        for v in dst.iter_mut() {
            *v = self.read_u64()?;
        }
        Ok(())
    }
    fn read_f32_slice(&mut self, dst: &mut [f32]) -> Result<(), CheckpointError> {
        for v in dst.iter_mut() {
            *v = self.read_f32()?;
        }
        Ok(())
    }
}
