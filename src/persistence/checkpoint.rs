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

use crate::action::basal_ganglia::ActionSelection;
use crate::arena::neuron_arena::{NeuronArena, NEURON_CAPACITY};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use crate::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing};
use crate::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace, TRACE_NODES};
use crate::modulator::NeuromodulatorBus;

pub const CHECKPOINT_MAGIC: [u8; 8] = *b"KRTLCHK1";
pub const CHECKPOINT_VERSION: u32 = 1;
pub const CHECKPOINT_MAGIC_V2: [u8; 8] = *b"KRTLCHK2";
pub const CHECKPOINT_VERSION_V2: u32 = 2;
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

/// Borrowed view of the six cognitive structures serialized by the v2 format.
pub struct CognitiveStateRef<'a> {
    pub contingency: &'a ContingencyTracker,
    pub lexicon: &'a SensoryLexicon,
    pub chunker: &'a FeatureChunker,
    pub rules: &'a RuleTable,
    pub tags: &'a SynapticTagRing,
    pub action_selection: &'a ActionSelection,
}

/// Mutably borrowable view of the six cognitive structures restored by
/// [`load_checkpoint_v2`].
pub struct CognitiveStateMut<'a> {
    pub contingency: &'a mut ContingencyTracker,
    pub lexicon: &'a mut SensoryLexicon,
    pub chunker: &'a mut FeatureChunker,
    pub rules: &'a mut RuleTable,
    pub tags: &'a mut SynapticTagRing,
    pub action_selection: &'a mut ActionSelection,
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
    write_core_payload(state, &mut payload);
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC,
        CHECKPOINT_VERSION,
        state.t_us,
        &payload,
    )
}

/// Atomically save the v2 (`KRTLCHK2`) checkpoint: the v1 core payload followed
/// by the `encode_binary` outputs of the six cognitive structures, in order
/// (`contingency`, `lexicon`, `chunker`, `rules`, `tags`, `action_selection`).
pub fn save_checkpoint_v2_atomic(
    path: &Path,
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    cog: CognitiveStateRef<'_>,
) -> Result<(), CheckpointError> {
    let mut payload = Vec::with_capacity(4 * 1024 * 1024);
    write_core_payload(
        &CheckpointState {
            t_us,
            arena,
            slabs,
            bus,
            dmn,
        },
        &mut payload,
    );
    cog.contingency.encode_binary(&mut payload);
    cog.lexicon.encode_binary(&mut payload);
    cog.chunker.encode_binary(&mut payload);
    cog.rules.encode_binary(&mut payload);
    cog.tags.encode_binary(&mut payload);
    cog.action_selection.encode_binary(&mut payload);
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC_V2,
        CHECKPOINT_VERSION_V2,
        t_us,
        &payload,
    )?;
    Ok(())
}

fn write_core_payload(state: &CheckpointState<'_>, payload: &mut Vec<u8>) {
    // 1) NeuronArena
    write_u64(payload, NEURON_CAPACITY as u64);
    write_u64(payload, state.arena.partition_size as u64);
    write_u64_slice(payload, &state.arena.active_mask);
    write_u64_slice(payload, &state.arena.mature_mask);
    write_u64_slice(payload, &state.arena.pacemaker_mask);
    write_f32_slice(payload, &state.arena.v);
    write_f32_slice(payload, &state.arena.theta);
    write_f32_slice(payload, &state.arena.s_trace);
    write_f32_slice(payload, &state.arena.x_resource);
    write_f32_slice(payload, &state.arena.sigma_est);
    write_f32_slice(payload, &state.arena.pre_trace);
    write_f32_slice(payload, &state.arena.post_trace);
    write_u64_slice(payload, &state.arena.t_last);
    write_u64_slice(payload, &state.arena.t_spike);
    payload.extend_from_slice(&state.arena.region_id);
    write_u64_slice(payload, &state.arena.spike_count);

    // 2) SynapseSlabAllocator
    write_u64(payload, state.slabs.capacity as u64);
    write_u32_slice(payload, &state.slabs.sources);
    write_u32_slice(payload, &state.slabs.targets);
    write_f32_slice(payload, &state.slabs.weights);
    write_f32_slice(payload, &state.slabs.eligibility);
    write_f32_slice(payload, &state.slabs.metaplasticity);
    write_u32_slice(payload, &state.slabs.delays_us);
    for &b in &state.slabs.alive {
        payload.push(b as u8);
    }

    // 3) NeuromodulatorBus
    write_f32(payload, state.bus.dopamine);
    write_f32(payload, state.bus.noradrenaline);
    write_f32(payload, state.bus.acetylcholine);
    write_f32(payload, state.bus.serotonin);
    write_f32(payload, state.bus.hawkes_base);
    write_f32(payload, state.bus.hawkes_alpha);
    write_f32(payload, state.bus.hawkes_beta);
    write_f32(payload, state.bus.hawkes_lambda);
    let (accum, last_ev, s_count, s_mean, s_m2) = state.bus.snapshot_internal();
    write_f32(payload, accum);
    write_u64(payload, last_ev);
    write_f64(payload, s_count);
    write_f64(payload, s_mean);
    write_f64(payload, s_m2);

    // 4) EpisodicBuffer (logical order 0..len)
    let dmn_len = state.dmn.len();
    write_u64(payload, dmn_len as u64);
    for i in 0..dmn_len {
        let tr = state.dmn.get(i).unwrap();
        write_u64(payload, tr.t_us);
        for &n in &tr.nodes {
            write_u32(payload, n);
        }
        payload.push(tr.n_nodes);
        write_f32(payload, tr.reward);
    }
}

fn write_file_atomic(
    path: &Path,
    magic: [u8; 8],
    version: u32,
    t_us: u64,
    payload: &[u8],
) -> io::Result<()> {
    let header = CheckpointHeader {
        magic,
        version,
        t_us,
        payload_len: payload.len() as u64,
        checksum: fnv1a_64(payload),
    };

    let tmp_path = tmp_path_for(path);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&header.magic)?;
        f.write_all(&header.version.to_le_bytes())?;
        f.write_all(&header.t_us.to_le_bytes())?;
        f.write_all(&header.payload_len.to_le_bytes())?;
        f.write_all(&header.checksum.to_le_bytes())?;
        f.write_all(payload)?;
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
    let (t_us, payload) = verify_header_and_payload(&data, CHECKPOINT_MAGIC, CHECKPOINT_VERSION)?;
    let mut cur = Cursor::new(payload);
    load_core_payload(&mut cur, arena, slabs, bus, dmn)?;
    Ok(t_us)
}

/// Validate and restore a v2 (`KRTLCHK2`) checkpoint. Legacy v1 (`KRTLCHK1`)
/// files load cleanly with the core restored and `cog` left untouched.
/// On any validation error (bad magic, checksum mismatch, truncated data),
/// target structs are left completely untouched.
pub fn load_checkpoint_v2(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    cog: CognitiveStateMut<'_>,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    if data.len() < HEADER_SIZE {
        return Err(CheckpointError::Truncated);
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&data[0..8]);
    if magic == CHECKPOINT_MAGIC {
        // Legacy v1 file: restore core only, leave `cog` untouched.
        let (t_us, payload) =
            verify_header_and_payload(&data, CHECKPOINT_MAGIC, CHECKPOINT_VERSION)?;
        let mut cur = Cursor::new(payload);
        load_core_payload(&mut cur, arena, slabs, bus, dmn)?;
        return Ok(t_us);
    }
    if magic != CHECKPOINT_MAGIC_V2 {
        return Err(CheckpointError::InvalidMagic);
    }
    let (t_us, payload) =
        verify_header_and_payload(&data, CHECKPOINT_MAGIC_V2, CHECKPOINT_VERSION_V2)?;

    // Pre-check capacities before touching any target struct.
    let words = NEURON_CAPACITY / 64;
    let saved_neurons = u64::from_le_bytes(payload[0..8].try_into().unwrap()) as usize;
    if saved_neurons != NEURON_CAPACITY {
        return Err(CheckpointError::CapacityMismatch {
            expected: NEURON_CAPACITY,
            found: saved_neurons,
        });
    }
    // Offset of the slab capacity field: neurons + partition + 3 masks +
    // 7 f32 slices + t_last + t_spike + region_id + spike_count.
    let slab_cap_off = 16 + 3 * words * 8 + 7 * NEURON_CAPACITY * 4 + 25 * NEURON_CAPACITY;
    if slab_cap_off + 8 > payload.len() {
        return Err(CheckpointError::Truncated);
    }
    let saved_slab_cap =
        u64::from_le_bytes(payload[slab_cap_off..slab_cap_off + 8].try_into().unwrap()) as usize;
    if saved_slab_cap != slabs.capacity {
        return Err(CheckpointError::CapacityMismatch {
            expected: slabs.capacity,
            found: saved_slab_cap,
        });
    }

    // The core payload length is deterministic given slab capacity and the
    // episodic length (both checksum-validated), so the cognitive section can
    // be located without decoding the core first.
    let dmn_len_off = slab_cap_off + 8 + 6 * slabs.capacity * 4 + slabs.capacity + 8 * 4 + 4 + 8 + 3 * 8;
    if dmn_len_off + 8 > payload.len() {
        return Err(CheckpointError::Truncated);
    }
    let dmn_len =
        u64::from_le_bytes(payload[dmn_len_off..dmn_len_off + 8].try_into().unwrap()) as usize;
    let core_len = dmn_len_off + 8 + dmn_len * (8 + TRACE_NODES * 4 + 1 + 4);
    if core_len > payload.len() {
        return Err(CheckpointError::Truncated);
    }

    // Decode all six cognitive structures into temporaries first; only commit
    // them to the targets once everything decoded cleanly.
    let cog_bytes = &payload[core_len..];
    let mut cur = 0usize;
    let contingency =
        ContingencyTracker::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let lexicon =
        SensoryLexicon::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let chunker =
        FeatureChunker::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let rules = RuleTable::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let tags =
        SynapticTagRing::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let action_selection =
        ActionSelection::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    if cur != cog_bytes.len() {
        return Err(CheckpointError::Truncated);
    }

    // Everything decoded cleanly: restore the core, then commit cognitive state.
    let mut core_cur = Cursor::new(&payload[..core_len]);
    load_core_payload(&mut core_cur, arena, slabs, bus, dmn)?;
    *cog.contingency = contingency;
    *cog.lexicon = lexicon;
    *cog.chunker = chunker;
    *cog.rules = rules;
    *cog.tags = tags;
    *cog.action_selection = action_selection;
    Ok(t_us)
}

fn verify_header_and_payload(
    data: &[u8],
    magic: [u8; 8],
    version: u32,
) -> Result<(u64, &[u8]), CheckpointError> {
    if data.len() < HEADER_SIZE {
        return Err(CheckpointError::Truncated);
    }
    let mut file_magic = [0u8; 8];
    file_magic.copy_from_slice(&data[0..8]);
    if file_magic != magic {
        return Err(CheckpointError::InvalidMagic);
    }
    let file_version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if file_version != version {
        return Err(CheckpointError::UnsupportedVersion(file_version));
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
    Ok((t_us, payload))
}

fn load_core_payload(
    cur: &mut Cursor<'_>,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
) -> Result<(), CheckpointError> {
    // Pre-check capacities before mutating any target struct.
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
            // Step 3A fields are not part of the .krtlchk2 binary layout yet;
            // restored traces get the safe defaults (source_conf_q8 = 204,
            // replay_count = 0) so a restored buffer never consolidates twice.
            source_conf_q8: 204,
            replay_count: 0,
        });
    }

    Ok(())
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
