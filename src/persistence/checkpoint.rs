//! Atomic binary checkpointing and crash recovery for `kartol-core`.
//!
//! Pure-Rust little-endian binary format with 64-bit FNV-1a integrity
//! verification (`b"KRTLCHK1"`). Writes go to `<path>.tmp`, call `sync_all()`,
//! and atomically `rename()` over `<path>`. Loads validate magic, version,
//! length, and checksum BEFORE mutating any target structure.
//!
//! Phase 14 Step 1B adds the v3 (`b"KRTLCHK3"`) full self-model format: the
//! v2 payload plus binary codecs for `MetacognitiveMonitor` (including the
//! nested `AgentCapabilityModel`), `AstrocyteGate`, and
//! `EpistemicPredictionEngine`. `load_checkpoint_v3` cleanly accepts v1, v2,
//! and v3 files; `load_checkpoint_v2` also reads v3 files by validating the
//! full payload checksum and decoding only the v2 prefix.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::action::basal_ganglia::ActionSelection;
use crate::arena::neuron_arena::{NeuronArena, NEURON_CAPACITY};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::contingency::{ContingencyTracker, SensoryLexicon};
use crate::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing, MAX_FEATURES, MAX_RULES};
use crate::cognition::epistemic_prediction::EpistemicPredictionEngine;
use crate::cognition::sequence_organ::{SequencePredictionOrgan, URCHIN_NEURONS_V2};
use crate::cognition::metacognitive::MetacognitiveMonitor;
use crate::cognition::self_model::SelfModel;
use crate::cognition::world_model::WorldModel;
use crate::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace, TRACE_NODES};
use crate::modulator::NeuromodulatorBus;
use crate::plasticity::stdp_three_factor::AstrocyteGate;

pub const CHECKPOINT_MAGIC: [u8; 8] = *b"KRTLCHK1";
pub const CHECKPOINT_VERSION: u32 = 1;
pub const CHECKPOINT_MAGIC_V2: [u8; 8] = *b"KRTLCHK2";
pub const CHECKPOINT_VERSION_V2: u32 = 2;
pub const CHECKPOINT_MAGIC_V3: [u8; 8] = *b"KRTLCHK3";
pub const CHECKPOINT_VERSION_V3: u32 = 3;
pub const CHECKPOINT_MAGIC_V4: [u8; 8] = *b"KRTLCHK4";
pub const CHECKPOINT_VERSION_V4: u32 = 4;
/// Phase 16 Step 1B — v5 adds a fixed-size integrity extension block after
/// the full v4 payload: FeatureChunker generations + eviction counter,
/// RuleTable provenance/replay-support extension, validated feature-chain
/// references, and the URCHIN model fingerprint.
pub const CHECKPOINT_MAGIC_V5: [u8; 8] = *b"KRTLCHK5";
pub const CHECKPOINT_VERSION_V5: u32 = 5;
/// Phase 18 Step 6A — v6 adds the Phase 18 subject state after the v5
/// integrity extension block: a `u64 wm_len` length prefix, the WorldModel
/// binary, a `u64 sm_len` length prefix, and the SelfModel binary. The v6
/// payload is a strict superset of the v5 payload, so every v1..v5 loader
/// keeps reading v6 files back-compatibly; conversely, v1..v5 files leave
/// WorldModel/SelfModel at fresh defaults.
pub const CHECKPOINT_MAGIC_V6: [u8; 8] = *b"KRTLCHK6";
pub const CHECKPOINT_VERSION_V6: u32 = 6;

/// FeatureChunker generation counter: one `u16` per feature slot.
pub const V5_EXT_GENERATION_BYTES: usize = MAX_FEATURES * 2;
/// FeatureChunker lifetime eviction counter (`u64`).
pub const V5_EXT_EVICTED_COUNT_BYTES: usize = 8;
/// RuleTable provenance extension: `replay_support` (`u16`) + `provenance`
/// (`u8`) per rule slot.
pub const V5_EXT_PROVENANCE_BYTES: usize = MAX_RULES * 3;
/// One feature-chain reference: presence tag (`u8`) + id (`u16`) +
/// generation (`u16`).
pub const V5_EXT_CHAIN_REF_BYTES: usize = 5;
/// URCHIN model fingerprint (`u64`); zero when no organ was attached.
pub const V5_EXT_FINGERPRINT_BYTES: usize = 8;
/// Total fixed size of the v5 extension block (666 bytes), computed from the
/// component sizes so it can never drift from the layout.
pub const V5_EXT_BYTES: usize = V5_EXT_GENERATION_BYTES
    + V5_EXT_EVICTED_COUNT_BYTES
    + V5_EXT_PROVENANCE_BYTES
    + 2 * V5_EXT_CHAIN_REF_BYTES
    + V5_EXT_FINGERPRINT_BYTES;

/// Phase 16 Step 1B — generation-validated feature-chain references restored
/// by a `KRTLCHK5` resume: `(last_promoted_feat, prev2_promoted_feat)`, each
/// an `Option<(feature_id, generation)>`.
pub type V5ChainRefs = (Option<(u16, u16)>, Option<(u16, u16)>);

/// Phase 16 Step 1B — outputs of a `KRTLCHK5` resume that the daemon must
/// wire back into its runtime state (the checkpoint payload itself only
/// carries the data, not the live structures).
#[derive(Clone, Copy, Debug, Default)]
pub struct V5ResumeTargets {
    /// `(feature_id, generation)` of `last_promoted_feat`, or `None` when the
    /// saved reference was absent or failed generation validation.
    pub last_promoted_feat: Option<(u16, u16)>,
    /// `(feature_id, generation)` of `prev2_promoted_feat`, same validation.
    pub prev2_promoted_feat: Option<(u16, u16)>,
    /// Saved URCHIN fingerprint stored in the checkpoint (zero when none).
    pub urchin_fingerprint: u64,
    /// True when an organ was attached but its fingerprint did not match the
    /// saved one: runtime state was NOT restored, the organ keeps its fresh
    /// state while RuleTable / EpisodicBuffer stay intact.
    pub urchin_fingerprint_mismatch: bool,
}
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

/// Borrowed view of the full Phase 14 self-model serialized by the v3
/// (`KRTLCHK3`) format: the six v2 cognitive structures plus the
/// metacognitive monitor, astrocyte gate, and epistemic prediction engine.
pub struct ExtendedCognitiveRef<'a> {
    pub cog: CognitiveStateRef<'a>,
    pub metacog: &'a MetacognitiveMonitor,
    pub astro: &'a AstrocyteGate,
    pub epistemic_engine: &'a EpistemicPredictionEngine,
}

/// Mutably borrowable view of the full Phase 14 self-model restored by
/// [`load_checkpoint_v3`].
pub struct ExtendedCognitiveMut<'a> {
    pub cog: CognitiveStateMut<'a>,
    pub metacog: &'a mut MetacognitiveMonitor,
    pub astro: &'a mut AstrocyteGate,
    pub epistemic_engine: &'a mut EpistemicPredictionEngine,
}

/// Phase 15 Step 2A: daemon organismic continuity state persisted in
/// `KRTLCHK4` checkpoints (neurogenesis evaluation queue, one-time curiosity
/// awakening flag, endogenous summon cooldown timestamp, and curiosity drive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DaemonContinuityState {
    pub young_neurons: [(u32, u64); 8],
    pub young_count: u8,
    pub epistemic_bootstrapped: bool,
    pub last_endogenous_summon_us: Option<u64>,
    pub curiosity_evidence: f32,
}

impl DaemonContinuityState {
    pub const BINARY_BYTES: usize = 8 * (4 + 8) + 1 + 1 + 1 + 8 + 4;

    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for &(nid, deadline) in &self.young_neurons {
            out.extend_from_slice(&nid.to_le_bytes());
            out.extend_from_slice(&deadline.to_le_bytes());
        }
        out.push(self.young_count);
        out.push(u8::from(self.epistemic_bootstrapped));
        match self.last_endogenous_summon_us {
            Some(t) => {
                out.push(1);
                out.extend_from_slice(&t.to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0u64.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.curiosity_evidence.to_le_bytes());
    }

    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        if *cursor + Self::BINARY_BYTES > bytes.len() {
            return Err("truncated");
        }
        let mut s = Self::default();
        for slot in &mut s.young_neurons {
            let nid = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
            let deadline = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap());
            *cursor += 8;
            *slot = (nid, deadline);
        }
        s.young_count = bytes[*cursor].min(8);
        *cursor += 1;
        s.epistemic_bootstrapped = bytes[*cursor] != 0;
        *cursor += 1;
        let has_summon = bytes[*cursor] != 0;
        *cursor += 1;
        let summon_t = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap());
        *cursor += 8;
        s.last_endogenous_summon_us = if has_summon { Some(summon_t) } else { None };
        s.curiosity_evidence = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        Ok(s)
    }
}

/// Borrowed view of the full Phase 15 continuity state serialized by `KRTLCHK4`.
pub struct ContinuityStateRef<'a> {
    pub ext: ExtendedCognitiveRef<'a>,
    pub continuity: &'a DaemonContinuityState,
    pub urchin: Option<&'a SequencePredictionOrgan>,
}

/// Mutably borrowable view of the full Phase 15 continuity state restored by
/// [`load_checkpoint_v4`].
pub struct ContinuityStateMut<'a> {
    pub ext: ExtendedCognitiveMut<'a>,
    pub continuity: &'a mut DaemonContinuityState,
    pub urchin: Option<&'a mut SequencePredictionOrgan>,
}

/// Phase 18 Step 6A — borrowed view of the Phase 18 subject state serialized
/// by `KRTLCHK6`: the distilled student `WorldModel` and the runtime
/// `SelfModel`.
pub struct Phase18SubjectRef<'a> {
    pub world_model: &'a WorldModel,
    pub self_model: &'a SelfModel,
}

/// Mutably borrowable view of the Phase 18 subject state restored by
/// [`load_checkpoint_v6`].
pub struct Phase18SubjectMut<'a> {
    pub world_model: &'a mut WorldModel,
    pub self_model: &'a mut SelfModel,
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

/// Atomically save the v3 (`KRTLCHK3`) checkpoint: the exact v2 payload
/// (core + six cognitive structures) followed by the `encode_binary` outputs
/// of the Phase 14 self-model extensions (`metacog`, `astro`,
/// `epistemic_engine`), in that order.
pub fn save_checkpoint_v3_atomic(
    path: &Path,
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    ext: ExtendedCognitiveRef<'_>,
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
    ext.cog.contingency.encode_binary(&mut payload);
    ext.cog.lexicon.encode_binary(&mut payload);
    ext.cog.chunker.encode_binary(&mut payload);
    ext.cog.rules.encode_binary(&mut payload);
    ext.cog.tags.encode_binary(&mut payload);
    ext.cog.action_selection.encode_binary(&mut payload);
    ext.metacog.encode_binary(&mut payload);
    ext.astro.encode_binary(&mut payload);
    ext.epistemic_engine.encode_binary(&mut payload);
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC_V3,
        CHECKPOINT_VERSION_V3,
        t_us,
        &payload,
    )?;
    Ok(())
}

/// Save core + v2 cognitive + v3 self-model + v4 continuity (`KRTLCHK4`)
/// atomically.
pub fn save_checkpoint_v4_atomic(
    path: &Path,
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    state: ContinuityStateRef<'_>,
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
    state.ext.cog.contingency.encode_binary(&mut payload);
    state.ext.cog.lexicon.encode_binary(&mut payload);
    state.ext.cog.chunker.encode_binary(&mut payload);
    state.ext.cog.rules.encode_binary(&mut payload);
    state.ext.cog.tags.encode_binary(&mut payload);
    state.ext.cog.action_selection.encode_binary(&mut payload);
    state.ext.metacog.encode_binary(&mut payload);
    state.ext.astro.encode_binary(&mut payload);
    state.ext.epistemic_engine.encode_binary(&mut payload);
    state.continuity.encode_binary(&mut payload);
    match state.urchin {
        Some(u) => {
            // Phase 17 Step 3B: tag 1 = 128-neuron URCN1 runtime state,
            // tag 2 = 256-neuron URCN2 runtime state. Legacy checkpoints
            // with tag 1 keep loading bit-exact.
            payload.push(if u.n_neurons == URCHIN_NEURONS_V2 { 2u8 } else { 1u8 });
            u.encode_runtime_state(&mut payload);
        }
        None => {
            payload.push(0);
        }
    }
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC_V4,
        CHECKPOINT_VERSION_V4,
        t_us,
        &payload,
    )?;
    Ok(())
}

/// Save core + v2 cognitive + v3 self-model + v4 continuity + Phase 16 v5
/// integrity extension (`KRTLCHK5`) atomically. The extension block carries
/// FeatureChunker generations/eviction count, RuleTable provenance, validated
/// feature-chain references, and the URCHIN model fingerprint.
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint_v5_atomic(
    path: &Path,
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    state: ContinuityStateRef<'_>,
    last_promoted_feat: Option<(u16, u16)>,
    prev2_promoted_feat: Option<(u16, u16)>,
) -> Result<(), CheckpointError> {
    let payload = build_v5_payload(
        t_us,
        arena,
        slabs,
        bus,
        dmn,
        state,
        last_promoted_feat,
        prev2_promoted_feat,
    );
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC_V5,
        CHECKPOINT_VERSION_V5,
        t_us,
        &payload,
    )?;
    Ok(())
}

/// Phase 18 Step 6A — build the complete `KRTLCHK5` payload (core + six
/// cognitive structures + self-model extensions + continuity + URCHIN tag +
/// fixed v5 integrity extension block). Shared by
/// [`save_checkpoint_v5_atomic`] and [`save_checkpoint_v6_atomic`].
#[allow(clippy::too_many_arguments)]
fn build_v5_payload(
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    state: ContinuityStateRef<'_>,
    last_promoted_feat: Option<(u16, u16)>,
    prev2_promoted_feat: Option<(u16, u16)>,
) -> Vec<u8> {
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
    state.ext.cog.contingency.encode_binary(&mut payload);
    state.ext.cog.lexicon.encode_binary(&mut payload);
    state.ext.cog.chunker.encode_binary(&mut payload);
    state.ext.cog.rules.encode_binary(&mut payload);
    state.ext.cog.tags.encode_binary(&mut payload);
    state.ext.cog.action_selection.encode_binary(&mut payload);
    state.ext.metacog.encode_binary(&mut payload);
    state.ext.astro.encode_binary(&mut payload);
    state.ext.epistemic_engine.encode_binary(&mut payload);
    state.continuity.encode_binary(&mut payload);
    match state.urchin {
        Some(u) => {
            // Phase 17 Step 3B: tag 1 = 128-neuron URCN1 runtime state,
            // tag 2 = 256-neuron URCN2 runtime state. Legacy checkpoints
            // with tag 1 keep loading bit-exact.
            payload.push(if u.n_neurons == URCHIN_NEURONS_V2 { 2u8 } else { 1u8 });
            u.encode_runtime_state(&mut payload);
        }
        None => {
            payload.push(0);
        }
    }

    // --- Phase 16 Step 1B: fixed-size integrity extension block ---
    let ext_start = payload.len();
    // (a) FeatureChunker generation counters + lifetime eviction count.
    for &g in state.ext.cog.chunker.generation.iter() {
        payload.extend_from_slice(&g.to_le_bytes());
    }
    write_u64(&mut payload, state.ext.cog.chunker.evicted_count);
    // (b) RuleTable provenance / replay-support extension.
    state.ext.cog.rules.encode_provenance_ext(&mut payload);
    // (c) Feature-chain references (presence tag + id + generation). Every
    // reference always occupies the full V5_EXT_CHAIN_REF_BYTES so the
    // extension block stays fixed-size; an absent reference is stored as a
    // zero tag with zero-padded id/generation.
    for reference in [last_promoted_feat, prev2_promoted_feat] {
        match reference {
            Some((id, gen)) => {
                payload.push(1);
                payload.extend_from_slice(&id.to_le_bytes());
                payload.extend_from_slice(&gen.to_le_bytes());
            }
            None => {
                payload.push(0);
                payload.extend_from_slice(&0u16.to_le_bytes());
                payload.extend_from_slice(&0u16.to_le_bytes());
            }
        }
    }
    // (d) URCHIN model fingerprint (zero when no organ attached).
    write_u64(
        &mut payload,
        state.urchin.map(|u| u.model_fingerprint()).unwrap_or(0),
    );
    debug_assert_eq!(payload.len() - ext_start, V5_EXT_BYTES);
    payload
}

/// Save core + cognitive + self-model + continuity + v5 integrity extension
/// and the Phase 18 subject state (`KRTLCHK6`) atomically. Phase 18 Step 6A
/// appends a `u64 wm_len` prefix, the WorldModel binary, a `u64 sm_len`
/// prefix, and the SelfModel binary after the fixed v5 extension block; the
/// v6 payload is a strict superset of the v5 payload, so every legacy loader
/// keeps reading v6 files by validating the checksum and decoding only the
/// prefix it understands.
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint_v6_atomic(
    path: &Path,
    t_us: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    bus: &NeuromodulatorBus,
    dmn: &EpisodicBuffer,
    state: ContinuityStateRef<'_>,
    last_promoted_feat: Option<(u16, u16)>,
    prev2_promoted_feat: Option<(u16, u16)>,
    subject: Phase18SubjectRef<'_>,
) -> Result<(), CheckpointError> {
    let mut payload = build_v5_payload(
        t_us,
        arena,
        slabs,
        bus,
        dmn,
        state,
        last_promoted_feat,
        prev2_promoted_feat,
    );
    // Phase 18 Step 6A subject tail: length-prefixed WorldModel binary
    // followed by length-prefixed SelfModel binary.
    let wm_bytes = subject.world_model.encode_binary();
    write_u64(&mut payload, wm_bytes.len() as u64);
    payload.extend_from_slice(&wm_bytes);
    let mut sm_bytes = Vec::new();
    subject.self_model.encode_binary(&mut sm_bytes);
    write_u64(&mut payload, sm_bytes.len() as u64);
    payload.extend_from_slice(&sm_bytes);
    write_file_atomic(
        path,
        CHECKPOINT_MAGIC_V6,
        CHECKPOINT_VERSION_V6,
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
/// Phase 14 Step 1B: v3 (`KRTLCHK3`) files also load cleanly here — the full
/// payload checksum is validated first, then only the v2 prefix (core + six
/// cognitive structures) is decoded; trailing v3 extension bytes are ignored.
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
    load_v2_payload(&data, arena, slabs, bus, dmn, cog, None, None, None, None)
}

/// Validate and restore a v3 (`KRTLCHK3`) checkpoint into pre-allocated core
/// structs plus the Phase 14 self-model extensions. Legacy v1 (`KRTLCHK1`)
/// and v2 (`KRTLCHK2`) files (as well as `KRTLCHK4` files) load cleanly.
pub fn load_checkpoint_v3(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    ext: ExtendedCognitiveMut<'_>,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    load_v2_payload(
        &data,
        arena,
        slabs,
        bus,
        dmn,
        ext.cog,
        Some((ext.metacog, ext.astro, ext.epistemic_engine)),
        None,
        None,
        None,
    )
}

/// Validate and restore a v4 (`KRTLCHK4`) checkpoint (or legacy v1/v2/v3).
pub fn load_checkpoint_v4(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    state: ContinuityStateMut<'_>,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    load_v2_payload(
        &data,
        arena,
        slabs,
        bus,
        dmn,
        state.ext.cog,
        Some((
            state.ext.metacog,
            state.ext.astro,
            state.ext.epistemic_engine,
        )),
        Some((state.continuity, state.urchin)),
        None,
        None,
    )
}

/// Validate and restore a v5 (`KRTLCHK5`) checkpoint (or any legacy
/// v1/v2/v3/v4 file). Beyond the full v4 restore, the fixed-size extension
/// block is decoded into `targets`: FeatureChunker generations and the
/// eviction counter are applied to the restored chunker, RuleTable
/// provenance/replay-support to the restored rule table, and the feature
/// chain references are generation-validated (a reference whose generation
/// does not match the restored chunker is discarded as `None`). The saved
/// URCHIN fingerprint is compared against the attached organ: on mismatch
/// the runtime state is NOT decoded (the organ keeps its fresh state) and
/// `targets.urchin_fingerprint_mismatch` is set.
pub fn load_checkpoint_v5(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    state: ContinuityStateMut<'_>,
    targets: &mut V5ResumeTargets,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    load_v2_payload(
        &data,
        arena,
        slabs,
        bus,
        dmn,
        state.ext.cog,
        Some((
            state.ext.metacog,
            state.ext.astro,
            state.ext.epistemic_engine,
        )),
        Some((state.continuity, state.urchin)),
        Some(targets),
        None,
    )
}

/// Validate and restore a v6 (`KRTLCHK6`) checkpoint (or any legacy
/// v1/v2/v3/v4/v5 file). Beyond the full v5 restore, a v6 file also decodes
/// the Phase 18 subject tail (WorldModel + SelfModel binaries) into
/// `phase18`; legacy files leave both subjects untouched at their fresh
/// defaults.
#[allow(clippy::too_many_arguments)]
pub fn load_checkpoint_v6(
    path: &Path,
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    state: ContinuityStateMut<'_>,
    targets: &mut V5ResumeTargets,
    phase18: Phase18SubjectMut<'_>,
) -> Result<u64, CheckpointError> {
    let data = fs::read(path)?;
    load_v2_payload(
        &data,
        arena,
        slabs,
        bus,
        dmn,
        state.ext.cog,
        Some((
            state.ext.metacog,
            state.ext.astro,
            state.ext.epistemic_engine,
        )),
        Some((state.continuity, state.urchin)),
        Some(targets),
        Some(phase18),
    )
}

/// Shared v1/v2/v3/v4/v5/v6 load path.
#[allow(clippy::too_many_arguments)]
fn load_v2_payload(
    data: &[u8],
    arena: &mut NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    bus: &mut NeuromodulatorBus,
    dmn: &mut EpisodicBuffer,
    cog: CognitiveStateMut<'_>,
    ext: Option<(
        &mut MetacognitiveMonitor,
        &mut AstrocyteGate,
        &mut EpistemicPredictionEngine,
    )>,
    v4_ext: Option<(
        &mut DaemonContinuityState,
        Option<&mut SequencePredictionOrgan>,
    )>,
    v5_ext: Option<&mut V5ResumeTargets>,
    phase18_ext: Option<Phase18SubjectMut<'_>>,
) -> Result<u64, CheckpointError> {
    if data.len() < HEADER_SIZE {
        return Err(CheckpointError::Truncated);
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&data[0..8]);
    if magic == CHECKPOINT_MAGIC {
        // Legacy v1 file: restore core only, leave `cog` untouched.
        let (t_us, payload) =
            verify_header_and_payload(data, CHECKPOINT_MAGIC, CHECKPOINT_VERSION)?;
        let mut cur = Cursor::new(payload);
        load_core_payload(&mut cur, arena, slabs, bus, dmn)?;
        return Ok(t_us);
    }
    if magic != CHECKPOINT_MAGIC_V2
        && magic != CHECKPOINT_MAGIC_V3
        && magic != CHECKPOINT_MAGIC_V4
        && magic != CHECKPOINT_MAGIC_V5
        && magic != CHECKPOINT_MAGIC_V6
    {
        return Err(CheckpointError::InvalidMagic);
    }
    // Phase 18 Step 6A: v6 is a strict superset of v5, so every v5 branch
    // (extension validation, trailing-bytes exemption) also applies to v6.
    let is_v6 = magic == CHECKPOINT_MAGIC_V6;
    let is_v5 = magic == CHECKPOINT_MAGIC_V5 || is_v6;
    let is_v4 = magic == CHECKPOINT_MAGIC_V4 || is_v5;
    let is_v3_or_v4 = magic == CHECKPOINT_MAGIC_V3 || is_v4;
    let (exp_magic, exp_version) = if is_v6 {
        (CHECKPOINT_MAGIC_V6, CHECKPOINT_VERSION_V6)
    } else if magic == CHECKPOINT_MAGIC_V5 {
        (CHECKPOINT_MAGIC_V5, CHECKPOINT_VERSION_V5)
    } else if magic == CHECKPOINT_MAGIC_V4 {
        (CHECKPOINT_MAGIC_V4, CHECKPOINT_VERSION_V4)
    } else if magic == CHECKPOINT_MAGIC_V3 {
        (CHECKPOINT_MAGIC_V3, CHECKPOINT_VERSION_V3)
    } else {
        (CHECKPOINT_MAGIC_V2, CHECKPOINT_VERSION_V2)
    };
    let (t_us, payload) = verify_header_and_payload(data, exp_magic, exp_version)?;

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
    // Phase 18 Step 3A: the saved slab capacity must FIT the allocator
    // (`<=`), not match it exactly. A KRTLCHK1..5 checkpoint saved with the
    // 16384-slot allocator loads into a 1048576-slot allocator (the tail
    // stays dead and rebuild_free_slots_and_count reclaims it); only a
    // saved capacity LARGER than the allocator's is a hard error.
    if saved_slab_cap > slabs.capacity {
        return Err(CheckpointError::CapacityMismatch {
            expected: slabs.capacity,
            found: saved_slab_cap,
        });
    }

    // The core payload length is deterministic given slab capacity and the
    // episodic length (both checksum-validated), so the cognitive section can
    // be located without decoding the core first.
    // Phase 18 Step 3A: the slab block occupies `saved_slab_cap` slots on
    // disk, so the DMN length follows the SAVED capacity, not the local
    // allocator's (which may be larger after the 1048576 scale-up).
    let dmn_len_off = slab_cap_off + 8 + 6 * saved_slab_cap * 4 + saved_slab_cap + 8 * 4 + 4 + 8 + 3 * 8;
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
    let mut chunker =
        FeatureChunker::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let mut rules = RuleTable::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let tags =
        SynapticTagRing::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    let action_selection =
        ActionSelection::decode_binary(cog_bytes, &mut cur).map_err(|_| CheckpointError::Truncated)?;
    // Phase 14 Step 1B: v3 files carry the full self-model extensions after
    // the v2 cognitive section; v2 files must end exactly at the cognitive
    // section boundary.
    let mut metacog_dec = None;
    let mut astro_dec = None;
    let mut epistemic_dec = None;
    if is_v3_or_v4 {
        metacog_dec = Some(
            MetacognitiveMonitor::decode_binary(cog_bytes, &mut cur)
                .map_err(|_| CheckpointError::Truncated)?,
        );
        astro_dec = Some(
            AstrocyteGate::decode_binary(cog_bytes, &mut cur)
                .map_err(|_| CheckpointError::Truncated)?,
        );
        epistemic_dec = Some(
            EpistemicPredictionEngine::decode_binary(cog_bytes, &mut cur)
                .map_err(|_| CheckpointError::Truncated)?,
        );
    }
    let mut continuity_dec = None;
    let mut has_urchin_state = false;
    let mut urchin_start = 0usize;
    if is_v4 {
        continuity_dec = Some(
            DaemonContinuityState::decode_binary(cog_bytes, &mut cur)
                .map_err(|_| CheckpointError::Truncated)?,
        );
        if cur >= cog_bytes.len() {
            return Err(CheckpointError::Truncated);
        }
        has_urchin_state = cog_bytes[cur] != 0;
        // Phase 17 Step 3B: tag 1 = 128-neuron runtime state, tag 2 =
        // 256-neuron runtime state. Any other nonzero tag is corrupt.
        let urchin_tag = cog_bytes[cur];
        cur += 1;
        if has_urchin_state {
            let state_len = match urchin_tag {
                1 => SequencePredictionOrgan::RUNTIME_STATE_BYTES,
                2 => SequencePredictionOrgan::RUNTIME_STATE_BYTES_V2,
                _ => return Err(CheckpointError::Truncated),
            };
            if cur + state_len > cog_bytes.len() {
                return Err(CheckpointError::Truncated);
            }
            urchin_start = cur;
            cur += state_len;
        }
    }
    if cur != cog_bytes.len() && !is_v5 {
        return Err(CheckpointError::Truncated);
    }

    // Phase 16 Step 1B: v5 files carry the fixed-size integrity extension
    // block after the v4 payload. Always validate its exact byte length
    // (even for legacy v2/v3/v4 loaders) and decode into a local temporary
    // BEFORE committing any target struct so errors leave caller state untouched.
    let mut v5_dec: Option<V5ResumeTargets> = None;
    let mut phase18_bytes: Option<&[u8]> = None;
    if is_v5 {
        let ext_all = &cog_bytes[cur..];
        if ext_all.len() < V5_EXT_BYTES {
            return Err(CheckpointError::Truncated);
        }
        let ext = &ext_all[..V5_EXT_BYTES];
        // Phase 18 Step 6A: v6 files carry the subject tail after the fixed
        // v5 extension block.
        if is_v6 {
            phase18_bytes = Some(&ext_all[V5_EXT_BYTES..]);
        }
        if v5_ext.is_some() {
            let mut decoded = V5ResumeTargets::default();
            let mut cur_ext = 0usize;
            // (a) generation counters + eviction counter.
            for slot in chunker.generation.iter_mut() {
                *slot = u16::from_le_bytes(
                    ext[cur_ext..cur_ext + 2]
                        .try_into()
                        .map_err(|_| CheckpointError::Truncated)?,
                );
                cur_ext += 2;
            }
            chunker.evicted_count = u64::from_le_bytes(
                ext[cur_ext..cur_ext + V5_EXT_EVICTED_COUNT_BYTES]
                    .try_into()
                    .map_err(|_| CheckpointError::Truncated)?,
            );
            cur_ext += V5_EXT_EVICTED_COUNT_BYTES;
            // (b) RuleTable provenance / replay-support extension.
            rules
                .decode_provenance_ext(ext, &mut cur_ext)
                .map_err(|_| CheckpointError::Truncated)?;
            // (c) feature-chain references, validated against the restored
            // generations: a reference is kept only when its generation is
            // non-zero and still matches the chunker slot.
            for out in [
                &mut decoded.last_promoted_feat,
                &mut decoded.prev2_promoted_feat,
            ] {
                let tag = ext[cur_ext];
                cur_ext += 1;
                let id = u16::from_le_bytes(
                    ext[cur_ext..cur_ext + 2]
                        .try_into()
                        .map_err(|_| CheckpointError::Truncated)?,
                );
                cur_ext += 2;
                let gen = u16::from_le_bytes(
                    ext[cur_ext..cur_ext + 2]
                        .try_into()
                        .map_err(|_| CheckpointError::Truncated)?,
                );
                cur_ext += 2;
                *out = if tag == 1 && gen != 0 && chunker.generation_of(id) == gen {
                    Some((id, gen))
                } else {
                    None
                };
            }
            // (d) URCHIN model fingerprint.
            decoded.urchin_fingerprint = u64::from_le_bytes(
                ext[cur_ext..cur_ext + V5_EXT_FINGERPRINT_BYTES]
                    .try_into()
                    .map_err(|_| CheckpointError::Truncated)?,
            );
            v5_dec = Some(decoded);
        }
    }

    // Phase 18 Step 6A: decode the v6 subject tail (u64 wm_len + WorldModel
    // binary + u64 sm_len + SelfModel binary) into temporaries; commit only
    // after all decodes succeed so errors leave caller state untouched.
    let mut wm_dec = None;
    let mut sm_dec = None;
    if let Some(bytes) = phase18_bytes {
        if bytes.len() < 8 {
            return Err(CheckpointError::Truncated);
        }
        let wm_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + wm_len > bytes.len() {
            return Err(CheckpointError::Truncated);
        }
        wm_dec = Some(
            WorldModel::decode_binary(&bytes[8..8 + wm_len])
                .map_err(|_| CheckpointError::Truncated)?,
        );
        let mut sm_len_off = 8 + wm_len;
        if sm_len_off + 8 > bytes.len() {
            return Err(CheckpointError::Truncated);
        }
        let sm_len =
            u64::from_le_bytes(bytes[sm_len_off..sm_len_off + 8].try_into().unwrap()) as usize;
        sm_len_off += 8;
        if sm_len_off + sm_len > bytes.len() {
            return Err(CheckpointError::Truncated);
        }
        let mut sm_cur = sm_len_off;
        sm_dec = Some(
            SelfModel::decode_binary(bytes, &mut sm_cur)
                .map_err(|_| CheckpointError::Truncated)?,
        );
        if sm_cur != sm_len_off + sm_len {
            return Err(CheckpointError::Truncated);
        }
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
    if let (Some(m), Some(a), Some(e)) = (metacog_dec, astro_dec, epistemic_dec) {
        if let Some((mt, at, et)) = ext {
            *mt = m;
            *at = a;
            *et = e;
        }
    }
    if let Some((out_cont, out_urchin)) = v4_ext {
        if let Some(c) = continuity_dec {
            *out_cont = c;
        }
        if has_urchin_state {
            if let Some(u) = out_urchin {
                // Phase 17 Step 3B: the saved runtime-state tag must match
                // the attached organ's neuron count (tag 1 -> 128, tag 2 ->
                // 256). On mismatch the runtime is NOT decoded and the organ
                // stays fresh, mirroring the fingerprint-mismatch behavior.
                let expected_neuron_tag: usize =
                    if u.n_neurons == URCHIN_NEURONS_V2 { 2 } else { 1 };
                let saved_neuron_tag: usize =
                    if cog_bytes[urchin_start - 1] == 2 { 2 } else { 1 };
                let fp_mismatch = v5_dec
                    .as_ref()
                    .is_some_and(|d| d.urchin_fingerprint != 0 && d.urchin_fingerprint != u.model_fingerprint())
                    || saved_neuron_tag != expected_neuron_tag;
                if fp_mismatch {
                    if let Some(ref mut d) = v5_dec {
                        d.urchin_fingerprint_mismatch = true;
                    }
                } else {
                    let mut u_cur = urchin_start;
                    u.decode_runtime_state(cog_bytes, &mut u_cur)
                        .map_err(|_| CheckpointError::Truncated)?;
                }
            }
        }
    }
    if let (Some(targets), Some(decoded)) = (v5_ext, v5_dec) {
        *targets = decoded;
    }
    if let (Some(subject), Some(wm), Some(sm)) = (phase18_ext, wm_dec, sm_dec) {
        *subject.world_model = wm;
        *subject.self_model = sm;
    }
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
    // Phase 18 Step 3A: `<=` compat — a smaller saved capacity (KRTLCHK1..5
    // 16384-era checkpoints) loads into a larger (1048576) allocator. Only
    // a saved capacity larger than the allocator is a hard error.
    if saved_slab_cap > slabs.capacity {
        return Err(CheckpointError::CapacityMismatch {
            expected: slabs.capacity,
            found: saved_slab_cap,
        });
    }
    // Phase 18 Step 3A: read only the first `saved_slab_cap` elements — the
    // on-disk arrays are sized by the SAVED capacity, never by the local
    // allocator's (which may be the 1048576 default).
    cur.read_u32_slice(&mut slabs.sources[..saved_slab_cap])?;
    cur.read_u32_slice(&mut slabs.targets[..saved_slab_cap])?;
    cur.read_f32_slice(&mut slabs.weights[..saved_slab_cap])?;
    cur.read_f32_slice(&mut slabs.eligibility[..saved_slab_cap])?;
    cur.read_f32_slice(&mut slabs.metaplasticity[..saved_slab_cap])?;
    cur.read_u32_slice(&mut slabs.delays_us[..saved_slab_cap])?;
    for slot in slabs.alive.iter_mut().take(saved_slab_cap) {
        *slot = cur.read_u8()? != 0;
    }
    // Phase 18 Step 3A: zero the tail beyond the saved capacity (dead slots;
    // last_elig_us is never persisted, so it stays zeroed by construction).
    for s in saved_slab_cap..slabs.capacity {
        slabs.alive[s] = false;
        slabs.weights[s] = 0.0;
        slabs.eligibility[s] = 0.0;
        slabs.metaplasticity[s] = 0.0;
        slabs.delays_us[s] = 0;
        slabs.last_elig_us[s] = 0;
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
        // Defensive clamp: a corrupt/foreign checkpoint must never restore an
        // n_nodes > TRACE_NODES (would index OOB in EpisodicTrace accessors).
        let n_nodes = cur.read_u8()?.min(TRACE_NODES as u8);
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
            // Phase 18 Step 3C: prioritized-replay signals are runtime-only
            // (NOT part of the KRTLCHK binary layout); restored traces start
            // neutral so replay priority re-accumulates after load.
            novelty: 0.0,
            prediction_error: 0.0,
            importance: 0.0,
            correction: 0.0,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::basal_ganglia::ActionCore;

    /// U-14 Step 1B: KRTLCHK3 round-trips the full cognitive core plus the
    /// three Phase 14 self-model surfaces (metacognition incl. capability
    /// model, astrocyte gate, epistemic engine) bit-exactly, and stays
    /// backward compatible: a v3 file loads through the v2 entry point (core
    /// restored, extensions ignored) and v1/v2 files load through the v3
    /// loader with the extensions left at their defaults.
    #[test]
    fn krtlchk3_persists_metacognition_astrocytes_and_stays_v2_compatible() {
        let dir = std::env::temp_dir();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock");
        let base = dir.join(format!(
            "kartol_krtlchk3_test_{}_{}.ckpt",
            std::process::id(),
            stamp.as_nanos()
        ));

        let mut arena = NeuronArena::new(NEURON_CAPACITY);
        let mut slabs = SynapseSlabAllocator::new(4096);
        let mut bus = NeuromodulatorBus::default();
        bus.dopamine = 0.42;
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        dmn.push(EpisodicTrace::new(777, 0.5));

        // Mutated cognitive core so a stale restore would be visible.
        let mut lexicon = SensoryLexicon::new();
        lexicon.bind(crate::ipc::SOCIAL_CHANNEL, b"room:human", 0, 1_000);
        let contingency = ContingencyTracker::new();
        let chunker = FeatureChunker::new();
        let rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let mut action_sel = ActionSelection::default();
        action_sel.reinforce_context([0.9, 0.1, 0.0, 0.0], ActionCore::N_SUMMON_LLM, 0.5, 0.1);

        // Metacognition: feed observations so calibration + capability move.
        let mut metacog = MetacognitiveMonitor::new();
        for i in 0..40u32 {
            let predicted = (i % 5) as f32 / 4.0;
            let actual = if i % 7 == 0 { 1.0 - predicted } else { predicted };
            metacog.observe_prediction(predicted, actual);
        }
        metacog.observe_action_outcome(2, 0.75);
        metacog.observe_action_outcome(2, 0.25);
        assert!(metacog.calibration_state().samples > 0);

        // Astrocyte gate: drive a few traces off zero via spikes.
        let mut astro = AstrocyteGate::new();
        for _ in 0..10 {
            astro.on_spike(7);
        }
        assert!(astro.astrocyte_trace(7) > 0.0);

        // Epistemic engine: non-default window.
        let epistemic = EpistemicPredictionEngine::new(4_000);

        let cog_ref = || CognitiveStateRef {
            contingency: &contingency,
            lexicon: &lexicon,
            chunker: &chunker,
            rules: &rules,
            tags: &tags,
            action_selection: &action_sel,
        };

        let t_us = 123_456_789u64;
        save_checkpoint_v3_atomic(
            &base,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ExtendedCognitiveRef {
                cog: cog_ref(),
                metacog: &metacog,
                astro: &astro,
                epistemic_engine: &epistemic,
            },
        )
        .expect("v3 save");

        // --- v3 round-trip: every surface restores bit-exactly. ---
        let mut lexicon2 = SensoryLexicon::new();
        let mut contingency2 = ContingencyTracker::new();
        let mut chunker2 = FeatureChunker::new();
        let mut rules2 = RuleTable::new();
        let mut tags2 = SynapticTagRing::new();
        let mut action_sel2 = ActionSelection::default();
        let mut metacog2 = MetacognitiveMonitor::new();
        let mut astro2 = AstrocyteGate::new();
        let mut epistemic2 = EpistemicPredictionEngine::new(0);
        let mut bus2 = NeuromodulatorBus::default();
        let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let t2 = load_checkpoint_v3(
            &base,
            &mut arena,
            &mut slabs,
            &mut bus2,
            &mut dmn2,
            ExtendedCognitiveMut {
                cog: CognitiveStateMut {
                    contingency: &mut contingency2,
                    lexicon: &mut lexicon2,
                    chunker: &mut chunker2,
                    rules: &mut rules2,
                    tags: &mut tags2,
                    action_selection: &mut action_sel2,
                },
                metacog: &mut metacog2,
                astro: &mut astro2,
                epistemic_engine: &mut epistemic2,
            },
        )
        .expect("v3 load");

        assert_eq!(t_us, t2);
        assert!((bus.dopamine - bus2.dopamine).abs() < f32::EPSILON);
        assert_eq!(dmn.len(), dmn2.len());

        // Bit-exact restoration of the three self-model surfaces (their
        // encode_binary layouts cover every serialized field, including the
        // nested AgentCapabilityModel and the epistemic expectation slots).
        let mut a = Vec::new();
        let mut b = Vec::new();
        metacog.encode_binary(&mut a);
        metacog2.encode_binary(&mut b);
        assert_eq!(a, b, "metacognition + capability model must restore bit-exactly");
        a.clear();
        b.clear();
        astro.encode_binary(&mut a);
        astro2.encode_binary(&mut b);
        assert_eq!(a, b, "astrocyte gate must restore bit-exactly");
        a.clear();
        b.clear();
        epistemic.encode_binary(&mut a);
        epistemic2.encode_binary(&mut b);
        assert_eq!(a, b, "epistemic engine must restore bit-exactly");

        // Spot-check through the public accessors as well.
        let cs1 = metacog.calibration_state();
        let cs2 = metacog2.calibration_state();
        assert!((cs1.ece - cs2.ece).abs() < f32::EPSILON);
        assert!((cs1.brier_ema - cs2.brier_ema).abs() < f32::EPSILON);
        assert!((cs1.action_outcome_error - cs2.action_outcome_error).abs() < f32::EPSILON);
        assert_eq!(cs1.samples, cs2.samples);
        assert_eq!(metacog.last_action_outcome_error(), metacog2.last_action_outcome_error());
        assert_eq!(astro.astrocyte_trace(7), astro2.astrocyte_trace(7));
        assert_eq!(astro.tau_astro_ms, astro2.tau_astro_ms);
        assert_eq!(epistemic.window_us(), epistemic2.window_us());
        assert_eq!(lexicon.label_str(crate::ipc::SOCIAL_CHANNEL), "room:human");

        // --- backward compat 1: v3 file loads through the v2 entry point. ---
        let mut lexicon3 = SensoryLexicon::new();
        let mut contingency3 = ContingencyTracker::new();
        let mut chunker3 = FeatureChunker::new();
        let mut rules3 = RuleTable::new();
        let mut tags3 = SynapticTagRing::new();
        let mut action_sel3 = ActionSelection::default();
        let mut bus3 = NeuromodulatorBus::default();
        let mut dmn3 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let t3 = load_checkpoint_v2(
            &base,
            &mut arena,
            &mut slabs,
            &mut bus3,
            &mut dmn3,
            CognitiveStateMut {
                contingency: &mut contingency3,
                lexicon: &mut lexicon3,
                chunker: &mut chunker3,
                rules: &mut rules3,
                tags: &mut tags3,
                action_selection: &mut action_sel3,
            },
        )
        .expect("v2 loader must accept v3 files");
        assert_eq!(t_us, t3);
        assert!((bus.dopamine - bus3.dopamine).abs() < f32::EPSILON);

        // --- backward compat 2: v1 and v2 files load through the v3 loader. ---
        let legacy_v2 = dir.join(format!("{}.v2.ckpt", base.display()));
        save_checkpoint_v2_atomic(
            &legacy_v2,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            cog_ref(),
        )
        .expect("v2 save");
        let legacy_v1 = dir.join(format!("{}.v1.ckpt", base.display()));
        save_checkpoint_atomic(
            &legacy_v1,
            &CheckpointState {
                t_us,
                arena: &arena,
                slabs: &slabs,
                bus: &bus,
                dmn: &dmn,
            },
        )
        .expect("v1 save");

        for legacy in [&legacy_v2, &legacy_v1] {
            let mut lexicon4 = SensoryLexicon::new();
            let mut contingency4 = ContingencyTracker::new();
            let mut chunker4 = FeatureChunker::new();
            let mut rules4 = RuleTable::new();
            let mut tags4 = SynapticTagRing::new();
            let mut action_sel4 = ActionSelection::default();
            let mut metacog4 = MetacognitiveMonitor::new();
            let mut astro4 = AstrocyteGate::new();
            let mut epistemic4 = EpistemicPredictionEngine::new(0);
            let mut bus4 = NeuromodulatorBus::default();
            let mut dmn4 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
            let t4 = load_checkpoint_v3(
                legacy,
                &mut arena,
                &mut slabs,
                &mut bus4,
                &mut dmn4,
                ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut contingency4,
                        lexicon: &mut lexicon4,
                        chunker: &mut chunker4,
                        rules: &mut rules4,
                        tags: &mut tags4,
                        action_selection: &mut action_sel4,
                    },
                    metacog: &mut metacog4,
                    astro: &mut astro4,
                    epistemic_engine: &mut epistemic4,
                },
            )
            .expect("v3 loader must accept v1/v2 files");
            assert_eq!(t_us, t4);
            // Extensions stay at their defaults for legacy payloads.
            assert_eq!(metacog4.calibration_state().samples, 0);
            assert_eq!(astro4.astrocyte_trace(7), 0.0);
            assert_eq!(epistemic4.window_us(), 0);
        }

        let _ = fs::remove_file(&base);
        let _ = fs::remove_file(&legacy_v2);
        let _ = fs::remove_file(&legacy_v1);
    }

    #[test]
    fn krtlchk4_persists_neurogenesis_queue_curiosity_cooldown_and_urchin_state() {
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(16_384);
        let bus = NeuromodulatorBus::default();
        let dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let contingency = ContingencyTracker::new();
        let lexicon = SensoryLexicon::new();
        let chunker = FeatureChunker::new();
        let rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let action_selection = ActionSelection::default();
        let metacog = MetacognitiveMonitor::new();
        let astro = AstrocyteGate::new();
        let epistemic = EpistemicPredictionEngine::new(2_000_000);

        let t_us = 20_000_000u64;
        let anchor_id = arena.spawn_neuron(100, true, false).unwrap();
        let new_id = arena.spawn_neuron(100, false, false).unwrap();
        let syn = slabs.add_synapse(anchor_id, new_id, 0.5, 1_000).unwrap() as usize;
        slabs.eligibility[syn] = 1.0; // above default contribution_threshold -> matures on eval
        let mut continuity = DaemonContinuityState::default();
        continuity.young_neurons[0] = (new_id, t_us + 10_000_000);
        continuity.young_count = 1;
        continuity.epistemic_bootstrapped = true;
        continuity.last_endogenous_summon_us = Some(t_us - 10_000_000);
        continuity.curiosity_evidence = 0.72;

        let mut urchin = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        for tok in [1u32, 2, 3, 4] {
            let _ = urchin.step_token(tok);
        }

        let path = std::env::temp_dir().join("krtlchk4_roundtrip.chk");
        save_checkpoint_v4_atomic(
            &path,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &continuity,
                urchin: Some(&urchin),
            },
        )
        .expect("save v4");

        // Reload into fresh structs via load_checkpoint_v4.
        let mut arena2 = NeuronArena::new(512);
        let mut slabs2 = SynapseSlabAllocator::new(16_384);
        let mut bus2 = NeuromodulatorBus::default();
        let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut c2 = ContingencyTracker::new();
        let mut l2 = SensoryLexicon::new();
        let mut ch2 = FeatureChunker::new();
        let mut r2 = RuleTable::new();
        let mut t2 = SynapticTagRing::new();
        let mut a2 = ActionSelection::default();
        let mut m2 = MetacognitiveMonitor::new();
        let mut as2 = AstrocyteGate::new();
        let mut ep2 = EpistemicPredictionEngine::new(0);
        let mut cont2 = DaemonContinuityState::default();
        let mut urchin2 = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);

        let loaded_t = load_checkpoint_v4(
            &path,
            &mut arena2,
            &mut slabs2,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
                continuity: &mut cont2,
                urchin: Some(&mut urchin2),
            },
        )
        .expect("load v4");
        assert_eq!(loaded_t, t_us);
        assert_eq!(cont2, continuity);

        // Resumed immature neuron stays immature until deadline, then matures via evaluate_neurogenesis.
        let (resumed_id, resumed_deadline) = cont2.young_neurons[0];
        assert_eq!(resumed_id, new_id);
        assert!(arena2.is_active(resumed_id));
        assert!(!arena2.is_mature(resumed_id));
        let now_after_deadline = resumed_deadline;
        assert!(now_after_deadline >= resumed_deadline);
        let stdp = crate::plasticity::stdp_three_factor::ThreeFactorStdp::default();
        assert!(
            stdp.evaluate_neurogenesis(&mut arena2, &slabs2, resumed_id),
            "resumed immature neuron with sufficient eligibility must mature"
        );
        assert!(arena2.is_mature(resumed_id));

        // URCHIN next-token prediction parity.
        let pa = urchin.step_token(5);
        let pb = urchin2.step_token(5);
        assert_eq!(pa.predicted_token, pb.predicted_token);
        assert_eq!(pa.confidence.to_bits(), pb.confidence.to_bits());

        // load_checkpoint_v4 with urchin: None cleanly skips the stored URCHIN runtime state.
        let mut cont_no_urchin = DaemonContinuityState::default();
        assert_eq!(
            load_checkpoint_v4(
                &path,
                &mut arena2,
                &mut slabs2,
                &mut bus2,
                &mut dmn2,
                ContinuityStateMut {
                    ext: ExtendedCognitiveMut {
                        cog: CognitiveStateMut {
                            contingency: &mut c2,
                            lexicon: &mut l2,
                            chunker: &mut ch2,
                            rules: &mut r2,
                            tags: &mut t2,
                            action_selection: &mut a2,
                        },
                        metacog: &mut m2,
                        astro: &mut as2,
                        epistemic_engine: &mut ep2,
                    },
                    continuity: &mut cont_no_urchin,
                    urchin: None,
                },
            )
            .expect("v4 loader with urchin: None must skip URCHIN state"),
            t_us
        );
        assert_eq!(cont_no_urchin, continuity);

        // load_checkpoint_v2 and load_checkpoint_v3 both accept KRTLCHK4 cleanly.
        assert_eq!(
            load_checkpoint_v2(
                &path,
                &mut arena2,
                &mut slabs2,
                &mut bus2,
                &mut dmn2,
                CognitiveStateMut {
                    contingency: &mut c2,
                    lexicon: &mut l2,
                    chunker: &mut ch2,
                    rules: &mut r2,
                    tags: &mut t2,
                    action_selection: &mut a2,
                },
            )
            .expect("v2 loader must accept v4"),
            t_us
        );
        assert_eq!(
            load_checkpoint_v3(
                &path,
                &mut arena2,
                &mut slabs2,
                &mut bus2,
                &mut dmn2,
                ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
            )
            .expect("v3 loader must accept v4"),
            t_us
        );

        // load_checkpoint_v4 accepts legacy v1, v2, and v3 files cleanly,
        // leaving DaemonContinuityState at its default.
        let p_v1 = std::env::temp_dir().join("krtlchk4_legacy_v1.chk");
        let p_v2 = std::env::temp_dir().join("krtlchk4_legacy_v2.chk");
        let p_v3 = std::env::temp_dir().join("krtlchk4_legacy_v3.chk");
        save_checkpoint_atomic(
            &p_v1,
            &CheckpointState {
                t_us,
                arena: &arena,
                slabs: &slabs,
                bus: &bus,
                dmn: &dmn,
            },
        )
        .expect("save legacy v1");
        save_checkpoint_v2_atomic(
            &p_v2,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            CognitiveStateRef {
                contingency: &contingency,
                lexicon: &lexicon,
                chunker: &chunker,
                rules: &rules,
                tags: &tags,
                action_selection: &action_selection,
            },
        )
        .expect("save legacy v2");
        save_checkpoint_v3_atomic(
            &p_v3,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ExtendedCognitiveRef {
                cog: CognitiveStateRef {
                    contingency: &contingency,
                    lexicon: &lexicon,
                    chunker: &chunker,
                    rules: &rules,
                    tags: &tags,
                    action_selection: &action_selection,
                },
                metacog: &metacog,
                astro: &astro,
                epistemic_engine: &epistemic,
            },
        )
        .expect("save legacy v3");

        for legacy in [&p_v1, &p_v2, &p_v3] {
            let mut cont_legacy = DaemonContinuityState::default();
            let lt = load_checkpoint_v4(
                legacy,
                &mut arena2,
                &mut slabs2,
                &mut bus2,
                &mut dmn2,
                ContinuityStateMut {
                    ext: ExtendedCognitiveMut {
                        cog: CognitiveStateMut {
                            contingency: &mut c2,
                            lexicon: &mut l2,
                            chunker: &mut ch2,
                            rules: &mut r2,
                            tags: &mut t2,
                            action_selection: &mut a2,
                        },
                        metacog: &mut m2,
                        astro: &mut as2,
                        epistemic_engine: &mut ep2,
                    },
                    continuity: &mut cont_legacy,
                    urchin: None,
                },
            )
            .expect("v4 loader must accept legacy v1/v2/v3 files");
            assert_eq!(lt, t_us);
            assert_eq!(cont_legacy, DaemonContinuityState::default());
        }

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&p_v1);
        let _ = fs::remove_file(&p_v2);
        let _ = fs::remove_file(&p_v3);
    }

    /// Phase 16 Step 1B: KRTLCHK5 round-trips the FeatureChunker generation
    /// array + eviction counter, the RuleTable provenance extension,
    /// generation-validated feature-chain references, and detects URCHIN
    /// model drift via the fingerprint. Legacy files stay loadable through
    /// the v5 loader and v2/v3/v4 loaders keep accepting v5 files.
    #[test]
    fn krtlchk5_persists_generations_provenance_feature_chain_and_urchin_fingerprint() {
        use crate::cognition::epistemic_bridge::{RuleProvenance, RuleStatus};

        // Fresh, independent target set for each load scenario.
        macro_rules! fresh_state {
            () => {
                (
                    NeuronArena::new(512),
                    SynapseSlabAllocator::new(16_384),
                    NeuromodulatorBus::default(),
                    EpisodicBuffer::new(EpisodicTrace::new(0, 0.0)),
                    ContingencyTracker::new(),
                    SensoryLexicon::new(),
                    FeatureChunker::new(),
                    RuleTable::new(),
                    SynapticTagRing::new(),
                    ActionSelection::default(),
                    MetacognitiveMonitor::new(),
                    AstrocyteGate::new(),
                    EpistemicPredictionEngine::new(0),
                    DaemonContinuityState::default(),
                )
            };
        }

        let mut arena = NeuronArena::new(512);
        let slabs = SynapseSlabAllocator::new(16_384);
        let bus = NeuromodulatorBus::default();
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let contingency = ContingencyTracker::new();
        let lexicon = SensoryLexicon::new();
        let mut chunker = FeatureChunker::new();
        let mut rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let action_selection = ActionSelection::default();
        let metacog = MetacognitiveMonitor::new();
        let astro = AstrocyteGate::new();
        let epistemic = EpistemicPredictionEngine::new(2_000_000);

        let t_us = 50_000_000u64;
        let _ = arena.spawn_neuron(100, true, false).unwrap();

        // Promote feature slot 0 (neuron pair 1->2 observed twice in-window).
        let t0 = 1_000_000u64;
        for (i, (n, dt)) in [(1u32, 0u64), (2, 1_000), (1, 2_000), (2, 3_000)]
            .iter()
            .enumerate()
        {
            let (promoted, evicted) =
                chunker.observe_spike_with_protection(*n, t0 + *dt, 500_000, 2, 0);
            assert!(evicted.is_none());
            if i == 3 {
                let (fid, gen) = promoted.expect("pair must promote at co_count >= 2");
                assert_eq!(fid, 0);
                assert_eq!(gen, 1);
            } else {
                assert!(promoted.is_none());
            }
        }

        // Saturate the remaining 127 slots (one eviction of slot 1 happens
        // inside the loop: the recreated slot is still the weakest unpromoted
        // one), then evict slot 1 again so its generation bumps to 3.
        for n in 3..=129u32 {
            let (_, _) = chunker.observe_spike_with_protection(
                n,
                t0 + 10_000 + n as u64 * 10,
                500_000,
                2,
                0,
            );
        }
        let (promoted, evicted) =
            chunker.observe_spike_with_protection(130, t0 + 200_000, 500_000, 2, 0);
        assert!(promoted.is_none());
        assert_eq!(evicted, Some(1), "weakest unpromoted slot must be evicted first");
        assert_eq!(chunker.generation_of(1), 3);
        assert_eq!(chunker.evicted_count, 2);
        // Invalidation on eviction: the reused slot 1 no longer means the old
        // pair (2, 1), so any rule referencing it must be cleared.
        rules.record_outcome(1, 7, true, t_us);
        let removed = rules.invalidate_feature(1);
        assert!(removed >= 1);
        dmn.invalidate_feature_node(1);
        assert!(rules
            .rules[..rules.len]
            .iter()
            .all(|r| r.pre_feature != 1 && r.post_feature != 1));

        // Verified rule (protects feature bits 0 and 5) + replay-augmented rules.
        for _ in 0..6 {
            rules.record_outcome(0, 5, true, t_us);
        }
        assert_eq!(rules.rules[0].status, RuleStatus::Verified);
        assert!(rules.record_replay_support(0, 5, t_us)); // -> Hybrid, support = 1
        assert!(rules.record_replay_support(9, 10, t_us)); // -> fresh ReplayCandidate
        assert_eq!(rules.rules[0].provenance, RuleProvenance::Hybrid);
        assert_eq!(rules.rules[1].provenance, RuleProvenance::ReplayCandidate);
        let mask = rules.verified_feature_mask();
        assert_eq!(mask & 1, 1);
        assert_eq!((mask >> 5) & 1, 1);

        // Episodic trace referencing the promoted feature 0.
        let mut tr = EpisodicTrace::new(t_us - 1_000, 0.4);
        tr.push_node(0);
        dmn.push(tr);

        let mut urchin = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        for tok in [1u32, 2, 3, 4] {
            let _ = urchin.step_token(tok);
        }

        let path = std::env::temp_dir().join("krtlchk5_roundtrip.chk");
        save_checkpoint_v5_atomic(
            &path,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: Some(&urchin),
            },
            Some((0, 1)), // generation-validated chain reference
            None,
        )
        .expect("save v5");

        // Header must carry the v5 magic.
        let head = fs::read(&path).expect("read v5 file");
        assert_eq!(&head[0..8], b"KRTLCHK5");

        // --- Matching resume: extensions + runtime restored exactly. ---
        let (mut arena2, mut slabs2, mut bus2, mut dmn2, mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2, mut m2, mut as2, mut ep2, mut cont2) =
            fresh_state!();
        let mut urchin2 = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        let mut targets = V5ResumeTargets::default();
        let loaded_t = load_checkpoint_v5(
            &path,
            &mut arena2,
            &mut slabs2,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
                continuity: &mut cont2,
                urchin: Some(&mut urchin2),
            },
            &mut targets,
        )
        .expect("load v5");
        assert_eq!(loaded_t, t_us);
        assert!(!targets.urchin_fingerprint_mismatch);
        assert_eq!(targets.last_promoted_feat, Some((0, 1)));
        assert_eq!(targets.prev2_promoted_feat, None);

        // Generation array + eviction counter restored.
        assert_eq!(ch2.generation_of(0), 1);
        assert_eq!(ch2.generation_of(1), 3);
        assert_eq!(ch2.evicted_count, 2);

        // Provenance extension restored: exact effective confidence per rule.
        assert_eq!(r2.len, rules.len);
        for i in 0..rules.len {
            assert_eq!(r2.rules[i].replay_support, rules.rules[i].replay_support);
            assert_eq!(
                r2.rules[i].provenance as u8,
                rules.rules[i].provenance as u8
            );
            assert_eq!(
                r2.rules[i].effective_confidence().to_bits(),
                rules.rules[i].effective_confidence().to_bits()
            );
        }

        // URCHIN runtime parity (fingerprint matches -> runtime decoded).
        let pa = urchin.step_token(5);
        let pb = urchin2.step_token(5);
        assert_eq!(pa.predicted_token, pb.predicted_token);
        assert_eq!(pa.confidence.to_bits(), pb.confidence.to_bits());

        // --- Stale generation chain reference must be discarded on load. ---
        let path_stale = std::env::temp_dir().join("krtlchk5_stale_chain.chk");
        save_checkpoint_v5_atomic(
            &path_stale,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: Some(&urchin),
            },
            Some((0, 999)), // generation does not match the saved chunker
            None,
        )
        .expect("save stale v5");
        let (mut arena_s, mut slabs_s, mut bus_s, mut dmn_s, mut c_s, mut l_s, mut ch_s, mut r_s, mut t_s, mut a_s, mut m_s, mut as_s, mut ep_s, mut cont_s) =
            fresh_state!();
        let mut targets_s = V5ResumeTargets::default();
        load_checkpoint_v5(
            &path_stale,
            &mut arena_s,
            &mut slabs_s,
            &mut bus_s,
            &mut dmn_s,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c_s,
                        lexicon: &mut l_s,
                        chunker: &mut ch_s,
                        rules: &mut r_s,
                        tags: &mut t_s,
                        action_selection: &mut a_s,
                    },
                    metacog: &mut m_s,
                    astro: &mut as_s,
                    epistemic_engine: &mut ep_s,
                },
                continuity: &mut cont_s,
                urchin: None,
            },
            &mut targets_s,
        )
        .expect("load stale v5");
        assert_eq!(
            targets_s.last_promoted_feat, None,
            "stale generation must discard the chain reference"
        );

        // --- URCHIN fingerprint mismatch: runtime NOT decoded, organ stays fresh. ---
        let (mut arena3, mut slabs3, mut bus3, mut dmn3, mut c3, mut l3, mut ch3, mut r3, mut t3, mut a3, mut m3, mut as3, mut ep3, mut cont3) =
            fresh_state!();
        let mut urchin3 = SequencePredictionOrgan::new_small_deterministic(32, 0xBEEF);
        let mut targets3 = V5ResumeTargets::default();
        load_checkpoint_v5(
            &path,
            &mut arena3,
            &mut slabs3,
            &mut bus3,
            &mut dmn3,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c3,
                        lexicon: &mut l3,
                        chunker: &mut ch3,
                        rules: &mut r3,
                        tags: &mut t3,
                        action_selection: &mut a3,
                    },
                    metacog: &mut m3,
                    astro: &mut as3,
                    epistemic_engine: &mut ep3,
                },
                continuity: &mut cont3,
                urchin: Some(&mut urchin3),
            },
            &mut targets3,
        )
        .expect("load v5 with mismatched organ");
        assert!(targets3.urchin_fingerprint_mismatch);
        // Cognitive state stays intact despite the mismatch.
        assert_eq!(r3.len, rules.len);
        // Organ runtime was not resumed: behaves exactly like a fresh organ.
        let mut urchin_fresh = SequencePredictionOrgan::new_small_deterministic(32, 0xBEEF);
        let pc = urchin3.step_token(5);
        let pd = urchin_fresh.step_token(5);
        assert_eq!(pc.predicted_token, pd.predicted_token);
        assert_eq!(pc.confidence.to_bits(), pd.confidence.to_bits());

        // --- v2/v3/v4 loaders keep accepting KRTLCHK5 (extension ignored). ---
        let (mut arena4, mut slabs4, mut bus4, mut dmn4, mut c4, mut l4, mut ch4, mut r4, mut t4, mut a4, mut m4, mut as4, mut ep4, mut cont4) =
            fresh_state!();
        assert_eq!(
            load_checkpoint_v2(
                &path,
                &mut arena4,
                &mut slabs4,
                &mut bus4,
                &mut dmn4,
                CognitiveStateMut {
                    contingency: &mut c4,
                    lexicon: &mut l4,
                    chunker: &mut ch4,
                    rules: &mut r4,
                    tags: &mut t4,
                    action_selection: &mut a4,
                },
            )
            .expect("v2 loader must accept v5"),
            t_us
        );
        assert_eq!(
            load_checkpoint_v3(
                &path,
                &mut arena4,
                &mut slabs4,
                &mut bus4,
                &mut dmn4,
                ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c4,
                        lexicon: &mut l4,
                        chunker: &mut ch4,
                        rules: &mut r4,
                        tags: &mut t4,
                        action_selection: &mut a4,
                    },
                    metacog: &mut m4,
                    astro: &mut as4,
                    epistemic_engine: &mut ep4,
                },
            )
            .expect("v3 loader must accept v5"),
            t_us
        );
        assert_eq!(
            load_checkpoint_v4(
                &path,
                &mut arena4,
                &mut slabs4,
                &mut bus4,
                &mut dmn4,
                ContinuityStateMut {
                    ext: ExtendedCognitiveMut {
                        cog: CognitiveStateMut {
                            contingency: &mut c4,
                            lexicon: &mut l4,
                            chunker: &mut ch4,
                            rules: &mut r4,
                            tags: &mut t4,
                            action_selection: &mut a4,
                        },
                        metacog: &mut m4,
                        astro: &mut as4,
                        epistemic_engine: &mut ep4,
                    },
                    continuity: &mut cont4,
                    urchin: None,
                },
            )
            .expect("v4 loader must accept v5"),
            t_us
        );

        // --- v5 loader accepts legacy v2 files (no extension -> defaults). ---
        let p_v2 = std::env::temp_dir().join("krtlchk5_legacy_v2.chk");
        save_checkpoint_v2_atomic(
            &p_v2,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            CognitiveStateRef {
                contingency: &contingency,
                lexicon: &lexicon,
                chunker: &chunker,
                rules: &rules,
                tags: &tags,
                action_selection: &action_selection,
            },
        )
        .expect("save legacy v2");
        let (mut arena5, mut slabs5, mut bus5, mut dmn5, mut c5, mut l5, mut ch5, mut r5, mut t5b, mut a5, mut m5, mut as5, mut ep5, mut cont5) =
            fresh_state!();
        let mut urchin5 = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        let mut targets5 = V5ResumeTargets::default();
        assert_eq!(
            load_checkpoint_v5(
                &p_v2,
                &mut arena5,
                &mut slabs5,
                &mut bus5,
                &mut dmn5,
                ContinuityStateMut {
                    ext: ExtendedCognitiveMut {
                        cog: CognitiveStateMut {
                            contingency: &mut c5,
                            lexicon: &mut l5,
                            chunker: &mut ch5,
                            rules: &mut r5,
                            tags: &mut t5b,
                            action_selection: &mut a5,
                        },
                        metacog: &mut m5,
                        astro: &mut as5,
                        epistemic_engine: &mut ep5,
                    },
                    continuity: &mut cont5,
                    urchin: Some(&mut urchin5),
                },
                &mut targets5,
            )
            .expect("v5 loader must accept legacy v2"),
            t_us
        );
        assert_eq!(targets5.last_promoted_feat, None);
        assert_eq!(targets5.prev2_promoted_feat, None);
        assert_eq!(targets5.urchin_fingerprint, 0);
        assert!(!targets5.urchin_fingerprint_mismatch);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&path_stale);
        let _ = fs::remove_file(&p_v2);
    }

    /// Phase 18 Step 6A: KRTLCHK6 is a strict superset of KRTLCHK5 — it
    /// round-trips the WorldModel latent state and SelfModel resource state
    /// bit-exactly, a legacy v5 file leaves the Phase 18 subjects at fresh
    /// defaults, and the v5 loader still accepts a v6 file.
    #[test]
    fn krtlchk6_roundtrips_world_and_self_model_and_reads_v5() {
        // WorldModel is ~1.4 MB on the stack and this scenario holds two at
        // once plus several fresh cognitive states; run on a large-stack
        // thread so the default test-thread stack cannot overflow.
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(krtlchk6_roundtrip_impl)
            .expect("spawn krtlchk6 thread")
            .join()
            .expect("join krtlchk6 thread");
    }

    fn krtlchk6_roundtrip_impl() {
        use crate::cognition::self_model::SelfModel;
        use crate::cognition::world_model::WorldModel;

        macro_rules! fresh_state {
            () => {
                (
                    NeuronArena::new(512),
                    SynapseSlabAllocator::new(16_384),
                    NeuromodulatorBus::default(),
                    EpisodicBuffer::new(EpisodicTrace::new(0, 0.0)),
                    ContingencyTracker::new(),
                    SensoryLexicon::new(),
                    FeatureChunker::new(),
                    RuleTable::new(),
                    SynapticTagRing::new(),
                    ActionSelection::default(),
                    MetacognitiveMonitor::new(),
                    AstrocyteGate::new(),
                    EpistemicPredictionEngine::new(0),
                    DaemonContinuityState::default(),
                )
            };
        }

        let arena = NeuronArena::new(512);
        let slabs = SynapseSlabAllocator::new(16_384);
        let bus = NeuromodulatorBus::default();
        let dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let contingency = ContingencyTracker::new();
        let lexicon = SensoryLexicon::new();
        let chunker = FeatureChunker::new();
        let rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let action_selection = ActionSelection::default();
        let metacog = MetacognitiveMonitor::new();
        let astro = AstrocyteGate::new();
        let epistemic = EpistemicPredictionEngine::new(0);

        // Drive the source WorldModel so the encode/decode path exercises
        // non-default weights, then snapshot the latent state for parity.
        let mut wm_src = WorldModel::new(0x5EED);
        let obs = [0.25f32; 256];
        let act = [-0.5f32; 64];
        let _pred = wm_src.step_and_predict(&obs, &act);
        let _ = wm_src.observe_next_and_update(&obs, 0.01);
        let wm_latent_src = *wm_src.latent_state();

        let mut sm_src = SelfModel::default();
        sm_src.sync_resources(0.42, 0.63, 0.25, true);

        let t_us = 70_000_000u64;
        let path = std::env::temp_dir().join("krtlchk6_roundtrip.chk");
        save_checkpoint_v6_atomic(
            &path,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: None,
            },
            None,
            None,
            Phase18SubjectRef {
                world_model: &wm_src,
                self_model: &sm_src,
            },
        )
        .expect("save v6");

        // Header must carry the v6 magic.
        let head = fs::read(&path).expect("read v6 file");
        assert_eq!(&head[0..8], b"KRTLCHK6");

        // --- v6 round-trip: WorldModel + SelfModel restored bit-exactly. ---
        let (mut arena2, mut slabs2, mut bus2, mut dmn2, mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2, mut m2, mut as2, mut ep2, mut cont2) =
            fresh_state!();
        let mut wm2 = WorldModel::new(0xBAD);
        let mut sm2 = SelfModel::default();
        let mut targets = V5ResumeTargets::default();
        let loaded_t = load_checkpoint_v6(
            &path,
            &mut arena2,
            &mut slabs2,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
                continuity: &mut cont2,
                urchin: None,
            },
            &mut targets,
            Phase18SubjectMut {
                world_model: &mut wm2,
                self_model: &mut sm2,
            },
        )
        .expect("load v6");
        assert_eq!(loaded_t, t_us);
        for (got, want) in wm2.latent_state().iter().zip(wm_latent_src.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        assert_eq!(sm2.resources.cpu_load.to_bits(), 0.42f32.to_bits());
        assert_eq!(sm2.resources.ram_load.to_bits(), 0.63f32.to_bits());
        assert_eq!(
            sm2.resources.metabolic_throttle.to_bits(),
            0.25f32.to_bits()
        );
        assert!(sm2.resources.qwen_available);

        // --- Legacy v5 file: Phase 18 subjects stay at fresh defaults. ---
        let path_v5 = std::env::temp_dir().join("krtlchk6_legacy_v5.chk");
        save_checkpoint_v5_atomic(
            &path_v5,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: None,
            },
            None,
            None,
        )
        .expect("save v5");
        let (mut arena3, mut slabs3, mut bus3, mut dmn3, mut c3, mut l3, mut ch3, mut r3, mut t3, mut a3, mut m3, mut as3, mut ep3, mut cont3) =
            fresh_state!();
        let mut wm3 = WorldModel::new(0xBAD);
        let sentinel_latent = *wm3.latent_state();
        let mut sm3 = SelfModel::default();
        sm3.sync_resources(0.99, 0.0, 0.0, false);
        let mut targets3 = V5ResumeTargets::default();
        let loaded_t3 = load_checkpoint_v6(
            &path_v5,
            &mut arena3,
            &mut slabs3,
            &mut bus3,
            &mut dmn3,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c3,
                        lexicon: &mut l3,
                        chunker: &mut ch3,
                        rules: &mut r3,
                        tags: &mut t3,
                        action_selection: &mut a3,
                    },
                    metacog: &mut m3,
                    astro: &mut as3,
                    epistemic_engine: &mut ep3,
                },
                continuity: &mut cont3,
                urchin: None,
            },
            &mut targets3,
            Phase18SubjectMut {
                world_model: &mut wm3,
                self_model: &mut sm3,
            },
        )
        .expect("v6 loader must accept v5");
        assert_eq!(loaded_t3, t_us);
        for (got, want) in wm3.latent_state().iter().zip(sentinel_latent.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "v5 load must not touch WorldModel");
        }
        assert_eq!(sm3.resources.cpu_load.to_bits(), 0.99f32.to_bits());
        assert!(!sm3.resources.qwen_available);
        assert_eq!(targets3.last_promoted_feat, None);
        assert_eq!(targets3.prev2_promoted_feat, None);

        // --- Back-compat: the v5 loader must still accept a v6 file. ---
        let (mut arena4, mut slabs4, mut bus4, mut dmn4, mut c4, mut l4, mut ch4, mut r4, mut t4, mut a4, mut m4, mut as4, mut ep4, mut cont4) =
            fresh_state!();
        let mut targets4 = V5ResumeTargets::default();
        let loaded_t4 = load_checkpoint_v5(
            &path,
            &mut arena4,
            &mut slabs4,
            &mut bus4,
            &mut dmn4,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c4,
                        lexicon: &mut l4,
                        chunker: &mut ch4,
                        rules: &mut r4,
                        tags: &mut t4,
                        action_selection: &mut a4,
                    },
                    metacog: &mut m4,
                    astro: &mut as4,
                    epistemic_engine: &mut ep4,
                },
                continuity: &mut cont4,
                urchin: None,
            },
            &mut targets4,
        )
        .expect("v5 loader must accept v6");
        assert_eq!(loaded_t4, t_us);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&path_v5);
    }

    /// Phase 17 Step 3B: KRTLCHK5 round-trips a 256-neuron URCN2 organ's
    /// runtime state (tag 2) and detects a neuron-count mismatch: reloading
    /// the same file with a 128-neuron organ sets
    /// `urchin_fingerprint_mismatch` and leaves the organ fresh, with zero
    /// panics.
    #[test]
    fn krtlchk5_persists_urcn2_256_runtime_state_and_detects_neuron_mismatch() {
        macro_rules! fresh_state {
            () => {
                (
                    NeuronArena::new(512),
                    SynapseSlabAllocator::new(16_384),
                    NeuromodulatorBus::default(),
                    EpisodicBuffer::new(EpisodicTrace::new(0, 0.0)),
                    ContingencyTracker::new(),
                    SensoryLexicon::new(),
                    FeatureChunker::new(),
                    RuleTable::new(),
                    SynapticTagRing::new(),
                    ActionSelection::default(),
                    MetacognitiveMonitor::new(),
                    AstrocyteGate::new(),
                    EpistemicPredictionEngine::new(0),
                    DaemonContinuityState::default(),
                )
            };
        }

        let arena = NeuronArena::new(512);
        let slabs = SynapseSlabAllocator::new(16_384);
        let bus = NeuromodulatorBus::default();
        let dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let contingency = ContingencyTracker::new();
        let lexicon = SensoryLexicon::new();
        let chunker = FeatureChunker::new();
        let rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let action_selection = ActionSelection::default();
        let metacog = MetacognitiveMonitor::new();
        let astro = AstrocyteGate::new();
        let epistemic = EpistemicPredictionEngine::new(0);

        let t_us = 60_000_000u64;
        let mut urchin =
            SequencePredictionOrgan::new_small_deterministic_with_neurons(32, URCHIN_NEURONS_V2, 0xCAFE);
        assert_eq!(urchin.n_neurons, URCHIN_NEURONS_V2);
        for tok in [1u32, 2, 3, 4] {
            let _ = urchin.step_token(tok);
        }

        let path = std::env::temp_dir().join("krtlchk5_urcn2_256.chk");
        save_checkpoint_v5_atomic(
            &path,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: Some(&urchin),
            },
            None,
            None,
        )
        .expect("save v5 with 256-neuron organ");

        // --- Matching resume: 256-neuron organ -> runtime decoded, parity. ---
        let (mut arena2, mut slabs2, mut bus2, mut dmn2, mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2, mut m2, mut as2, mut ep2, mut cont2) =
            fresh_state!();
        let mut urchin2 = SequencePredictionOrgan::new_small_deterministic_with_neurons(
            32,
            URCHIN_NEURONS_V2,
            0xCAFE,
        );
        let mut targets = V5ResumeTargets::default();
        let loaded_t = load_checkpoint_v5(
            &path,
            &mut arena2,
            &mut slabs2,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
                continuity: &mut cont2,
                urchin: Some(&mut urchin2),
            },
            &mut targets,
        )
        .expect("load v5 with matching 256-neuron organ");
        assert_eq!(loaded_t, t_us);
        assert!(!targets.urchin_fingerprint_mismatch);
        // Runtime restored: next-token predictions are bit-identical.
        let pa = urchin.step_token(5);
        let pb = urchin2.step_token(5);
        assert_eq!(pa.predicted_token, pb.predicted_token);
        assert_eq!(pa.confidence.to_bits(), pb.confidence.to_bits());
        assert_eq!(pa.spike_count, pb.spike_count);

        // --- Neuron-count mismatch: 128-neuron organ -> mismatch flagged, ---
        // --- runtime NOT decoded, organ stays fresh. Zero panics. ---
        let (mut arena3, mut slabs3, mut bus3, mut dmn3, mut c3, mut l3, mut ch3, mut r3, mut t3, mut a3, mut m3, mut as3, mut ep3, mut cont3) =
            fresh_state!();
        let mut urchin3 = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        assert_eq!(urchin3.n_neurons, 128);
        let mut targets3 = V5ResumeTargets::default();
        load_checkpoint_v5(
            &path,
            &mut arena3,
            &mut slabs3,
            &mut bus3,
            &mut dmn3,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c3,
                        lexicon: &mut l3,
                        chunker: &mut ch3,
                        rules: &mut r3,
                        tags: &mut t3,
                        action_selection: &mut a3,
                    },
                    metacog: &mut m3,
                    astro: &mut as3,
                    epistemic_engine: &mut ep3,
                },
                continuity: &mut cont3,
                urchin: Some(&mut urchin3),
            },
            &mut targets3,
        )
        .expect("load v5 with mismatched neuron count must not panic");
        assert!(targets3.urchin_fingerprint_mismatch);
        // Organ runtime was not resumed: behaves exactly like a fresh organ.
        let mut urchin_fresh = SequencePredictionOrgan::new_small_deterministic(32, 0xCAFE);
        let pc = urchin3.step_token(5);
        let pd = urchin_fresh.step_token(5);
        assert_eq!(pc.predicted_token, pd.predicted_token);
        assert_eq!(pc.confidence.to_bits(), pd.confidence.to_bits());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn legacy_16384_krtlchk5_loads_into_1048576_slabs() {
        // Phase 18 Step 3A: a KRTLCHK1..5 checkpoint saved with the old
        // 16384-slot allocator must load into a 1048576-slot allocator
        // (saved_slab_cap <= capacity), with the tail zeroed and free slots
        // rebuilt. The binary layout itself is untouched.
        let path = std::env::temp_dir().join("kartol_ckpt_step3a_legacy16k.bin");
        let t_us = 777_000u64;

        let mut arena = NeuronArena::new(NEURON_CAPACITY);
        let _ = arena.spawn_neuron(1, true, false);
        let _ = arena.spawn_neuron(2, true, false);
        let mut slabs = SynapseSlabAllocator::new(16_384);
        // One synapse at slot 0: neuron 1 -> neuron 2, weight 0.42, delay 7.
        let syn = slabs.add_synapse(1, 2, 0.42, 7).expect("slot 0");
        assert_eq!(syn, 0);
        slabs.eligibility[syn as usize] = 0.9;
        slabs.last_elig_us[syn as usize] = t_us.saturating_sub(1000);
        let bus = NeuromodulatorBus::default();
        let dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let contingency = ContingencyTracker::new();
        let lexicon = SensoryLexicon::new();
        let chunker = FeatureChunker::new();
        let rules = RuleTable::new();
        let tags = SynapticTagRing::new();
        let action_selection = ActionSelection::default();
        let metacog = MetacognitiveMonitor::new();
        let astro = AstrocyteGate::new();
        let epistemic = EpistemicPredictionEngine::new(0);

        save_checkpoint_v5_atomic(
            &path,
            t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_selection,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &DaemonContinuityState::default(),
                urchin: None,
            },
            None,
            None,
        )
        .expect("16384-slot save");

        // --- Load into the 1048576-slot allocator (the Step 3A default). ---
        let mut arena2 = NeuronArena::new(NEURON_CAPACITY);
        let mut slabs2 = SynapseSlabAllocator::new(
            crate::arena::synapse_slab::DEFAULT_SYNAPSE_CAPACITY,
        );
        let mut bus2 = NeuromodulatorBus::default();
        let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut c2 = ContingencyTracker::new();
        let mut l2 = SensoryLexicon::new();
        let mut ch2 = FeatureChunker::new();
        let mut r2 = RuleTable::new();
        let mut t2 = SynapticTagRing::new();
        let mut a2 = ActionSelection::default();
        let mut m2 = MetacognitiveMonitor::new();
        let mut as2 = AstrocyteGate::new();
        let mut ep2 = EpistemicPredictionEngine::new(0);
        let mut cont2 = DaemonContinuityState::default();
        let mut targets = V5ResumeTargets::default();
        let loaded_t = load_checkpoint_v5(
            &path,
            &mut arena2,
            &mut slabs2,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c2,
                        lexicon: &mut l2,
                        chunker: &mut ch2,
                        rules: &mut r2,
                        tags: &mut t2,
                        action_selection: &mut a2,
                    },
                    metacog: &mut m2,
                    astro: &mut as2,
                    epistemic_engine: &mut ep2,
                },
                continuity: &mut cont2,
                urchin: None,
            },
            &mut targets,
        )
        .expect("KRTLCHK5 legacy 16384 checkpoint must load into 1048576 slabs");
        assert_eq!(loaded_t, t_us);
        assert_eq!(slabs2.capacity, 1_048_576);
        assert_eq!(slabs2.alive_count, 1);
        // The surviving slot keeps its exact values; last_elig_us is never
        // persisted, so it stays zeroed (lazy decay restarts from the first
        // touch after resume).
        assert_eq!(slabs2.sources[syn as usize], 1);
        assert_eq!(slabs2.targets[syn as usize], 2);
        assert_eq!(slabs2.weights[syn as usize].to_bits(), 0.42f32.to_bits());
        assert_eq!(slabs2.eligibility[syn as usize].to_bits(), 0.9f32.to_bits());
        assert_eq!(slabs2.delays_us[syn as usize], 7);
        assert_eq!(slabs2.last_elig_us[syn as usize], 0);
        // The whole tail beyond the saved capacity is dead and zeroed.
        assert!(slabs2.alive[16_384..].iter().all(|&a| !a));
        assert!(slabs2.weights[16_384..].iter().all(|&w| w == 0.0));
        assert!(slabs2.eligibility[16_384..].iter().all(|&e| e == 0.0));
        assert!(slabs2.last_elig_us.iter().all(|&v| v == 0));
        // rebuild_free_slots_and_count reclaimed the tail: a fresh synapse
        // allocates from the (now huge) free list without error.
        assert!(slabs2.add_synapse(5, 6, 0.1, 0).is_some());

        // --- A saved capacity LARGER than the allocator is still an error. ---
        let mut small = SynapseSlabAllocator::new(4_096);
        let mut c3 = ContingencyTracker::new();
        let mut l3 = SensoryLexicon::new();
        let mut ch3 = FeatureChunker::new();
        let mut r3 = RuleTable::new();
        let mut t3 = SynapticTagRing::new();
        let mut a3 = ActionSelection::default();
        let mut m3 = MetacognitiveMonitor::new();
        let mut as3 = AstrocyteGate::new();
        let mut ep3 = EpistemicPredictionEngine::new(0);
        let mut cont3 = DaemonContinuityState::default();
        let mut targets3 = V5ResumeTargets::default();
        let err = load_checkpoint_v5(
            &path,
            &mut arena2,
            &mut small,
            &mut bus2,
            &mut dmn2,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut c3,
                        lexicon: &mut l3,
                        chunker: &mut ch3,
                        rules: &mut r3,
                        tags: &mut t3,
                        action_selection: &mut a3,
                    },
                    metacog: &mut m3,
                    astro: &mut as3,
                    epistemic_engine: &mut ep3,
                },
                continuity: &mut cont3,
                urchin: None,
            },
            &mut targets3,
        )
        .expect_err("4096 allocator must reject a 16384-cap checkpoint");
        assert!(matches!(err, CheckpointError::CapacityMismatch { .. }));

        let _ = fs::remove_file(&path);
    }
}
