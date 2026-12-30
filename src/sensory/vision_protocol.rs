//! Phase 20 — Step 1A (`u-20-1-a`): Hardware-independent `KOBS/1` binary vision protocol.
//!
//! Fixed-header (32 B), little-endian, CRC32-verified datagram codec with
//! maximum packet size `KOBS_MAX_PACKET_BYTES = 512`. Every encode/decode path
//! operates purely on caller-supplied byte slices with **zero heap allocation**.

/// 4-byte protocol magic (`"KOBS"`).
pub const KOBS_MAGIC: [u8; 4] = *b"KOBS";
/// Current protocol wire version.
pub const KOBS_VERSION: u16 = 1;
/// Fixed header length in bytes (8-byte aligned, zero padding).
pub const KOBS_HEADER_BYTES: usize = 32;
/// Maximum datagram size (fits cleanly in a single UnixDatagram / UDP packet).
pub const KOBS_MAX_PACKET_BYTES: usize = 512;

/// Fixed payload byte sizes for each message type.
pub const DORSAL_PAYLOAD_BYTES: usize = 132;
pub const FOVEAL_PAYLOAD_BYTES: usize = 416;
pub const FOVEAL_PAYLOAD_BYTES_EXT: usize = 420;
pub const EXPERT_LABEL_PAYLOAD_BYTES: usize = 52;
pub const EXPERT_LABEL_PAYLOAD_BYTES_EXT: usize = 56;
pub const ATTENTION_REQ_PAYLOAD_BYTES: usize = 20;
pub const ATTENTION_REQ_PAYLOAD_BYTES_EXT: usize = 24;
pub const HEALTH_TELEM_PAYLOAD_BYTES: usize = 12;

/// Expert bitmask carried in `AttentionRequestPayload::expert_mask`.
pub const EXPERT_MASK_YOLOX: u8 = 1 << 0;
pub const EXPERT_MASK_DINOV2: u8 = 1 << 1;
pub const EXPERT_MASK_FACE_ID: u8 = 1 << 2;
pub const EXPERT_MASK_VLM: u8 = 1 << 3;

/// Sensory modality discriminator carried in `AttentionRequestPayload::modality_id`.
pub const MODALITY_VISION: u8 = 0;
pub const MODALITY_AUDITION: u8 = 1;
pub const MODALITY_TOUCH: u8 = 2;

/// Protocol capability/state bitflags carried in [`KobsHeader::flags`].
pub const KOBS_FLAG_CAMERA_MOVING: u16 = 1 << 0;
pub const KOBS_FLAG_LOW_LIGHT: u16 = 1 << 1;
pub const KOBS_FLAG_STANDALONE_MODE: u16 = 1 << 2;
pub const KOBS_FLAG_HAS_IMU: u16 = 1 << 3;
pub const KOBS_FLAG_HAS_TOF: u16 = 1 << 4;

/// `KOBS/1` message discriminator.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KobsMsgType {
    DorsalObservation = 1,
    FovealEmbedding = 2,
    ExpertLabel = 3,
    AttentionRequest = 4,
    HealthTelemetry = 5,
}

impl KobsMsgType {
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::DorsalObservation),
            2 => Some(Self::FovealEmbedding),
            3 => Some(Self::ExpertLabel),
            4 => Some(Self::AttentionRequest),
            5 => Some(Self::HealthTelemetry),
            _ => None,
        }
    }
}

/// Kind of top-down attention request emitted by `kartol-core`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AttentionRequestKind {
    #[default]
    FovealEncode = 1,
    EdgeMask = 2,
    SemanticExpert = 3,
    GazeShift = 4,
}

impl AttentionRequestKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::FovealEncode),
            2 => Some(Self::EdgeMask),
            3 => Some(Self::SemanticExpert),
            4 => Some(Self::GazeShift),
            _ => None,
        }
    }
}

/// Codec error codes (no heap allocation, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KobsError {
    BufferTooSmall,
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion(u16),
    UnknownMsgType(u16),
    PayloadLengthMismatch,
    BadChecksum,
}

/// Fixed 32-byte `KOBS/1` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KobsHeader {
    pub version: u16,
    pub msg_type: KobsMsgType,
    pub flags: u16,
    pub payload_len: u16,
    pub checksum: u32,
    pub sequence: u64,
    pub timestamp_ns: u64,
}

/// Dorsal fast-path observation (132 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DorsalObservationPayload {
    /// 8x8 retino-topic dorsal saliency + time-surface + ego-compensated motion (`0..=255`).
    pub grid_saliency_q8: [u8; 64],
    /// 32 proximity / Time-to-Collision / ToF sectors (`0..=255`).
    pub ttc_tof_sectors_q8: [u8; 32],
    /// Normalized 6-DoF ego-motion `[vx, vy, vz, wx, wy, wz]` in Q15 (`-32767..=32767`).
    pub ego_motion_q15: [i16; 6],
    /// Current normalized gaze `[x, y]` in Q15.
    pub gaze_norm_q15: [i16; 2],
    /// Dominant proto-object ROI `[u, v, w, h]` normalized in `0..=65535`.
    pub proto_roi_norm: [u16; 4],
    /// Mean scene luminance (`0..=255`).
    pub global_luma_mean: u8,
    /// Dominant proto-object confidence (`0..=255`).
    pub proto_confidence: u8,
    /// Monotonic camera frame identifier.
    pub frame_id: u64,
}

impl Default for DorsalObservationPayload {
    fn default() -> Self {
        Self {
            grid_saliency_q8: [0u8; 64],
            ttc_tof_sectors_q8: [0u8; 32],
            ego_motion_q15: [0i16; 6],
            gaze_norm_q15: [0i16; 2],
            proto_roi_norm: [0u16; 4],
            global_luma_mean: 0,
            proto_confidence: 0,
            frame_id: 0,
        }
    }
}

/// Ventral/foveal 384D INT8 embedding packet (416 B legacy / 420 B extended with `request_id`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FovealEmbeddingPayload {
    pub frame_id: u64,
    pub roi_norm: [u16; 4],
    pub pos_3d: [f32; 3],
    pub embedding_scale: f32,
    pub embedding_q8: [i8; 384],
    /// Monotonic correlation ID matching the triggering `AttentionRequestPayload::request_id`.
    pub request_id: u32,
}

impl Default for FovealEmbeddingPayload {
    fn default() -> Self {
        Self {
            frame_id: 0,
            roi_norm: [0u16; 4],
            pos_3d: [0.0; 3],
            embedding_scale: 1.0,
            embedding_q8: [0i8; 384],
            request_id: 0,
        }
    }
}

/// Semantic expert label metadata (52 B legacy / 56 B extended with `request_id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLabelPayload {
    pub object_id: u64,
    pub frame_id: u64,
    pub confidence_q8: u8,
    pub provenance_expert: bool,
    pub label_len: u8,
    pub label_utf8: [u8; 32],
    /// Monotonic correlation ID matching the triggering `AttentionRequestPayload::request_id`.
    pub request_id: u32,
}

impl Default for ExpertLabelPayload {
    fn default() -> Self {
        Self {
            object_id: 0,
            frame_id: 0,
            confidence_q8: 0,
            provenance_expert: true,
            label_len: 0,
            label_utf8: [0u8; 32],
            request_id: 0,
        }
    }
}

/// Top-down attention / saccade / expert request from `kartol-core` (20 B legacy / 24 B extended).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AttentionRequestPayload {
    pub frame_id: u64,
    pub roi_norm: [u16; 4],
    pub urgency_q8: u8,
    pub request_kind: AttentionRequestKind,
    /// Bitmask of specific experts requested (`EXPERT_MASK_*`); `0` falls back to `request_kind`.
    pub expert_mask: u8,
    /// Sensory modality (`MODALITY_VISION=0`, `MODALITY_AUDITION=1`, `MODALITY_TOUCH=2`).
    pub modality_id: u8,
    /// Monotonic correlation ID for matching expert responses (`0` in legacy 20 B packets).
    pub request_id: u32,
}

/// Adapter health & thermal telemetry (12 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HealthTelemetryPayload {
    pub fps_x10: u16,
    pub dropped_frames: u32,
    pub rss_mb: u16,
    pub temp_c_x10: u16,
    pub gpu_duty_pct: u8,
    pub mode_flags: u8,
}

/// Decoded `KOBS/1` packet envelope (zero heap — intentionally unboxed).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KobsPacket {
    Dorsal(KobsHeader, DorsalObservationPayload),
    Foveal(KobsHeader, FovealEmbeddingPayload),
    ExpertLabel(KobsHeader, ExpertLabelPayload),
    AttentionRequest(KobsHeader, AttentionRequestPayload),
    Health(KobsHeader, HealthTelemetryPayload),
}

/// Pure-Rust IEEE 802.3 CRC32 (no external crate, deterministic, zero heap).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[inline]
fn write_u16(dst: &mut [u8], off: usize, v: u16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_i16(dst: &mut [u8], off: usize, v: i16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u32(dst: &mut [u8], off: usize, v: u32) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f32(dst: &mut [u8], off: usize, v: f32) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(dst: &mut [u8], off: usize, v: u64) {
    dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn read_u16(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn read_i16(src: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn read_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn read_f32(src: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn read_u64(src: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        src[off],
        src[off + 1],
        src[off + 2],
        src[off + 3],
        src[off + 4],
        src[off + 5],
        src[off + 6],
        src[off + 7],
    ])
}

fn finalize_packet(
    out: &mut [u8],
    msg_type: KobsMsgType,
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    payload_len: usize,
) -> usize {
    let total = KOBS_HEADER_BYTES + payload_len;
    out[0..4].copy_from_slice(&KOBS_MAGIC);
    write_u16(out, 4, KOBS_VERSION);
    write_u16(out, 6, msg_type as u16);
    write_u16(out, 8, flags);
    write_u16(out, 10, payload_len as u16);
    write_u32(out, 12, 0); // zeroed during checksum calculation
    write_u64(out, 16, sequence);
    write_u64(out, 24, timestamp_ns);
    let crc = crc32_ieee(&out[..total]);
    write_u32(out, 12, crc);
    total
}

/// Encode a `DorsalObservationPayload` into `out` (requires >= 164 bytes).
pub fn encode_dorsal(
    out: &mut [u8],
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    p: &DorsalObservationPayload,
) -> Result<usize, KobsError> {
    let total = KOBS_HEADER_BYTES + DORSAL_PAYLOAD_BYTES;
    if out.len() < total {
        return Err(KobsError::BufferTooSmall);
    }
    let body = &mut out[KOBS_HEADER_BYTES..total];
    body[0..64].copy_from_slice(&p.grid_saliency_q8);
    body[64..96].copy_from_slice(&p.ttc_tof_sectors_q8);
    for (i, &v) in p.ego_motion_q15.iter().enumerate() {
        write_i16(body, 96 + i * 2, v);
    }
    write_i16(body, 108, p.gaze_norm_q15[0]);
    write_i16(body, 110, p.gaze_norm_q15[1]);
    for (i, &v) in p.proto_roi_norm.iter().enumerate() {
        write_u16(body, 112 + i * 2, v);
    }
    body[120] = p.global_luma_mean;
    body[121] = p.proto_confidence;
    write_u16(body, 122, 0);
    write_u64(body, 124, p.frame_id);
    Ok(finalize_packet(
        out,
        KobsMsgType::DorsalObservation,
        flags,
        sequence,
        timestamp_ns,
        DORSAL_PAYLOAD_BYTES,
    ))
}

/// Encode a `FovealEmbeddingPayload` into `out` (452 B extended with `request_id`).
pub fn encode_foveal(
    out: &mut [u8],
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    p: &FovealEmbeddingPayload,
) -> Result<usize, KobsError> {
    let total = KOBS_HEADER_BYTES + FOVEAL_PAYLOAD_BYTES_EXT;
    if out.len() < total {
        return Err(KobsError::BufferTooSmall);
    }
    let body = &mut out[KOBS_HEADER_BYTES..total];
    write_u64(body, 0, p.frame_id);
    for (i, &v) in p.roi_norm.iter().enumerate() {
        write_u16(body, 8 + i * 2, v);
    }
    for (i, &v) in p.pos_3d.iter().enumerate() {
        write_f32(body, 16 + i * 4, v);
    }
    write_f32(body, 28, p.embedding_scale);
    for (i, &v) in p.embedding_q8.iter().enumerate() {
        body[32 + i] = v as u8;
    }
    write_u32(body, 416, p.request_id);
    Ok(finalize_packet(
        out,
        KobsMsgType::FovealEmbedding,
        flags,
        sequence,
        timestamp_ns,
        FOVEAL_PAYLOAD_BYTES_EXT,
    ))
}

/// Encode an `ExpertLabelPayload` into `out` (88 B extended with `request_id`).
pub fn encode_expert_label(
    out: &mut [u8],
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    p: &ExpertLabelPayload,
) -> Result<usize, KobsError> {
    let total = KOBS_HEADER_BYTES + EXPERT_LABEL_PAYLOAD_BYTES_EXT;
    if out.len() < total {
        return Err(KobsError::BufferTooSmall);
    }
    let body = &mut out[KOBS_HEADER_BYTES..total];
    write_u64(body, 0, p.object_id);
    write_u64(body, 8, p.frame_id);
    body[16] = p.confidence_q8;
    body[17] = u8::from(p.provenance_expert);
    body[18] = p.label_len.min(32);
    body[19] = 0;
    body[20..52].copy_from_slice(&p.label_utf8);
    write_u32(body, 52, p.request_id);
    Ok(finalize_packet(
        out,
        KobsMsgType::ExpertLabel,
        flags,
        sequence,
        timestamp_ns,
        EXPERT_LABEL_PAYLOAD_BYTES_EXT,
    ))
}

/// Encode an `AttentionRequestPayload` into `out` (requires >= 52 bytes).
pub fn encode_attention_request(
    out: &mut [u8],
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    p: &AttentionRequestPayload,
) -> Result<usize, KobsError> {
    let payload_len = ATTENTION_REQ_PAYLOAD_BYTES_EXT;
    let total = KOBS_HEADER_BYTES + payload_len;
    if out.len() < total {
        return Err(KobsError::BufferTooSmall);
    }
    let body = &mut out[KOBS_HEADER_BYTES..total];
    write_u64(body, 0, p.frame_id);
    for (i, &v) in p.roi_norm.iter().enumerate() {
        write_u16(body, 8 + i * 2, v);
    }
    body[16] = p.urgency_q8;
    body[17] = p.request_kind as u8;
    body[18] = p.expert_mask;
    body[19] = p.modality_id;
    write_u32(body, 20, p.request_id);
    Ok(finalize_packet(
        out,
        KobsMsgType::AttentionRequest,
        flags,
        sequence,
        timestamp_ns,
        payload_len,
    ))
}

/// Encode a `HealthTelemetryPayload` into `out` (requires >= 44 bytes).
pub fn encode_health(
    out: &mut [u8],
    flags: u16,
    sequence: u64,
    timestamp_ns: u64,
    p: &HealthTelemetryPayload,
) -> Result<usize, KobsError> {
    let total = KOBS_HEADER_BYTES + HEALTH_TELEM_PAYLOAD_BYTES;
    if out.len() < total {
        return Err(KobsError::BufferTooSmall);
    }
    let body = &mut out[KOBS_HEADER_BYTES..total];
    write_u16(body, 0, p.fps_x10);
    write_u32(body, 2, p.dropped_frames);
    write_u16(body, 6, p.rss_mb);
    write_u16(body, 8, p.temp_c_x10);
    body[10] = p.gpu_duty_pct;
    body[11] = p.mode_flags;
    Ok(finalize_packet(
        out,
        KobsMsgType::HealthTelemetry,
        flags,
        sequence,
        timestamp_ns,
        HEALTH_TELEM_PAYLOAD_BYTES,
    ))
}

/// Validate header + CRC32 and decode a `KOBS/1` packet with zero heap allocation.
pub fn decode_packet(buf: &[u8]) -> Result<KobsPacket, KobsError> {
    if buf.len() < KOBS_HEADER_BYTES {
        return Err(KobsError::TruncatedHeader);
    }
    if buf[0..4] != KOBS_MAGIC {
        return Err(KobsError::BadMagic);
    }
    let version = read_u16(buf, 4);
    if version != KOBS_VERSION {
        return Err(KobsError::UnsupportedVersion(version));
    }
    let raw_type = read_u16(buf, 6);
    let msg_type = KobsMsgType::from_u16(raw_type).ok_or(KobsError::UnknownMsgType(raw_type))?;
    let flags = read_u16(buf, 8);
    let payload_len = read_u16(buf, 10) as usize;
    let stored_crc = read_u32(buf, 12);
    let sequence = read_u64(buf, 16);
    let timestamp_ns = read_u64(buf, 24);

    let total = KOBS_HEADER_BYTES.saturating_add(payload_len);
    if total > KOBS_MAX_PACKET_BYTES || buf.len() < total {
        return Err(KobsError::PayloadLengthMismatch);
    }

    // Verify CRC32 with checksum field zeroed on stack scratch.
    let mut scratch = [0u8; KOBS_MAX_PACKET_BYTES];
    scratch[..total].copy_from_slice(&buf[..total]);
    scratch[12..16].copy_from_slice(&[0u8; 4]);
    let computed_crc = crc32_ieee(&scratch[..total]);
    if computed_crc != stored_crc {
        return Err(KobsError::BadChecksum);
    }

    let hdr = KobsHeader {
        version,
        msg_type,
        flags,
        payload_len: payload_len as u16,
        checksum: stored_crc,
        sequence,
        timestamp_ns,
    };
    let body = &buf[KOBS_HEADER_BYTES..total];

    match msg_type {
        KobsMsgType::DorsalObservation => {
            if payload_len != DORSAL_PAYLOAD_BYTES {
                return Err(KobsError::PayloadLengthMismatch);
            }
            let mut p = DorsalObservationPayload::default();
            p.grid_saliency_q8.copy_from_slice(&body[0..64]);
            p.ttc_tof_sectors_q8.copy_from_slice(&body[64..96]);
            for (i, slot) in p.ego_motion_q15.iter_mut().enumerate() {
                *slot = read_i16(body, 96 + i * 2);
            }
            p.gaze_norm_q15[0] = read_i16(body, 108);
            p.gaze_norm_q15[1] = read_i16(body, 110);
            for (i, slot) in p.proto_roi_norm.iter_mut().enumerate() {
                *slot = read_u16(body, 112 + i * 2);
            }
            p.global_luma_mean = body[120];
            p.proto_confidence = body[121];
            p.frame_id = read_u64(body, 124);
            Ok(KobsPacket::Dorsal(hdr, p))
        }
        KobsMsgType::FovealEmbedding => {
            if payload_len != FOVEAL_PAYLOAD_BYTES && payload_len != FOVEAL_PAYLOAD_BYTES_EXT {
                return Err(KobsError::PayloadLengthMismatch);
            }
            let mut p = FovealEmbeddingPayload {
                frame_id: read_u64(body, 0),
                ..FovealEmbeddingPayload::default()
            };
            for (i, slot) in p.roi_norm.iter_mut().enumerate() {
                *slot = read_u16(body, 8 + i * 2);
            }
            for (i, slot) in p.pos_3d.iter_mut().enumerate() {
                *slot = read_f32(body, 16 + i * 4);
            }
            p.embedding_scale = read_f32(body, 28);
            for i in 0..384 {
                p.embedding_q8[i] = body[32 + i] as i8;
            }
            p.request_id = if payload_len == FOVEAL_PAYLOAD_BYTES_EXT {
                read_u32(body, 416)
            } else {
                0
            };
            Ok(KobsPacket::Foveal(hdr, p))
        }
        KobsMsgType::ExpertLabel => {
            if payload_len != EXPERT_LABEL_PAYLOAD_BYTES
                && payload_len != EXPERT_LABEL_PAYLOAD_BYTES_EXT
            {
                return Err(KobsError::PayloadLengthMismatch);
            }
            let mut label_utf8 = [0u8; 32];
            label_utf8.copy_from_slice(&body[20..52]);
            let request_id = if payload_len == EXPERT_LABEL_PAYLOAD_BYTES_EXT {
                read_u32(body, 52)
            } else {
                0
            };
            let p = ExpertLabelPayload {
                object_id: read_u64(body, 0),
                frame_id: read_u64(body, 8),
                confidence_q8: body[16],
                provenance_expert: body[17] != 0,
                label_len: body[18].min(32),
                label_utf8,
                request_id,
            };
            Ok(KobsPacket::ExpertLabel(hdr, p))
        }
        KobsMsgType::AttentionRequest => {
            if payload_len != ATTENTION_REQ_PAYLOAD_BYTES
                && payload_len != ATTENTION_REQ_PAYLOAD_BYTES_EXT
            {
                return Err(KobsError::PayloadLengthMismatch);
            }
            let mut roi_norm = [0u16; 4];
            for (i, slot) in roi_norm.iter_mut().enumerate() {
                *slot = read_u16(body, 8 + i * 2);
            }
            let kind = AttentionRequestKind::from_u8(body[17])
                .ok_or(KobsError::UnknownMsgType(u16::from(body[17])))?;
            let request_id = if payload_len == ATTENTION_REQ_PAYLOAD_BYTES_EXT {
                read_u32(body, 20)
            } else {
                0
            };
            let p = AttentionRequestPayload {
                frame_id: read_u64(body, 0),
                roi_norm,
                urgency_q8: body[16],
                request_kind: kind,
                expert_mask: body[18],
                modality_id: body[19],
                request_id,
            };
            Ok(KobsPacket::AttentionRequest(hdr, p))
        }
        KobsMsgType::HealthTelemetry => {
            if payload_len != HEALTH_TELEM_PAYLOAD_BYTES {
                return Err(KobsError::PayloadLengthMismatch);
            }
            let p = HealthTelemetryPayload {
                fps_x10: read_u16(body, 0),
                dropped_frames: read_u32(body, 2),
                rss_mb: read_u16(body, 6),
                temp_c_x10: read_u16(body, 8),
                gpu_duty_pct: body[10],
                mode_flags: body[11],
            };
            Ok(KobsPacket::Health(hdr, p))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kobs_dorsal_encode_decode_roundtrip_and_checksum_reject() {
        let mut payload = DorsalObservationPayload {
            ego_motion_q15: [120, -45, 8, 300, -120, 15],
            gaze_norm_q15: [4096, -2048],
            proto_roi_norm: [10000, 12000, 8000, 9000],
            global_luma_mean: 142,
            proto_confidence: 215,
            frame_id: 987_654,
            ..DorsalObservationPayload::default()
        };
        payload.grid_saliency_q8[27] = 240;
        payload.ttc_tof_sectors_q8[15] = 190;

        let mut buf = [0u8; KOBS_MAX_PACKET_BYTES];
        let n = encode_dorsal(
            &mut buf,
            KOBS_FLAG_HAS_IMU | KOBS_FLAG_CAMERA_MOVING,
            42,
            1_234_567_890,
            &payload,
        )
        .expect("encode_dorsal");
        assert_eq!(n, KOBS_HEADER_BYTES + DORSAL_PAYLOAD_BYTES);

        let decoded = decode_packet(&buf[..n]).expect("decode_packet");
        match decoded {
            KobsPacket::Dorsal(hdr, got) => {
                assert_eq!(hdr.version, KOBS_VERSION);
                assert_eq!(hdr.sequence, 42);
                assert_eq!(hdr.timestamp_ns, 1_234_567_890);
                assert_eq!(hdr.flags, KOBS_FLAG_HAS_IMU | KOBS_FLAG_CAMERA_MOVING);
                assert_eq!(got, payload);
            }
            _ => panic!("expected Dorsal packet"),
        }

        // Flip 1 bit in payload -> must fail with BadChecksum.
        buf[KOBS_HEADER_BYTES + 27] ^= 0x01;
        assert_eq!(decode_packet(&buf[..n]), Err(KobsError::BadChecksum));
    }

    #[test]
    fn kobs_attention_request_roundtrip_zero_panic_on_truncated() {
        let req = AttentionRequestPayload {
            frame_id: 77,
            roi_norm: [1000, 2000, 3000, 4000],
            urgency_q8: 220,
            request_kind: AttentionRequestKind::FovealEncode,
            ..AttentionRequestPayload::default()
        };
        let mut buf = [0u8; KOBS_MAX_PACKET_BYTES];
        let n = encode_attention_request(&mut buf, 0, 9, 555_000, &req).expect("encode");
        assert_eq!(n, KOBS_HEADER_BYTES + ATTENTION_REQ_PAYLOAD_BYTES_EXT);

        match decode_packet(&buf[..n]).expect("decode") {
            KobsPacket::AttentionRequest(hdr, got) => {
                assert_eq!(hdr.sequence, 9);
                assert_eq!(got, req);
            }
            _ => panic!("expected AttentionRequest"),
        }

        // Every truncated slice 0..32 must return TruncatedHeader without panicking.
        for len in 0..KOBS_HEADER_BYTES {
            assert_eq!(decode_packet(&buf[..len]), Err(KobsError::TruncatedHeader));
        }
        // Truncated payload must return PayloadLengthMismatch.
        assert_eq!(
            decode_packet(&buf[..n - 1]),
            Err(KobsError::PayloadLengthMismatch)
        );
    }

    #[test]
    fn kobs_foveal_and_expert_roundtrip() {
        let mut fov = FovealEmbeddingPayload {
            frame_id: 123,
            roi_norm: [1, 2, 3, 4],
            pos_3d: [0.5, -0.25, 1.75],
            embedding_scale: 0.0125,
            embedding_q8: [0i8; 384],
            request_id: 77,
        };
        for (i, slot) in fov.embedding_q8.iter_mut().enumerate() {
            *slot = ((i % 200) as i16 - 100) as i8;
        }
        let mut buf = [0u8; KOBS_MAX_PACKET_BYTES];
        let n = encode_foveal(&mut buf, 0, 100, 999, &fov).expect("encode_foveal");
        assert!(n <= KOBS_MAX_PACKET_BYTES);
        match decode_packet(&buf[..n]).expect("decode_foveal") {
            KobsPacket::Foveal(_, got) => assert_eq!(got, fov),
            _ => panic!("expected Foveal"),
        }

        let mut lbl = ExpertLabelPayload {
            object_id: 42,
            frame_id: 123,
            confidence_q8: 230,
            provenance_expert: true,
            label_len: 3,
            label_utf8: [0u8; 32],
            request_id: 88,
        };
        lbl.label_utf8[..3].copy_from_slice(b"cup");
        let n2 = encode_expert_label(&mut buf, 0, 101, 1000, &lbl).expect("encode_expert");
        match decode_packet(&buf[..n2]).expect("decode_expert") {
            KobsPacket::ExpertLabel(_, got) => assert_eq!(got, lbl),
            _ => panic!("expected ExpertLabel"),
        }
    }

    #[test]
    fn kobs_attention_request_24b_extended_and_20b_legacy_backward_compat() {
        // 1) Extended 24-byte roundtrip with expert_mask, modality_id, and request_id.
        let req_ext = AttentionRequestPayload {
            frame_id: 555,
            roi_norm: [1000, 2000, 12000, 14000],
            urgency_q8: 215,
            request_kind: AttentionRequestKind::SemanticExpert,
            expert_mask: EXPERT_MASK_YOLOX | EXPERT_MASK_FACE_ID,
            modality_id: MODALITY_VISION,
            request_id: 9001,
        };
        let mut buf = [0u8; KOBS_MAX_PACKET_BYTES];
        let n = encode_attention_request(&mut buf, 0, 7, 123_456, &req_ext).expect("encode_ext");
        assert_eq!(n, KOBS_HEADER_BYTES + ATTENTION_REQ_PAYLOAD_BYTES_EXT);
        match decode_packet(&buf[..n]).expect("decode_ext") {
            KobsPacket::AttentionRequest(hdr, got) => {
                assert_eq!(hdr.payload_len as usize, ATTENTION_REQ_PAYLOAD_BYTES_EXT);
                assert_eq!(got, req_ext);
            }
            _ => panic!("expected AttentionRequest"),
        }

        // 2) Hand-built legacy 20-byte KOBS/1 packet must decode cleanly with request_id == 0.
        let mut legacy = [0u8; KOBS_MAX_PACKET_BYTES];
        let body = &mut legacy[KOBS_HEADER_BYTES..KOBS_HEADER_BYTES + ATTENTION_REQ_PAYLOAD_BYTES];
        write_u64(body, 0, 777);
        write_u16(body, 8, 100);
        write_u16(body, 10, 200);
        write_u16(body, 12, 3000);
        write_u16(body, 14, 4000);
        body[16] = 180;
        body[17] = AttentionRequestKind::FovealEncode as u8;
        write_u16(body, 18, 0);
        let n_leg = finalize_packet(
            &mut legacy,
            KobsMsgType::AttentionRequest,
            0,
            8,
            222_333,
            ATTENTION_REQ_PAYLOAD_BYTES,
        );
        assert_eq!(n_leg, KOBS_HEADER_BYTES + ATTENTION_REQ_PAYLOAD_BYTES);
        match decode_packet(&legacy[..n_leg]).expect("decode_legacy_20b") {
            KobsPacket::AttentionRequest(hdr, got) => {
                assert_eq!(hdr.payload_len as usize, ATTENTION_REQ_PAYLOAD_BYTES);
                assert_eq!(got.frame_id, 777);
                assert_eq!(got.urgency_q8, 180);
                assert_eq!(got.request_kind, AttentionRequestKind::FovealEncode);
                assert_eq!(got.expert_mask, 0);
                assert_eq!(got.modality_id, 0);
                assert_eq!(got.request_id, 0);
            }
            _ => panic!("expected legacy AttentionRequest"),
        }
    }
}
