//! Phase 20 — Step 4A (`u-20-4-a`): Atomic `KVIS0001` Sidecar Checkpoint for `VisualMemoryHnsw`.
//!
//! Stores unlabeled multi-prototype visual episodic memory independently of `KRTLCHK1..6`
//! with an FNV-1a 64-bit checksum and atomic `temp + rename` writes. If the sidecar is
//! absent or corrupted, core SNN checkpoints remain 100% unaffected.

use std::fs;
use std::io::Write as _;
use std::path::Path;

use crate::cognition::visual_latent::VISUAL_EMB_DIM;
use crate::cognition::visual_memory::{
    QuantizedVec384, VisualMemoryHnsw, VisualMemoryRecord, MAX_VIEW_PROTOTYPES,
};
use crate::persistence::fnv1a_64;

pub const KVIS_MAGIC: [u8; 8] = *b"KVIS0001";
pub const KVIS_VERSION: u32 = 1;

#[derive(Debug)]
pub enum VisualCheckpointError {
    Io(std::io::Error),
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    ChecksumMismatch,
}

impl From<std::io::Error> for VisualCheckpointError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Atomically persist `VisualMemoryHnsw` to `path` (`KVIS0001` + FNV-1a 64 checksum).
pub fn save_visual_checkpoint_atomic(
    path: &Path,
    mem: &VisualMemoryHnsw,
) -> Result<(), VisualCheckpointError> {
    let mut buf = Vec::with_capacity(32 + mem.records.len() * 1640);
    buf.extend_from_slice(&KVIS_MAGIC);
    buf.extend_from_slice(&KVIS_VERSION.to_le_bytes());
    buf.extend_from_slice(&mem.next_object_id.to_le_bytes());
    buf.extend_from_slice(&(mem.records.len() as u32).to_le_bytes());

    for r in &mem.records {
        buf.extend_from_slice(&r.object_id.to_le_bytes());
        buf.extend_from_slice(&r.first_seen_ns.to_le_bytes());
        buf.extend_from_slice(&r.last_seen_ns.to_le_bytes());
        buf.push(r.proto_count);
        buf.push(u8::from(r.provenance_expert));
        buf.push(r.expert_confidence_q8);
        buf.push(r.expert_label_len);
        buf.extend_from_slice(&r.observation_count.to_le_bytes());
        for &p in &r.position_world {
            buf.extend_from_slice(&p.to_le_bytes());
        }
        for &s in &r.size_estimate {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend_from_slice(&r.expert_label_utf8);
        for proto in &r.prototypes {
            buf.extend_from_slice(&proto.scale.to_le_bytes());
            for &qi in &proto.q {
                buf.push(qi as u8);
            }
        }
    }

    let csum = fnv1a_64(&buf);
    buf.extend_from_slice(&csum.to_le_bytes());

    let tmp_path = path.with_extension("kvis.tmp");
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Validate magic, version, and FNV-1a 64 checksum before restoring `VisualMemoryHnsw`.
pub fn load_visual_checkpoint(
    path: &Path,
    mem: &mut VisualMemoryHnsw,
) -> Result<usize, VisualCheckpointError> {
    let data = fs::read(path)?;
    if data.len() < 32 {
        return Err(VisualCheckpointError::Truncated);
    }
    let body_len = data.len() - 8;
    let stored_csum = u64::from_le_bytes(data[body_len..].try_into().unwrap());
    let computed_csum = fnv1a_64(&data[..body_len]);
    if stored_csum != computed_csum {
        return Err(VisualCheckpointError::ChecksumMismatch);
    }
    if data[0..8] != KVIS_MAGIC {
        return Err(VisualCheckpointError::BadMagic);
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if version != KVIS_VERSION {
        return Err(VisualCheckpointError::UnsupportedVersion(version));
    }
    let next_oid = u64::from_le_bytes(data[12..20].try_into().unwrap());
    let count = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;

    let rec_size = 8 + 8 + 8 + 4 + 4 + 12 + 12 + 32 + MAX_VIEW_PROTOTYPES * (4 + VISUAL_EMB_DIM);
    if 24 + count * rec_size != body_len {
        return Err(VisualCheckpointError::Truncated);
    }

    let mut parsed = Vec::with_capacity(count);
    let mut off = 24usize;
    for _ in 0..count {
        let object_id = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let first_seen_ns = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let last_seen_ns = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let proto_count = data[off].min(MAX_VIEW_PROTOTYPES as u8);
        let provenance_expert = data[off + 1] != 0;
        let expert_confidence_q8 = data[off + 2];
        let expert_label_len = data[off + 3].min(32);
        off += 4;
        let observation_count = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        off += 4;
        let mut position_world = [0.0f32; 3];
        for slot in &mut position_world {
            *slot = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            off += 4;
        }
        let mut size_estimate = [0.0f32; 3];
        for slot in &mut size_estimate {
            *slot = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            off += 4;
        }
        let mut expert_label_utf8 = [0u8; 32];
        expert_label_utf8.copy_from_slice(&data[off..off + 32]);
        off += 32;

        let mut prototypes = [QuantizedVec384::default(); MAX_VIEW_PROTOTYPES];
        for proto in &mut prototypes {
            let scale = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            off += 4;
            let mut q = [0i8; VISUAL_EMB_DIM];
            for (dst, &b) in q.iter_mut().zip(data[off..off + VISUAL_EMB_DIM].iter()) {
                *dst = b as i8;
            }
            off += VISUAL_EMB_DIM;
            *proto = QuantizedVec384::from_raw_q8(q, scale);
        }

        parsed.push(VisualMemoryRecord {
            object_id,
            first_seen_ns,
            last_seen_ns,
            proto_count,
            prototypes,
            position_world,
            size_estimate,
            observation_count,
            provenance_expert,
            expert_confidence_q8,
            expert_label_len,
            expert_label_utf8,
        });
    }

    mem.records = parsed;
    mem.next_object_id = next_oid;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::visual_memory::RecallOutcome;

    #[test]
    fn kvis0001_sidecar_atomic_roundtrip_and_corruption_reject() {
        let mut mem = VisualMemoryHnsw::new(100);
        let mut v = [0.0f32; VISUAL_EMB_DIM];
        v[0] = 0.8;
        v[1] = 0.6;
        let oid = match mem.recall_or_register(&v, [0.5, 0.2, 1.5], 123_456) {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel"),
        };
        assert!(mem.attach_expert_label(oid, b"mug", 210));

        let path = std::env::temp_dir().join(format!("kartol_kvis_{}.bin", std::process::id()));
        save_visual_checkpoint_atomic(&path, &mem).expect("save KVIS0001");

        let mut mem2 = VisualMemoryHnsw::new(100);
        let n = load_visual_checkpoint(&path, &mut mem2).expect("load KVIS0001");
        assert_eq!(n, 1);
        assert_eq!(mem2.get(oid).unwrap().expert_label_str(), Some("mug"));
        assert!(mem2.get(oid).unwrap().provenance_expert);

        // Corrupt 1 byte -> must fail with ChecksumMismatch without mutating destination.
        let mut raw = fs::read(&path).unwrap();
        raw[30] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        let mut mem3 = VisualMemoryHnsw::new(100);
        assert!(matches!(
            load_visual_checkpoint(&path, &mut mem3),
            Err(VisualCheckpointError::ChecksumMismatch)
        ));
        assert!(mem3.is_empty());

        let _ = fs::remove_file(&path);
    }
}
