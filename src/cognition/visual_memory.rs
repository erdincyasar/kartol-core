//! Phase 20 — Step 4A (`u-20-4-a`): Pure-Rust 384D INT8 Multi-Prototype `VisualMemoryHnsw`.
//!
//! Enables unlabeled object permanence and next-day recall (`ProtoObjectId`) without
//! any YOLO/VLM classifier. Each object stores up to `4` distinct view/lighting
//! prototypes (`QuantizedVec384`, 384 B each) plus 3D position/size estimates.
//! Expert labels are strictly optional metadata (`provenance_expert = true`) and
//! never grant self-reward or alter object identity logic.

use crate::cognition::visual_latent::VISUAL_EMB_DIM;

pub const MAX_VIEW_PROTOTYPES: usize = 4;
pub const DEFAULT_RECALL_THRESHOLD: f32 = 0.75;
pub const DEFAULT_NEW_VIEW_THRESHOLD: f32 = 0.90;

/// One 384-D embedding quantized to signed INT8 with per-vector scale (exact `i32` dot).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizedVec384 {
    pub scale: f32,
    pub q: [i8; VISUAL_EMB_DIM],
    pub norm_sq_i64: i64,
}

impl Default for QuantizedVec384 {
    fn default() -> Self {
        Self {
            scale: 1.0,
            q: [0i8; VISUAL_EMB_DIM],
            norm_sq_i64: 0,
        }
    }
}

impl QuantizedVec384 {
    pub fn from_f32(v: &[f32; VISUAL_EMB_DIM]) -> Self {
        let mut max_abs = 0.0f32;
        for &x in v.iter() {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-8 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let mut q = [0i8; VISUAL_EMB_DIM];
        let mut norm_sq_i64 = 0i64;
        for (dst, &x) in q.iter_mut().zip(v.iter()) {
            let qi = (x * inv).round().clamp(-127.0, 127.0) as i8;
            *dst = qi;
            let q64 = i64::from(qi);
            norm_sq_i64 += q64 * q64;
        }
        Self {
            scale,
            q,
            norm_sq_i64,
        }
    }

    pub fn from_raw_q8(q: [i8; VISUAL_EMB_DIM], scale: f32) -> Self {
        let mut norm_sq_i64 = 0i64;
        for &qi in q.iter() {
            let q64 = i64::from(qi);
            norm_sq_i64 += q64 * q64;
        }
        Self {
            scale,
            q,
            norm_sq_i64,
        }
    }

    /// Approximate cosine similarity using exact integer dot product (error < 0.01).
    pub fn cosine_approx(&self, other: &Self) -> f32 {
        if self.norm_sq_i64 == 0 || other.norm_sq_i64 == 0 {
            return 0.0;
        }
        let mut dot = 0i64;
        for i in 0..VISUAL_EMB_DIM {
            dot += i64::from(self.q[i]) * i64::from(other.q[i]);
        }
        let denom = ((self.norm_sq_i64 as f64).sqrt() * (other.norm_sq_i64 as f64).sqrt()) as f32;
        if denom > 1e-6 {
            (dot as f32 / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Persistent unlabeled episodic visual object with up to 4 view/lighting prototypes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisualMemoryRecord {
    pub object_id: u64,
    pub first_seen_ns: u64,
    pub last_seen_ns: u64,
    pub proto_count: u8,
    pub prototypes: [QuantizedVec384; MAX_VIEW_PROTOTYPES],
    pub position_world: [f32; 3],
    pub size_estimate: [f32; 3],
    pub observation_count: u32,
    pub provenance_expert: bool,
    pub expert_confidence_q8: u8,
    pub expert_label_len: u8,
    pub expert_label_utf8: [u8; 32],
}

impl VisualMemoryRecord {
    pub fn new(object_id: u64, first_proto: QuantizedVec384, pos_3d: [f32; 3], now_ns: u64) -> Self {
        let mut prototypes = [QuantizedVec384::default(); MAX_VIEW_PROTOTYPES];
        prototypes[0] = first_proto;
        Self {
            object_id,
            first_seen_ns: now_ns,
            last_seen_ns: now_ns,
            proto_count: 1,
            prototypes,
            position_world: pos_3d,
            size_estimate: [0.0; 3],
            observation_count: 1,
            provenance_expert: false,
            expert_confidence_q8: 0,
            expert_label_len: 0,
            expert_label_utf8: [0u8; 32],
        }
    }

    pub fn best_cosine(&self, query: &QuantizedVec384) -> f32 {
        let n = usize::from(self.proto_count).min(MAX_VIEW_PROTOTYPES);
        let mut best = -1.0f32;
        for proto in &self.prototypes[..n] {
            let c = proto.cosine_approx(query);
            if c > best {
                best = c;
            }
        }
        best
    }

    pub fn expert_label_str(&self) -> Option<&str> {
        if !self.provenance_expert || self.expert_label_len == 0 {
            return None;
        }
        std::str::from_utf8(&self.expert_label_utf8[..usize::from(self.expert_label_len).min(32)])
            .ok()
    }
}

/// Outcome of querying [`VisualMemoryHnsw::recall_or_register`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RecallOutcome {
    Matched { object_id: u64, cosine: f32 },
    Novel { object_id: u64 },
}

/// Pure-Rust multi-prototype 384D INT8 visual episodic memory store.
pub struct VisualMemoryHnsw {
    pub records: Vec<VisualMemoryRecord>,
    pub next_object_id: u64,
    pub recall_threshold: f32,
    pub new_view_threshold: f32,
    pub max_objects: usize,
}

impl Default for VisualMemoryHnsw {
    fn default() -> Self {
        Self::new(10_000)
    }
}

impl VisualMemoryHnsw {
    pub fn new(max_objects: usize) -> Self {
        Self {
            records: Vec::with_capacity(max_objects.min(1024)),
            next_object_id: 1,
            recall_threshold: DEFAULT_RECALL_THRESHOLD,
            new_view_threshold: DEFAULT_NEW_VIEW_THRESHOLD,
            max_objects: max_objects.max(16),
        }
    }

    /// Recall an existing `ProtoObjectId` or register a new unlabeled object.
    /// When matched with a novel view angle (`recall_threshold <= cos < new_view_threshold`),
    /// adds an additional view prototype (up to 4) for viewpoint/lighting invariance.
    pub fn recall_or_register(
        &mut self,
        emb: &[f32; VISUAL_EMB_DIM],
        pos_3d: [f32; 3],
        now_ns: u64,
    ) -> RecallOutcome {
        let qv = QuantizedVec384::from_f32(emb);
        self.recall_or_register_q8(qv, pos_3d, now_ns)
    }

    pub fn recall_or_register_q8(
        &mut self,
        qv: QuantizedVec384,
        pos_3d: [f32; 3],
        now_ns: u64,
    ) -> RecallOutcome {
        let mut best_idx: Option<usize> = None;
        let mut best_cos = -1.0f32;
        for (i, rec) in self.records.iter().enumerate() {
            let c = rec.best_cosine(&qv);
            if c > best_cos {
                best_cos = c;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            if best_cos >= self.recall_threshold {
                let rec = &mut self.records[idx];
                rec.last_seen_ns = now_ns;
                rec.observation_count = rec.observation_count.saturating_add(1);
                // Smoothly update world position estimate.
                for k in 0..3 {
                    rec.position_world[k] = 0.8 * rec.position_world[k] + 0.2 * pos_3d[k];
                }
                // Store distinct view prototype if below new_view_threshold and slot available.
                if best_cos < self.new_view_threshold
                    && usize::from(rec.proto_count) < MAX_VIEW_PROTOTYPES
                {
                    let slot = usize::from(rec.proto_count);
                    rec.prototypes[slot] = qv;
                    rec.proto_count += 1;
                }
                return RecallOutcome::Matched {
                    object_id: rec.object_id,
                    cosine: best_cos,
                };
            }
        }

        // Novel object -> assign fresh unlabeled ProtoObjectId.
        let oid = self.next_object_id;
        self.next_object_id = self.next_object_id.saturating_add(1);
        let rec = VisualMemoryRecord::new(oid, qv, pos_3d, now_ns);
        if self.records.len() >= self.max_objects {
            // Evict least-recently-seen record.
            if let Some((evict_idx, _)) = self
                .records
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.last_seen_ns)
            {
                self.records[evict_idx] = rec;
            }
        } else {
            self.records.push(rec);
        }
        RecallOutcome::Novel { object_id: oid }
    }

    /// Attach an optional semantic label from the Expert Gateway (`provenance_expert = true`).
    /// Wireheading lock: metadata only — returns `bool` indicating record found, never grants reward.
    pub fn attach_expert_label(
        &mut self,
        object_id: u64,
        label_utf8: &[u8],
        confidence_q8: u8,
    ) -> bool {
        if let Some(rec) = self.records.iter_mut().find(|r| r.object_id == object_id) {
            let n = label_utf8.len().min(32);
            rec.expert_label_utf8.fill(0);
            rec.expert_label_utf8[..n].copy_from_slice(&label_utf8[..n]);
            rec.expert_label_len = n as u8;
            rec.expert_confidence_q8 = confidence_q8;
            rec.provenance_expert = true;
            true
        } else {
            false
        }
    }

    pub fn get(&self, object_id: u64) -> Option<&VisualMemoryRecord> {
        self.records.iter().find(|r| r.object_id == object_id)
    }

    /// Best cross-prototype cosine similarity between two stored `ProtoObjectId` records.
    pub fn record_similarity(&self, a_id: u64, b_id: u64) -> Option<f32> {
        let a = self.get(a_id)?;
        let b = self.get(b_id)?;
        let na = usize::from(a.proto_count).min(MAX_VIEW_PROTOTYPES);
        let nb = usize::from(b.proto_count).min(MAX_VIEW_PROTOTYPES);
        let mut best = -1.0f32;
        for pa in &a.prototypes[..na] {
            for pb in &b.prototypes[..nb] {
                let c = pa.cosine_approx(pb);
                if c > best {
                    best = c;
                }
            }
        }
        Some(best)
    }

    /// Merge `source_id`'s primary view prototype into `target_id` (deduplicating split views
    /// of the same person/object) and remove `source_id`. Returns `true` if merged.
    pub fn merge_records(&mut self, target_id: u64, source_id: u64) -> bool {
        if target_id == source_id {
            return false;
        }
        let Some(src_pos) = self.records.iter().position(|r| r.object_id == source_id) else {
            return false;
        };
        let src = self.records[src_pos];
        let Some(dst) = self.records.iter_mut().find(|r| r.object_id == target_id) else {
            return false;
        };
        if src.proto_count > 0 {
            let slot = if usize::from(dst.proto_count) < MAX_VIEW_PROTOTYPES {
                let s = usize::from(dst.proto_count);
                dst.proto_count += 1;
                s
            } else {
                MAX_VIEW_PROTOTYPES - 1
            };
            dst.prototypes[slot] = src.prototypes[0];
        }
        dst.observation_count = dst.observation_count.saturating_add(src.observation_count);
        dst.last_seen_ns = dst.last_seen_ns.max(src.last_seen_ns);
        self.records.remove(src_pos);
        true
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// Natural cross-modal Hebbian identity link (`ProtoObjectId <-> conversational peer`).
///
/// Follows developmental robotics / Cross-Situational Learning (CSL): no explicit
/// "this is X" registration command is needed. When a single visual person cluster
/// repeatedly co-occurs with an active conversational partner across multiple turns,
/// the Hebbian association strengthens until naturally established (`weight >= 0.65`,
/// `co_count >= 3`). Ambiguous multi-person scenes are ignored (cocktail-party guard),
/// and competing links decay via anti-Hebbian normalization.
#[derive(Clone, Debug, PartialEq)]
pub struct HebbianIdentityLink {
    pub object_id: u64,
    pub peer_name: String,
    pub weight: f32,
    pub co_count: u32,
    pub last_seen_us: u64,
}

#[derive(Clone, Debug, Default)]
pub struct CrossModalIdentityBinder {
    pub links: Vec<HebbianIdentityLink>,
}

impl CrossModalIdentityBinder {
    pub const ESTABLISHED_WEIGHT: f32 = 0.65;
    pub const ESTABLISHED_MIN_COUNT: u32 = 3;

    /// Observe natural co-occurrence between a currently visible visual `object_id`
    /// and an active social peer (`peer_name`), deduplicating split views of the same peer
    /// when visual similarity confirms it is a viewpoint/lighting shift (`sim >= 0.55`).
    pub fn observe_cooccurrence_with_memory(
        &mut self,
        object_id: u64,
        peer_name: &str,
        person_count: u8,
        now_us: u64,
        memory: &mut VisualMemoryHnsw,
    ) -> u64 {
        if object_id == 0 || person_count != 1 || peer_name.trim().is_empty() {
            return object_id;
        }
        // Check if this peer already has a canonical visual object_id that is visually compatible.
        let canonical = self
            .links
            .iter()
            .filter(|l| l.peer_name == peer_name)
            .max_by(|a, b| {
                a.co_count
                    .cmp(&b.co_count)
                    .then_with(|| a.weight.total_cmp(&b.weight))
            })
            .map(|l| l.object_id);

        let target_oid = if let Some(canon_id) = canonical {
            if canon_id != object_id {
                let sim = memory.record_similarity(canon_id, object_id).unwrap_or(0.0);
                if sim >= 0.55 && memory.merge_records(canon_id, object_id) {
                    self.links
                        .retain(|l| !(l.object_id == object_id && l.peer_name == peer_name));
                    canon_id
                } else {
                    object_id
                }
            } else {
                object_id
            }
        } else {
            object_id
        };

        self.observe_cooccurrence(target_oid, peer_name, person_count, now_us);
        target_oid
    }

    /// Observe natural co-occurrence between a currently visible visual `object_id`
    /// and an active social peer (`peer_name`). Only strengthens when `person_count == 1`
    /// (unambiguous presence); skips multi-person or empty scenes.
    pub fn observe_cooccurrence(
        &mut self,
        object_id: u64,
        peer_name: &str,
        person_count: u8,
        now_us: u64,
    ) {
        if object_id == 0 || person_count != 1 || peer_name.trim().is_empty() {
            return;
        }
        // Anti-Hebbian competitive decay for other visual clusters previously linked to this peer.
        for link in &mut self.links {
            if link.peer_name == peer_name && link.object_id != object_id {
                link.weight = (link.weight * 0.90).max(0.0);
            }
        }
        if let Some(existing) = self
            .links
            .iter_mut()
            .find(|l| l.object_id == object_id && l.peer_name == peer_name)
        {
            existing.weight = (existing.weight + 0.25).min(1.0);
            existing.co_count = existing.co_count.saturating_add(1);
            existing.last_seen_us = now_us;
        } else {
            self.links.push(HebbianIdentityLink {
                object_id,
                peer_name: peer_name.to_string(),
                weight: 0.25,
                co_count: 1,
                last_seen_us: now_us,
            });
        }
        self.links.retain(|l| l.weight >= 0.05);
    }

    /// Resolve the strongest cross-modal identity for `object_id`.
    /// Returns `Some((peer_name, confidence, is_established))`.
    pub fn resolve(&self, object_id: u64) -> Option<(&str, f32, bool)> {
        let best = self
            .links
            .iter()
            .filter(|l| l.object_id == object_id)
            .max_by(|a, b| a.weight.total_cmp(&b.weight))?;
        let established =
            best.weight >= Self::ESTABLISHED_WEIGHT && best.co_count >= Self::ESTABLISHED_MIN_COUNT;
        Some((best.peer_name.as_str(), best.weight, established))
    }

    pub fn save_tsv_atomic(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = String::from("# object_id\tpeer_name\tweight\tco_count\tlast_seen_us\n");
        for l in &self.links {
            let clean = l.peer_name.replace(['\t', '\n', '\r'], " ");
            out.push_str(&format!(
                "{}\t{}\t{:.4}\t{}\t{}\n",
                l.object_id, clean, l.weight, l.co_count, l.last_seen_us
            ));
        }
        let tmp = path.with_extension("tsv.tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_tsv(&mut self, path: &std::path::Path) -> std::io::Result<usize> {
        let txt = std::fs::read_to_string(path)?;
        self.links.clear();
        for line in txt.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 5 {
                continue;
            }
            if let (Ok(oid), Ok(w), Ok(c), Ok(ts)) = (
                parts[0].parse::<u64>(),
                parts[2].parse::<f32>(),
                parts[3].parse::<u32>(),
                parts[4].parse::<u64>(),
            ) {
                self.links.push(HebbianIdentityLink {
                    object_id: oid,
                    peer_name: parts[1].to_string(),
                    weight: w.clamp(0.0, 1.0),
                    co_count: c,
                    last_seen_us: ts,
                });
            }
        }
        Ok(self.links.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(seed: u64) -> [f32; VISUAL_EMB_DIM] {
        let mut s = seed ^ 0xCAFE_BABE_1234_5678;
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

    fn blend_unit(a: &[f32; VISUAL_EMB_DIM], b: &[f32; VISUAL_EMB_DIM], alpha: f32) -> [f32; VISUAL_EMB_DIM] {
        let mut out = [0.0f32; VISUAL_EMB_DIM];
        let mut norm_sq = 0.0f32;
        for i in 0..VISUAL_EMB_DIM {
            out[i] = (1.0 - alpha) * a[i] + alpha * b[i];
            norm_sq += out[i] * out[i];
        }
        let inv = 1.0 / (norm_sq.sqrt() + 1e-6);
        for v in out.iter_mut() {
            *v *= inv;
        }
        out
    }

    #[test]
    fn visual_memory_multi_view_prototype_recalls_same_object_under_angle_shift() {
        let mut mem = VisualMemoryHnsw::new(1000);
        let obj_a = unit_vec(11);
        let noise1 = unit_vec(22);
        let noise2 = unit_vec(33);
        let obj_b = unit_vec(999);

        let r0 = mem.recall_or_register(&obj_a, [1.0, 0.0, 2.0], 1_000);
        let oid_a = match r0 {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel for first view"),
        };

        // Shifted angle (~0.84 cosine) must match oid_a and append a 2nd view prototype.
        let view2 = blend_unit(&obj_a, &noise1, 0.40);
        match mem.recall_or_register(&view2, [1.05, 0.0, 2.0], 2_000) {
            RecallOutcome::Matched { object_id, cosine } => {
                assert_eq!(object_id, oid_a);
                assert!(cosine >= mem.recall_threshold);
            }
            _ => panic!("expected Matched for angle-shifted view2"),
        }
        assert_eq!(mem.get(oid_a).unwrap().proto_count, 2);

        // Another angle variant still recalls oid_a.
        let view3 = blend_unit(&obj_a, &noise2, 0.35);
        match mem.recall_or_register(&view3, [1.02, 0.0, 2.0], 3_000) {
            RecallOutcome::Matched { object_id, .. } => assert_eq!(object_id, oid_a),
            _ => panic!("expected Matched for view3"),
        }

        // Completely distinct object B must get a new ProtoObjectId.
        match mem.recall_or_register(&obj_b, [-1.0, 0.0, 3.0], 4_000) {
            RecallOutcome::Novel { object_id } => assert_ne!(object_id, oid_a),
            _ => panic!("expected Novel for distinct object B"),
        }
    }

    #[test]
    fn cross_modal_hebbian_identity_learns_naturally_and_ignores_ambiguous_crowds() {
        let mut binder = CrossModalIdentityBinder::default();
        // Ambiguous 2-person scene must NOT bind identity.
        binder.observe_cooccurrence(1, "Erdinç", 2, 1_000);
        assert!(binder.resolve(1).is_none());

        // Single-person natural co-occurrence across 3 turns establishes identity without manual commands.
        binder.observe_cooccurrence(1, "Erdinç", 1, 2_000);
        assert_eq!(binder.resolve(1).map(|(n, _, e)| (n, e)), Some(("Erdinç", false)));
        binder.observe_cooccurrence(1, "Erdinç", 1, 3_000);
        assert_eq!(binder.resolve(1).map(|(n, _, e)| (n, e)), Some(("Erdinç", false)));
        binder.observe_cooccurrence(1, "Erdinç", 1, 4_000);
        assert_eq!(binder.resolve(1).map(|(n, _, e)| (n, e)), Some(("Erdinç", true)));

        // Unseen person #2 remains unidentified (never confused with Erdinç).
        assert!(binder.resolve(2).is_none());
    }

    #[test]
    fn cross_modal_hebbian_deduplicates_split_views_of_same_peer() {
        let mut mem = VisualMemoryHnsw::new(100);
        let mut binder = CrossModalIdentityBinder::default();
        let v1 = unit_vec(70);
        // Moderately shifted view (~0.68 cosine: below 0.75 recall_threshold, above 0.55 merge gate)
        let v2 = blend_unit(&v1, &unit_vec(72), 0.52);

        let oid1 = match mem.recall_or_register(&v1, [0.0, 0.0, 1.0], 1_000) {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel"),
        };
        let oid2 = match mem.recall_or_register(&v2, [0.0, 0.0, 1.0], 2_000) {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel split view"),
        };
        assert_ne!(oid1, oid2);

        assert_eq!(
            binder.observe_cooccurrence_with_memory(oid1, "Erdinç", 1, 10_000, &mut mem),
            oid1
        );
        // Second turn sees split view oid2 -> merges into canonical oid1 instead of creating duplicate!
        assert_eq!(
            binder.observe_cooccurrence_with_memory(oid2, "Erdinç", 1, 20_000, &mut mem),
            oid1
        );
        assert_eq!(binder.links.len(), 1);
        assert_eq!(mem.get(oid1).unwrap().proto_count, 2);
        assert!(mem.get(oid2).is_none());
    }
}
