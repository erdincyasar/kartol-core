//! Phase 20 — Step 1B (`u-20-1-b`): Zero-heap `VisualEventEncoder` for `REGION_VISUAL` (`384..512`).
//!
//! Maps hardware-independent `KOBS/1` [`DorsalObservationPayload`] frames onto
//! the dedicated 128-neuron visual/proprioceptive band `[384, 512)` with zero
//! overlap against text/inotify (`0..64`), associative/DMN (`64..320`),
//! homeostatic (`320..352`), or action (`352..384`) bands.

use crate::arena::neuron_arena::{NeuronArena, REGION_VISUAL};
use crate::arena::synapse_slab::SynapseSlabAllocator;
use crate::cognition::global_workspace::GW_FEATURES;
use crate::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
use crate::sensory::vision_protocol::{
    AttentionRequestKind, AttentionRequestPayload, DorsalObservationPayload, EXPERT_MASK_DINOV2,
    MODALITY_VISION,
};

/// Start neuron ID for `REGION_VISUAL` (disjoint from `0..384`).
pub const VISUAL_NEURON_START: u32 = 384;
/// Exclusive end neuron ID for `REGION_VISUAL`.
pub const VISUAL_NEURON_END: u32 = 512;
/// Number of dedicated visual + proprioceptive neurons (`128`).
pub const VISUAL_NEURON_COUNT: usize = (VISUAL_NEURON_END - VISUAL_NEURON_START) as usize;

/// Sub-band offsets inside `[384, 512)`:
/// - `0..64`   (`384..448`): 8x8 retino-topic dorsal saliency / time-surface / dynamic motion
/// - `64..96`  (`448..480`): 32 TTC / ToF proximity sectors
/// - `96..128` (`480..512`): 12 signed ego-motion + 4 signed gaze + 16 proto-ROI/luma population
pub const VISUAL_GRID_LEN: usize = 64;
pub const VISUAL_TTC_OFFSET: usize = 64;
pub const VISUAL_PROPRIO_OFFSET: usize = 96;

/// Consecutive sustained frames required before emitting a top-down `AttentionRequest`.
pub const ATTENTION_SUSTAIN_FRAMES: u8 = 3;

/// Zero-heap visual event encoder and short-window attention persistence filter.
#[derive(Clone, Copy, Debug)]
pub struct VisualEventEncoder {
    /// Minimum normalized current (`0.0..=1.0`) to emit a spike into `EventQueue`.
    pub spike_threshold: f32,
    /// Minimum dorsal salience (`0.0..=1.0`) to count toward sustained attention.
    pub attention_salience_threshold: f32,
    /// Consecutive frames exceeding `attention_salience_threshold`.
    sustained_high_frames: u8,
    /// Last dominant 8x8 cell index (`0..64`) for spatial persistence.
    last_peak_cell: u8,
    /// Zero-heap 8x8 Inhibition-of-Return / habituation cooldown (frames remaining per cell).
    /// Suppresses repeated attention storms on a static object while keeping new regions instant.
    ior_cooldown: [u8; 64],
}

impl Default for VisualEventEncoder {
    fn default() -> Self {
        Self {
            spike_threshold: 0.20,
            attention_salience_threshold: 0.45,
            sustained_high_frames: 0,
            last_peak_cell: 0,
            ior_cooldown: [0u8; 64],
        }
    }
}

impl VisualEventEncoder {
    pub const fn new() -> Self {
        Self {
            spike_threshold: 0.20,
            attention_salience_threshold: 0.45,
            sustained_high_frames: 0,
            last_peak_cell: 0,
            ior_cooldown: [0u8; 64],
        }
    }

    /// Deterministically encode a `DorsalObservationPayload` into 128 normalized currents (`0.0..=1.0`).
    /// Strictly zero heap.
    pub fn encode_dorsal_currents(
        &self,
        obs: &DorsalObservationPayload,
        out: &mut [f32; VISUAL_NEURON_COUNT],
    ) {
        out.fill(0.0);

        // 0..64: 8x8 retino-topic dorsal saliency
        for (i, &q) in obs.grid_saliency_q8.iter().enumerate() {
            out[i] = f32::from(q) / 255.0;
        }

        // 64..96: 32 proximity / TTC / ToF sectors
        for (i, &q) in obs.ttc_tof_sectors_q8.iter().enumerate() {
            out[VISUAL_TTC_OFFSET + i] = f32::from(q) / 255.0;
        }

        // 96..108: 6-DoF ego-motion split into positive/negative half-wave rectified channels
        for (i, &q15) in obs.ego_motion_q15.iter().enumerate() {
            let v = (f32::from(q15) / 32767.0).clamp(-1.0, 1.0);
            out[VISUAL_PROPRIO_OFFSET + i * 2] = v.max(0.0);
            out[VISUAL_PROPRIO_OFFSET + i * 2 + 1] = (-v).max(0.0);
        }

        // 108..112: 2D gaze split into positive/negative channels
        for (i, &q15) in obs.gaze_norm_q15.iter().enumerate() {
            let v = (f32::from(q15) / 32767.0).clamp(-1.0, 1.0);
            out[VISUAL_PROPRIO_OFFSET + 12 + i * 2] = v.max(0.0);
            out[VISUAL_PROPRIO_OFFSET + 12 + i * 2 + 1] = (-v).max(0.0);
        }

        // 112..116: proto-object ROI center/size normalized
        for (i, &u) in obs.proto_roi_norm.iter().enumerate() {
            out[VISUAL_PROPRIO_OFFSET + 16 + i] = f32::from(u) / 65535.0;
        }

        // 116..120: proto-object confidence & luma summary
        let conf = f32::from(obs.proto_confidence) / 255.0;
        let luma = f32::from(obs.global_luma_mean) / 255.0;
        out[VISUAL_PROPRIO_OFFSET + 20] = conf;
        out[VISUAL_PROPRIO_OFFSET + 21] = luma;
        out[VISUAL_PROPRIO_OFFSET + 22] = (1.0 - luma).clamp(0.0, 1.0); // low-light indicator
        out[VISUAL_PROPRIO_OFFSET + 23] = self.compute_dorsal_salience(obs);
    }

    /// Enqueue threshold-crossing visual events into `EventQueue` on neuron IDs `[384, 512)`.
    /// Returns the number of spikes enqueued. Zero heap.
    pub fn enqueue_dorsal_spikes(
        &self,
        obs: &DorsalObservationPayload,
        now_us: u64,
        queue: &mut EventQueue,
    ) -> usize {
        let mut currents = [0.0f32; VISUAL_NEURON_COUNT];
        self.encode_dorsal_currents(obs, &mut currents);
        let mut count = 0usize;
        for (offset, &cur) in currents.iter().enumerate() {
            if cur >= self.spike_threshold {
                let neuron_id = VISUAL_NEURON_START + offset as u32;
                debug_assert!((VISUAL_NEURON_START..VISUAL_NEURON_END).contains(&neuron_id));
                let ev = Event {
                    t_us: now_us,
                    neuron: neuron_id,
                    drive: cur * 3.5,
                    class: EventClass::Telemetry,
                    source: EventSource::External,
                };
                let _ = queue.push(ev);
                count += 1;
            }
        }
        count
    }

    /// Scalar dorsal salience (`0.0..=1.0`) combining peak grid activity, mean activity, and proto confidence.
    pub fn compute_dorsal_salience(&self, obs: &DorsalObservationPayload) -> f32 {
        let mut peak = 0u8;
        let mut sum = 0u32;
        for &v in &obs.grid_saliency_q8 {
            if v > peak {
                peak = v;
            }
            sum += u32::from(v);
        }
        let peak_f = f32::from(peak) / 255.0;
        let mean_f = (sum as f32) / (64.0 * 255.0);
        let proto_f = f32::from(obs.proto_confidence) / 255.0;
        (0.55 * peak_f + 0.25 * proto_f + 0.20 * mean_f).clamp(0.0, 1.0)
    }

    /// Populate a `GlobalWorkspaceV2` 512D feature vector from dorsal currents (zero heap).
    pub fn fill_gw_visual_features(
        &self,
        obs: &DorsalObservationPayload,
        gw_features: &mut [f32; GW_FEATURES],
    ) {
        let mut currents = [0.0f32; VISUAL_NEURON_COUNT];
        self.encode_dorsal_currents(obs, &mut currents);
        // Project 128 visual channels cleanly into the upper 128 slots of the 512D GW vector
        // without clobbering the core 0..384 membrane-state band.
        for (i, &c) in currents.iter().enumerate() {
            gw_features[384 + i] = c;
        }
    }

    /// Short-window temporal persistence + 8x8 Inhibition-of-Return (IOR) habituation filter:
    /// suppresses single-frame flashes AND static-region request storms while keeping novel
    /// spatial regions immediate.
    pub fn maybe_emit_attention_request(
        &mut self,
        obs: &DorsalObservationPayload,
    ) -> Option<AttentionRequestPayload> {
        // Decay IOR habituation map every dorsal frame (zero heap).
        for c in &mut self.ior_cooldown {
            *c = c.saturating_sub(1);
        }

        let salience = self.compute_dorsal_salience(obs);
        if salience < self.attention_salience_threshold {
            self.sustained_high_frames = 0;
            return None;
        }

        // Find peak 8x8 cell.
        let mut peak_idx = 0usize;
        let mut peak_val = 0u8;
        for (i, &v) in obs.grid_saliency_q8.iter().enumerate() {
            if v > peak_val {
                peak_val = v;
                peak_idx = i;
            }
        }
        // Require genuine dorsal change/motion in the 8x8 time-surface (`peak_val >= 90`)
        // so static objects with high V2 proto_confidence (Exp 8) stay visible in WorldModel
        // WITHOUT continuously triggering heavy experts on an unchanging scene.
        if peak_val < 90 {
            self.sustained_high_frames = 0;
            return None;
        }
        // If this spatial cell is still habituated (IOR active), do not re-spam the same static spot.
        if self.ior_cooldown[peak_idx] > 0 {
            self.sustained_high_frames = 0;
            return None;
        }

        let px = (peak_idx % 8) as i32;
        let py = (peak_idx / 8) as i32;
        let lx = (self.last_peak_cell as usize % 8) as i32;
        let ly = (self.last_peak_cell as usize / 8) as i32;
        let near_prev = (px - lx).abs() <= 2 && (py - ly).abs() <= 2;

        if self.sustained_high_frames == 0 || near_prev {
            self.sustained_high_frames = self.sustained_high_frames.saturating_add(1);
        } else {
            self.sustained_high_frames = 1;
        }
        self.last_peak_cell = peak_idx as u8;

        if self.sustained_high_frames >= ATTENTION_SUSTAIN_FRAMES {
            // Reset frame counter ONLY — do NOT commit 8x8 IOR yet!
            // Caller must invoke `commit_attention_ior(req.roi_norm)` only after
            // `HardwareGovernor` admits the request AND `send_attention_request()` succeeds.
            self.sustained_high_frames = 0;
            let roi = if obs.proto_roi_norm[2] > 0 && obs.proto_roi_norm[3] > 0 {
                obs.proto_roi_norm
            } else {
                let cell_w = 65535u16 / 8;
                let u = ((px as u16).saturating_mul(cell_w)).saturating_sub(cell_w / 4);
                let v = ((py as u16).saturating_mul(cell_w)).saturating_sub(cell_w / 4);
                [u, v, cell_w.saturating_mul(2), cell_w.saturating_mul(2)]
            };
            Some(AttentionRequestPayload {
                frame_id: obs.frame_id,
                roi_norm: roi,
                urgency_q8: (salience * 255.0).clamp(0.0, 255.0) as u8,
                request_kind: AttentionRequestKind::FovealEncode,
                expert_mask: EXPERT_MASK_DINOV2,
                modality_id: MODALITY_VISION,
                request_id: 0,
            })
        } else {
            None
        }
    }

    /// Commit 8x8 Inhibition-of-Return (~10 s at 15 FPS) on the attended ROI and its
    /// immediate neighbors ONLY after an `AttentionRequest` was actually admitted and sent.
    pub fn commit_attention_ior(&mut self, roi_norm: [u16; 4]) {
        let cx = ((u32::from(roi_norm[0]) + u32::from(roi_norm[2]) / 2) * 8 / 65536).min(7) as i32;
        let cy = ((u32::from(roi_norm[1]) + u32::from(roi_norm[3]) / 2) * 8 / 65536).min(7) as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let nx = cx + dx;
                let ny = cy + dy;
                if (0..8).contains(&nx) && (0..8).contains(&ny) {
                    let idx = (ny as usize) * 8 + (nx as usize);
                    self.ior_cooldown[idx] = self.ior_cooldown[idx].max(150);
                }
            }
        }
    }
}

/// Strictly clear an active inflight `AttentionRequest` ONLY when `resp_request_id`
/// is non-zero and matches the active `request_id` exactly. Uncorrelated legacy (`0`)
/// or stale delayed responses never clear a newer inflight request.
#[inline]
pub fn clear_inflight_if_matched(
    inflight: &mut Option<(u32, u64)>,
    resp_request_id: u32,
) -> bool {
    if let Some((active_rid, _)) = *inflight {
        if resp_request_id != 0 && resp_request_id == active_rid {
            *inflight = None;
            return true;
        }
    }
    false
}

/// Ensure the `384..512` `REGION_VISUAL` neuron band exists in `arena` and has
/// deterministic sparse projections into `REGION_ASSOCIATIVE` (`80..320`).
/// Safe to call both on fresh startup and after loading a legacy 384-neuron `KRTLCHK6`.
pub fn ensure_visual_neuron_band(arena: &mut NeuronArena, slabs: &mut SynapseSlabAllocator) -> usize {
    let mut spawned = 0usize;
    while arena.active_count() < VISUAL_NEURON_END as usize {
        if let Some(id) = arena.spawn_neuron(REGION_VISUAL, true, false) {
            spawned += 1;
            // Connect each new visual neuron sparsely into the associative band (80..320).
            if id >= VISUAL_NEURON_START {
                let rel = id - VISUAL_NEURON_START;
                for k in 0..2u32 {
                    let dst = 80 + ((rel * 13 + k * 59) % 240);
                    let _ = slabs.rewire_synapses(id, dst, 1.6, 2_000);
                }
            }
        } else {
            break;
        }
    }
    spawned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_neuron_band_disjoint_from_text_and_action() {
        let enc = VisualEventEncoder::new();
        let mut obs = DorsalObservationPayload {
            proto_confidence: 200,
            global_luma_mean: 120,
            ego_motion_q15: [16000, -16000, 8000, 0, 0, 0],
            gaze_norm_q15: [12000, -12000],
            proto_roi_norm: [10000, 20000, 15000, 15000],
            ..DorsalObservationPayload::default()
        };
        obs.grid_saliency_q8[10] = 240;
        obs.ttc_tof_sectors_q8[5] = 220;

        let mut q = EventQueue::new(512);
        let n = enc.enqueue_dorsal_spikes(&obs, 1_000, &mut q);
        assert!(n > 0);

        let mut popped = 0usize;
        while let Some(ev) = q.pop() {
            assert!(
                (VISUAL_NEURON_START..VISUAL_NEURON_END).contains(&ev.neuron),
                "visual neuron {} leaked outside [384, 512)",
                ev.neuron
            );
            popped += 1;
        }
        assert_eq!(popped, n);
    }

    #[test]
    fn visual_encoder_sustained_salience_emits_attention_request() {
        let mut enc = VisualEventEncoder::new();
        let mut obs = DorsalObservationPayload {
            frame_id: 1,
            proto_confidence: 220,
            proto_roi_norm: [12000, 14000, 8000, 9000],
            ..DorsalObservationPayload::default()
        };
        obs.grid_saliency_q8[27] = 230;

        // Single-frame flash must NOT emit immediately.
        assert!(enc.maybe_emit_attention_request(&obs).is_none());

        // Drop back to quiet resets persistence.
        let quiet = DorsalObservationPayload::default();
        assert!(enc.maybe_emit_attention_request(&quiet).is_none());

        // 3 consecutive high-salience frames emit FovealEncode with matching ROI.
        assert!(enc.maybe_emit_attention_request(&obs).is_none());
        obs.frame_id = 2;
        assert!(enc.maybe_emit_attention_request(&obs).is_none());
        obs.frame_id = 3;
        let req = enc
            .maybe_emit_attention_request(&obs)
            .expect("3rd sustained frame must emit AttentionRequest");
        assert_eq!(req.frame_id, 3);
        assert_eq!(req.roi_norm, [12000, 14000, 8000, 9000]);
        assert_eq!(req.request_kind, AttentionRequestKind::FovealEncode);
    }
}
