//! Zero-heap, probabilistic live `SelfModel` (Phase 18 Step 2C).
//!
//! Replaces a static system prompt with a continuously updated self-model:
//!
//! - **`CAPABILITY_SLOTS = 64` `CapabilityState`s** — confidence-weighted
//!   Beta distributions `Beta(α, β)` with expected success
//!   `E[p] = α / (α + β)` and Beta standard deviation as uncertainty.
//! - **`GOAL_SLOTS = 64` `GoalState`s** — `active`, `priority`,
//!   `expected_value`, `uncertainty`, `progress`, `persistence`,
//!   `capability_idx`.
//! - **`ResourceState`** — read-only instantaneous snapshot from
//!   `HardwareGovernor` telemetry (`cpu_load`, `ram_load`,
//!   `metabolic_throttle`, `qwen_available`). Boundary 1 preserved: it
//!   never writes to (or reads from) serotonin.
//! - **`UncertaintyState`** — epistemic uncertainty, aleatoric noise and a
//!   5-bin `SelfModel` ECE calibration tracker (`MODEL_ECE_BINS = 5`).
//! - **Wireheading lock** — [`SelfModel::observe_capability`] only applies
//!   the `α`/`β` update when `externally_verified` is `true`; without
//!   external verification confidence can never grow (only the
//!   `unverified_claims` counter increments).
//!
//! **Zero heap & `Copy`.** Every field is a fixed-size array
//! (`[CapabilityState; 64]`, `[GoalState; 64]`, …); the hot loop performs
//! zero heap allocations. Soft forgetting scales `α`/`β` by `0.95` once
//! their sum exceeds `200.0` (floor `1.0` preserved).
//!
//! Naming invariant: no self-prefixed constants anywhere in `src/` — the
//! fixed names are `CAPABILITY_SLOTS`, `GOAL_SLOTS`, `MODEL_ECE_BINS`.

/// Number of Beta-distributed capability slots.
pub const CAPABILITY_SLOTS: usize = 64;
/// Number of goal slots.
pub const GOAL_SLOTS: usize = 64;
/// Number of calibration bins for the self-model ECE tracker.
pub const MODEL_ECE_BINS: usize = 5;

/// Magic header of the little-endian binary codec.
const SM_BINARY_MAGIC: &[u8; 8] = b"KRTLSM01";
/// Soft-forgetting trigger: once `α + β` exceeds this, both decay by 0.95.
const SOFT_FORGET_SUM: f32 = 200.0;
/// Soft-forgetting decay factor.
const SOFT_FORGET_SCALE: f32 = 0.95;
/// Per-slot `α`/`β` floor preserved through soft forgetting.
const BETA_FLOOR: f32 = 1.0;

/// Confidence-weighted Beta capability posterior for one skill slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapabilityState {
    /// Beta `α` parameter (success mass).
    pub alpha: f32,
    /// Beta `β` parameter (failure mass).
    pub beta: f32,
    /// Number of externally verified observations applied.
    pub observations: u32,
    /// Wireheading-guard counter: unverified success claims seen (never
    /// applied to `α`/`β`).
    pub unverified_claims: u32,
}

impl Default for CapabilityState {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            observations: 0,
            unverified_claims: 0,
        }
    }
}

impl CapabilityState {
    /// Expected success `E[p] = α / (α + β)`.
    pub fn expected_success(&self) -> f32 {
        self.alpha / (self.alpha + self.beta)
    }

    /// Beta standard deviation
    /// `sqrt(αβ / ((α+β)² (α+β+1)))` as the uncertainty measure.
    pub fn uncertainty(&self) -> f32 {
        let a = self.alpha;
        let b = self.beta;
        let sum = a + b;
        (a * b / (sum * sum * (sum + 1.0))).sqrt()
    }
}

/// Lifecycle state of one goal slot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GoalState {
    /// Whether the goal is currently active.
    pub active: bool,
    /// Goal priority in `0.0..=1.0`.
    pub priority: f32,
    /// Expected value of pursuing the goal.
    pub expected_value: f32,
    /// Current uncertainty about the goal's feasibility.
    pub uncertainty: f32,
    /// Progress in `0.0..=1.0`.
    pub progress: f32,
    /// Persistence weight controlling how long the goal is retained.
    pub persistence: f32,
    /// Capability slot this goal is delegated to.
    pub capability_idx: usize,
}

/// Read-only instantaneous resource snapshot from `HardwareGovernor`
/// telemetry. Boundary 1: purely observational — never touches serotonin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResourceState {
    /// CPU load fraction in `0.0..=1.0`.
    pub cpu_load: f32,
    /// RAM load fraction in `0.0..=1.0`.
    pub ram_load: f32,
    /// Metabolic throttle fraction in `0.0..=1.0`.
    pub metabolic_throttle: f32,
    /// Whether the Qwen endpoint is currently available.
    pub qwen_available: bool,
}

/// Epistemic / aleatoric uncertainty plus the 5-bin calibration tracker.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UncertaintyState {
    /// Epistemic (model) uncertainty in `0.0..=1.0`.
    pub epistemic: f32,
    /// Aleatoric (observation noise) level in `0.0..=1.0`.
    pub aleatoric: f32,
    /// Per-bin observation counts.
    pub bin_counts: [u32; MODEL_ECE_BINS],
    /// Per-bin sum of observed confidences.
    pub bin_conf_sum: [f32; MODEL_ECE_BINS],
    /// Per-bin sum of binary outcomes.
    pub bin_outcome_sum: [f32; MODEL_ECE_BINS],
    /// Total externally verified observations recorded.
    pub total_observations: u32,
}

/// Live zero-heap self-model: 64 Beta capabilities, 64 goals, resource
/// snapshot and calibration/uncertainty state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfModel {
    /// Beta capability posteriors, one per skill slot.
    pub capabilities: [CapabilityState; CAPABILITY_SLOTS],
    /// Goal slots.
    pub goals: [GoalState; GOAL_SLOTS],
    /// Read-only resource snapshot.
    pub resources: ResourceState,
    /// Uncertainty + calibration tracker.
    pub uncertainty: UncertaintyState,
}

impl Default for SelfModel {
    fn default() -> Self {
        Self {
            capabilities: core::array::from_fn(|_| CapabilityState::default()),
            goals: core::array::from_fn(|_| GoalState::default()),
            resources: ResourceState::default(),
            uncertainty: UncertaintyState::default(),
        }
    }
}

/// Append a little-endian `f32` to `out`.
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Append a little-endian `u32` to `out`.
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Read a little-endian `f32` at `*cur`, advancing `*cur`.
fn read_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, &'static str> {
    if cur.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("truncated SelfModel buffer (f32)");
    }
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[*cur..*cur + 4]);
    *cur += 4;
    Ok(f32::from_le_bytes(buf))
}

/// Read a little-endian `u32` at `*cur`, advancing `*cur`.
fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, &'static str> {
    if cur.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("truncated SelfModel buffer (u32)");
    }
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[*cur..*cur + 4]);
    *cur += 4;
    Ok(u32::from_le_bytes(buf))
}

/// Read a `u8` at `*cur`, advancing `*cur`.
fn read_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, &'static str> {
    if *cur >= bytes.len() {
        return Err("truncated SelfModel buffer (u8)");
    }
    let v = bytes[*cur];
    *cur += 1;
    Ok(v)
}

impl SelfModel {
    /// Apply one externally verified (or unverified) capability observation.
    ///
    /// **Wireheading lock:** the `α`/`β` update (and the ECE record) only
    /// happens when `externally_verified` is `true`. Unverified claims only
    /// increment `unverified_claims` — confidence can never grow without
    /// external verification. Verified updates use `w = weight.clamp(0.05,
    /// 1.0)`: success → `α += w`, failure → `β += w`, and the pre-update
    /// `expected_success()` is recorded into the 5-bin ECE tracker against
    /// the binary outcome. Soft forgetting scales both parameters by `0.95`
    /// once `α + β > 200.0` (floor `1.0` preserved).
    pub fn observe_capability(
        &mut self,
        slot: usize,
        success: bool,
        weight: f32,
        externally_verified: bool,
    ) {
        // Compute ECE before mutable borrow to avoid borrow checker conflict
        let ece = self.calibration_ece();
        
        let Some(cap) = self.capabilities.get_mut(slot) else {
            return;
        };
        if !externally_verified {
            cap.unverified_claims += 1;
            return;
        }
        let w = weight.clamp(0.05, 1.0);
        let observed_conf = cap.expected_success();
        if success {
            cap.alpha += w;
        } else {
            cap.beta += w;
        }
        cap.observations += 1;
        // 5-bin ECE record: (observed_conf, outcome).
        let bin = ((observed_conf * MODEL_ECE_BINS as f32) as usize).min(MODEL_ECE_BINS - 1);
        let u = &mut self.uncertainty;
        u.bin_counts[bin] += 1;
        u.bin_conf_sum[bin] += observed_conf;
        u.bin_outcome_sum[bin] += if success { 1.0 } else { 0.0 };
        u.total_observations += 1;
        
        // Adaptive soft forgetting for non-stationarity (Boundary 1 compliant).
        // Volatility computed from SelfModel's own cognitive surprise, NOT HardwareGovernor.
        let outcome = if success { 1.0 } else { 0.0 };
        
        // Compute surprise and forget_scale before using cap mutably
        let surprise = ((outcome - observed_conf).abs() + 0.5 * ece).clamp(0.0, 1.0);
        let forget_scale = (SOFT_FORGET_SCALE - 0.15 * surprise).clamp(0.75, SOFT_FORGET_SCALE);
        
        // Trigger on sum threshold OR regime change (high surprise with moderate evidence)
        let current_sum = cap.alpha + cap.beta;
        let regime_change = surprise >= 0.55 && current_sum > 20.0;
        
        if current_sum > SOFT_FORGET_SUM || regime_change {
            cap.alpha = (cap.alpha * forget_scale).max(BETA_FLOOR);
            cap.beta = (cap.beta * forget_scale).max(BETA_FLOOR);
        }
    }

    /// Insert or replace the goal stored at `slot`.
    pub fn upsert_goal(&mut self, slot: usize, goal: GoalState) {
        if let Some(dst) = self.goals.get_mut(slot) {
            *dst = goal;
        }
    }

    /// Advance a goal's progress (clamped to `0.0..=1.0`) and refresh its
    /// uncertainty estimate.
    pub fn update_goal_progress(&mut self, slot: usize, delta_progress: f32, new_uncertainty: f32) {
        if let Some(goal) = self.goals.get_mut(slot) {
            goal.progress = (goal.progress + delta_progress).clamp(0.0, 1.0);
            goal.uncertainty = new_uncertainty;
        }
    }

    /// Sync the read-only resource snapshot from `HardwareGovernor`
    /// telemetry. All fractions are clamped to `0.0..=1.0` (Boundary 1:
    /// purely observational, never touches serotonin).
    pub fn sync_resources(
        &mut self,
        cpu: f32,
        ram: f32,
        metabolic_throttle: f32,
        qwen_available: bool,
    ) {
        self.resources.cpu_load = cpu.clamp(0.0, 1.0);
        self.resources.ram_load = ram.clamp(0.0, 1.0);
        self.resources.metabolic_throttle = metabolic_throttle.clamp(0.0, 1.0);
        self.resources.qwen_available = qwen_available;
    }

    /// Count-weighted expected calibration error over the 5 bins
    /// (`Σ (n_b / N) · |mean_conf_b − mean_outcome_b|`); `0.0` when no
    /// verified observations have been recorded.
    pub fn calibration_ece(&self) -> f32 {
        let total = self.uncertainty.total_observations;
        if total == 0 {
            return 0.0;
        }
        let mut ece = 0.0f32;
        for b in 0..MODEL_ECE_BINS {
            let n = self.uncertainty.bin_counts[b];
            if n == 0 {
                continue;
            }
            let mean_conf = self.uncertainty.bin_conf_sum[b] / n as f32;
            let mean_outcome = self.uncertainty.bin_outcome_sum[b] / n as f32;
            ece += (n as f32 / total as f32) * (mean_conf - mean_outcome).abs();
        }
        ece
    }

    /// Serialize the full state (magic `KRTLSM01` + fixed-order
    /// little-endian fields) by appending to `out`.
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(SM_BINARY_MAGIC);
        for cap in self.capabilities.iter() {
            write_f32(out, cap.alpha);
            write_f32(out, cap.beta);
            write_u32(out, cap.observations);
            write_u32(out, cap.unverified_claims);
        }
        for goal in self.goals.iter() {
            out.push(u8::from(goal.active));
            write_f32(out, goal.priority);
            write_f32(out, goal.expected_value);
            write_f32(out, goal.uncertainty);
            write_f32(out, goal.progress);
            write_f32(out, goal.persistence);
            write_u32(out, goal.capability_idx as u32);
        }
        write_f32(out, self.resources.cpu_load);
        write_f32(out, self.resources.ram_load);
        write_f32(out, self.resources.metabolic_throttle);
        out.push(u8::from(self.resources.qwen_available));
        write_f32(out, self.uncertainty.epistemic);
        write_f32(out, self.uncertainty.aleatoric);
        for &count in self.uncertainty.bin_counts.iter() {
            write_u32(out, count);
        }
        for &conf in self.uncertainty.bin_conf_sum.iter() {
            write_f32(out, conf);
        }
        for &outcome in self.uncertainty.bin_outcome_sum.iter() {
            write_f32(out, outcome);
        }
        write_u32(out, self.uncertainty.total_observations);
    }

    /// Deserialize state produced by [`SelfModel::encode_binary`], reading
    /// from `bytes` starting at `*cur` and advancing `*cur` past the
    /// consumed record. Returns `Err` on a bad magic header or truncation.
    pub fn decode_binary(bytes: &[u8], cur: &mut usize) -> Result<Self, &'static str> {
        if bytes.len() < *cur + SM_BINARY_MAGIC.len()
            || &bytes[*cur..*cur + SM_BINARY_MAGIC.len()] != SM_BINARY_MAGIC
        {
            return Err("invalid SelfModel binary magic header");
        }
        *cur += SM_BINARY_MAGIC.len();
        let mut capabilities = [CapabilityState::default(); CAPABILITY_SLOTS];
        for cap in capabilities.iter_mut() {
            cap.alpha = read_f32(bytes, cur)?;
            cap.beta = read_f32(bytes, cur)?;
            cap.observations = read_u32(bytes, cur)?;
            cap.unverified_claims = read_u32(bytes, cur)?;
        }
        let mut goals = [GoalState::default(); GOAL_SLOTS];
        for goal in goals.iter_mut() {
            goal.active = read_u8(bytes, cur)? != 0;
            goal.priority = read_f32(bytes, cur)?;
            goal.expected_value = read_f32(bytes, cur)?;
            goal.uncertainty = read_f32(bytes, cur)?;
            goal.progress = read_f32(bytes, cur)?;
            goal.persistence = read_f32(bytes, cur)?;
            goal.capability_idx = read_u32(bytes, cur)? as usize;
        }
        let resources = ResourceState {
            cpu_load: read_f32(bytes, cur)?,
            ram_load: read_f32(bytes, cur)?,
            metabolic_throttle: read_f32(bytes, cur)?,
            qwen_available: read_u8(bytes, cur)? != 0,
        };
        let mut uncertainty = UncertaintyState {
            epistemic: read_f32(bytes, cur)?,
            aleatoric: read_f32(bytes, cur)?,
            ..Default::default()
        };
        for bin in uncertainty.bin_counts.iter_mut() {
            *bin = read_u32(bytes, cur)?;
        }
        for bin in uncertainty.bin_conf_sum.iter_mut() {
            *bin = read_f32(bytes, cur)?;
        }
        for bin in uncertainty.bin_outcome_sum.iter_mut() {
            *bin = read_f32(bytes, cur)?;
        }
        uncertainty.total_observations = read_u32(bytes, cur)?;
        Ok(Self {
            capabilities,
            goals,
            resources,
            uncertainty,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_capability_converges_and_blocks_unverified_wireheading() {
        let mut sm = SelfModel::default();
        // 20 externally verified successes on slot 3: α = 1 + 20 = 21,
        // β = 1 → E[p] = 21/22 ≈ 0.9545 > 0.85.
        for _ in 0..20 {
            sm.observe_capability(3, true, 1.0, true);
        }
        let conf = sm.capabilities[3].expected_success();
        println!("slot3 expected_success={conf:.4}");
        assert!(conf > 0.85, "20 verified successes must push E[p] > 0.85");

        // Wireheading lock: 50 unverified successes must NOT move E[p].
        let before = sm.capabilities[5].expected_success();
        assert_eq!(before, 0.5);
        for _ in 0..50 {
            sm.observe_capability(5, true, 1.0, false);
        }
        assert_eq!(
            sm.capabilities[5].expected_success(),
            before,
            "unverified claims must never raise confidence"
        );
        assert_eq!(sm.capabilities[5].unverified_claims, 50);
        assert_eq!(sm.capabilities[5].observations, 0);
        // Out-of-range slots are ignored, not panics.
        sm.observe_capability(CAPABILITY_SLOTS, true, 1.0, true);
        sm.observe_capability(usize::MAX, false, 1.0, false);
    }

    #[test]
    fn goal_64_slots_lifecycle_and_resource_snapshot() {
        let mut sm = SelfModel::default();
        for slot in 0..GOAL_SLOTS {
            sm.upsert_goal(
                slot,
                GoalState {
                    active: true,
                    priority: slot as f32 / GOAL_SLOTS as f32,
                    expected_value: 0.5,
                    uncertainty: 0.2,
                    progress: 0.0,
                    persistence: 0.8,
                    capability_idx: slot % CAPABILITY_SLOTS,
                },
            );
        }
        assert_eq!(sm.goals[63].priority, 63.0 / 64.0);
        sm.update_goal_progress(0, 0.3, 0.25);
        assert_eq!(sm.goals[0].progress, 0.3);
        assert_eq!(sm.goals[0].uncertainty, 0.25);
        // Progress clamps to 1.0 on overshoot.
        sm.update_goal_progress(0, 5.0, 0.1);
        assert_eq!(sm.goals[0].progress, 1.0);
        assert_eq!(sm.goals[0].uncertainty, 0.1);
        // Resource snapshot clamps to 0.0..=1.0 (Boundary 1: read-only).
        sm.sync_resources(1.7, -0.3, 2.0, true);
        assert_eq!(sm.resources.cpu_load, 1.0);
        assert_eq!(sm.resources.ram_load, 0.0);
        assert_eq!(sm.resources.metabolic_throttle, 1.0);
        assert!(sm.resources.qwen_available);
        sm.sync_resources(0.4, 0.6, 0.2, false);
        assert!(!sm.resources.qwen_available);
    }

    #[test]
    fn self_model_ece_below_0_10_when_calibrated_and_binary_roundtrip() {
        let mut sm = SelfModel::default();
        // 100 deterministic calibrated observations spread over 5 slots:
        // each outcome is drawn (deterministic xorshift32) with probability
        // equal to the slot's current expected_success(), so per-bin mean
        // outcome tracks mean confidence.
        let mut rng: u32 = 3496;
        for i in 0..100u32 {
            let slot = (i % 5) as usize;
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let draw = (rng >> 8) % 1000;
            let conf = sm.capabilities[slot].expected_success();
            let success = (draw as f32 / 1000.0) < conf;
            sm.observe_capability(slot, success, 0.5, true);
        }
        let ece = sm.calibration_ece();
        println!("calibration_ece={ece:.4} total={}", sm.uncertainty.total_observations);
        assert!(
            ece <= 0.10,
            "calibrated stream must keep ECE <= 0.10 (got {ece:.4})"
        );

        // Bit-exact binary roundtrip.
        let mut buf = Vec::new();
        sm.encode_binary(&mut buf);
        let mut cur = 0usize;
        let decoded = SelfModel::decode_binary(&buf, &mut cur).expect("full buffer decodes");
        assert_eq!(decoded, sm, "decoded state must equal the original");
        assert_eq!(cur, buf.len(), "decoder consumed the full buffer");
        let mut rebuf = Vec::new();
        decoded.encode_binary(&mut rebuf);
        assert_eq!(rebuf, buf, "re-encode must be bit-exact");
        // Truncated buffer must fail.
        let mut short = 0usize;
        assert!(SelfModel::decode_binary(&buf[..buf.len() - 1], &mut short).is_err());
    }

    #[test]
    fn adaptive_forgetting_accelerates_on_regime_change_without_governor() {
        let mut sm = SelfModel::default();
        // Build strong confidence (30 verified successes -> alpha = 31, beta = 1).
        for _ in 0..30 {
            sm.observe_capability(0, true, 1.0, true);
        }
        let sum_before = sm.capabilities[0].alpha + sm.capabilities[0].beta;
        assert!(sum_before > 30.0);
        // Sudden regime-change failure triggers adaptive discounting (surprise > 0.9).
        sm.observe_capability(0, false, 1.0, true);
        let sum_after = sm.capabilities[0].alpha + sm.capabilities[0].beta;
        assert!(
            sum_after < sum_before,
            "regime change must discount old Beta mass ({sum_before} -> {sum_after})"
        );
        assert!(sm.capabilities[0].alpha >= BETA_FLOOR);
        assert!(sm.capabilities[0].beta >= BETA_FLOOR);
    }
}