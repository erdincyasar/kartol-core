//! Hardware governor: deterministic `SafetyMachine` state machine producing
//! `metabolic_throttle` in `0.1..=1.0` from CPU/RAM/GPU limits. Fully
//! independent of serotonin and takes priority over every modulator path.

use crate::sensory::nvml_observer::GpuMetrics;

/// Deterministic safety state machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SafetyMachine {
    Healthy,
    Warning,
    Braked,
    Recovering,
}

/// Distinct cognitive priority classes for heavy sensory experts (calibrated separately
/// from raw `urgency_q8` so latent prediction error never falsely preempts active LLM decode).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionPriorityClass {
    /// Safety / TTC / newly arrived human / direct user visual query.
    SafetyOrNewHuman,
    /// Novel unlabeled object or elevated latent prediction error.
    NoveltyOrLatentSurprise,
    /// Routine background refresh or low-salience curiosity.
    RoutineRefresh,
}

/// Cognitive resource arbitration outcome for heavy sensory experts (zero heap).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExpertBudgetDecision {
    Allow,
    DeferWhileLlmBusy,
    CoalesceInflight,
    DenyPressure,
}

pub struct HardwareGovernor {
    pub state: SafetyMachine,
    pub metabolic_throttle: f32,
    /// Hard limits (fraction of capacity).
    pub cpu_limit: f32,
    pub ram_limit: f32,
    pub gpu_limit: f32,
    /// Warning band: fraction of the hard limit where Warning begins.
    pub warn_band: f32,
    /// Throttle recovery increment per update while Recovering.
    pub recovery_step: f32,
    /// GPU temperature thresholds (Celsius).
    pub gpu_temp_warn_c: u32,
    pub gpu_temp_brake_c: u32,
    /// Latest observed GPU free VRAM and temperature (if NVML is active).
    pub last_gpu_free_bytes: Option<u64>,
    pub last_gpu_temp_c: Option<u32>,
    /// When true (Regime B LLM loaded), static ~7.5 GB VRAM utilization is
    /// exempted while GPU temperature and host CPU/RAM remain strictly gated.
    pub regime_b_active: bool,
    /// When true, `set_regime_b_active(false)` is a no-op: the VRAM exemption
    /// stays open for the whole run. Used by the daemon when an external
    /// llama-server is shared via `--llm-endpoint`, so a completed LLM response
    /// cannot re-brake the core on shared VRAM. GPU temperature (>= brake
    /// threshold) and CPU/RAM limits keep gating exactly as before.
    pub regime_b_sticky: bool,
}

impl Default for HardwareGovernor {
    fn default() -> Self {
        HardwareGovernor {
            state: SafetyMachine::Healthy,
            metabolic_throttle: 1.0,
            cpu_limit: 0.90,
            ram_limit: 0.85,
            gpu_limit: 0.90,
            warn_band: 0.75,
            recovery_step: 0.05,
            gpu_temp_warn_c: 85,
            gpu_temp_brake_c: 92,
            last_gpu_free_bytes: None,
            last_gpu_temp_c: None,
            regime_b_active: false,
            regime_b_sticky: false,
        }
    }
}

impl HardwareGovernor {
    /// Mark whether Regime B (Qwen4 in VRAM) is currently active.
    /// With `regime_b_sticky` set, deactivation is ignored (exemption is
    /// permanent for the run); activation always applies.
    #[inline]
    pub fn set_regime_b_active(&mut self, active: bool) {
        if active || !self.regime_b_sticky {
            self.regime_b_active = active;
        }
    }

    /// Deterministic update from the current hardware loads (fractions).
    /// Serotonin is never consulted here.
    ///
    /// Phase 16 Step 1A: GPU thermal hysteresis — the thermal brake latches
    /// while the last observed GPU temperature stays at/above the brake
    /// threshold (and a hold applies while at/above the warn threshold), so a
    /// subsequent low CPU/RAM `update()` can no longer cancel the brake while
    /// the GPU is still overheating.
    pub fn update(&mut self, cpu: f32, ram: f32, gpu: f32) -> f32 {
        let over = |x: f32, lim: f32| x > lim;
        let warn = |x: f32, lim: f32| x > lim * self.warn_band;
        let eff_gpu = if self.regime_b_active { 0.0 } else { gpu };

        let gpu_thermal_brake = self
            .last_gpu_temp_c
            .is_some_and(|t| t >= self.gpu_temp_brake_c);
        let gpu_thermal_hold = self.state == SafetyMachine::Braked
            && self.last_gpu_temp_c.is_some_and(|t| t >= self.gpu_temp_warn_c);
        let gpu_thermal_warn = self
            .last_gpu_temp_c
            .is_some_and(|t| t >= self.gpu_temp_warn_c);

        if over(cpu, self.cpu_limit)
            || over(ram, self.ram_limit)
            || over(eff_gpu, self.gpu_limit)
            || gpu_thermal_brake
            || gpu_thermal_hold
        {
            self.state = SafetyMachine::Braked;
            self.metabolic_throttle = 0.1;
        } else {
            match self.state {
                SafetyMachine::Braked | SafetyMachine::Recovering => {
                    // Deterministic recovery: throttle climbs back stepwise.
                    self.state = SafetyMachine::Recovering;
                    self.metabolic_throttle =
                        (self.metabolic_throttle + self.recovery_step).min(1.0);
                    if self.metabolic_throttle >= 1.0 {
                        self.state = SafetyMachine::Healthy;
                    }
                }
                _ => {
                    if warn(cpu, self.cpu_limit)
                        || warn(ram, self.ram_limit)
                        || warn(eff_gpu, self.gpu_limit)
                        || gpu_thermal_warn
                    {
                        self.state = SafetyMachine::Warning;
                        self.metabolic_throttle = 0.7;
                    } else {
                        self.state = SafetyMachine::Healthy;
                        self.metabolic_throttle = 1.0;
                    }
                }
            }
        }
        self.metabolic_throttle.clamp(0.1, 1.0)
    }

    /// Update GPU telemetry from NVML (Boundary 1: never touches serotonin).
    pub fn update_gpu(&mut self, metrics: GpuMetrics) -> f32 {
        self.last_gpu_free_bytes = Some(metrics.free_bytes);
        self.last_gpu_temp_c = Some(metrics.temp_c);
        let gpu_util = if metrics.total_bytes > 0 {
            (metrics.used_bytes as f32 / metrics.total_bytes as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let eff_gpu_util = if self.regime_b_active { 0.0 } else { gpu_util };

        if metrics.temp_c >= self.gpu_temp_brake_c || eff_gpu_util > self.gpu_limit {
            self.state = SafetyMachine::Braked;
            self.metabolic_throttle = 0.1;
        } else if metrics.temp_c >= self.gpu_temp_warn_c
            || eff_gpu_util > self.gpu_limit * self.warn_band
        {
            if self.state != SafetyMachine::Braked {
                self.state = SafetyMachine::Warning;
                self.metabolic_throttle = self.metabolic_throttle.min(0.7);
            }
        }
        self.metabolic_throttle.clamp(0.1, 1.0)
    }

    /// Regime B admission gate: requires non-Braked governor, safe GPU
    /// temperature, and at least `min_free_vram_bytes` available (when GPU
    /// telemetry is present). When `regime_b_active` is already true (e.g. a
    /// shared external `llama-server` via `--llm-endpoint`), the free-VRAM
    /// check is skipped: the LLM's VRAM is already resident, so low free-VRAM
    /// readings must not re-block admission. The Braked and thermal gates
    /// always apply, even under the exemption.
    pub fn can_enter_regime_b(&self, min_free_vram_bytes: u64) -> bool {
        if self.state == SafetyMachine::Braked {
            return false;
        }
        if let Some(temp) = self.last_gpu_temp_c {
            if temp >= self.gpu_temp_brake_c {
                return false;
            }
        }
        if !self.regime_b_active {
            if let Some(free) = self.last_gpu_free_bytes {
                if free < min_free_vram_bytes {
                    return false;
                }
            }
        }
        true
    }

    /// Single-authority Cognitive Resource Arbiter gate for heavy sensory experts
    /// (YOLOX-S, DINOv2, YuNet+SFace, and future ASR/VLM). Zero-heap, serotonin-independent.
    ///
    /// - `SafetyMachine::Braked`: always denies heavy experts (dorsal perception continues).
    /// - `inflight_experts >= 1`: coalesces until current expert completes or times out.
    /// - `llm_busy == true`: defers `NoveltyOrLatentSurprise` and `RoutineRefresh` so Qwen4
    ///   decode/prefill is never starved; allows `SafetyOrNewHuman` only when urgency clears
    ///   the calibrated threshold (`critical_urgency_threshold`, default 210).
    pub fn evaluate_expert_budget(
        &self,
        llm_busy: bool,
        priority: AttentionPriorityClass,
        urgency_q8: u8,
        inflight_experts: u8,
        critical_urgency_threshold: u8,
    ) -> ExpertBudgetDecision {
        if self.state == SafetyMachine::Braked {
            return ExpertBudgetDecision::DenyPressure;
        }
        if inflight_experts >= 1 {
            return ExpertBudgetDecision::CoalesceInflight;
        }
        if llm_busy {
            match priority {
                AttentionPriorityClass::SafetyOrNewHuman
                    if urgency_q8 >= critical_urgency_threshold =>
                {
                    ExpertBudgetDecision::Allow
                }
                _ => ExpertBudgetDecision::DeferWhileLlmBusy,
            }
        } else {
            ExpertBudgetDecision::Allow
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HardwareGovernor, SafetyMachine};
    use crate::sensory::nvml_observer::GpuMetrics;

    fn gpu(total: u64, used: u64, temp: u32) -> GpuMetrics {
        GpuMetrics {
            total_bytes: total,
            used_bytes: used,
            free_bytes: total.saturating_sub(used),
            temp_c: temp,
        }
    }

    /// Phase 16 Step 1A: the GPU thermal brake must survive low CPU/RAM
    /// `update()` calls until the observed temperature cools below the warn
    /// threshold, then recover deterministically to Healthy.
    #[test]
    fn gpu_thermal_brake_survives_low_cpu_ram_update_until_cooled() {
        let mut gov = HardwareGovernor::default();
        let hot = gpu(8 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, 94);
        gov.update_gpu(hot);
        assert_eq!(gov.state, SafetyMachine::Braked, "94 C must brake");

        // Five low-load updates must NOT cancel the thermal brake.
        for _ in 0..5 {
            let throttle = gov.update(0.1, 0.1, 0.1);
            assert_eq!(gov.state, SafetyMachine::Braked);
            assert!((gov.metabolic_throttle - 0.1).abs() < f32::EPSILON);
            assert!((throttle - 0.1).abs() < f32::EPSILON);
        }

        // Cooled below the warn threshold: deterministic recovery to Healthy.
        let cool = gpu(8 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, 70);
        gov.update_gpu(cool);
        for _ in 0..40 {
            gov.update(0.1, 0.1, 0.1);
        }
        assert_eq!(gov.state, SafetyMachine::Healthy);
        assert!((gov.metabolic_throttle - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn low_free_vram_blocks_admission_when_regime_b_inactive() {
        let mut gov = HardwareGovernor::default();
        gov.last_gpu_free_bytes = Some(512 * 1024 * 1024);
        gov.last_gpu_temp_c = Some(60);
        assert!(!gov.can_enter_regime_b(4 * 1024 * 1024 * 1024));
    }

    #[test]
    fn low_free_vram_admitted_when_regime_b_active_shared_vram() {
        // Shared-VRAM exemption: with Regime B already active (external
        // llama-server), low free VRAM must not block admission; temperature
        // stays safe here.
        let mut gov = HardwareGovernor::default();
        gov.regime_b_active = true;
        gov.last_gpu_free_bytes = Some(512 * 1024 * 1024);
        gov.last_gpu_temp_c = Some(56);
        assert!(gov.can_enter_regime_b(4 * 1024 * 1024 * 1024));
    }

    #[test]
    fn thermal_gate_never_bypassed_by_vram_exemption() {
        // The thermal gate always applies, even with regime_b_active. The
        // brake threshold is configurable (default 92 C); pin it to 85 C and
        // verify a reading at the threshold blocks admission.
        let mut gov = HardwareGovernor::default();
        gov.regime_b_active = true;
        gov.gpu_temp_brake_c = 85;
        gov.last_gpu_temp_c = Some(85);
        gov.last_gpu_free_bytes = Some(16 * 1024 * 1024 * 1024);
        assert!(!gov.can_enter_regime_b(4 * 1024 * 1024 * 1024));
    }

    #[test]
    fn braked_state_blocks_admission_even_with_vram_exemption() {
        let mut gov = HardwareGovernor::default();
        gov.state = SafetyMachine::Braked;
        gov.regime_b_active = true;
        gov.last_gpu_free_bytes = Some(16 * 1024 * 1024 * 1024);
        assert!(!gov.can_enter_regime_b(4 * 1024 * 1024 * 1024));
    }
}