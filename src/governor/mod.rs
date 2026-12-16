//! Hardware governor: deterministic `SafetyMachine` state machine producing
//! `metabolic_throttle` in `0.1..=1.0` from CPU/RAM/GPU limits. Fully
//! independent of serotonin and takes priority over every modulator path.

/// Deterministic safety state machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SafetyMachine {
    Healthy,
    Warning,
    Braked,
    Recovering,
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
        }
    }
}

impl HardwareGovernor {
    /// Deterministic update from the current hardware loads (fractions).
    /// Serotonin is never consulted here.
    pub fn update(&mut self, cpu: f32, ram: f32, gpu: f32) -> f32 {
        let over = |x: f32, lim: f32| x > lim;
        let warn = |x: f32, lim: f32| x > lim * self.warn_band;

        if over(cpu, self.cpu_limit) || over(ram, self.ram_limit) || over(gpu, self.gpu_limit) {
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
                        || warn(gpu, self.gpu_limit)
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
}