//! Regime A <-> Regime B lifecycle manager for child-process VRAM isolation.
//!
//! Guarantees that `kartol-gpu-worker` exits cleanly (`SIGTERM` + `wait`,
//! fallback `SIGKILL` + `wait`) before Regime B (`llama.cpp` / `Qwen4-35B-A3B`)
//! is admitted by `HardwareGovernor::can_enter_regime_b`.

use std::fmt;
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::governor::{HardwareGovernor, SafetyMachine};
use crate::sensory::nvml_observer::NvmlObserver;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegimeState {
    RegimeAOffline,
    TransitioningToB,
    RegimeBLlmActive,
    TransitioningToA,
}

#[derive(Debug)]
pub enum RegimeError {
    SpawnFailed(io::Error),
    WorkerNotReady,
    WorkerWaitFailed(io::Error),
    InsufficientVram { free_bytes: u64, required_bytes: u64 },
    GovernorBraked,
}

impl fmt::Display for RegimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegimeError::SpawnFailed(e) => write!(f, "failed to spawn gpu worker: {}", e),
            RegimeError::WorkerNotReady => write!(f, "gpu worker exited before READY"),
            RegimeError::WorkerWaitFailed(e) => write!(f, "failed waiting for gpu worker: {}", e),
            RegimeError::InsufficientVram {
                free_bytes,
                required_bytes,
            } => write!(
                f,
                "insufficient free VRAM ({} MiB < {} MiB required)",
                free_bytes / (1024 * 1024),
                required_bytes / (1024 * 1024)
            ),
            RegimeError::GovernorBraked => write!(f, "HardwareGovernor is Braked; Regime B denied"),
        }
    }
}

impl std::error::Error for RegimeError {}

/// Zero-heap exponential backoff gate for Regime B LLM submissions.
///
/// Applied only at the `LlmOrgan` submit gate (transport/regime layer): when
/// `llama-server` is offline, loading (503), or erroring, the daemon skips the
/// summon instead of hammering a dead port every tick, keeping the SNN hot
/// loop at `< 1 ms` latency. Delays progress `base -> 2*base -> 4*base ...`
/// capped at `max_delay_us` (overflow-safe `saturating_mul`).
#[derive(Clone, Copy, Debug)]
pub struct LlmBackoff {
    pub consecutive_failures: u32,
    pub next_allowed_us: u64,
    pub base_delay_us: u64,
    pub max_delay_us: u64,
}

impl LlmBackoff {
    /// Defaults: 2 s base delay, 60 s ceiling.
    pub fn new(base_delay_us: u64, max_delay_us: u64) -> Self {
        LlmBackoff {
            consecutive_failures: 0,
            next_allowed_us: 0,
            base_delay_us,
            max_delay_us,
        }
    }

    /// True when the LLM submit gate is open at `now_us`.
    #[inline]
    pub fn can_attempt(&self, now_us: u64) -> bool {
        now_us >= self.next_allowed_us
    }

    /// Record a connection/HTTP failure: double the delay, capped at the ceiling.
    pub fn record_failure(&mut self, now_us: u64) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let factor = 1u64 << (self.consecutive_failures - 1).min(32);
        let delay = self.base_delay_us.saturating_mul(factor).min(self.max_delay_us);
        self.next_allowed_us = now_us.saturating_add(delay);
    }

    /// Record a successful session: reset the gate immediately.
    #[inline]
    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
        self.next_allowed_us = 0;
    }
}

/// Manages the isolated `kartol-gpu-worker` child process and Regime A/B transitions.
pub struct RegimeManager {
    pub state: RegimeState,
    worker: Option<Child>,
}

impl Default for RegimeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl RegimeManager {
    pub fn new() -> Self {
        RegimeManager {
            state: RegimeState::RegimeAOffline,
            worker: None,
        }
    }

    pub fn has_active_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// Spawn `kartol-gpu-worker` in Regime A and wait for its `"READY"` handshake.
    pub fn start_gpu_worker(
        &mut self,
        worker_bin: &Path,
        probe_cuda: bool,
        checkpoint: Option<&Path>,
    ) -> Result<(), RegimeError> {
        self.stop_worker_if_running()?;

        let mut cmd = Command::new(worker_bin);
        cmd.arg("--hold-until-signal");
        if probe_cuda {
            cmd.arg("--probe-cuda");
        }
        if let Some(chk) = checkpoint {
            cmd.arg("--checkpoint").arg(chk);
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());

        let mut child = cmd.spawn().map_err(RegimeError::SpawnFailed)?;
        let stdout = child.stdout.take().ok_or(RegimeError::WorkerNotReady)?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|_| RegimeError::WorkerNotReady)?;
        if n == 0 || line.trim() != "READY" {
            let _ = child.kill();
            let _ = child.wait();
            return Err(RegimeError::WorkerNotReady);
        }

        self.worker = Some(child);
        self.state = RegimeState::RegimeAOffline;
        Ok(())
    }

    /// Deterministically terminate `kartol-gpu-worker` (zero zombies), re-sample
    /// NVML VRAM, and gate Regime B admission via `HardwareGovernor`.
    pub fn transition_to_regime_b(
        &mut self,
        governor: &mut HardwareGovernor,
        nvml: Option<&NvmlObserver>,
        min_free_vram_bytes: u64,
    ) -> Result<(), RegimeError> {
        self.state = RegimeState::TransitioningToB;
        self.stop_worker_if_running()?;

        if let Some(obs) = nvml {
            if let Some(metrics) = obs.sample() {
                governor.update_gpu(metrics);
            }
        }

        if governor.state == SafetyMachine::Braked {
            self.state = RegimeState::RegimeAOffline;
            return Err(RegimeError::GovernorBraked);
        }
        if !governor.can_enter_regime_b(min_free_vram_bytes) {
            self.state = RegimeState::RegimeAOffline;
            let free = governor.last_gpu_free_bytes.unwrap_or(0);
            return Err(RegimeError::InsufficientVram {
                free_bytes: free,
                required_bytes: min_free_vram_bytes,
            });
        }

        self.state = RegimeState::RegimeBLlmActive;
        governor.set_regime_b_active(true);
        Ok(())
    }

    /// Return from Regime B to Regime A.
    pub fn transition_to_regime_a(&mut self) {
        self.state = RegimeState::TransitioningToA;
        self.state = RegimeState::RegimeAOffline;
    }

    /// Return from Regime B to Regime A and clear the governor's Regime B VRAM exemption.
    pub fn transition_to_regime_a_with_governor(&mut self, governor: &mut HardwareGovernor) {
        governor.set_regime_b_active(false);
        self.transition_to_regime_a();
    }

    fn stop_worker_if_running(&mut self) -> Result<(), RegimeError> {
        let Some(mut child) = self.worker.take() else {
            return Ok(());
        };
        let pid = child.id() as libc::pid_t;
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match child.try_wait().map_err(RegimeError::WorkerWaitFailed)? {
                Some(_) => return Ok(()),
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    child.wait().map_err(RegimeError::WorkerWaitFailed)?;
                    return Ok(());
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }
}

impl Drop for RegimeManager {
    fn drop(&mut self) {
        let _ = self.stop_worker_if_running();
    }
}

#[cfg(test)]
mod tests {
    use super::LlmBackoff;

    #[test]
    fn test_llm_backoff_progression_and_reset() {
        let mut b = LlmBackoff::new(2_000_000, 60_000_000);
        assert!(b.can_attempt(0));

        // 2 s -> 4 s -> 8 s -> 16 s -> 32 s -> 60 s (capped).
        let expected = [2_000_000u64, 4_000_000, 8_000_000, 16_000_000, 32_000_000, 60_000_000];
        let mut now = 0u64;
        for i in 0..expected.len() {
            b.record_failure(now);
            assert_eq!(b.consecutive_failures, (i + 1) as u32);
            assert_eq!(b.next_allowed_us, now + expected[i]);
            assert!(!b.can_attempt(now));
            assert!(b.can_attempt(now + expected[i]));
            now += expected[i];
        }

        // Ceiling holds even after many more failures (no overflow).
        for _ in 0..64 {
            b.record_failure(now);
        }
        assert_eq!(b.next_allowed_us, now + 60_000_000);

        // Success resets the gate.
        b.record_success();
        assert_eq!(b.consecutive_failures, 0);
        assert_eq!(b.next_allowed_us, 0);
        assert!(b.can_attempt(0));
    }
}
