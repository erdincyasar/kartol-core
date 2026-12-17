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
