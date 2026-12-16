//! Zero-allocation Linux `/proc` system observer (`/proc/stat`, `/proc/meminfo`).
//!
//! Boundary 1: System metrics feed ONLY [`HardwareGovernor`] (`SafetyMachine`)
//! and are NEVER coupled to [`crate::modulator::NeuromodulatorBus`] or serotonin.

use std::fs::File;
use std::io::{self, Read};

use crate::governor::HardwareGovernor;

/// Snapshot of host CPU and RAM utilization in `0.0..=1.0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemMetrics {
    pub cpu_util: f32,
    pub ram_util: f32,
}

impl SystemMetrics {
    /// Feed host metrics directly into [`HardwareGovernor`] (decoupled from serotonin).
    #[inline]
    pub fn apply_to_governor(&self, governor: &mut HardwareGovernor, gpu_util: f32) -> f32 {
        governor.update(self.cpu_util, self.ram_util, gpu_util)
    }
}

/// Pre-allocated `/proc` observer (zero `String`/`Vec` allocation in `sample()`).
pub struct ProcObserver {
    buf: [u8; 4096],
    prev_total: u64,
    prev_idle: u64,
    has_prev: bool,
}

impl Default for ProcObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcObserver {
    pub fn new() -> Self {
        ProcObserver {
            buf: [0u8; 4096],
            prev_total: 0,
            prev_idle: 0,
            has_prev: false,
        }
    }

    /// Read `/proc/stat` and `/proc/meminfo` into the fixed 4 KiB buffer and
    /// compute CPU (delta between samples) and RAM utilization in `0.0..=1.0`.
    pub fn sample(&mut self) -> io::Result<SystemMetrics> {
        let cpu_util = self.sample_cpu()?;
        let ram_util = self.sample_ram()?;
        Ok(SystemMetrics { cpu_util, ram_util })
    }

    fn read_into_buf(&mut self, path: &str) -> io::Result<usize> {
        let mut f = File::open(path)?;
        let mut total = 0usize;
        while total < self.buf.len() {
            let n = f.read(&mut self.buf[total..])?;
            if n == 0 {
                break;
            }
            total += n;
        }
        Ok(total)
    }

    fn sample_cpu(&mut self) -> io::Result<f32> {
        let n = self.read_into_buf("/proc/stat")?;
        let slice = &self.buf[..n];
        let (total, idle) = parse_proc_stat_cpu(slice)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid /proc/stat"))?;

        let util = if self.has_prev {
            let d_total = total.saturating_sub(self.prev_total);
            let d_idle = idle.saturating_sub(self.prev_idle);
            if d_total > 0 {
                (d_total.saturating_sub(d_idle) as f32 / d_total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        self.prev_total = total;
        self.prev_idle = idle;
        self.has_prev = true;
        Ok(util)
    }

    fn sample_ram(&mut self) -> io::Result<f32> {
        let n = self.read_into_buf("/proc/meminfo")?;
        let slice = &self.buf[..n];
        let (mem_total, mem_avail) = parse_proc_meminfo(slice)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid /proc/meminfo"))?;

        if mem_total == 0 {
            return Ok(0.0);
        }
        let used = mem_total.saturating_sub(mem_avail);
        Ok((used as f32 / mem_total as f32).clamp(0.0, 1.0))
    }
}

/// Parse the first `cpu ` aggregate line from `/proc/stat` bytes without heap allocation.
fn parse_proc_stat_cpu(data: &[u8]) -> Option<(u64, u64)> {
    let line_end = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let line = &data[..line_end];
    if !line.starts_with(b"cpu ") {
        return None;
    }
    let mut i = 4usize;
    let mut total = 0u64;
    let mut idle = 0u64;
    let mut field_idx = 0usize;

    while i < line.len() {
        while i < line.len() && line[i] == b' ' {
            i += 1;
        }
        if i >= line.len() {
            break;
        }
        let mut val = 0u64;
        let start = i;
        while i < line.len() && line[i].is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add((line[i] - b'0') as u64);
            i += 1;
        }
        if i == start {
            break;
        }
        total = total.saturating_add(val);
        // field 3 = idle, field 4 = iowait
        if field_idx == 3 || field_idx == 4 {
            idle = idle.saturating_add(val);
        }
        field_idx += 1;
    }

    if field_idx >= 4 {
        Some((total, idle))
    } else {
        None
    }
}

/// Parse `MemTotal` and `MemAvailable` (kB) from `/proc/meminfo` bytes without heap allocation.
fn parse_proc_meminfo(data: &[u8]) -> Option<(u64, u64)> {
    let mut mem_total = None;
    let mut mem_avail = None;
    let mut pos = 0usize;

    while pos < data.len() {
        let line_end = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|off| pos + off)
            .unwrap_or(data.len());
        let line = &data[pos..line_end];
        if line.starts_with(b"MemTotal:") {
            mem_total = parse_first_u64(&line[9..]);
        } else if line.starts_with(b"MemAvailable:") {
            mem_avail = parse_first_u64(&line[13..]);
        }
        if mem_total.is_some() && mem_avail.is_some() {
            break;
        }
        pos = line_end + 1;
    }

    Some((mem_total?, mem_avail?))
}

fn parse_first_u64(bytes: &[u8]) -> Option<u64> {
    let mut i = 0usize;
    while i < bytes.len() && !bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let mut val = 0u64;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.saturating_mul(10).saturating_add((bytes[i] - b'0') as u64);
        i += 1;
    }
    Some(val)
}
