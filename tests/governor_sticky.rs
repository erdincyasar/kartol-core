//! Sticky Regime-B VRAM exemption tests (shared `--llm-endpoint` llama-server).
//!
//! Condition under test: when the daemon shares an external llama-server
//! (`--llm-endpoint`), the governor VRAM exemption must stay open for the
//! whole run — a completed LLM response (`set_regime_b_active(false)`) must
//! not re-brake the core on shared VRAM. GPU temperature (>= 92 C) and
//! CPU/RAM protections remain strictly enforced.

use kartol_core::governor::{HardwareGovernor, SafetyMachine};
use kartol_core::sensory::nvml_observer::GpuMetrics;

fn gpu(total: u64, used: u64, temp: u32) -> GpuMetrics {
    GpuMetrics {
        total_bytes: total,
        used_bytes: used,
        free_bytes: total.saturating_sub(used),
        temp_c: temp,
    }
}

/// Sticky mode: deactivation is a no-op, exemption persists across many
/// LLM responses (summon -> respond -> summon cycles).
#[test]
fn test_sticky_regime_b_exemption_persists_across_responses() {
    let mut g = HardwareGovernor::default();
    g.regime_b_sticky = true;

    for _ in 0..5 {
        g.set_regime_b_active(true); // submit
        g.set_regime_b_active(false); // response arrived: must NOT clear
        assert!(g.regime_b_active, "sticky exemption must survive response");
    }

    // Shared llama-server saturates VRAM: with the exemption open the
    // governor stays out of Braked even after repeated responses.
    let m = gpu(8 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024 - 1, 60);
    for _ in 0..10 {
        g.update_gpu(m);
        g.update(0.2, 0.3, 1.0); // gpu util saturated, cpu/ram safe
        assert_ne!(g.state, SafetyMachine::Braked);
    }
}

/// Non-sticky (default) behavior is unchanged: deactivation clears the flag.
#[test]
fn test_non_sticky_still_clears_exemption() {
    let mut g = HardwareGovernor::default();
    assert!(!g.regime_b_sticky);
    g.set_regime_b_active(true);
    assert!(g.regime_b_active);
    g.set_regime_b_active(false);
    assert!(!g.regime_b_active);
}

/// Sticky exemption never disables the GPU thermal brake (>= 92 C).
#[test]
fn test_sticky_keeps_gpu_temp_brake() {
    let mut g = HardwareGovernor::default();
    g.regime_b_sticky = true;
    g.set_regime_b_active(true);
    g.set_regime_b_active(false); // response: exemption stays open

    let hot = gpu(8 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, 92);
    g.update_gpu(hot);
    assert_eq!(g.state, SafetyMachine::Braked, "92 C must brake");

    // Admission gate stays closed while hot, even with exemption open.
    assert!(!g.can_enter_regime_b(0));

    // Cooling below the brake threshold lets the machine recover.
    let cool = gpu(8 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, 70);
    for _ in 0..40 {
        g.update_gpu(cool);
        g.update(0.2, 0.3, 0.0);
    }
    assert_ne!(g.state, SafetyMachine::Braked);
}

/// Sticky exemption never disables CPU or RAM protections.
#[test]
fn test_sticky_keeps_cpu_ram_brakes() {
    let mut g = HardwareGovernor::default();
    g.regime_b_sticky = true;
    g.set_regime_b_active(true);
    g.set_regime_b_active(false);

    g.update(0.95, 0.2, 0.0); // cpu over 0.90 limit
    assert_eq!(g.state, SafetyMachine::Braked, "cpu brake must hold");
    g.update(0.2, 0.9, 0.0); // ram over 0.85 limit
    assert_eq!(g.state, SafetyMachine::Braked, "ram brake must hold");

    // Back to safe loads: deterministic recovery, exemption still open.
    for _ in 0..40 {
        g.update(0.2, 0.3, 0.0);
    }
    assert_ne!(g.state, SafetyMachine::Braked);
    assert!(g.regime_b_active, "exemption must remain open throughout");
}

/// Daemon startup wiring regression: with a shared `--llm-endpoint`, the
/// exemption must be live from the very first moment (sticky AND active set
/// at startup). Otherwise a pre-saturated shared VRAM brakes the core before
/// the first LLM summon, and `can_enter_regime_b` ("not Braked") can never be
/// satisfied again — a permanent deadlock with zero insights.
#[test]
fn test_sticky_startup_exemption_prevents_vram_deadlock() {
    let mut g = HardwareGovernor::default();
    // Mirror of the daemon startup wiring (kartol-daemon.rs):
    // regime_b_sticky = regime_b_active = llm_endpoint.is_some().
    g.regime_b_sticky = true;
    g.regime_b_active = true;

    // Shared llama-server already saturates VRAM (~273 MiB free of 8 GiB).
    let m = gpu(8 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024 - 273 * 1024 * 1024, 56);
    for _ in 0..20 {
        g.update_gpu(m);
        g.update(0.65, 0.42, 1.0); // cpu/ram within limits, raw gpu saturated
        assert_ne!(g.state, SafetyMachine::Braked, "shared VRAM must not brake the core");
    }
    assert!(g.can_enter_regime_b(0), "first LLM summon must stay admissible");
}
