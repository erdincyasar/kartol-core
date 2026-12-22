//! Behavioral Timescale Synaptic Plasticity (BTSP).
//!
//! Classic millisecond STDP cannot bind sensory and behavioral events that are
//! separated by 1–4 seconds in one shot. BTSP bridges behavioral delays
//! (seconds) by combining:
//!
//! 1. A slow, synapse-local eligibility trace (`slabs.eligibility[s]`,
//!    `tau_ms = 3_000.0` ms) stamped by presynaptic spikes, and
//! 2. Occasional dendritic plateau signals (triggered by genuine high
//!    prediction error or delayed human social feedback) that produce a
//!    strong one-shot weight update gated by
//!    `(1.0 - metaplasticity) * astro.plasticity_gate(pre)`.
//!
//! Invariants: 100% zero-heap in hot loop, zero external crates, zero
//! `if/else` action overrides, and zero changes to the `KRTLCHK2` binary
//! format.

use crate::arena::synapse_slab::{SynapseSlabAllocator, SYNAPSE_NONE};
use crate::plasticity::stdp_three_factor::AstrocyteGate;

/// Slow eligibility trace decay time constant (ms).
pub const BTSP_TAU_ELIGIBILITY_MS: f32 = 3_000.0;

/// Minimum plateau signal magnitude required to trigger one-shot remodeling.
pub const BTSP_PLATEAU_THRESHOLD: f32 = 0.65;

/// One-shot plateau learning rate.
pub const BTSP_LR: f32 = 0.25;

/// Maximum eligibility trace value (prevents unbounded accumulation).
pub const BTSP_ELI_MAX: f32 = 2.0;

/// Minimum eligible trace to participate in plateau remodeling.
pub const BTSP_MIN_ELIGIBLE_TRACE: f32 = 0.05;

/// Fraction of the eligibility trace consumed by a plateau event.
pub const BTSP_CONSUME_FRACTION: f32 = 0.25;

/// Per-synapse metaplasticity increment after a meaningful plateau update.
pub const BTSP_METAPLASTICITY_INCREMENT: f32 = 0.05;

/// Maximum metaplasticity lock accumulated by plateau updates.
pub const BTSP_METAPLASTICITY_MAX: f32 = 0.95;

/// Minimum absolute weight change to be considered meaningful.
pub const BTSP_MIN_MEANINGFUL_DW: f32 = 0.01;

/// BtspRule implements behavioral-timescale synaptic plasticity as described
/// above. All fields are public so the daemon can inspect/override them, but
/// all methods are zero-heap and side-effect only on the provided slab state.
#[derive(Debug, Clone)]
pub struct BtspRule {
    /// Eligibility trace decay time constant (ms).
    pub tau_ms: f32,
    /// Minimum plateau signal magnitude to trigger remodeling.
    pub plateau_threshold: f32,
    /// One-shot plateau learning rate.
    pub eta: f32,
    /// Soft upper bound for synaptic weights (same sign rule as ThreeFactorStdp).
    pub w_max: f32,
}

impl Default for BtspRule {
    fn default() -> Self {
        Self {
            tau_ms: BTSP_TAU_ELIGIBILITY_MS,
            plateau_threshold: BTSP_PLATEAU_THRESHOLD,
            eta: BTSP_LR,
            w_max: 20.0,
        }
    }
}

impl BtspRule {
    /// Stamp a slow eligibility trace on every alive synapse sourced from `pre`.
    ///
    /// The trace saturates at [`BTSP_ELI_MAX`] so repeated spikes cannot grow
    /// the trace without bound. Phase 11 Step 1A: walks the intrusive
    /// outgoing chain in O(degree) instead of scanning `0..capacity`.
    pub fn mark_presynaptic_spike(
        &self,
        slabs: &mut SynapseSlabAllocator,
        pre: u32,
        strength: f32,
    ) {
        let mut s_cur = slabs.first_out[pre as usize];
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = slabs.next_out[s];
            if slabs.alive[s] {
                slabs.eligibility[s] = (slabs.eligibility[s] + strength).min(BTSP_ELI_MAX);
            }
        }
    }

    /// Slow exponential decay of every eligibility trace on alive synapses.
    ///
    /// This is the only mechanism that lets the trace forget: a plateau event
    /// that arrives too late finds a much smaller `eligibility[s]` and therefore
    /// produces a much smaller (or zero) weight change.
    pub fn decay_eligibility(&self, slabs: &mut SynapseSlabAllocator, dt_ms: f32) {
        let factor = (-(dt_ms / self.tau_ms)).exp();
        for s in 0..slabs.capacity {
            if slabs.alive[s] {
                slabs.eligibility[s] *= factor;
            }
        }
    }

    /// Apply a dendritic plateau signal. Returns the number of synapses that
    /// were meaningfully remodeled.
    ///
    /// A plateau is only meaningful when `|plateau_signal| >= plateau_threshold`.
    /// For every alive synapse with `eligibility[s] > 0.05`, the update is gated by
    /// both the local metaplasticity lock and the Phase 7A astrocyte gate, so
    /// heavily reinforced or consistently active neurons change less than fresh
    /// ones. The trace is partially consumed (`*= 0.25`) to prevent double-counting.
    pub fn apply_plateau(
        &self,
        slabs: &mut SynapseSlabAllocator,
        plateau_signal: f32,
        astro: &AstrocyteGate,
    ) -> usize {
        if plateau_signal.abs() < self.plateau_threshold {
            return 0;
        }

        let mut remodeled = 0usize;
        for s in 0..slabs.capacity {
            if !slabs.alive[s] {
                continue;
            }
            let elig = slabs.eligibility[s];
            if elig <= BTSP_MIN_ELIGIBLE_TRACE {
                continue;
            }

            let mu = slabs.metaplasticity[s];
            let gate = (1.0 - mu).max(0.0) * astro.plasticity_gate(slabs.sources[s]);
            let w = slabs.weights[s];

            // Soft-bounded raw update, same sign rule as ThreeFactorStdp.
            let raw = self.eta * plateau_signal * elig * gate;
            let dw = if raw >= 0.0 {
                raw * (1.0 - (w / self.w_max)).max(0.0)
            } else {
                raw * (w / self.w_max).max(0.0)
            };

            slabs.weights[s] = (w + dw).max(0.0);

            if dw.abs() > BTSP_MIN_MEANINGFUL_DW {
                slabs.metaplasticity[s] =
                    (mu + BTSP_METAPLASTICITY_INCREMENT).min(BTSP_METAPLASTICITY_MAX);
                remodeled += 1;
            }

            // Partially consume the trace so the same spike cannot be credited
            // indefinitely by repeated plateau signals.
            slabs.eligibility[s] = elig * BTSP_CONSUME_FRACTION;
        }

        remodeled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_slabs() -> SynapseSlabAllocator {
        SynapseSlabAllocator::new(64)
    }

    #[test]
    fn btsp_one_shot_binds_across_2_5_second_delay() {
        let mut slabs = make_slabs();
        let rule = BtspRule::default();
        let astro = AstrocyteGate::new();

        // Create a synapse from neuron 10 to neuron 20.
        let s = slabs.add_synapse(10, 20, 0.5, 1_000).unwrap() as usize;
        let w0 = slabs.weights[s];

        // Stamp a presynaptic spike at t = 0 (strong enough that even after
        // the 2.5 s decay the trace still yields a meaningful one-shot dw).
        rule.mark_presynaptic_spike(&mut slabs, 10, 2.0);
        assert!(slabs.eligibility[s] > 0.0);

        // Decay for 2.5 seconds (typical behavioral delay).
        rule.decay_eligibility(&mut slabs, 2_500.0);
        let elig_after_decay = slabs.eligibility[s];
        assert!(elig_after_decay > BTSP_MIN_ELIGIBLE_TRACE);

        // Trigger a genuine plateau (e.g., high prediction error).
        let remodeled = rule.apply_plateau(&mut slabs, 1.0, &astro);
        assert_eq!(remodeled, 1);

        let dw = slabs.weights[s] - w0;
        assert!(dw > 0.1, "expected meaningful one-shot increase, got dw = {}", dw);
    }

    #[test]
    fn btsp_ignores_subthreshold_plateau() {
        let mut slabs = make_slabs();
        let rule = BtspRule::default();
        let astro = AstrocyteGate::new();

        let s = slabs.add_synapse(10, 20, 0.5, 1_000).unwrap() as usize;
        let w0 = slabs.weights[s];

        rule.mark_presynaptic_spike(&mut slabs, 10, 0.5);
        rule.decay_eligibility(&mut slabs, 1_000.0);

        // 0.2 is well below the 0.65 plateau threshold.
        let remodeled = rule.apply_plateau(&mut slabs, 0.2, &astro);
        assert_eq!(remodeled, 0);
        assert_eq!(slabs.weights[s], w0);
    }

    #[test]
    fn btsp_respects_astrocyte_and_metaplasticity_protection() {
        let mut slabs = make_slabs();
        let rule = BtspRule::default();
        let mut astro = AstrocyteGate::new();

        // Fresh unlocked synapse.
        let fresh = slabs.add_synapse(10, 20, 0.5, 1_000).unwrap() as usize;
        // Heavily active / locked synapse: high metaplasticity and charged astrocyte.
        let locked = slabs.add_synapse(11, 20, 0.5, 1_000).unwrap() as usize;
        slabs.metaplasticity[locked] = 0.8;
        for _ in 0..10 {
            astro.on_spike(11);
        }

        // Stamp both with the same spike strength.
        rule.mark_presynaptic_spike(&mut slabs, 10, 0.5);
        rule.mark_presynaptic_spike(&mut slabs, 11, 0.5);

        let w_fresh0 = slabs.weights[fresh];
        let w_locked0 = slabs.weights[locked];

        let remodeled = rule.apply_plateau(&mut slabs, 1.0, &astro);
        assert_eq!(remodeled, 2);

        let dw_fresh = slabs.weights[fresh] - w_fresh0;
        let dw_locked = slabs.weights[locked] - w_locked0;

        assert!(dw_fresh > 0.1, "fresh synapse should potentiate strongly");
        assert!(
            dw_locked < dw_fresh,
            "locked/active synapse must change strictly less ({} < {})",
            dw_locked,
            dw_fresh
        );
    }
}