//! Three-factor STDP with silent-synapse neurogenesis.
//!
//! `w += eta * M_eff * e_ij * (1.0 - mu_ij)` where
//! `M_eff = dopamine - beta * noradrenaline`. The metaplasticity lock `mu_ij`
//! relaxes slowly exponentially (`exp(-dt / tau_mu)`) to prevent a permanent
//! plasticity lock.
//!
//! Silent-synapse neurogenesis: when the regional prediction error is high
//! AND the mean `mu_ij > 0.75`, a young neuron (`mature = false`) is spawned.
//! While immature it emits no outgoing signal and only accumulates
//! `eligibility`; at the end of the evaluation window it matures if the
//! contribution threshold is exceeded, otherwise it is despawned.

use crate::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE};
use crate::arena::synapse_slab::SynapseSlabAllocator;

/// Mean-metaplasticity gate for neurogenesis (spec: > 0.75).
pub const MU_NEUROGENESIS_GATE: f32 = 0.75;

pub struct ThreeFactorStdp {
    /// Learning rate.
    pub eta: f32,
    /// Noradrenaline penalty in `M_eff`.
    pub beta: f32,
    /// Soft upper bound for synaptic weights (Phase 1B).
    pub w_max: f32,
    /// Metaplasticity unlock time constant (ms).
    pub tau_mu_ms: f32,
    /// Prediction-error level above which neurogenesis may trigger.
    pub prediction_error_threshold: f32,
    /// Eligibility contribution required to mature a young neuron.
    pub contribution_threshold: f32,
}

impl Default for ThreeFactorStdp {
    fn default() -> Self {
        ThreeFactorStdp {
            eta: 0.01,
            beta: 0.3,
            w_max: 20.0,
            tau_mu_ms: 5_000.0,
            prediction_error_threshold: 0.5,
            contribution_threshold: 0.1,
        }
    }
}

impl ThreeFactorStdp {
    /// Apply the soft-bounded three-factor update to one synapse and relax its
    /// metaplasticity lock (zero heap allocation).
    pub fn apply(
        &self,
        slabs: &mut SynapseSlabAllocator,
        syn: u32,
        dt_ms: f32,
        dopamine: f32,
        noradrenaline: f32,
        e_ij: f32,
    ) {
        let s = syn as usize;
        let m_eff = dopamine - self.beta * noradrenaline;
        let mu = slabs.metaplasticity[s];
        let w = slabs.weights[s];
        let raw = self.eta * m_eff * e_ij * (1.0 - mu);
        let dw = if raw >= 0.0 {
            raw * (1.0 - (w / self.w_max)).max(0.0)
        } else {
            raw * (w / self.w_max).max(0.0)
        };
        slabs.weights[s] = (w + dw).max(0.0);
        // Slow exponential unlock of the metaplasticity lock.
        slabs.metaplasticity[s] = mu * (-(dt_ms / self.tau_mu_ms)).exp();
    }

    /// Accumulate eligibility on all synapses targeting `post` (used by the
    /// silent-synapse path: young neurons only accumulate eligibility).
    pub fn accumulate_eligibility(
        &self,
        slabs: &mut SynapseSlabAllocator,
        post: u32,
        amount: f32,
    ) {
        for s in 0..slabs.capacity {
            if slabs.alive[s] && slabs.targets[s] == post {
                slabs.eligibility[s] += amount;
            }
        }
    }

    /// Raise the metaplasticity lock on synapses sourced from `pre`.
    pub fn raise_metaplasticity(&self, slabs: &mut SynapseSlabAllocator, pre: u32, mu: f32) {
        for s in 0..slabs.capacity {
            if slabs.alive[s] && slabs.sources[s] == pre {
                slabs.metaplasticity[s] = mu.max(slabs.metaplasticity[s]);
            }
        }
    }

    /// Silent-synapse neurogenesis trigger: high regional prediction error
    /// AND mean `mu_ij > 0.75` spawns a young (immature) associative neuron.
    pub fn maybe_spawn_neurogenesis(
        &self,
        arena: &mut NeuronArena,
        prediction_error: f32,
        mean_mu: f32,
    ) -> Option<u32> {
        if prediction_error >= self.prediction_error_threshold && mean_mu > MU_NEUROGENESIS_GATE {
            arena.spawn_neuron(REGION_ASSOCIATIVE, false, false)
        } else {
            None
        }
    }

    /// End-of-window evaluation of a young neuron: it matures if its
    /// accumulated eligibility contribution exceeds the threshold, otherwise
    /// it is despawned. Returns true when the neuron matured.
    pub fn evaluate_neurogenesis(
        &self,
        arena: &mut NeuronArena,
        slabs: &SynapseSlabAllocator,
        id: u32,
    ) -> bool {
        if slabs.target_eligibility(id) >= self.contribution_threshold {
            arena.set_mature(id, true);
            true
        } else {
            arena.despawn_neuron(id);
            false
        }
    }
}

/// Multiplicative synaptic scaling for consolidation (`N_CONSOLIDATE`):
/// whenever an active neuron's outgoing synaptic weight sum exceeds
/// `target_sum`, all of its outgoing weights are scaled proportionally
/// (`target_sum / sum`), preserving relative weight ratios without saturation.
/// Zero heap allocation. Returns the number of neurons scaled.
pub fn apply_multiplicative_scaling(
    arena: &NeuronArena,
    slabs: &mut SynapseSlabAllocator,
    target_sum: f32,
) -> usize {
    if target_sum <= 0.0 {
        return 0;
    }
    let mut scaled_neurons = 0usize;
    arena.for_each_active(&mut |pre| {
        let mut sum = 0.0f32;
        for s in 0..slabs.capacity {
            if slabs.alive[s] && slabs.sources[s] == pre {
                sum += slabs.weights[s];
            }
        }
        if sum > target_sum {
            let factor = target_sum / sum;
            for s in 0..slabs.capacity {
                if slabs.alive[s] && slabs.sources[s] == pre {
                    slabs.weights[s] *= factor;
                }
            }
            scaled_neurons += 1;
        }
    });
    scaled_neurons
}