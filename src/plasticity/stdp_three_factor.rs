//! Three-factor STDP with silent-synapse neurogenesis.
//!
//! `w += eta * M_eff * e_ij * (1.0 - mu_ij)` where
//! `M_eff = dopamine - beta * noradrenaline`. The metaplasticity lock `mu_ij`
//! relaxes slowly exponentially (`exp(-dt / tau_mu)`) to prevent a permanent
//! plasticity lock.
//!
//! Phase 7A (AGMP-inspired 4th factor): [`AstrocyteGate`] tracks slow
//! per-neuron astrocytic activity (`tau_astro_ms = 30 s`) and scales synaptic
//! updates through `apply_astrocyte_gated` — consistently active neurons
//! suppress their own plasticity (gate floor 0.15) to resist catastrophic
//! forgetting, while quiet/new neurons keep full plasticity (gate 1.0).
//! Reinforced synapses (`|dw| > 0.002`) accumulate real metaplasticity lock
//! (`mu_ij += 0.08`, capped at 0.95) before the slow exponential relaxation.
//!
//! Silent-synapse neurogenesis: when the regional prediction error is high
//! AND the mean `mu_ij > 0.75`, a young neuron (`mature = false`) is spawned.
//! While immature it emits no outgoing signal and only accumulates
//! `eligibility`; at the end of the evaluation window it matures if the
//! contribution threshold is exceeded, otherwise it is despawned.

use crate::arena::neuron_arena::{NeuronArena, NEURON_CAPACITY, REGION_ASSOCIATIVE};
use crate::arena::synapse_slab::{SynapseSlabAllocator, SYNAPSE_NONE};
use crate::neuron::ed_alif::EventDrivenAlif;

/// Mean-metaplasticity gate for neurogenesis (spec: > 0.75).
pub const MU_NEUROGENESIS_GATE: f32 = 0.75;

/// Maximum number of neurons tracked by the astrocyte gate (zero-heap bound).
pub const MAX_ASTROCYTE_NEURONS: usize = NEURON_CAPACITY;
const LEGACY_ASTROCYTE_NEURONS: usize = 512;

/// Zero-heap 4th-factor astrocyte gate (inspired by AGMP, Frontiers in
/// Neuroscience 2026). Each neuron carries a slow astrocytic activity trace
/// (`tau_astro_ms = 30 s`): repeated spiking saturates the trace toward 1.0
/// and the plasticity gate `(1.0 - 0.85 * s).clamp(0.15, 1.0)` suppresses
/// further potentiation of consistently active neurons (preventing
/// catastrophic forgetting), while quiet/new neurons keep gate 1.0.
pub struct AstrocyteGate {
    /// Slow astrocytic activity trace per neuron (saturating at 1.0).
    state: Vec<f32>,
    /// Astrocytic decay time constant (ms).
    pub tau_astro_ms: f32,
}

impl Default for AstrocyteGate {
    fn default() -> Self {
        AstrocyteGate {
            state: vec![0.0; MAX_ASTROCYTE_NEURONS],
            tau_astro_ms: 30_000.0,
        }
    }
}

impl AstrocyteGate {
    /// Create a fresh gate with all traces at 0.0 (zero heap allocation).
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one spike from `neuron`: the astrocytic trace rises by 0.04,
    /// saturating at 1.0. Neurons beyond [`MAX_ASTROCYTE_NEURONS`] are
    /// silently ignored (zero-heap bound).
    pub fn on_spike(&mut self, neuron: u32) {
        let i = neuron as usize;
        if i < MAX_ASTROCYTE_NEURONS {
            self.state[i] = (self.state[i] + 0.04).min(1.0);
        }
    }

    /// Slow exponential decay of every astrocytic trace (`exp(-dt / tau)`).
    pub fn decay_all(&mut self, dt_ms: f32) {
        let factor = (-(dt_ms / self.tau_astro_ms)).exp();
        for s in self.state.iter_mut() {
            *s *= factor;
        }
    }

    /// Plasticity multiplier for `neuron`: `(1.0 - 0.85 * s).clamp(0.15, 1.0)`.
    /// Consistently active neurons suppress plasticity toward 0.15; quiet or
    /// new neurons stay at 1.0.
    pub fn plasticity_gate(&self, neuron: u32) -> f32 {
        let i = neuron as usize;
        let s = if i < MAX_ASTROCYTE_NEURONS {
            self.state[i]
        } else {
            0.0
        };
        (1.0 - 0.85 * s).clamp(0.15, 1.0)
    }

    /// Read-only access to the astrocytic trace of `neuron` (diagnostics and
    /// `KRTLCHK3` checkpoint round-trip tests). Out-of-range indices return
    /// 0.0.
    pub fn astrocyte_trace(&self, neuron: u32) -> f32 {
        let i = neuron as usize;
        if i < MAX_ASTROCYTE_NEURONS {
            self.state[i]
        } else {
            0.0
        }
    }

    /// Phase 14 Step 1B / Phase 15 Step 1A: serialize `tau_astro_ms`,
    /// `state.len()` (`u32`), and every astrocytic trace in little-endian
    /// layout (cold path only, `KRTLCHK3` checkpoint).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tau_astro_ms.to_le_bytes());
        out.extend_from_slice(&(self.state.len() as u32).to_le_bytes());
        for &v in self.state.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Phase 14 Step 1B / Phase 15 Step 1A: deserialize from `bytes` starting
    /// at `cursor`; supports both 65,536-neuron and legacy 512-neuron v3
    /// payloads. `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        if *cursor + 4 > bytes.len() {
            return Err("truncated");
        }
        let mut g = AstrocyteGate::new();
        g.tau_astro_ms = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;

        let has_count_header = if *cursor + 4 <= bytes.len() {
            let count = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
            count == MAX_ASTROCYTE_NEURONS as u32
                && *cursor + 4 + MAX_ASTROCYTE_NEURONS * 4 <= bytes.len()
        } else {
            false
        };

        if has_count_header {
            *cursor += 4;
            for s in g.state.iter_mut() {
                *s = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
                *cursor += 4;
            }
        } else {
            if *cursor + LEGACY_ASTROCYTE_NEURONS * 4 > bytes.len() {
                return Err("truncated");
            }
            for s in g.state[..LEGACY_ASTROCYTE_NEURONS].iter_mut() {
                *s = f32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
                *cursor += 4;
            }
        }
        Ok(g)
    }
}

/// Phase 18 Step 3B: unified reward components feeding the three-factor
/// R-STDP pathway. `Copy` + fixed fields only (zero-heap hot loop).
#[derive(Clone, Copy, Debug)]
pub struct RewardComponents {
    /// External outcome reward `r_outcome`.
    pub r_outcome: f32,
    /// Prediction-error-derived reward `r_prediction`.
    pub r_prediction: f32,
    /// Calibration reward `r_calibration`.
    pub r_calibration: f32,
    /// Correction (human/external fix) reward `r_correction`.
    pub r_correction: f32,
}

impl Default for RewardComponents {
    fn default() -> Self {
        RewardComponents {
            r_outcome: 0.0,
            r_prediction: 0.0,
            r_calibration: 0.0,
            r_correction: 0.0,
        }
    }
}

/// Phase 18 Step 3B: mixing weights of [`RewardComponents`]. Defaults:
/// `(alpha, beta, gamma, delta) = (0.50, 0.15, 0.15, 0.20)`.
#[derive(Clone, Copy, Debug)]
pub struct RewardWeights {
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
    pub delta: f32,
}

impl Default for RewardWeights {
    fn default() -> Self {
        RewardWeights {
            alpha: 0.50,
            beta: 0.15,
            gamma: 0.15,
            delta: 0.20,
        }
    }
}

/// Phase 18 Step 3B: unified composite reward
/// `r_t = clip(alpha * r_outcome + beta * r_prediction + gamma * r_calibration
/// + delta * r_correction, -1.0, 1.0)`. The result is guaranteed to stay
/// inside `[-1.0, 1.0]` for any finite input (zero heap).
pub fn compute_composite_reward(c: RewardComponents, w: RewardWeights) -> f32 {
    (w.alpha * c.r_outcome
        + w.beta * c.r_prediction
        + w.gamma * c.r_calibration
        + w.delta * c.r_correction)
    .clamp(-1.0, 1.0)
}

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
    /// Phase 18 Step 3C: importance-protection gain in the effective
    /// learning rate `eta_eff = eta / (1 + kappa_importance * max(F_ij, 0))`.
    /// High-importance synapses learn slower, which bounds how far
    /// conflicting updates can erase them (catastrophic-forgetting guard).
    pub kappa_importance: f32,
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
            kappa_importance: 4.0,
        }
    }
}

impl ThreeFactorStdp {
    /// Phase 18 Step 3C: importance-protected effective learning rate.
    /// `F_ij` (slab importance) in `[0, 10]` divides `eta` by
    /// `1 + kappa_importance * F_ij`, so a fully-protected synapse
    /// (`F_ij = 10`, `kappa = 4`) learns at `eta / 41`. Zero-heap, O(1).
    #[inline]
    pub fn effective_eta(&self, importance: f32) -> f32 {
        self.eta / (1.0 + self.kappa_importance * importance.max(0.0))
    }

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
        let m_gate = if e_ij < 0.0 { m_eff.max(0.0) } else { m_eff };
        let mu = slabs.metaplasticity[s];
        let w = slabs.weights[s];
        let raw = self.eta * m_gate * e_ij * (1.0 - mu);
        let dw = if raw >= 0.0 {
            raw * (1.0 - (w / self.w_max)).max(0.0)
        } else {
            raw * (w / self.w_max).max(0.0)
        };
        slabs.weights[s] = (w + dw).clamp(0.0, self.w_max);
        // Slow exponential unlock of the metaplasticity lock.
        slabs.metaplasticity[s] = mu * (-(dt_ms / self.tau_mu_ms)).exp();
    }

    /// Astrocyte-gated three-factor update (Phase 7A): same soft-bounded
    /// formula as [`Self::apply`], multiplied by the 4th-factor
    /// `astro_gate.clamp(0.15, 1.0)`. Reinforced synapses (`|dw| > 0.002`)
    /// accumulate real metaplasticity lock (`mu_ij += 0.08`, capped at 0.95)
    /// BEFORE the slow exponential relaxation, so meaningful updates leave a
    /// durable plasticity footprint that feeds the neurogenesis gate
    /// (zero heap allocation).
    pub fn apply_astrocyte_gated(
        &self,
        slabs: &mut SynapseSlabAllocator,
        syn: u32,
        dt_ms: f32,
        dopamine: f32,
        noradrenaline: f32,
        e_ij: f32,
        astro_gate: f32,
    ) {
        let s = syn as usize;
        let m_eff = dopamine - self.beta * noradrenaline;
        let m_gate = if e_ij < 0.0 { m_eff.max(0.0) } else { m_eff };
        let mu = slabs.metaplasticity[s];
        let w = slabs.weights[s];
        // Phase 18 Step 3C: importance-protected learning rate.
        let eta = self.effective_eta(slabs.importance[s]);
        let raw = eta * m_gate * e_ij * (1.0 - mu) * astro_gate.clamp(0.15, 1.0);
        let dw = if raw >= 0.0 {
            raw * (1.0 - (w / self.w_max)).max(0.0)
        } else {
            raw * (w / self.w_max).max(0.0)
        };
        slabs.weights[s] = (w + dw).clamp(0.0, self.w_max);
        // Phase 18 Step 3C: successful updates accumulate the importance
        // score F_ij (capped at 10.0), making the synapse progressively
        // harder to overwrite.
        slabs.importance[s] = (slabs.importance[s] + 0.05 * dw.abs()).min(10.0);
        // Meaningful reinforcement locks metaplasticity before relaxation.
        let mu = if dw.abs() > 0.002 {
            (mu + 0.08).min(0.95)
        } else {
            mu
        };
        // Slow exponential unlock of the metaplasticity lock.
        slabs.metaplasticity[s] = mu * (-(dt_ms / self.tau_mu_ms)).exp();
    }

    /// Phase 18 Step 3B: lazy three-factor R-STDP update driven by the
    /// unified clipped composite reward (zero heap, O(1) per synapse):
    /// 1. Materialises the lazy eligibility trace via
    ///    [`SynapseSlabAllocator::flush_eligibility`] (exponential decay to
    ///    `now_us` under `tau_e_ms`) and folds the decayed trace into the
    ///    update signal: `e_ij = composite_reward + e_decayed`.
    /// 2. Applies the soft-bounded three-factor weight update with the
    ///    4th-factor `astro_gate.clamp(0.15, 1.0)` (same formula as
    ///    [`Self::apply_astrocyte_gated`]).
    pub fn apply_r_stdp_lazy(
        &self,
        slabs: &mut SynapseSlabAllocator,
        syn: u32,
        now_us: u64,
        tau_e_ms: f32,
        composite_reward: f32,
        astro_gate: f32,
    ) {
        let s = syn as usize;
        // 1) Lazy eligibility decay folded into the update signal (O(1)).
        let e = slabs.flush_eligibility(s, now_us, tau_e_ms);
        let e_ij = composite_reward + e;
        // 2) Soft-bounded three-factor update with the clipped reward.
        let mu = slabs.metaplasticity[s];
        let w = slabs.weights[s];
        // Phase 18 Step 3C: importance-protected learning rate.
        let eta = self.effective_eta(slabs.importance[s]);
        let raw = eta * e_ij * (1.0 - mu) * astro_gate.clamp(0.15, 1.0);
        let dw = if raw >= 0.0 {
            raw * (1.0 - (w / self.w_max)).max(0.0)
        } else {
            raw * (w / self.w_max).max(0.0)
        };
        slabs.weights[s] = (w + dw).clamp(0.0, self.w_max);
        // Phase 18 Step 3C: successful updates accumulate the importance
        // score F_ij (capped at 10.0), making the synapse progressively
        // harder to overwrite.
        slabs.importance[s] = (slabs.importance[s] + 0.05 * dw.abs()).min(10.0);
    }

    /// True temporal causal STDP (Phase 11 Step 1B): invoked when
    /// `spiked_neuron` fires at `t_us`. Walks the intrusive adjacency chains
    /// from Step 1A in O(in_degree + out_degree), zero heap:
    ///   1. **Postsynaptic LTP** over incoming synapses (`first_in`): each
    ///      presynaptic partner with a decayed `pre_trace > 0.02` potentiates
    ///      the synapse with `e_ij = min(2.2 * pre_trace, 3.0) > 0` (pre
    ///      before post => causal potentiation).
    ///   2. **Presynaptic anti-causal LTD** over outgoing synapses (`first_out`):
    ///      each postsynaptic partner that fired *earlier* (not synchronously)
    ///      with a decayed `post_trace > 0.05` depresses the synapse with
    ///      `e_ij = -min(0.45 * post_trace, 1.0) < 0` (post before pre =>
    ///      anti-causal depression, bounded gently so causal bursts still
    ///      net-potentiate cleanly).
    /// Gated by `dopamine > 0.15` and presynaptic maturity.
    pub fn on_spike_causal_stdp(
        &self,
        arena: &NeuronArena,
        slabs: &mut SynapseSlabAllocator,
        astro: &AstrocyteGate,
        spiked_neuron: u32,
        t_us: u64,
        dopamine: f32,
        noradrenaline: f32,
    ) {
        if dopamine <= 0.15 || !arena.is_mature(spiked_neuron) {
            return;
        }

        // 1) Postsynaptic LTP over incoming synapses (capped at 16 steps).
        let mut s_cur = slabs.first_in[spiked_neuron as usize];
        let mut fan = 0usize;
        while s_cur != SYNAPSE_NONE && fan < 16 {
            let s = s_cur as usize;
            s_cur = slabs.next_in[s];
            if slabs.alive[s] {
                let pre = slabs.sources[s];
                let pre_tr = EventDrivenAlif::decayed_pre_trace(arena, pre, t_us, 20.0);
                if pre_tr > 0.02 {
                    let e_ltp = (2.2 * pre_tr).min(3.0);
                    self.apply_astrocyte_gated(
                        slabs,
                        s as u32,
                        20.0,
                        dopamine,
                        noradrenaline,
                        e_ltp,
                        astro.plasticity_gate(pre),
                    );
                }
            }
            fan += 1;
        }

        // 2) Presynaptic anti-causal LTD over outgoing synapses (capped at 16).
        let mut s_cur = slabs.first_out[spiked_neuron as usize];
        let mut fan = 0usize;
        while s_cur != SYNAPSE_NONE && fan < 16 {
            let s = s_cur as usize;
            s_cur = slabs.next_out[s];
            if slabs.alive[s] {
                let post = slabs.targets[s];
                // A synchronous spike is not anti-causal — skip it.
                if arena.t_spike[post as usize] != t_us {
                    let post_tr = EventDrivenAlif::decayed_post_trace(arena, post, t_us, 20.0);
                    if post_tr > 0.05 {
                        let e_ltd = -(0.45 * post_tr).min(1.0);
                        self.apply_astrocyte_gated(
                            slabs,
                            s as u32,
                            20.0,
                            dopamine,
                            noradrenaline,
                            e_ltd,
                            astro.plasticity_gate(spiked_neuron),
                        );
                    }
                }
            }
            fan += 1;
        }
    }

    /// Accumulate eligibility on all synapses targeting `post` (used by the
    /// silent-synapse path: young neurons only accumulate eligibility).
    /// Phase 11 Step 1A: walks the intrusive incoming chain in O(degree).
    pub fn accumulate_eligibility(
        &self,
        slabs: &mut SynapseSlabAllocator,
        post: u32,
        amount: f32,
    ) {
        let mut s_cur = slabs.first_in[post as usize];
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = slabs.next_in[s];
            if slabs.alive[s] {
                slabs.eligibility[s] += amount;
            }
        }
    }

    /// Raise the metaplasticity lock on synapses sourced from `pre`.
    /// Phase 11 Step 1A: walks the intrusive outgoing chain in O(degree).
    pub fn raise_metaplasticity(&self, slabs: &mut SynapseSlabAllocator, pre: u32, mu: f32) {
        let mut s_cur = slabs.first_out[pre as usize];
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = slabs.next_out[s];
            if slabs.alive[s] {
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
/// Zero heap allocation. Phase 11 Step 1A: both passes walk the intrusive
/// outgoing chain in O(degree). Returns the number of neurons scaled.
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
        let mut s_cur = slabs.first_out[pre as usize];
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = slabs.next_out[s];
            if slabs.alive[s] {
                sum += slabs.weights[s];
            }
        }
        if sum > target_sum {
            let factor = target_sum / sum;
            let mut s_cur = slabs.first_out[pre as usize];
            while s_cur != SYNAPSE_NONE {
                let s = s_cur as usize;
                s_cur = slabs.next_out[s];
                if slabs.alive[s] {
                    slabs.weights[s] *= factor;
                }
            }
            scaled_neurons += 1;
        }
    });
    scaled_neurons
}

/// Mean metaplasticity across all alive synapses (zero heap allocation,
/// Phase 18.1 bitset-accelerated): returns `0.0` when no synapse is alive.
/// Used as the neurogenesis gate input (`mean_mu > MU_NEUROGENESIS_GATE`).
pub fn mean_alive_metaplasticity(slabs: &SynapseSlabAllocator) -> f32 {
    if slabs.alive_count == 0 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    let mut count = 0usize;
    slabs.for_each_alive(|s| {
        sum += slabs.metaplasticity[s];
        count += 1;
    });
    if count == 0 {
        0.0
    } else {
        sum / count as f32
    }
}

#[cfg(test)]
mod tests {
    use super::{
        compute_composite_reward, mean_alive_metaplasticity, AstrocyteGate, RewardComponents,
        RewardWeights, ThreeFactorStdp, MAX_ASTROCYTE_NEURONS,
    };
    use crate::arena::neuron_arena::NeuronArena;
    use crate::arena::synapse_slab::SynapseSlabAllocator;

    #[test]
    fn astrocyte_gate_suppresses_plasticity_and_relaxes() {
        let mut gate = AstrocyteGate::new();
        // Fresh neuron: full plasticity.
        assert!((gate.plasticity_gate(7) - 1.0).abs() < f32::EPSILON);
        // Repeated spiking saturates the trace and drives the gate toward 0.15.
        for _ in 0..64 {
            gate.on_spike(7);
        }
        assert!(gate.plasticity_gate(7) <= 0.15 + f32::EPSILON);
        assert!(gate.plasticity_gate(7) >= 0.15);
        // Out-of-range neurons are ignored (zero-heap bound) and stay at 1.0.
        gate.on_spike(MAX_ASTROCYTE_NEURONS as u32);
        assert!((gate.plasticity_gate(MAX_ASTROCYTE_NEURONS as u32) - 1.0).abs() < f32::EPSILON);
        // Slow decay relaxes the gate back toward 1.0.
        for _ in 0..50 {
            gate.decay_all(30_000.0);
        }
        assert!(gate.plasticity_gate(7) > 0.9);
    }

    #[test]
    fn apply_astrocyte_gated_scales_update_and_builds_metaplasticity() {
        let stdp = ThreeFactorStdp::default();

        // Gate 1.0: full update.
        let mut slabs_full = SynapseSlabAllocator::new(2048);
        let a = slabs_full.add_synapse(1, 65, 1.0, 1_000).unwrap();
        stdp.apply_astrocyte_gated(&mut slabs_full, a, 20.0, 0.5, 0.0, 2.0, 1.0);
        let dw_full = slabs_full.weights[a as usize] - 1.0;

        // Gate 0.15: strictly smaller |dw| than the ungated update.
        let mut slabs_gated = SynapseSlabAllocator::new(2048);
        let b = slabs_gated.add_synapse(1, 65, 1.0, 1_000).unwrap();
        stdp.apply_astrocyte_gated(&mut slabs_gated, b, 20.0, 0.5, 0.0, 2.0, 0.15);
        let dw_gated = slabs_gated.weights[b as usize] - 1.0;

        assert!(dw_full > 0.0 && dw_gated > 0.0);
        assert!(dw_gated < dw_full, "gated |dw| must be smaller than ungated |dw|");

        // Meaningful updates accumulate real metaplasticity lock (> 0.0).
        assert!(slabs_full.metaplasticity[a as usize] > 0.0);
        // The heavily gated update stays below the 0.002 lock threshold, so it
        // leaves no metaplasticity footprint.
        assert_eq!(slabs_gated.metaplasticity[b as usize], 0.0);

        // Repeated reinforcement pushes the lock toward its 0.95 cap.
        for _ in 0..30 {
            stdp.apply_astrocyte_gated(&mut slabs_full, a, 1.0, 0.5, 0.0, 2.0, 1.0);
        }
        assert!(slabs_full.metaplasticity[a as usize] <= 0.95 + f32::EPSILON);
        assert!(slabs_full.metaplasticity[a as usize] > 0.1);
    }

    #[test]
    fn mean_alive_metaplasticity_computes_exact_average() {
        let mut slabs = SynapseSlabAllocator::new(2048);
        // No alive synapses: 0.0.
        assert_eq!(mean_alive_metaplasticity(&slabs), 0.0);

        let a = slabs.add_synapse(1, 65, 1.0, 1_000).unwrap();
        let b = slabs.add_synapse(2, 66, 2.0, 1_000).unwrap();
        slabs.metaplasticity[a as usize] = 0.5;
        // Both synapses alive: mean of (0.5, 0.0) = 0.25.
        assert!((mean_alive_metaplasticity(&slabs) - 0.25).abs() < 1e-6);

        // Prune the weak synapse (pruning is weight-based: |w| < threshold):
        // keep `a` strong, make `b` weak, then mean over alive only = 0.5.
        slabs.weights[a as usize] = 2.0;
        slabs.weights[b as usize] = 1.0;
        assert_eq!(slabs.prune_weak_synapses(1.5), 1);
        assert!(slabs.alive[a as usize]);
        assert!(!slabs.alive[b as usize]);
        assert_eq!(mean_alive_metaplasticity(&slabs), 0.5);
    }

    #[test]
    fn neurogenesis_lifecycle_spawn_eligibility_mature_despawn() {
        // Phase 7A wiring invariant: high prediction error + mean mu > 0.75
        // spawns a young neuron on the pre-allocated arena; while immature it
        // only accumulates eligibility, then matures past the contribution
        // threshold or is despawned below it.
        let stdp = ThreeFactorStdp::default();
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(2048);
        let mut gate = AstrocyteGate::new();

        let base_active = arena.active_count();
        let young = stdp
            .maybe_spawn_neurogenesis(&mut arena, 1.0, 0.9)
            .expect("high error + mean mu must spawn a young neuron");
        assert!(arena.is_active(young));
        assert!(!arena.is_mature(young), "spawned neuron starts immature");
        assert_eq!(arena.active_count(), base_active + 1);

        // Immature target: incoming spikes only accumulate eligibility.
        let syn = slabs.add_synapse(3, young, 0.5, 1_000).unwrap();
        gate.on_spike(3);
        for _ in 0..10 {
            stdp.accumulate_eligibility(&mut slabs, young, 0.15 * gate.plasticity_gate(3));
        }
        assert!(slabs.target_eligibility(young) >= stdp.contribution_threshold);

        // Evaluation window elapsed: mature neuron survives and matures.
        assert!(stdp.evaluate_neurogenesis(&mut arena, &slabs, young));
        assert!(arena.is_mature(young));
        assert!(arena.is_active(young));

        // A second young neuron with no eligibility is despawned.
        let young2 = stdp
            .maybe_spawn_neurogenesis(&mut arena, 1.0, 0.9)
            .expect("second spawn must succeed while free slots remain");
        assert!(!stdp.evaluate_neurogenesis(&mut arena, &slabs, young2));
        assert!(!arena.is_active(young2), "unearned young neuron is despawned");
        assert_eq!(arena.active_count(), base_active + 1);

        // Gated update on the mature path still builds metaplasticity.
        stdp.apply_astrocyte_gated(&mut slabs, syn, 20.0, 0.5, 0.0, 2.0, gate.plasticity_gate(3));
        assert!(mean_alive_metaplasticity(&slabs) > 0.0);
    }

    #[test]
    fn causal_pre_before_post_potentiates_while_post_before_pre_depresses() {
        let stdp = ThreeFactorStdp::default();
        let astro = AstrocyteGate::new();
        let mut arena = NeuronArena::new(64);
        let a = arena.spawn_neuron(1, true, false).expect("spawn A");
        let b = arena.spawn_neuron(1, true, false).expect("spawn B");

        let mut slabs = SynapseSlabAllocator::new(64);
        let s_ab = slabs.add_synapse(a, b, 2.0, 0).expect("A->B synapse");
        let s_ba = slabs.add_synapse(b, a, 2.0, 0).expect("B->A synapse");

        // Fire A at t = 1_000 us (stamp its traces exactly like on_event does).
        arena.t_spike[a as usize] = 1_000;
        arena.t_last[a as usize] = 1_000;
        arena.pre_trace[a as usize] = 1.0;
        arena.post_trace[a as usize] = 1.0;
        stdp.on_spike_causal_stdp(&arena, &mut slabs, &astro, a, 1_000, 0.8, 0.0);
        // B has never fired: no causal evidence yet, weights untouched.
        assert!((slabs.weights[s_ab as usize] - 2.0).abs() < f32::EPSILON);
        assert!((slabs.weights[s_ba as usize] - 2.0).abs() < f32::EPSILON);

        // Fire B at t = 8_000 us (+7 ms causal gap after A).
        arena.t_spike[b as usize] = 8_000;
        arena.t_last[b as usize] = 8_000;
        arena.pre_trace[b as usize] = 1.0;
        arena.post_trace[b as usize] = 1.0;
        stdp.on_spike_causal_stdp(&arena, &mut slabs, &astro, b, 8_000, 0.8, 0.0);

        // A fired BEFORE B on the A->B path => causal LTP potentiation.
        assert!(
            slabs.weights[s_ab as usize] > 2.0,
            "causal pre-before-post must potentiate (got {})",
            slabs.weights[s_ab as usize]
        );
        // B fired AFTER A on the B->A path => anti-causal LTD depression.
        assert!(
            slabs.weights[s_ba as usize] < 2.0,
            "anti-causal post-before-pre must depress (got {})",
            slabs.weights[s_ba as usize]
        );
    }

    #[test]
    fn astrocyte_gate_tracks_high_neuron_ids_above_512() {
        let mut gate = AstrocyteGate::new();
        for &id in &[512u32, 513, 4096, 65_535] {
            assert_eq!(gate.astrocyte_trace(id), 0.0);
            gate.on_spike(id);
            assert!(gate.astrocyte_trace(id) > 0.0);
            assert!(gate.plasticity_gate(id) < 1.0);
        }
    }

    #[test]
    fn anti_causal_ltd_never_potentiates_under_high_noradrenaline() {
        let stdp = ThreeFactorStdp::default();
        let mut slabs = SynapseSlabAllocator::new(64);
        let s0 = slabs.add_synapse(0, 1, 2.0, 1_000).unwrap();
        let s1 = slabs.add_synapse(2, 3, 2.0, 1_000).unwrap();
        let w0_before = slabs.weights[s0 as usize];
        let w1_before = slabs.weights[s1 as usize];

        // dopamine = 0.2, noradrenaline = 1.0 => m_eff < 0.0; e_ij = -0.8 (anti-causal LTD).
        stdp.apply(&mut slabs, s0, 10.0, 0.2, 1.0, -0.8);
        stdp.apply_astrocyte_gated(&mut slabs, s1, 10.0, 0.2, 1.0, -0.8, 1.0);

        assert!(
            slabs.weights[s0 as usize] <= w0_before,
            "apply: anti-causal LTD must never potentiate (before={w0_before}, after={})",
            slabs.weights[s0 as usize]
        );
        assert!(
            slabs.weights[s1 as usize] <= w1_before,
            "apply_astrocyte_gated: anti-causal LTD must never potentiate (before={w1_before}, after={})",
            slabs.weights[s1 as usize]
        );
    }

    /// Phase 18 Step 3B: the composite reward is hard-clipped to
    /// `[-1.0, 1.0]` for extreme inputs, and `apply_r_stdp_lazy` folds the
    /// `tau_e`-decayed lazy eligibility trace into an exactly predictable
    /// soft-bounded weight delta (zero heap, O(1)).
    #[test]
    fn composite_reward_clips_to_unit_interval_and_applies_lazy_r_stdp() {
        // Clipping: extreme positive/negative mixtures stay in [-1.0, 1.0].
        let w = RewardWeights::default();
        let c_pos = RewardComponents {
            r_outcome: 10.0,
            r_prediction: -20.0,
            r_calibration: 5.0,
            r_correction: -3.0,
        };
        let r_pos = compute_composite_reward(c_pos, w);
        assert!(r_pos >= -1.0 && r_pos <= 1.0, "composite reward must stay clipped");
        // 0.5*10 + 0.15*(-20) + 0.15*5 + 0.2*(-3) = 2.15 -> clipped to 1.0.
        assert!((r_pos - 1.0).abs() < f32::EPSILON);
        let c_neg = RewardComponents {
            r_outcome: -10.0,
            r_prediction: 20.0,
            r_calibration: -5.0,
            r_correction: 3.0,
        };
        let r_neg = compute_composite_reward(c_neg, w);
        assert!((r_neg + 1.0).abs() < f32::EPSILON);
        // Zero components with default weights produce exactly 0.0.
        assert_eq!(compute_composite_reward(RewardComponents::default(), w), 0.0);

        // Lazy R-STDP: eligibility written at t0 decays by exp(-dt/tau_e)
        // and folds into the update signal `e_ij = composite + e_decayed`.
        let stdp = ThreeFactorStdp::default();
        let mut slabs = SynapseSlabAllocator::new(64);
        let syn = slabs.add_synapse(1, 2, 1.0, 0).expect("synapse");
        let t0 = 1_000_000u64;
        let tau_e_ms = 15_000.0;
        slabs.touch_eligibility(syn as usize, t0, 0.8, tau_e_ms);
        let now_us = t0 + 15_000_000; // +15 s = exactly one tau_e of decay.
        let e_decayed = 0.8f32 * (-(15_000.0f32 / tau_e_ms)).exp();

        let composite = 0.5f32;
        stdp.apply_r_stdp_lazy(&mut slabs, syn, now_us, tau_e_ms, composite, 1.0);

        // Exact soft-bounded dw: eta * e_ij * (1 - mu) * gate * (1 - w/w_max).
        let expected_dw = stdp.eta * (composite + e_decayed) * (1.0 - 1.0 / stdp.w_max);
        assert!(
            (slabs.weights[syn as usize] - (1.0 + expected_dw)).abs() < 1e-6,
            "lazy R-STDP must apply the tau_e-decayed composite update (got {})",
            slabs.weights[syn as usize]
        );
        // The eligibility trace was flushed: slot holds the decayed trace and
        // is stamped at `now_us` (lazy materialisation, zero heap).
        assert_eq!(slabs.last_elig_us[syn as usize], now_us);
        assert!((slabs.eligibility[syn as usize] - e_decayed).abs() < 1e-6);
    }
    #[test]
    fn importance_protected_eta_limits_catastrophic_forgetting_below_5_percent() {
        // Phase 18 Step 3C: a high-importance synapse must retain >= 95% of
        // its weight under sustained conflicting (negative) training.
        let stdp = ThreeFactorStdp::default();
        let mut slabs = SynapseSlabAllocator::new(64);
        let protected = slabs.add_synapse(1, 2, 1.0, 0).expect("slot protected");
        let plain = slabs.add_synapse(3, 4, 1.0, 0).expect("slot plain");
        // Pre-seed the protected synapse with a high importance score.
        slabs.importance[protected as usize] = 5.0;

        // effective_eta formula: eta / (1 + kappa * max(F_ij, 0)).
        let eta_prot = stdp.effective_eta(5.0);
        assert!((eta_prot - 0.01 / 21.0).abs() < 1e-9);
        assert!((stdp.effective_eta(-2.0) - stdp.eta).abs() < 1e-9);

        // 1000 conflicting updates (e_ij = -1, full dopamine, full astro gate).
        for _ in 0..1000 {
            stdp.apply_astrocyte_gated(&mut slabs, protected, 0.0, 1.0, 0.0, -1.0, 1.0);
            stdp.apply_astrocyte_gated(&mut slabs, plain, 0.0, 1.0, 0.0, -1.0, 1.0);
        }

        let loss_prot = 1.0 - slabs.weights[protected as usize];
        let loss_plain = 1.0 - slabs.weights[plain as usize];
        // Forgetting target: protected loss stays below 5%.
        assert!(loss_prot <= 0.05, "protected loss {loss_prot} exceeded 5%");
        // ... and the unprotected synapse forgets dramatically faster.
        assert!(
            loss_plain > 5.0 * loss_prot,
            "plain loss {loss_plain} vs protected {loss_prot}"
        );
        // Importance accumulated monotonically from the updates, capped at 10.
        assert!(slabs.importance[protected as usize] >= 5.0);
        assert!(slabs.importance[protected as usize] <= 10.0);
    }
}
