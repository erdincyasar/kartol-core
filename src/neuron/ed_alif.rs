//! Event-Driven ALIF + Tsodyks-Markram short-term depression (STD).
//!
//! There is NO fixed `dt = 1ms` loop: every state update happens on event
//! arrival using analytic exponential integration over the elapsed time.

use crate::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE};

pub struct EventDrivenAlif {
    /// Resting membrane potential (leak target).
    pub v_rest: f32,
    /// Post-spike membrane reset.
    pub v_reset: f32,
    /// Initial threshold.
    pub theta0: f32,
    /// Post-spike threshold increase.
    pub delta_theta: f32,
    /// Tsodyks-Markram utilization parameter.
    pub u_se: f32,
    /// Membrane leak time constant (ms).
    pub tau_v_ms: f32,
    /// Threshold relaxation time constant (ms).
    pub tau_theta_ms: f32,
    /// STDP pre/post trace decay time constant (ms) — Phase 12 Step 1A: the
    /// slow `s_trace` working-memory window moved to `tau_nmda_ms`.
    pub tau_s_ms: f32,
    /// Phase 12 Step 1A: slow NMDA-like working-memory trace time constant
    /// (ms) governing the `s_trace` conductance window (distinct from the
    /// 20 ms `tau_s_ms` STDP-trace window).
    pub tau_nmda_ms: f32,
    /// Phase 12 Step 1A: bounded NMDA carry-over gain applied to the slow
    /// `s_trace` conductance on excitatory associative neurons.
    pub nmda_gain: f32,
    /// Resource recovery time constant (ms).
    pub tau_rec_ms: f32,
    /// Refractory period (us).
    pub t_ref_us: u64,
    /// Sigma EMA rate for the local branching-rate estimate.
    pub sigma_alpha: f32,
}

impl Default for EventDrivenAlif {
    fn default() -> Self {
        EventDrivenAlif {
            v_rest: 0.0,
            v_reset: 0.0,
            theta0: 1.0,
            delta_theta: 0.05,
            u_se: 0.15,
            tau_v_ms: 20.0,
            tau_theta_ms: 1e5,
            tau_s_ms: 20.0,
            tau_nmda_ms: 180.0,
            nmda_gain: 0.10,
            tau_rec_ms: 500.0,
            t_ref_us: 2_000,
            sigma_alpha: 0.02,
        }
    }
}

impl EventDrivenAlif {
    /// Process one event on neuron `id` at time `t_us` with external drive
    /// `drive` (already scaled by upstream `weight * release`).
    ///
    /// Returns `Some(release)` when the neuron spikes AND is mature (young
    /// neurons emit no outgoing signal); `None` otherwise. The outgoing
    /// current for each target is `weight * release`.
    pub fn on_event(
        &self,
        arena: &mut NeuronArena,
        id: u32,
        t_us: u64,
        drive: f32,
    ) -> Option<f32> {
        let i = id as usize;

        // 1) Analytic exponential leak over the elapsed event gap.
        let dt_ms = if arena.t_last[i] == u64::MAX {
            0.0
        } else {
            t_us.saturating_sub(arena.t_last[i]) as f32 / 1000.0
        };
        arena.t_last[i] = t_us;

        let ev = (-(dt_ms / self.tau_v_ms)).exp();
        // Phase 12 Step 1A: `s_trace` is a slow NMDA-like working-memory
        // conductance with its own `tau_nmda_ms` window; the 20 ms `tau_s_ms`
        // window below stays reserved for the causal STDP traces.
        let en = (-(dt_ms / self.tau_nmda_ms)).exp();
        let s = arena.s_trace[i] * en;
        arena.s_trace[i] = s;
        let mut v = self.v_rest + (arena.v[i] - self.v_rest) * ev;
        if drive > 0.0 {
            // Phase 12 Step 1A: bounded NMDA carry-over on excitatory
            // associative neurons lets cell assemblies hold recent context
            // across inter-event gaps (Boundary 3: the trace ONLY decays on
            // event arrival — zero background current when idle).
            if arena.region_id[i] == REGION_ASSOCIATIVE && !arena.is_inhibitory(id) {
                let nmda_carry = self.nmda_gain * s.min(2.5);
                v += nmda_carry;
            }
            v += drive;
        } else {
            // Phase 12 Step 1A: signed (inhibitory) drive passes through
            // directly, clamped at the biological reversal-potential floor so
            // inhibition cannot drive `v` to `-infinity`.
            v += drive;
            v = v.max(-1.5);
        }
        let et = (-(dt_ms / self.tau_theta_ms)).exp();
        let mut theta = self.theta0 + (arena.theta[i] - self.theta0) * et;
        let es = (-(dt_ms / self.tau_s_ms)).exp();
        // Phase 11 Step 1B: analytic decay of the causal STDP traces over the
        // same exponential window (tau_s_ms = 20 ms, standard biological STDP).
        let mut pre_tr = arena.pre_trace[i] * es;
        let mut post_tr = arena.post_trace[i] * es;
        // Tsodyks-Markram resource recovery: x = 1 - (1 - x) * exp(-dt/tau_rec)
        let er = (-(dt_ms / self.tau_rec_ms)).exp();
        let x = 1.0 - (1.0 - arena.x_resource[i]) * er;
        arena.x_resource[i] = x;

        // 2) Refractory period check.
        let in_refractory = arena.t_spike[i] != u64::MAX
            && t_us.wrapping_sub(arena.t_spike[i]) < self.t_ref_us;
        if in_refractory {
            arena.v[i] = v;
            arena.theta[i] = theta;
            arena.s_trace[i] = s;
            arena.pre_trace[i] = pre_tr;
            arena.post_trace[i] = post_tr;
            arena.update_sigma(id, false, self.sigma_alpha);
            return None;
        }

        // Regional sigma homeostasis gain on the threshold.
        let gain = arena.sigma_gain(id);

        let mut release = 0.0f32;
        let spiked = v >= theta * gain;
        if spiked {
            // 3) Presynaptic depression at spike time.
            release = self.u_se * x;
            arena.x_resource[i] = x - release;
            // Membran reset + threshold increase.
            v = self.v_reset;
            theta += self.delta_theta;
            arena.t_spike[i] = t_us;
            arena.spike_count[i] += 1;
            arena.s_trace[i] = s + 1.0;
            // Phase 11 Step 1B: stamp BOTH causal STDP traces on a spike.
            pre_tr += 1.0;
            post_tr += 1.0;
        }

        arena.v[i] = v;
        arena.theta[i] = theta;
        arena.pre_trace[i] = pre_tr;
        arena.post_trace[i] = post_tr;
        arena.update_sigma(id, spiked, self.sigma_alpha);

        if spiked && arena.is_mature(id) {
            Some(release)
        } else {
            None
        }
    }

    /// Analytic decay of neuron `id`'s presynaptic STDP trace to `now_us`:
    /// `pre_trace * exp(-(now - t_last) / tau_ms)` (zero heap, Boundary 3 —
    /// no fixed `dt = 1 ms` stepping). Returns `0.0` for never-fired neurons.
    #[inline]
    pub fn decayed_pre_trace(arena: &NeuronArena, id: u32, now_us: u64, tau_ms: f32) -> f32 {
        if arena.t_last[id as usize] == u64::MAX {
            return 0.0;
        }
        let dt_ms = now_us.saturating_sub(arena.t_last[id as usize]) as f32 / 1000.0;
        arena.pre_trace[id as usize] * (-(dt_ms / tau_ms)).exp()
    }

    /// Analytic decay of neuron `id`'s postsynaptic STDP trace to `now_us`:
    /// `post_trace * exp(-(now - t_last) / tau_ms)` (zero heap, Boundary 3).
    /// Returns `0.0` for never-fired neurons.
    #[inline]
    pub fn decayed_post_trace(arena: &NeuronArena, id: u32, now_us: u64, tau_ms: f32) -> f32 {
        if arena.t_last[id as usize] == u64::MAX {
            return 0.0;
        }
        let dt_ms = now_us.saturating_sub(arena.t_last[id as usize]) as f32 / 1000.0;
        arena.post_trace[id as usize] * (-(dt_ms / tau_ms)).exp()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::neuron_arena::{REGION_SENSORY, NEURON_CAPACITY};

    /// Phase 12 Step 1A: Dale's Law 80/20 E/I lateral inhibition + NMDA slow
    /// working-memory trace on the main arena.
    #[test]
    fn dale_inhibitory_interneuron_hyperpolarizes_competitor_and_nmda_holds_trace() {
        let mut arena = NeuronArena::new(NEURON_CAPACITY);
        // 80 sensory neurons (ids 0..79) so associative ids start at 80:
        // 81 excitatory competitor, 82 cold excitatory control,
        // 84 GABAergic interneuron (84 % 5 == 4).
        for _ in 0..80 {
            arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
        }
        for _ in 0..5 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).unwrap();
        }
        assert!(arena.is_inhibitory(84));
        assert!(!arena.is_inhibitory(81));
        assert!(!arena.is_inhibitory(82));
        // Sensory neurons are never inhibitory regardless of id.
        assert!(!arena.is_inhibitory(79));

        let alif = EventDrivenAlif::default();
        assert!((alif.tau_nmda_ms - 180.0).abs() < 1e-6);
        assert!((alif.nmda_gain - 0.10).abs() < 1e-6);
        // Keep the fast STDP window intact at 20 ms.
        assert!((alif.tau_s_ms - 20.0).abs() < 1e-6);

        // Calibrate homeostatic gain to ~1.0 (sigma_est = regional target) and
        // seed the biological resting threshold so the comparison is exact.
        let assoc_target = NeuronArena::sigma_target(REGION_ASSOCIATIVE);
        for id in [81u32, 82, 83, 84] {
            arena.sigma_est[id as usize] = assoc_target;
            arena.theta[id as usize] = 1.0;
        }

        // --- Dale's Law lateral inhibition -------------------------------
        // Interneuron 84 fires and delivers signed negative current.
        let release = alif.on_event(&mut arena, 84, 0, 1.2).expect("84 must spike");
        assert!(release > 0.0);
        // Daemon-identical propagation formula for an inhibitory source.
        let w = 0.5f32;
        let post_drive = -0.60 * release * w * 10.0;
        assert!(post_drive < 0.0);
        // The competing excitatory neuron is hyperpolarized, never below the
        // biological reversal-potential floor.
        alif.on_event(&mut arena, 81, 1_000, post_drive);
        let v_target = arena.v[81 as usize];
        assert!(v_target < 0.0, "inhibition must lower v, got {v_target}");
        assert!(v_target >= -1.5, "inhibition must respect the -1.5 floor");
        // Extreme inhibition clamps exactly at the reversal floor.
        alif.on_event(&mut arena, 81, 2_000, -50.0);
        assert!((arena.v[81 as usize] + 1.5).abs() < 1e-6);

        // --- NMDA slow working-memory trace -------------------------------
        // Warm excitatory neuron 83 spikes at t = 0, stamping s_trace.
        alif.on_event(&mut arena, 83, 0, 1.2).expect("83 must spike");
        assert!((arena.s_trace[83 as usize] - 1.0).abs() < 1e-6);
        // Across a 100 ms gap the trace decays with tau_nmda_ms = 180 ms.
        let s_expected = (-(100.0f32 / 180.0)).exp();
        alif.on_event(&mut arena, 83, 100_000, 0.0);
        assert!((arena.s_trace[83 as usize] - s_expected).abs() < 1e-5);
        // Re-calibrate the gain (quiet events pull sigma_est down slightly).
        arena.sigma_est[82 as usize] = assoc_target;
        arena.sigma_est[83 as usize] = assoc_target;
        // Same sub-threshold cue (0.995 < theta): the cold neuron 82 stays
        // silent...
        alif.on_event(&mut arena, 82, 100_000, 0.995);
        assert_eq!(arena.t_spike[82 as usize], u64::MAX, "cold neuron must stay silent");
        // ...while the warm neuron crosses threshold thanks to the NMDA
        // carry-over (v = 0.995 + 0.10 * exp(-100/180) ~ 1.052 >= theta ~ 1.050).
        assert!(
            alif.on_event(&mut arena, 83, 100_000, 0.995).is_some(),
            "NMDA carry-over must let the warm neuron fire"
        );
    }
}