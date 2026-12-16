//! Event-Driven ALIF + Tsodyks-Markram short-term depression (STD).
//!
//! There is NO fixed `dt = 1ms` loop: every state update happens on event
//! arrival using analytic exponential integration over the elapsed time.

use crate::arena::neuron_arena::NeuronArena;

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
    /// s_trace decay time constant (ms).
    pub tau_s_ms: f32,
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
        let mut v = self.v_rest + (arena.v[i] - self.v_rest) * ev + drive;
        let et = (-(dt_ms / self.tau_theta_ms)).exp();
        let mut theta = self.theta0 + (arena.theta[i] - self.theta0) * et;
        let es = (-(dt_ms / self.tau_s_ms)).exp();
        let s = arena.s_trace[i] * es;
        arena.s_trace[i] = s;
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
        }

        arena.v[i] = v;
        arena.theta[i] = theta;
        arena.s_trace[i] = arena.s_trace[i];
        arena.update_sigma(id, spiked, self.sigma_alpha);

        if spiked && arena.is_mature(id) {
            Some(release)
        } else {
            None
        }
    }
}