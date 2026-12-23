//! Dentate gate barrier: a feed-forward inhibitory passage that brakes
//! hyperexcitation propagation between clusters. NOT coupled to serotonin.

pub struct DentateGate {
    /// Firing-rate threshold where inhibition starts to bite (Hz).
    pub r_th: f32,
    /// Sigmoid steepness.
    pub kappa: f32,
    /// Critical seizure rate: transmission is cut to 0.0 above this.
    pub r_seizure: f32,
    /// When false, the gate is bypassed (gain = 1.0).
    pub enabled: bool,
    /// Current transmission gain.
    pub gain: f32,
}

impl Default for DentateGate {
    fn default() -> Self {
        DentateGate {
            r_th: 30.0,
            kappa: 5.0,
            r_seizure: 80.0,
            enabled: true,
            gain: 1.0,
        }
    }
}

impl DentateGate {
    /// Update the gate with the source-cluster firing rate `r_in` (Hz).
    pub fn update(&mut self, r_in: f32) -> f32 {
        if !self.enabled {
            self.gain = 1.0;
            return 1.0;
        }
        if r_in > self.r_seizure {
            // Critical seizure threshold exceeded: cut transmission.
            self.gain = 0.0;
            return 0.0;
        }
        let g = 1.0 / (1.0 + ((r_in - self.r_th) / self.kappa).exp());
        self.gain = g;
        g
    }

    /// Apply the gate to an inter-cluster transmission current.
    #[inline]
    pub fn filter(&self, current: f32) -> f32 {
        if current < 0.0 {
            current.max(-12.0)
        } else {
            current * self.gain
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dentate_gate_preserves_signed_inhibition_during_seizure_cutoff() {
        let gate = DentateGate {
            gain: 0.0,
            ..Default::default()
        };
        assert_eq!(gate.filter(5.0), 0.0);
        assert_eq!(gate.filter(-3.5), -3.5);
        assert_eq!(gate.filter(-50.0), -12.0);
    }
}