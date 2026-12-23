//! Endogenous pacemaker: nested slow oscillation (SO, 1-2 Hz) and spindle
//! (12 Hz) rhythms emitting ONLY discrete `EventSource::Internal` spikes.
//! Continuous current injection is forbidden. Each wave excites a fixed
//! small number (`SEED_COUNT = 16`) of pacemaker neurons.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::arena::neuron_arena::NeuronArena;
use crate::neuron::ed_alif::EventDrivenAlif;

/// Pacemaker neurons excited per wave.
pub const SEED_COUNT: usize = 16;

pub struct EndogenousPacemaker {
    /// Slow oscillation period (us). 1.5 Hz -> 666_667 us (inside 1-2 Hz).
    pub so_period_us: u64,
    /// Spindle period (us). 12 Hz -> 83_333 us.
    pub spindle_period_us: u64,
    next_so_us: u64,
    next_spindle_us: u64,
    rng: StdRng,
}

impl EndogenousPacemaker {
    pub fn new(seed: u64) -> Self {
        let so = 666_667u64; // 1.5 Hz
        let spindle = 83_333u64; // 12 Hz
        EndogenousPacemaker {
            so_period_us: so,
            spindle_period_us: spindle,
            next_so_us: so,
            next_spindle_us: spindle,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Next discrete internal event time and whether it is an SO wave.
    pub fn next_event(&self) -> (u64, bool) {
        if self.next_so_us <= self.next_spindle_us {
            (self.next_so_us, true)
        } else {
            (self.next_spindle_us, false)
        }
    }

    /// Advance schedule past time `t` (no allocation).
    ///
    /// Phase 16 Step 1A: O(1) catch-up via integer division (guarded against
    /// zero period and `u64` overflow) instead of a per-beat `while` loop,
    /// so resuming a 1-month checkpoint (`t ≈ 2.6e12 us`) is instant.
    pub fn advance(&mut self, t: u64) {
        if self.so_period_us > 0 && self.next_so_us <= t {
            let steps = (t - self.next_so_us) / self.so_period_us + 1;
            self.next_so_us = self
                .next_so_us
                .saturating_add(steps.saturating_mul(self.so_period_us));
        }
        if self.spindle_period_us > 0 && self.next_spindle_us <= t {
            let steps = (t - self.next_spindle_us) / self.spindle_period_us + 1;
            self.next_spindle_us = self
                .next_spindle_us
                .saturating_add(steps.saturating_mul(self.spindle_period_us));
        }
    }

    /// Excite up to `SEED_COUNT` pacemaker neurons for one wave.
    /// Returns the number of neurons excited.
    pub fn seed_wave(
        &mut self,
        arena: &mut NeuronArena,
        alif: &EventDrivenAlif,
        t_us: u64,
        drive: f32,
    ) -> usize {
        let mut seeds = [0u32; SEED_COUNT];
        let mut n = 0;
        // Deterministic scan over the pacemaker bitset; jitter via RNG.
        for p in 0..arena.n_partitions() {
            if n >= SEED_COUNT {
                break;
            }
            arena.for_each_active_in_partition(p, &mut |id| {
                if n < SEED_COUNT && arena.is_pacemaker(id) {
                    seeds[n] = id;
                    n += 1;
                }
            });
        }
        for k in 0..n {
            let jitter = self.rng.gen_range(0..(self.spindle_period_us / 4).max(1));
            let _ = alif.on_event(arena, seeds[k], t_us + jitter, drive);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::EndogenousPacemaker;
    use std::time::Instant;

    /// Phase 16 Step 1A: resuming a ~1-month checkpoint must be O(1), not a
    /// 31+ million iteration `while` loop.
    #[test]
    fn advance_o1_handles_one_month_jump_instantly() {
        let t = 30 * 86_400 * 1_000_000u64; // 30 days in microseconds
        let mut pm = EndogenousPacemaker::new(42);
        let start = Instant::now();
        pm.advance(t);
        let elapsed = start.elapsed();

        assert!(pm.next_so_us > t, "SO schedule must be past t");
        assert!(pm.next_so_us - t <= pm.so_period_us, "SO within one period");
        assert!(pm.next_spindle_us > t, "spindle schedule must be past t");
        assert!(
            pm.next_spindle_us - t <= pm.spindle_period_us,
            "spindle within one period"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(1),
            "O(1) advance must be instant, took {elapsed:?}"
        );
    }
}