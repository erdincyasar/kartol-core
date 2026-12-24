//! Neuromodulator bus: ONLY cognitive signals (dopamine, noradrenaline,
//! acetylcholine, serotonin) plus an O(1) incremental Hawkes intensity and
//! a Surprise z-score pre-filter. Hardware metrics are NOT bound here (that
//! is the exclusive job of `crate::governor::HardwareGovernor`).

/// Phase 8 per-channel decay time constants (milliseconds).
pub const TAU_DOPAMINE_MS: f32 = 1_500.0;
pub const TAU_NORADRENALINE_MS: f32 = 3_000.0;
pub const TAU_ACETYLCHOLINE_MS: f32 = 5_000.0;
pub const TAU_SEROTONIN_MS: f32 = 20_000.0;

/// Phase 16 Step 1A: adaptive Welford cap. Beyond this many samples the
/// count is pinned and `s_m2` is decayed once per new sample, so the
/// surprise detector keeps adapting to regime shifts instead of freezing
/// (`d / s_count -> 0`) after 100k+ constant steps.
const WELFORD_COUNT_CAP: f64 = 1024.0;

/// Phase 18 Step 3B: attention/arousal gains of the decoupled prediction
/// error routing (`route_prediction_error`).
pub const PE_ACH_GAIN: f32 = 0.35;
pub const PE_NE_GAIN: f32 = 0.25;

/// Welford-style incremental surprise statistics (O(1), no allocation).
pub struct NeuromodulatorBus {
    pub dopamine: f32,
    pub noradrenaline: f32,
    pub acetylcholine: f32,
    pub serotonin: f32,

    // O(1) incremental Hawkes density: lambda = base + beta * accum,
    // accum decays exponentially between events.
    pub hawkes_base: f32,
    pub hawkes_alpha: f32,
    pub hawkes_beta: f32,
    pub hawkes_lambda: f32,
    accum: f32,
    last_event_us: u64,

    // Surprise z-score (Welford).
    s_count: f64,
    s_mean: f64,
    s_m2: f64,
}

impl Default for NeuromodulatorBus {
    fn default() -> Self {
        NeuromodulatorBus {
            dopamine: 0.0,
            noradrenaline: 0.0,
            acetylcholine: 0.0,
            serotonin: 0.0,
            hawkes_base: 0.1,
            hawkes_alpha: 0.01, // per ms
            hawkes_beta: 0.5,
            hawkes_lambda: 0.1,
            accum: 0.0,
            last_event_us: 0,
            s_count: 0.0,
            s_mean: 0.0,
            s_m2: 0.0,
        }
    }
}

impl NeuromodulatorBus {
    /// Exponential decay of all cognitive signals over `dt_ms`.
    pub fn tick(&mut self, dt_ms: f32, tau_ms: f32) {
        let k = (-(dt_ms / tau_ms)).exp();
        self.dopamine *= k;
        self.noradrenaline *= k;
        self.acetylcholine *= k;
        self.serotonin *= k;
    }

    /// Phase 8: decoupled per-channel exponential decay. Each cognitive
    /// channel relaxes with its own time constant (DA = 1.5 s, NE = 3.0 s,
    /// ACh = 5.0 s, 5-HT = 20.0 s) instead of a single shared `tau_ms`.
    /// Zero heap allocation; [`tick`](Self::tick) stays intact for
    /// backward compatibility.
    pub fn tick_decoupled(&mut self, dt_ms: f32) {
        self.dopamine *= (-(dt_ms / TAU_DOPAMINE_MS)).exp();
        self.noradrenaline *= (-(dt_ms / TAU_NORADRENALINE_MS)).exp();
        self.acetylcholine *= (-(dt_ms / TAU_ACETYLCHOLINE_MS)).exp();
        self.serotonin *= (-(dt_ms / TAU_SEROTONIN_MS)).exp();
    }

    /// O(1) incremental Hawkes density update at event time `t_us`.
    pub fn hawkes_event(&mut self, t_us: u64) {
        let dt_ms = t_us.saturating_sub(self.last_event_us) as f32 / 1000.0;
        self.last_event_us = t_us;
        self.accum *= (-(dt_ms * self.hawkes_alpha)).exp();
        self.accum += 1.0;
        self.hawkes_lambda = self.hawkes_base + self.hawkes_beta * self.accum;
    }

    /// Incremental surprise z-score (Welford); returns the z-score.
    ///
    /// Phase 16 Step 1A: once `s_count` reaches [`WELFORD_COUNT_CAP`] it is
    /// pinned there and `s_m2` is decayed by `(CAP - 1) / CAP` per new
    /// sample, keeping the estimator responsive across checkpoints. The
    /// checkpoint format (`snapshot_internal` / `restore_internal`) is
    /// untouched.
    pub fn surprise_zscore(&mut self, x: f32) -> f32 {
        if self.s_count >= WELFORD_COUNT_CAP {
            self.s_m2 *= (WELFORD_COUNT_CAP - 1.0) / WELFORD_COUNT_CAP;
            // s_count stays pinned at the cap (never grows past it).
        } else {
            self.s_count += 1.0;
        }
        let d = x as f64 - self.s_mean;
        self.s_mean += d / self.s_count;
        self.s_m2 += d * (x as f64 - self.s_mean);
        let var = if self.s_count > 1.0 {
            self.s_m2 / (self.s_count - 1.0)
        } else {
            0.0
        };
        let std = var.sqrt();
        if std < 1e-9 {
            0.0
        } else {
            ((x as f64 - self.s_mean) / std) as f32
        }
    }

    /// Snapshot internal Hawkes & Welford state for binary checkpointing.
    pub fn snapshot_internal(&self) -> (f32, u64, f64, f64, f64) {
        (self.accum, self.last_event_us, self.s_count, self.s_mean, self.s_m2)
    }

    /// Restore internal Hawkes & Welford state from a verified checkpoint.
    pub fn restore_internal(
        &mut self,
        accum: f32,
        last_event_us: u64,
        s_count: f64,
        s_mean: f64,
        s_m2: f64,
    ) {
        self.accum = accum;
        self.last_event_us = last_event_us;
        self.s_count = s_count;
        self.s_mean = s_mean;
        self.s_m2 = s_m2;
    }

    /// Pre-filter: only surprises beyond `z_thresh` pass into the cognitive
    /// pipeline.
    #[inline]
    pub fn prefilter(&self, z: f32, z_thresh: f32) -> bool {
        z > z_thresh
    }

    /// Phase 18 Step 3B: route a prediction-error (PE) signal to attention
    /// (acetylcholine) and arousal (noradrenaline) WITHOUT a blind negative
    /// dopamine penalty. A positive PE raises only `acetylcholine` and
    /// `noradrenaline` (clamped to `[0.0, 1.0]`); `dopamine` is never
    /// depressed by PE alone and `serotonin` is never touched here
    /// (Boundary 1: hardware-bound serotonin stays exclusive to
    /// `HardwareGovernor`). Zero heap allocation.
    pub fn route_prediction_error(&mut self, pe: f32) {
        if pe > 0.0 {
            self.acetylcholine = (self.acetylcholine + pe * PE_ACH_GAIN).clamp(0.0, 1.0);
            self.noradrenaline = (self.noradrenaline + pe * PE_NE_GAIN).clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::NeuromodulatorBus;

    /// Phase 18 Step 3B: a positive prediction error raises attention
    /// (acetylcholine) and arousal (noradrenaline) but must NOT apply a
    /// blind negative dopamine penalty; serotonin is never touched.
    #[test]
    fn prediction_error_routes_to_attention_without_blind_dopamine_penalty() {
        let mut bus = NeuromodulatorBus::default();
        bus.dopamine = 0.5;
        bus.serotonin = 0.3;

        bus.route_prediction_error(0.8);

        assert!(
            bus.acetylcholine > 0.0 && bus.acetylcholine <= 1.0,
            "PE must raise acetylcholine within [0, 1], got {}",
            bus.acetylcholine
        );
        assert!(
            bus.noradrenaline > 0.0 && bus.noradrenaline <= 1.0,
            "PE must raise noradrenaline within [0, 1], got {}",
            bus.noradrenaline
        );
        assert!(
            bus.dopamine >= 0.5,
            "PE must not apply a blind negative dopamine penalty, got {}",
            bus.dopamine
        );
        assert!(
            (bus.serotonin - 0.3).abs() < f32::EPSILON,
            "serotonin must never be touched by PE routing"
        );

        // A non-positive PE routes nowhere (no blind punishment anywhere).
        let mut bus2 = NeuromodulatorBus::default();
        bus2.route_prediction_error(-0.9);
        bus2.route_prediction_error(0.0);
        assert_eq!(bus2.acetylcholine, 0.0);
        assert_eq!(bus2.noradrenaline, 0.0);
        assert_eq!(bus2.dopamine, 0.0);

        // Saturation: repeated large PEs clamp at 1.0.
        let mut bus3 = NeuromodulatorBus::default();
        for _ in 0..10 {
            bus3.route_prediction_error(1.0);
        }
        assert!(bus3.acetylcholine <= 1.0 && bus3.noradrenaline <= 1.0);
    }

    /// Phase 16 Step 1A: after 100k constant samples the capped Welford
    /// estimator must still respond strongly to a regime shift and adapt its
    /// mean toward the new level instead of freezing at the old one.
    #[test]
    fn welford_adapts_after_100k_constant_steps_on_regime_shift() {
        let mut bus = NeuromodulatorBus::default();
        for _ in 0..100_000 {
            bus.surprise_zscore(1.0);
        }
        // First shifted sample: strong surprise response.
        let first_shift = bus.surprise_zscore(5.0);
        assert!(
            first_shift > 5.0,
            "regime shift must produce a strong z-score, got {first_shift}"
        );
        for _ in 1..20 {
            bus.surprise_zscore(5.0);
        }
        // Uncapped Welford would leave s_mean at ~1.0008 (d/100k per step);
        // the capped estimator moves materially toward 5.0.
        assert!(
            bus.s_mean > 1.05,
            "s_mean must adapt toward the new regime, got {}",
            bus.s_mean
        );
    }
}