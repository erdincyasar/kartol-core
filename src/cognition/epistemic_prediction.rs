//! Phase 6 / Faz 3A — Zero-Heap Epistemic Prediction Engine.
//!
//! Computes bounded numeric epistemic signals ([`EpistemicSignal`]) from the
//! explicit symbolic rule layer ([`RuleTable`](super::epistemic_bridge::RuleTable)).
//! The signals measure surprise (prediction error), failed expectations
//! (omission), and model uncertainty so they can feed the existing Basal
//! Ganglia D1/D2 competition as event-driven curiosity drive.
//!
//! Invariants:
//! - 100% zero-heap: every state lives in `Copy` / stack arrays.
//! - No action selection here: only bounded `f32` signals are produced.

use super::epistemic_bridge::{RuleStatus, RuleTable, TransitionRule};

/// Maximum number of simultaneously tracked learned expectations.
pub const MAX_PENDING_EXPECTATIONS: usize = 16;

/// Prediction-error penalty charged per violated (mismatched or omitted) rule expectation.
pub const EXPECTATION_VIOLATION_PENALTY: f32 = 1.0;

/// Upper bound of the combined epistemic curiosity drive.
pub const DRIVE_MAX: f32 = 2.2;

// Compile-time zero-heap / bounded-size guarantees.
const _: () = assert!(core::mem::size_of::<EpistemicSignal>() <= 32);
const _: () = assert!(core::mem::size_of::<PendingExpectation>() <= 16);

/// Bounded epistemic signal emitted for one event or one expiry sweep.
#[derive(Clone, Copy, Debug, Default)]
pub struct EpistemicSignal {
    /// Surprise excess + violated rule expectation (`>= 0.0`).
    pub prediction_error: f32,
    /// `0.0` or `1.0`: learned expectation failed to arrive within event window.
    pub omission: f32,
    /// `0.0..=1.0`: `1.0 - confidence` of best matching rule.
    pub uncertainty: f32,
    /// `0.0..=2.2`: combined event-driven epistemic curiosity drive.
    pub drive: f32,
    /// `(pre_feature, expected_post_feature)` when mismatch/omission occurs.
    pub violated_rule: Option<(u16, u16)>,
}

impl EpistemicSignal {
    /// Combine the numeric channels into the bounded curiosity drive.
    #[inline]
    fn finalize(mut self) -> Self {
        self.prediction_error = self.prediction_error.max(0.0).min(DRIVE_MAX);
        self.uncertainty = self.uncertainty.clamp(0.0, 1.0);
        self.drive = (self.prediction_error + self.omission + self.uncertainty).clamp(0.0, DRIVE_MAX);
        self
    }

    /// Phase 10 Step 2A: selective biological dopamine for epistemic learning
    /// progress (Noisy-TV resistant, zero-heap pure function).
    ///
    /// - Refuted / omitted expectations (`prediction_error > 0.0 || omission > 0.0`)
    ///   yield `0.0`: a contradicted expectation raises epistemic error and
    ///   noradrenaline, NOT dopamine — this blocks random Noisy-TV channels
    ///   that keep refuting rules.
    /// - Otherwise, if the best matching rule is confident (`uncertainty < 0.85`),
    ///   the prediction was confirmed by the world: mastery reward `0.12`.
    /// - Otherwise (unrefuted first-encounter discovery on a genuinely new
    ///   feature transition), a small exploration spark `0.07` lets coherent
    ///   multi-step bursts cross `REPLAY_MIN_DOPAMINE = 0.35`.
    #[inline]
    pub fn learning_dopamine_delta(&self) -> f32 {
        if self.prediction_error > 0.0 || self.omission > 0.0 {
            0.0
        } else if self.uncertainty < 0.85 {
            0.12
        } else {
            0.07
        }
    }
}

/// A learned expectation: feature `pre_feature` should be followed by
/// `expected_post_feature` within `window_us`.
#[derive(Clone, Copy, Debug)]
struct PendingExpectation {
    pre_feature: u16,
    expected_post: u16,
    deadline_us: u64,
    active: bool,
}

impl Default for PendingExpectation {
    fn default() -> Self {
        Self {
            pre_feature: 0,
            expected_post: 0,
            deadline_us: 0,
            active: false,
        }
    }
}

/// Zero-heap epistemic prediction engine over the explicit rule table.
///
/// The engine owns no rule state of its own: every method operates on the
/// caller's single authoritative [`RuleTable`] (shared with `epistemic_bridge`
/// and persisted via `KRTLCHK2`), so checkpoint-loaded rules are immediately
/// visible with no duplicate rule table.
pub struct EpistemicPredictionEngine {
    pending: [PendingExpectation; MAX_PENDING_EXPECTATIONS],
    window_us: u64,
}

impl Default for EpistemicPredictionEngine {
    fn default() -> Self {
        Self::new(0)
    }
}

impl EpistemicPredictionEngine {
    /// Create an engine with the given event-window duration (microseconds).
    pub fn new(window_us: u64) -> Self {
        Self {
            pending: [PendingExpectation::default(); MAX_PENDING_EXPECTATIONS],
            window_us,
        }
    }

    #[inline]
    pub fn window_us(&self) -> u64 {
        self.window_us
    }

    /// Phase 14 Step 1B: serialize the event window and every pending
    /// expectation slot in fixed little-endian layout (cold path only,
    /// `KRTLCHK3` checkpoint): `window_us`, then
    /// `MAX_PENDING_EXPECTATIONS` × (`pre_feature`, `expected_post`,
    /// `deadline_us`, `active`).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.window_us.to_le_bytes());
        for p in self.pending.iter() {
            out.extend_from_slice(&p.pre_feature.to_le_bytes());
            out.extend_from_slice(&p.expected_post.to_le_bytes());
            out.extend_from_slice(&p.deadline_us.to_le_bytes());
            out.push(p.active as u8);
        }
    }

    /// Phase 14 Step 1B: deserialize from `bytes` starting at `cursor`;
    /// `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        const SLOT_LEN: usize = 2 + 2 + 8 + 1;
        const LEN: usize = 8 + MAX_PENDING_EXPECTATIONS * SLOT_LEN;
        if *cursor + LEN > bytes.len() {
            return Err("truncated");
        }
        let mut e = EpistemicPredictionEngine::new(0);
        e.window_us = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap());
        *cursor += 8;
        for p in e.pending.iter_mut() {
            p.pre_feature = u16::from_le_bytes(bytes[*cursor..*cursor + 2].try_into().unwrap());
            *cursor += 2;
            p.expected_post = u16::from_le_bytes(bytes[*cursor..*cursor + 2].try_into().unwrap());
            *cursor += 2;
            p.deadline_us = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap());
            *cursor += 8;
            p.active = bytes[*cursor] != 0;
            *cursor += 1;
        }
        Ok(e)
    }

    /// Register a learned expectation: after `pre_feature`, feature
    /// `expected_post` is expected within the event window. If all slots are
    /// busy, the entry with the nearest deadline is replaced.
    pub fn expect(&mut self, pre_feature: u16, expected_post: u16, now_us: u64) {
        let deadline = now_us.saturating_add(self.window_us);
        let mut slot = None;
        for (i, p) in self.pending.iter().enumerate() {
            if !p.active {
                slot = Some(i);
                break;
            }
            if p.pre_feature == pre_feature && p.expected_post == expected_post {
                // Refresh the existing expectation.
                self.pending[i].deadline_us = deadline;
                return;
            }
        }
        let idx = match slot {
            Some(i) => i,
            None => {
                let mut nearest = 0usize;
                for i in 1..MAX_PENDING_EXPECTATIONS {
                    if self.pending[i].active
                        && self.pending[i].deadline_us < self.pending[nearest].deadline_us
                    {
                        nearest = i;
                    }
                }
                nearest
            }
        };
        self.pending[idx] = PendingExpectation {
            pre_feature,
            expected_post,
            deadline_us: deadline,
            active: true,
        };
    }

    /// Observe an actual transition `pre_feature -> post_feature` at `t_us`.
    ///
    /// Records the outcome in the rule table (matched = true) and resolves any
    /// pending expectation for `pre_feature`:
    /// - expected post arrives  -> satisfied, no error;
    /// - a different post arrives -> mismatch violation (omission + prediction error).
    pub fn observe_transition(
        &mut self,
        rules: &mut RuleTable,
        pre_feature: u16,
        post_feature: u16,
        t_us: u64,
    ) -> EpistemicSignal {
        rules.record_outcome(pre_feature, post_feature, true, t_us);

        let mut signal = EpistemicSignal::default();
        if let Some(idx) = self.find_pending(pre_feature, post_feature) {
            // Expectation satisfied exactly: clear it silently.
            self.pending[idx].active = false;
        } else if let Some(idx) = self.find_expectation_for(pre_feature) {
            // Mismatch: the expected post did not arrive.
            let p = self.pending[idx];
            self.pending[idx].active = false;
            signal.prediction_error += EXPECTATION_VIOLATION_PENALTY;
            signal.omission = 1.0;
            signal.violated_rule = Some((p.pre_feature, p.expected_post));
            // Refute the violated expectation in the rule layer.
            rules.record_outcome(p.pre_feature, p.expected_post, false, t_us);
        }

        signal.uncertainty = self.uncertainty_for(rules, pre_feature);
        signal.finalize()
    }

    /// Sweep expired expectations at `now_us`. Each expectation whose deadline
    /// has passed is treated as an omission: prediction error is charged, the
    /// rule is refuted, and `violated_rule` reports the first violation found.
    pub fn step(&mut self, rules: &mut RuleTable, now_us: u64) -> EpistemicSignal {
        let mut signal = EpistemicSignal::default();
        for i in 0..MAX_PENDING_EXPECTATIONS {
            let p = self.pending[i];
            if !p.active || now_us < p.deadline_us {
                continue;
            }
            self.pending[i].active = false;
            signal.prediction_error += EXPECTATION_VIOLATION_PENALTY;
            signal.omission = 1.0;
            if signal.violated_rule.is_none() {
                signal.violated_rule = Some((p.pre_feature, p.expected_post));
            }
            rules
                .record_outcome(p.pre_feature, p.expected_post, false, p.deadline_us);
        }
        // Uncertainty reflects the best matching rule across all observed pre-features.
        let mut worst: f32 = 0.0;
        for i in 0..rules.len {
            let u = 1.0 - rules.rules[i].confidence();
            if u > worst {
                worst = u;
            }
        }
        signal.uncertainty = if rules.len == 0 { 1.0 } else { worst };
        signal.finalize()
    }

    /// `1.0 - confidence` of the best (highest-confidence, non-refuted) rule
    /// whose `pre_feature` matches; `1.0` when no rule matches at all.
    #[inline]
    pub fn uncertainty_for(&self, rules: &RuleTable, pre_feature: u16) -> f32 {
        let mut best: Option<f32> = None;
        for i in 0..rules.len {
            let r = &rules.rules[i];
            if r.pre_feature != pre_feature || r.status == RuleStatus::Refuted {
                continue;
            }
            let c = r.confidence();
            if best.map_or(true, |b| c > b) {
                best = Some(c);
            }
        }
        best.map_or(1.0, |c| (1.0 - c).clamp(0.0, 1.0))
    }

    /// Best matching (highest-confidence, non-refuted) rule for `pre_feature`.
    #[inline]
    pub fn best_match<'a>(&self, rules: &'a RuleTable, pre_feature: u16) -> Option<&'a TransitionRule> {
        let mut best: Option<&'a TransitionRule> = None;
        for i in 0..rules.len {
            let r = &rules.rules[i];
            if r.pre_feature != pre_feature || r.status == RuleStatus::Refuted {
                continue;
            }
            if best.map_or(true, |b| r.confidence() > b.confidence()) {
                best = Some(r);
            }
        }
        best
    }

    #[inline]
    fn find_pending(&self, pre_feature: u16, post_feature: u16) -> Option<usize> {
        (0..MAX_PENDING_EXPECTATIONS).find(|&i| {
            let p = &self.pending[i];
            p.active && p.pre_feature == pre_feature && p.expected_post == post_feature
        })
    }

    #[inline]
    fn find_expectation_for(&self, pre_feature: u16) -> Option<usize> {
        (0..MAX_PENDING_EXPECTATIONS).find(|&i| {
            let p = &self.pending[i];
            p.active && p.pre_feature == pre_feature
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> EpistemicPredictionEngine {
        EpistemicPredictionEngine::new(1_000)
    }

    #[test]
    fn default_signal_is_zero() {
        let s = EpistemicSignal::default();
        assert_eq!(s.prediction_error, 0.0);
        assert_eq!(s.omission, 0.0);
        assert_eq!(s.uncertainty, 0.0);
        assert_eq!(s.drive, 0.0);
        assert!(s.violated_rule.is_none());
    }

    #[test]
    fn unknown_pre_feature_is_maximally_uncertain() {
        let e = engine();
        let rules = RuleTable::new();
        assert_eq!(e.uncertainty_for(&rules, 7), 1.0);
        assert!(e.best_match(&rules, 7).is_none());
    }

    #[test]
    fn satisfied_expectation_emits_no_error() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        e.expect(5, 9, 0);
        let s = e.observe_transition(&mut rules, 5, 9, 100);
        assert_eq!(s.prediction_error, 0.0);
        assert_eq!(s.omission, 0.0);
        assert!(s.violated_rule.is_none());
    }

    #[test]
    fn mismatched_post_charges_violation_and_omission() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        e.expect(5, 9, 0);
        let s = e.observe_transition(&mut rules, 5, 11, 100);
        assert!(s.prediction_error >= EXPECTATION_VIOLATION_PENALTY);
        assert_eq!(s.omission, 1.0);
        assert_eq!(s.violated_rule, Some((5, 9)));
    }

    #[test]
    fn expired_expectation_triggers_omission_in_step() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        e.expect(3, 4, 0);
        let s = e.step(&mut rules, 1_500); // window is 1_000us -> expired
        assert_eq!(s.omission, 1.0);
        assert!(s.prediction_error >= EXPECTATION_VIOLATION_PENALTY);
        assert_eq!(s.violated_rule, Some((3, 4)));
    }

    #[test]
    fn step_before_deadline_is_quiet() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        e.expect(3, 4, 0);
        let s = e.step(&mut rules, 500);
        assert_eq!(s.omission, 0.0);
        assert_eq!(s.prediction_error, 0.0);
        assert!(s.violated_rule.is_none());
    }

    #[test]
    fn violated_expectation_penalizes_rule_confidence() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        // Learn rule 5->9 twice (verified), then expect and violate it.
        e.observe_transition(&mut rules, 5, 9, 0);
        e.observe_transition(&mut rules, 5, 9, 10);
        let conf_before = e.best_match(&rules, 5).map_or(0.0, |r| r.confidence());
        e.expect(5, 9, 20);
        let s = e.step(&mut rules, 2_000); // never arrives -> omission + violation
        assert_eq!(s.omission, 1.0);
        assert_eq!(s.violated_rule, Some((5, 9)));
        // The rule layer must register the failed expectation: either the rule
        // is refuted outright or its confidence drops below its verified level.
        let r = e.best_match(&rules, 5);
        assert!(r.is_none() || r.unwrap().status == RuleStatus::Refuted || r.unwrap().confidence() < conf_before);
    }

    #[test]
    fn uncertainty_reflects_best_rule_confidence() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        // One success out of one observation -> confidence 2/3.
        e.observe_transition(&mut rules, 5, 9, 0);
        let u = e.uncertainty_for(&rules, 5);
        assert!((u - (1.0 - 2.0 / 3.0)).abs() < 1e-6);
        assert!(u >= 0.0 && u <= 1.0);
    }

    #[test]
    fn drive_is_bounded_by_max() {
        let mut e = engine();
        let mut rules = RuleTable::new();
        // Saturate the pending slots with distinct expectations, then expire all at once.
        for i in 0..MAX_PENDING_EXPECTATIONS {
            e.expect(i as u16, (i + 100) as u16, 0);
        }
        let s = e.step(&mut rules, 10_000);
        assert!(s.drive <= DRIVE_MAX);
        assert!(s.prediction_error >= 0.0 && s.prediction_error <= DRIVE_MAX);
        assert!(s.omission == 0.0 || s.omission == 1.0);
    }

    #[test]
    fn fresh_engine_sees_checkpoint_loaded_rules() {
        // Simulate a KRTLCHK2 checkpoint resume: the rule table is populated
        // elsewhere (by epistemic_bridge / checkpoint load), then a brand-new
        // engine must immediately recognize the verified rule without relearning.
        let mut rules = RuleTable::new();
        for t in 0..6u64 {
            rules.record_outcome(5, 9, true, t * 10);
        }
        assert_eq!(rules.rules[0].status, RuleStatus::Verified);

        let e = engine();
        let r = e.best_match(&rules, 5).expect("verified rule must be visible");
        assert_eq!(r.status, RuleStatus::Verified);
        assert_eq!((r.pre_feature, r.post_feature), (5, 9));
        let u = e.uncertainty_for(&rules, 5);
        assert!((u - (1.0 - r.confidence())).abs() < 1e-6);
    }

    #[test]
    fn engine_is_stack_bounded() {
        // Zero-heap sanity: the whole engine lives in a fixed-size stack frame.
        const _: () = assert!(core::mem::size_of::<EpistemicPredictionEngine>() < 8192);
        let e = engine();
        // No internal rule table: an empty external table is maximally uncertain.
        let rules = RuleTable::new();
        assert_eq!(e.uncertainty_for(&rules, 0), 1.0);
    }

    /// Phase 10 Step 2A: learning-progress dopamine rewards confirmed mastery
    /// and novel discovery sparks, but NEVER pays refuted / omitted signals
    /// (Noisy-TV resistance).
    #[test]
    fn learning_dopamine_rewards_mastery_and_blocks_refutation() {
        // Refuted expectation -> zero dopamine.
        let refuted = EpistemicSignal {
            prediction_error: 1.0,
            omission: 0.0,
            uncertainty: 0.2,
            ..Default::default()
        };
        assert_eq!(refuted.learning_dopamine_delta(), 0.0);

        // Omitted expectation -> zero dopamine even with tiny uncertainty.
        let omitted = EpistemicSignal {
            prediction_error: 0.0,
            omission: 1.0,
            uncertainty: 0.1,
            ..Default::default()
        };
        assert_eq!(omitted.learning_dopamine_delta(), 0.0);

        // Unrefuted first-encounter discovery (high uncertainty) -> 0.07 spark.
        let novel = EpistemicSignal {
            prediction_error: 0.0,
            omission: 0.0,
            uncertainty: 1.0,
            ..Default::default()
        };
        assert_eq!(novel.learning_dopamine_delta(), 0.07);

        // Confirmed prediction on a known transition (low uncertainty) -> 0.12.
        let confirmed = EpistemicSignal {
            prediction_error: 0.0,
            omission: 0.0,
            uncertainty: 0.5,
            ..Default::default()
        };
        assert_eq!(confirmed.learning_dopamine_delta(), 0.12);

        // End-to-end: a satisfied learned expectation pays mastery dopamine,
        // while a violated one pays nothing.
        let mut e = engine();
        let mut rules = RuleTable::new();
        e.expect(5, 9, 0);
        let good = e.observe_transition(&mut rules, 5, 9, 100);
        assert!(good.learning_dopamine_delta() > 0.0);
        e.expect(5, 9, 200);
        let bad = e.observe_transition(&mut rules, 5, 11, 300);
        assert_eq!(bad.learning_dopamine_delta(), 0.0);
    }
}