//! Phase 21 — Design B: Zero-Heap Distributed Social Appraisal & Social Prediction Error (SPE).
//!
//! Replaces blind unconditional `dopamine += 0.25` and fixed positive STDP/BTSP credit with
//! an orthogonal, event-driven social valuation loop:
//! - **Valence Prediction Error (`valence_pe = v_obs - expected_valence`)**: distinguishes
//!   positive feedback, negative/correction feedback, and neutral utterances.
//! - **Timing Surprise (`timing_surprise`)**: treats delayed replies as *unexpected*
//!   (raising NE/ACh attention/volatility) WITHOUT miscategorizing delay as negative valence.
//! - **Explicit Social Omission**: fires ONLY when Kartol opened a social reply expectation
//!   (`on_kartol_probe`) and it timed out; ordinary ambient silence stays strictly `0.0`.
//! - **Boundary 1 Safe**: never touches `bus.serotonin` or hardware safety gates.

use crate::cognition::contingency::ContingencyProfile;
use crate::cognition::global_workspace::GW_FEATURES;

/// Verified free slice inside `GlobalWorkspaceV2`'s 512D feature vector (`460..468`).
pub const GW_SOCIAL_OFFSET: usize = 460;
pub const GW_SOCIAL_LEN: usize = 8;

/// Default timeout (30 s) before an unanswered Kartol social probe becomes an omission.
pub const DEFAULT_SOCIAL_OMISSION_US: u64 = 30_000_000;

/// Coarse social event classification for observability and testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocialEventClass {
    Neutral,
    Positive,
    NegativeOrCorrection,
    DelayedNeutral,
    Omission,
}

/// Output of one event-driven social appraisal step (zero heap, `Copy`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SocialAppraisalOutcome {
    pub class: Option<SocialEventClass>,
    /// Observed interaction valence in `[-1.0, +1.0]` (delayed neutral == `0.0`).
    pub valence_obs: f32,
    /// Signed valence prediction error `valence_obs - expected_valence`.
    pub valence_pe: f32,
    /// Non-negative timing/expectation surprise in `[0.0, 1.0]` (never penalizes valence).
    pub timing_surprise: f32,
    /// Phasic dopamine increment (`>= 0.0`, strictly driven by positive SPE).
    pub da_delta: f32,
    /// Noradrenaline increment (social volatility / unexpectedness / correction).
    pub ne_delta: f32,
    /// Acetylcholine increment (social attention / precision gain).
    pub ach_delta: f32,
    /// Signed plasticity credit in `[-0.85, +0.85]` for three-factor STDP & D1/D2 `ActionSelection`.
    pub plasticity_credit: f32,
    /// Salience contribution for `WorkspaceChannel::Social`.
    pub social_salience: f32,
}

/// Zero-heap, `Copy` social appraisal and expectation tracker.
#[derive(Clone, Copy, Debug)]
pub struct SocialAppraisalEngine {
    pub expected_valence: f32,
    pub expected_latency_ms: f32,
    pub latency_mad_ms: f32,
    pub valence_ema: f32,
    pub arousal_ema: f32,
    pub last_valence_pe: f32,
    pub last_timing_surprise: f32,
    pub pending_probe_us: Option<u64>,
    pub omission_timeout_us: u64,
    pub last_social_event_us: u64,
    pub total_social_turns: u32,
    pub total_omissions: u32,
}

impl Default for SocialAppraisalEngine {
    fn default() -> Self {
        Self {
            expected_valence: 0.0,
            expected_latency_ms: 4_000.0,
            latency_mad_ms: 2_500.0,
            valence_ema: 0.0,
            arousal_ema: 0.0,
            last_valence_pe: 0.0,
            last_timing_surprise: 0.0,
            pending_probe_us: None,
            omission_timeout_us: DEFAULT_SOCIAL_OMISSION_US,
            last_social_event_us: 0,
            total_social_turns: 0,
            total_omissions: 0,
        }
    }
}

impl SocialAppraisalEngine {
    /// Lightweight, LLM-free, **zero-heap** heuristic valence cue extractor over Turkish & English
    /// conversational markers (not full semantic NLU). Uses a fixed 512-byte stack buffer for
    /// ASCII + Turkish case-folding and handles common negation phrases (`"doğru değil"`,
    /// `"harika değil"`, `"yanlış değil"`, `"not good"`, etc.).
    /// Returns `0.0` for ordinary neutral utterances; positive in `(0, 0.8]` for clear
    /// confirmation/praise; negative in `[-0.8, 0)` for clear correction/rejection.
    pub fn extract_valence_cue(text: &str) -> f32 {
        // Zero-heap UTF-8 lowercase fold into a fixed 512-byte stack buffer.
        let mut buf = [0u8; 512];
        let mut len = 0usize;
        for ch in text.chars() {
            let mapped = match ch {
                'A'..='Z' => (ch as u8 + 32) as char,
                'İ' => 'i',
                'Ç' => 'ç',
                'Ğ' => 'ğ',
                'Ö' => 'ö',
                'Ş' => 'ş',
                'Ü' => 'ü',
                other => other,
            };
            let mut enc = [0u8; 4];
            let s = mapped.encode_utf8(&mut enc);
            if len + s.len() > buf.len() {
                break;
            }
            buf[len..len + s.len()].copy_from_slice(s.as_bytes());
            len += s.len();
        }
        let lower = core::str::from_utf8(&buf[..len]).unwrap_or("");

        // Negated-positive phrases count as negative and suppress the positive root;
        // negated-negative phrases suppress the negative root (neutral/reassuring).
        let negated_pos = [
            "doğru değil", "harika değil", "güzel değil", "iyi değil", "başarılı değil",
            "süper değil", "mükemmel değil", "not right", "not correct", "not good", "not great",
        ];
        let negated_neg = [
            "yanlış değil", "hatalı değil", "kötü değil", "bozuk değil", "sorun değil",
            "yanlış olduğunu söylemiyorum", "not wrong", "not bad", "not broken",
        ];

        let pos_cues = [
            "harika", "süper", "mükemmel", "bravo", "teşekkür", "sağ ol", "aferin", "doğru",
            "evet doğru", "güzel oldu", "başarılı", "tam isabet", "beğendim", "great", "awesome",
            "thanks", "thank you", "correct", "well done", "nice",
        ];
        let neg_cues = [
            "yanlış", "hatalı", "katılmıyorum", "hayır", "olmadı", "bozuk", "kötü", "saçma",
            "dur", "yapma", "böyle değil", "kesinlikle değil", "wrong", "incorrect", "bad",
            "disagree", "stop", "broken", "failed",
        ];

        fn matches_cue(haystack: &str, cue: &str, exact_word: bool) -> bool {
            let mut offset = 0usize;
            while let Some(pos) = haystack[offset..].find(cue) {
                let start = offset + pos;
                let end = start + cue.len();
                let left_ok = haystack[..start]
                    .chars()
                    .next_back()
                    .map_or(true, |c| !c.is_alphanumeric());
                let right_ok = !exact_word
                    || haystack[end..]
                        .chars()
                        .next()
                        .map_or(true, |c| !c.is_alphanumeric());
                if left_ok && right_ok {
                    return true;
                }
                offset = start + cue.len();
            }
            false
        }

        let mut neg_pos_hits = 0i32;
        for phrase in negated_pos {
            if matches_cue(lower, phrase, false) {
                neg_pos_hits += 1;
            }
        }
        let mut neg_neg_hits = 0i32;
        for phrase in negated_neg {
            if matches_cue(lower, phrase, false) {
                neg_neg_hits += 1;
            }
        }

        let mut pos_hits = 0i32;
        for cue in pos_cues {
            let exact = matches!(cue, "nice");
            if matches_cue(lower, cue, exact) {
                pos_hits += 1;
            }
        }
        let mut neg_hits = 0i32;
        for cue in neg_cues {
            let exact = matches!(cue, "dur" | "bad" | "stop");
            if matches_cue(lower, cue, exact) {
                neg_hits += 1;
            }
        }

        // Apply negation adjustments: a negated-positive flips a positive hit into negative;
        // a negated-negative cancels a negative hit.
        pos_hits = (pos_hits - neg_pos_hits).max(0);
        neg_hits = (neg_hits - neg_neg_hits).max(0) + neg_pos_hits;

        if pos_hits == 0 && neg_hits == 0 {
            0.0
        } else if neg_hits > pos_hits {
            (-0.45 - 0.15 * (neg_hits - 1).min(2) as f32).clamp(-0.80, -0.30)
        } else if pos_hits > neg_hits {
            (0.45 + 0.15 * (pos_hits - 1).min(2) as f32).clamp(0.30, 0.80)
        } else {
            0.0
        }
    }

    /// Arm an explicit social reply expectation when Kartol emits an utterance/probe.
    #[inline]
    pub fn on_kartol_probe(&mut self, now_us: u64) {
        self.pending_probe_us = Some(now_us);
    }

    /// Evaluate an incoming human utterance with orthogonal valence SPE and timing surprise.
    pub fn on_human_utterance(
        &mut self,
        text: &str,
        now_us: u64,
        agency_score: f32,
    ) -> SocialAppraisalOutcome {
        let valence_obs = Self::extract_valence_cue(text);
        let valence_pe = (valence_obs - self.expected_valence).clamp(-1.5, 1.5);

        // Timing surprise: computed only when replying to a pending probe or active turn gap.
        let mut timing_surprise = 0.0f32;
        if let Some(probe_us) = self.pending_probe_us.take() {
            let lat_ms = now_us.saturating_sub(probe_us) as f32 / 1_000.0;
            let dev = (lat_ms - self.expected_latency_ms).abs();
            let norm_dev = dev / self.latency_mad_ms.max(500.0);
            if norm_dev > 1.0 {
                timing_surprise = ((norm_dev - 1.0) * 0.35).clamp(0.0, 1.0);
            }
            self.expected_latency_ms = 0.80 * self.expected_latency_ms + 0.20 * lat_ms;
            self.latency_mad_ms = (0.85 * self.latency_mad_ms + 0.15 * dev).clamp(500.0, 15_000.0);
        } else if self.last_social_event_us > 0 {
            let gap_s = now_us.saturating_sub(self.last_social_event_us) as f32 / 1_000_000.0;
            // Returning after a long silence (> 60 s) raises attentional orienting (ACh/NE),
            // never negative valence.
            if gap_s > 60.0 {
                timing_surprise = ((gap_s - 60.0) / 180.0).clamp(0.15, 0.85);
            }
        }

        // Update slow internal expectations & affect EMAs.
        self.expected_valence = (0.80 * self.expected_valence + 0.20 * valence_obs).clamp(-1.0, 1.0);
        self.valence_ema = (0.75 * self.valence_ema + 0.25 * valence_obs).clamp(-1.0, 1.0);
        let inst_arousal = (valence_pe.abs() * 0.70 + timing_surprise * 0.60).clamp(0.0, 1.0);
        self.arousal_ema = (0.70 * self.arousal_ema + 0.30 * inst_arousal).clamp(0.0, 1.0);
        self.last_valence_pe = valence_pe;
        self.last_timing_surprise = timing_surprise;
        self.last_social_event_us = now_us;
        self.total_social_turns = self.total_social_turns.saturating_add(1);

        // Decoupled neuromodulator routing (NO blind DA += 0.25; NO serotonin touch):
        let da_delta = (valence_pe.max(0.0) * 0.30).clamp(0.0, 0.35);
        let ne_delta = (valence_pe.abs() * 0.22 + timing_surprise * 0.20).clamp(0.0, 0.40);
        let ach_delta =
            (0.06 + valence_pe.abs() * 0.25 + timing_surprise * 0.22 + 0.05 * agency_score)
                .clamp(0.0, 0.45);
        let plasticity_credit = valence_pe.clamp(-0.85, 0.85);
        let social_salience = (0.45 + valence_pe.abs() * 0.85 + timing_surprise * 0.40).clamp(0.35, 1.8);

        let class = if valence_obs > 0.2 {
            SocialEventClass::Positive
        } else if valence_obs < -0.2 {
            SocialEventClass::NegativeOrCorrection
        } else if timing_surprise > 0.25 {
            SocialEventClass::DelayedNeutral
        } else {
            SocialEventClass::Neutral
        };

        SocialAppraisalOutcome {
            class: Some(class),
            valence_obs,
            valence_pe,
            timing_surprise,
            da_delta,
            ne_delta,
            ach_delta,
            plasticity_credit,
            social_salience,
        }
    }

    /// Check if an *explicit* pending Kartol social probe expired without reply.
    /// Ordinary silence with no pending probe strictly returns `None` (zero false alarms).
    pub fn poll_omission(&mut self, now_us: u64) -> Option<SocialAppraisalOutcome> {
        let probe_us = self.pending_probe_us?;
        if now_us.saturating_sub(probe_us) < self.omission_timeout_us {
            return None;
        }
        self.pending_probe_us = None;
        self.total_omissions = self.total_omissions.saturating_add(1);
        let omission_pe = (-0.35 - self.expected_valence * 0.25).clamp(-0.65, -0.15);
        self.expected_valence = (0.90 * self.expected_valence + 0.10 * (-0.20)).clamp(-1.0, 1.0);
        self.last_valence_pe = omission_pe;
        self.last_timing_surprise = 0.65;
        self.arousal_ema = (0.70 * self.arousal_ema + 0.30 * 0.55).clamp(0.0, 1.0);

        Some(SocialAppraisalOutcome {
            class: Some(SocialEventClass::Omission),
            valence_obs: 0.0,
            valence_pe: omission_pe,
            timing_surprise: 0.65,
            da_delta: 0.0,
            ne_delta: 0.20,
            ach_delta: 0.18,
            plasticity_credit: omission_pe,
            social_salience: 0.60,
        })
    }

    /// Write compact 8D social-affective state into the verified free `gw_features[460..468]` slice.
    pub fn fill_gw_social_features(
        &self,
        social_prof: &ContingencyProfile,
        now_us: u64,
        gw_features: &mut [f32; GW_FEATURES],
    ) {
        let silence_norm = if self.last_social_event_us == 0 {
            1.0
        } else {
            (now_us.saturating_sub(self.last_social_event_us) as f32 / 120_000_000.0).clamp(0.0, 1.0)
        };
        gw_features[GW_SOCIAL_OFFSET] = social_prof.agency_score.clamp(0.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 1] = social_prof.vocal_contingency.clamp(0.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 2] = self.expected_valence.clamp(-1.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 3] = self.valence_ema.clamp(-1.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 4] = self.arousal_ema.clamp(0.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 5] = (self.last_valence_pe / 1.5).clamp(-1.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 6] = self.last_timing_surprise.clamp(0.0, 1.0);
        gw_features[GW_SOCIAL_OFFSET + 7] = silence_norm;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn social_appraisal_separates_positive_negative_neutral_delayed_and_omission() {
        let mut eng = SocialAppraisalEngine::default();

        // 1) Neutral utterance: zero valence, zero blind DA spike.
        let n = eng.on_human_utterance("bugün hava bulutlu görünüyor", 1_000_000, 0.5);
        assert_eq!(n.class, Some(SocialEventClass::Neutral));
        assert_eq!(n.valence_obs, 0.0);
        assert_eq!(n.da_delta, 0.0);

        // 2) Positive feedback: positive SPE -> phasic DA > 0 & positive plasticity credit.
        let p = eng.on_human_utterance("harika olmuş, doğru tespit, teşekkürler", 5_000_000, 0.8);
        assert_eq!(p.class, Some(SocialEventClass::Positive));
        assert!(p.valence_pe > 0.3);
        assert!(p.da_delta > 0.05);
        assert!(p.plasticity_credit > 0.3);

        // 3) Negative/correction feedback: negative SPE -> NO DA boost, NE/ACh rise, negative credit.
        let neg = eng.on_human_utterance("hayır yanlış oldu, buna katılmıyorum", 9_000_000, 0.8);
        assert_eq!(neg.class, Some(SocialEventClass::NegativeOrCorrection));
        assert!(neg.valence_pe < -0.3);
        assert_eq!(neg.da_delta, 0.0);
        assert!(neg.ne_delta > 0.1);
        assert!(neg.plasticity_credit < -0.3);

        // 4) Delayed neutral reply: high timing_surprise, valence_obs == 0 (NOT negative!).
        eng.on_kartol_probe(10_000_000);
        let del = eng.on_human_utterance("tamam baktım şimdi", 32_000_000, 0.8);
        assert_eq!(del.class, Some(SocialEventClass::DelayedNeutral));
        assert_eq!(del.valence_obs, 0.0);
        assert!(del.timing_surprise > 0.3);
        assert!(del.ne_delta > 0.05);

        // 5) Ambient silence with no pending probe produces ZERO omissions.
        assert!(eng.poll_omission(100_000_000).is_none());

        // 6) Explicit pending probe that times out produces an Omission.
        eng.on_kartol_probe(100_000_000);
        assert!(eng.poll_omission(110_000_000).is_none());
        let om = eng.poll_omission(135_000_000).expect("expected social omission");
        assert_eq!(om.class, Some(SocialEventClass::Omission));
        assert_eq!(om.da_delta, 0.0);
        assert!(om.plasticity_credit < 0.0);
    }
}
