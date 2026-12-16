//! Basal-ganglia action selection: Dopamin-modulated D1/D2 competition over
//! the four action cores. Score-array based; if/else decision trees are
//! forbidden.

/// The four action cores.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActionCore {
    N_OBSERVE,
    N_EXPLORE,
    N_CONSOLIDATE,
    N_SUMMON_LLM,
}

pub const N_CORES: usize = 4;
pub const N_CONTEXTS: usize = 4;
pub const CTX_W_MAX: f32 = 2.0;

pub struct ActionSelection {
    /// Direct pathway (D1, go) weights per core.
    pub d1_weights: [f32; N_CORES],
    /// Indirect pathway (D2, no-go) weights per core.
    pub d2_weights: [f32; N_CORES],
    /// Contextual plastic direct-pathway (D1, go) weights `[context][core]`.
    pub ctx_d1: [[f32; N_CORES]; N_CONTEXTS],
    /// Contextual plastic indirect-pathway (D2, no-go) weights `[context][core]`.
    pub ctx_d2: [[f32; N_CORES]; N_CONTEXTS],
    /// Latest competition scores (exposed for experiments/telemetry).
    pub scores: [f32; N_CORES],
    pub last_choice: Option<ActionCore>,
}

impl Default for ActionSelection {
    fn default() -> Self {
        ActionSelection {
            d1_weights: [1.0, 0.8, 0.4, 0.6],
            d2_weights: [0.2, 0.2, 0.8, 0.6],
            ctx_d1: [[0.0; N_CORES]; N_CONTEXTS],
            ctx_d2: [[0.0; N_CORES]; N_CONTEXTS],
            scores: [0.0; N_CORES],
            last_choice: None,
        }
    }
}

impl ActionSelection {
    const CORES: [ActionCore; N_CORES] = [
        ActionCore::N_OBSERVE,
        ActionCore::N_EXPLORE,
        ActionCore::N_CONSOLIDATE,
        ActionCore::N_SUMMON_LLM,
    ];

    /// Map an `ActionCore` variant to its score/weight index.
    #[inline]
    pub fn core_index(core: ActionCore) -> usize {
        match core {
            ActionCore::N_OBSERVE => 0,
            ActionCore::N_EXPLORE => 1,
            ActionCore::N_CONSOLIDATE => 2,
            ActionCore::N_SUMMON_LLM => 3,
        }
    }

    /// Dopamine-modulated D1/D2 competition:
    /// `score_i = evidence_i + d1_i * dopamine - d2_i * (1 - dopamine)`.
    /// Pure score-array arithmetic; no conditional decision tree.
    pub fn select(&mut self, evidence: [f32; N_CORES], dopamine: f32) -> ActionCore {
        let mut best = 0;
        for i in 0..N_CORES {
            let s = evidence[i] + self.d1_weights[i] * dopamine
                - self.d2_weights[i] * (1.0 - dopamine);
            self.scores[i] = s;
            if s > self.scores[best] {
                best = i;
            }
        }
        self.last_choice = Some(Self::CORES[best]);
        Self::CORES[best]
    }

    /// Context-modulated D1/D2 competition over plastic `[context][core]` weights.
    /// Zero heap allocation; pure linear score-array arithmetic.
    pub fn select_contextual(
        &mut self,
        ctx_features: [f32; N_CONTEXTS],
        evidence: [f32; N_CORES],
        dopamine: f32,
    ) -> ActionCore {
        let mut best = 0;
        for i in 0..N_CORES {
            let mut d1 = self.d1_weights[i];
            let mut d2 = self.d2_weights[i];
            for c in 0..N_CONTEXTS {
                d1 += ctx_features[c] * self.ctx_d1[c][i];
                d2 += ctx_features[c] * self.ctx_d2[c][i];
            }
            let s = evidence[i] + d1.max(0.0) * dopamine - d2.max(0.0) * (1.0 - dopamine);
            self.scores[i] = s;
            if s > self.scores[best] {
                best = i;
            }
        }
        self.last_choice = Some(Self::CORES[best]);
        Self::CORES[best]
    }

    /// Soft-bounded contextual corticostriatal D1/D2 reinforcement from prediction error `rpe_delta`.
    pub fn reinforce_context(
        &mut self,
        ctx_features: [f32; N_CONTEXTS],
        action: ActionCore,
        rpe_delta: f32,
        eta: f32,
    ) {
        let i = Self::core_index(action);
        for c in 0..N_CONTEXTS {
            let x = ctx_features[c].clamp(0.0, 1.0);
            if rpe_delta >= 0.0 {
                self.ctx_d1[c][i] +=
                    eta * x * rpe_delta * (1.0 - self.ctx_d1[c][i] / CTX_W_MAX).max(0.0);
                self.ctx_d2[c][i] = (self.ctx_d2[c][i] - 0.5 * eta * x * rpe_delta).max(0.0);
            } else {
                let loss = -rpe_delta;
                self.ctx_d2[c][i] +=
                    eta * x * loss * (1.0 - self.ctx_d2[c][i] / CTX_W_MAX).max(0.0);
                self.ctx_d1[c][i] = (self.ctx_d1[c][i] - 0.5 * eta * x * loss).max(0.0);
            }
        }
    }
}