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

pub struct ActionSelection {
    /// Direct pathway (D1, go) weights per core.
    pub d1_weights: [f32; N_CORES],
    /// Indirect pathway (D2, no-go) weights per core.
    pub d2_weights: [f32; N_CORES],
    /// Latest competition scores (exposed for experiments/telemetry).
    pub scores: [f32; N_CORES],
    pub last_choice: Option<ActionCore>,
}

impl Default for ActionSelection {
    fn default() -> Self {
        ActionSelection {
            d1_weights: [1.0, 0.8, 0.4, 0.6],
            d2_weights: [0.2, 0.2, 0.8, 0.6],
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
}