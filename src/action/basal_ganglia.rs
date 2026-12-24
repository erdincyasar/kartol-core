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

    /// Phase 18 Step 2D — intrinsic-motivation bridge (Boundary 7 safe).
    ///
    /// Merges the continuous 4-channel evidence projected from the extended
    /// 8-action utility policy ([`crate::cognition::IntrinsicMotivation`])
    /// into the base evidence array and delegates to
    /// [`ActionSelection::select_contextual`] unchanged. The extended policy
    /// is only a *prior*: it can never override the D1/D2 competition with
    /// a hard action choice — there is no central if/else action tree here.
    pub fn select_contextual_with_motivation(
        &mut self,
        ctx_features: [f32; N_CONTEXTS],
        base_evidence: [f32; N_CORES],
        motivation_evidence: [f32; N_CORES],
        dopamine: f32,
    ) -> ActionCore {
        let mut merged = [0.0f32; N_CORES];
        for i in 0..N_CORES {
            merged[i] = base_evidence[i] + motivation_evidence[i];
        }
        self.select_contextual(ctx_features, merged, dopamine)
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

    // -------------------------------------------------------------------------
    // KRTLCHK2 step 2: pure-Rust little-endian binary codec (cold path only;
    // same style as cognition::contingency). No external crates.
    // -------------------------------------------------------------------------

    fn put_f32(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    fn get_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, &'static str> {
        if *cur + 4 > bytes.len() {
            return Err("truncated");
        }
        let mut b = [0u8; 4];
        b.copy_from_slice(&bytes[*cur..*cur + 4]);
        *cur += 4;
        Ok(f32::from_bits(u32::from_le_bytes(b)))
    }

    fn put_action_core(out: &mut Vec<u8>, v: ActionCore) {
        out.push(v as u8);
    }

    fn get_action_core(bytes: &[u8], cur: &mut usize) -> Result<ActionCore, &'static str> {
        if *cur + 1 > bytes.len() {
            return Err("truncated");
        }
        let tag = bytes[*cur];
        *cur += 1;
        match tag {
            0 => Ok(ActionCore::N_OBSERVE),
            1 => Ok(ActionCore::N_EXPLORE),
            2 => Ok(ActionCore::N_CONSOLIDATE),
            3 => Ok(ActionCore::N_SUMMON_LLM),
            _ => Err("invalid enum tag"),
        }
    }

    /// Serialize D1/D2 weights, contextual matrices, scores and last choice
    /// in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for &w in self.d1_weights.iter() {
            Self::put_f32(out, w);
        }
        for &w in self.d2_weights.iter() {
            Self::put_f32(out, w);
        }
        for row in self.ctx_d1.iter() {
            for &w in row.iter() {
                Self::put_f32(out, w);
            }
        }
        for row in self.ctx_d2.iter() {
            for &w in row.iter() {
                Self::put_f32(out, w);
            }
        }
        for &s in self.scores.iter() {
            Self::put_f32(out, s);
        }
        match self.last_choice {
            Some(c) => {
                out.push(1);
                Self::put_action_core(out, c);
            }
            None => out.push(0),
        }
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut s = ActionSelection::default();
        for w in s.d1_weights.iter_mut() {
            *w = Self::get_f32(bytes, cursor)?;
        }
        for w in s.d2_weights.iter_mut() {
            *w = Self::get_f32(bytes, cursor)?;
        }
        for row in s.ctx_d1.iter_mut() {
            for w in row.iter_mut() {
                *w = Self::get_f32(bytes, cursor)?;
            }
        }
        for row in s.ctx_d2.iter_mut() {
            for w in row.iter_mut() {
                *w = Self::get_f32(bytes, cursor)?;
            }
        }
        for sc in s.scores.iter_mut() {
            *sc = Self::get_f32(bytes, cursor)?;
        }
        if *cursor >= bytes.len() {
            return Err("truncated");
        }
        let has_choice = bytes[*cursor];
        *cursor += 1;
        match has_choice {
            0 => s.last_choice = None,
            1 => s.last_choice = Some(Self::get_action_core(bytes, cursor)?),
            _ => return Err("invalid enum tag"),
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_action_selection_binary_roundtrip() {
        let mut bg = ActionSelection::default();
        bg.reinforce_context([0.5, 1.0, 0.2, 0.0], ActionCore::N_EXPLORE, 0.3, 0.15);
        bg.reinforce_context([0.0, 0.8, 0.1, 0.4], ActionCore::N_CONSOLIDATE, -0.2, 0.1);
        let choice = bg.select([0.1, 0.5, 0.2, 0.0], 0.7);

        let mut buf = Vec::new();
        bg.encode_binary(&mut buf);
        let mut cur = 0usize;
        let mut d = ActionSelection::decode_binary(&buf, &mut cur).expect("decode");
        assert_eq!(cur, buf.len());

        for i in 0..N_CORES {
            assert_eq!(bg.d1_weights[i].to_bits(), d.d1_weights[i].to_bits());
            assert_eq!(bg.d2_weights[i].to_bits(), d.d2_weights[i].to_bits());
            assert_eq!(bg.scores[i].to_bits(), d.scores[i].to_bits());
        }
        for c in 0..N_CONTEXTS {
            for i in 0..N_CORES {
                assert_eq!(bg.ctx_d1[c][i].to_bits(), d.ctx_d1[c][i].to_bits());
                assert_eq!(bg.ctx_d2[c][i].to_bits(), d.ctx_d2[c][i].to_bits());
            }
        }
        assert_eq!(bg.last_choice, d.last_choice);

        // select() output must be identical on the decoded instance.
        let choice2 = d.select([0.1, 0.5, 0.2, 0.0], 0.7);
        assert_eq!(choice, choice2);

        let mut cur = 0usize;
        assert!(ActionSelection::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());
    }
}