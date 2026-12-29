//! Intrinsic motivation — extended 8-action utility catalog (Phase 18 Step 2D).
//!
//! The daemon's action competition runs on the four `ActionCore` channels
//! (`N_OBSERVE`, `N_EXPLORE`, `N_CONSOLIDATE`, `N_SUMMON_LLM`). This module
//! adds a fixed, zero-heap catalog of **eight extended sub-actions** with a
//! linear utility model and a temperature-scaled softmax policy:
//!
//! ```text
//! V(a) = V_goal(a) + beta * I(a) - lambda * R(a) - mu * C(a)
//! pi(a) = softmax(V / T)
//! ```
//!
//! where `I` is expected information gain, `R` is risk and `C` is cost.
//!
//! # Boundary 7 (no central if/else action tree)
//!
//! The extended policy never overrides the D1/D2 competition directly. It is
//! *projected* onto the four core channels via [`IntrinsicMotivation::project_to_core_evidence`],
//! which returns continuous evidence priors that are merged into the existing
//! `ActionSelection::select_contextual` evidence array. Sub-action selection
//! inside a core is a pure argmax over the projected probabilities
//! ([`IntrinsicMotivation::select_subaction_for_core`]) — no control-flow
//! tree, only score arithmetic.
//!
//! # Wireheading guard (daemon side)
//!
//! The daemon never rewards an LLM verdict that lacks independent evidence
//! (`tool_calls_made == 0` or an empty `evidence_summary`). That guard lives
//! in `kartol-daemon` (`verdict_has_independent_evidence`); this module only
//! supplies the utility catalog.
//!
//! Zero-heap: every buffer is a fixed-size `[f32; N]` on the stack.

/// Number of extended sub-actions in the intrinsic-motivation catalog.
pub const N_EXTENDED_ACTIONS: usize = 8;

/// Number of core D1/D2 channels the extended policy projects onto.
pub const N_CORE_EVIDENCE: usize = 4;

/// Extended sub-action catalog (discriminant values are the fixed indices
/// used in every `[f32; N_EXTENDED_ACTIONS]` buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExtendedAction {
    /// Passive sensory sampling (maps to `N_OBSERVE`).
    Observe = 0,
    /// Directed sampling of an unexplored context (maps to `N_EXPLORE`).
    Explore = 1,
    /// Episodic recall from the DMN buffer (maps to `N_EXPLORE`).
    Recall = 2,
    /// Rule consolidation / replay pass (maps to `N_CONSOLIDATE`).
    Consolidate = 3,
    /// Knowledge-base search (maps to `N_EXPLORE`).
    SearchKnowledge = 4,
    /// Deterministic local command execution (maps to `N_SUMMON_LLM`).
    RunCommand = 5,
    /// Qwen LLM summon through the governed worker (maps to `N_SUMMON_LLM`).
    InvokeQwen = 6,
    /// Idle wait — no motor output (maps to `N_OBSERVE`).
    Wait = 7,
}

impl ExtendedAction {
    /// Fixed catalog index (`0..N_EXTENDED_ACTIONS`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Inverse of [`ExtendedAction::index`]; out-of-range indices clamp to
    /// `Wait` (the safest, lowest-cost action).
    #[inline]
    pub const fn from_index(i: usize) -> ExtendedAction {
        match i {
            0 => ExtendedAction::Observe,
            1 => ExtendedAction::Explore,
            2 => ExtendedAction::Recall,
            3 => ExtendedAction::Consolidate,
            4 => ExtendedAction::SearchKnowledge,
            5 => ExtendedAction::RunCommand,
            6 => ExtendedAction::InvokeQwen,
            _ => ExtendedAction::Wait,
        }
    }

    /// Core D1/D2 channel this sub-action projects onto:
    /// `0 = N_OBSERVE`, `1 = N_EXPLORE`, `2 = N_CONSOLIDATE`, `3 = N_SUMMON_LLM`.
    #[inline]
    pub const fn core_group(self) -> usize {
        match self {
            ExtendedAction::Observe | ExtendedAction::Wait => 0,
            ExtendedAction::Explore | ExtendedAction::Recall | ExtendedAction::SearchKnowledge => 1,
            ExtendedAction::Consolidate => 2,
            ExtendedAction::RunCommand | ExtendedAction::InvokeQwen => 3,
        }
    }
}

/// Linear-utility inputs for the extended action catalog (all fixed arrays,
/// zero-heap). Every term is a bounded continuous scalar produced by the
/// caller from existing cognitive signals — there is no hidden state here.
#[derive(Clone, Copy, Debug)]
pub struct ActionUtilityInputs {
    /// Task/goal value `V_goal(a)` per extended action.
    pub v_goal: [f32; N_EXTENDED_ACTIONS],
    /// Expected information gain `I(a)` per extended action.
    pub info_gain: [f32; N_EXTENDED_ACTIONS],
    /// Risk `R(a)` per extended action (hardware-safety aware).
    pub risk: [f32; N_EXTENDED_ACTIONS],
    /// Cost `C(a)` per extended action (energy / latency / quota).
    pub cost: [f32; N_EXTENDED_ACTIONS],
}

impl Default for ActionUtilityInputs {
    fn default() -> Self {
        Self {
            v_goal: [0.0; N_EXTENDED_ACTIONS],
            info_gain: [0.0; N_EXTENDED_ACTIONS],
            risk: [0.0; N_EXTENDED_ACTIONS],
            cost: [0.0; N_EXTENDED_ACTIONS],
        }
    }
}

/// Intrinsic-motivation coefficients: exploration bonus `beta`, risk
/// aversion `lambda`, cost aversion `mu` and policy temperature `T`.
#[derive(Clone, Copy, Debug)]
pub struct IntrinsicMotivation {
    /// Exploration (information-gain) bonus.
    pub beta: f32,
    /// Risk-aversion coefficient.
    pub lambda: f32,
    /// Cost-aversion coefficient.
    pub mu: f32,
    /// Softmax temperature; must be `> 0`.
    pub temperature: f32,
}

impl Default for IntrinsicMotivation {
    fn default() -> Self {
        Self {
            beta: 0.5,
            lambda: 0.3,
            mu: 0.2,
            temperature: 1.0,
        }
    }
}

impl IntrinsicMotivation {
    /// Evaluate the linear utility and the softmax policy for all eight
    /// extended actions. Returns `(values, probs)` with
    /// `V(a) = V_goal + beta*I - lambda*R - mu*C` and
    /// `probs = softmax(V / temperature)`. Deterministic; zero-heap.
    pub fn evaluate(&self, inputs: &ActionUtilityInputs) -> ([f32; N_EXTENDED_ACTIONS], [f32; N_EXTENDED_ACTIONS]) {
        let t = if self.temperature > 1e-6 {
            self.temperature
        } else {
            1e-6
        };
        let mut values = [0.0f32; N_EXTENDED_ACTIONS];
        let mut max_v = f32::NEG_INFINITY;
        for i in 0..N_EXTENDED_ACTIONS {
            let v = inputs.v_goal[i] + self.beta * inputs.info_gain[i]
                - self.lambda * inputs.risk[i]
                - self.mu * inputs.cost[i];
            values[i] = v;
            if v > max_v {
                max_v = v;
            }
        }
        // Numerically stable softmax (max-subtraction), fixed stack buffers.
        let mut exps = [0.0f32; N_EXTENDED_ACTIONS];
        let mut sum = 0.0f32;
        for i in 0..N_EXTENDED_ACTIONS {
            let e = ((values[i] - max_v) / t).exp();
            exps[i] = e;
            sum += e;
        }
        let mut probs = [0.0f32; N_EXTENDED_ACTIONS];
        if sum > 0.0 {
            for i in 0..N_EXTENDED_ACTIONS {
                probs[i] = exps[i] / sum;
            }
        } else {
            // Degenerate inputs: uniform policy (still deterministic).
            let u = 1.0 / N_EXTENDED_ACTIONS as f32;
            for p in probs.iter_mut() {
                *p = u;
            }
        }
        (values, probs)
    }

    /// Project the extended policy onto the four core D1/D2 evidence
    /// channels. Each channel receives the probability mass of its member
    /// sub-actions plus a small bounded bonus from the mean utility of that
    /// group (clamped to `[0.0, 1.0]`). The result sums to at most
    /// `1.0 + 0.05 * 4` and is meant to be added as a *continuous prior*
    /// into the existing evidence array — never as a hard override
    /// (Boundary 7).
    pub fn project_to_core_evidence(
        probs: &[f32; N_EXTENDED_ACTIONS],
        values: &[f32; N_EXTENDED_ACTIONS],
    ) -> [f32; N_CORE_EVIDENCE] {
        let mut mass = [0.0f32; N_CORE_EVIDENCE];
        let mut vsum = [0.0f32; N_CORE_EVIDENCE];
        let mut vcount = [0usize; N_CORE_EVIDENCE];
        for a in 0..N_EXTENDED_ACTIONS {
            let g = ExtendedAction::from_index(a).core_group();
            mass[g] += probs[a];
            vsum[g] += values[a];
            vcount[g] += 1;
        }
        let mut core = [0.0f32; N_CORE_EVIDENCE];
        for i in 0..N_CORE_EVIDENCE {
            let mean_v = if vcount[i] > 0 { vsum[i] / vcount[i] as f32 } else { 0.0 };
            core[i] = (mass[i] + 0.05 * mean_v).clamp(0.0, 1.0);
        }
        core
    }

    /// Deterministic sub-action choice inside one core channel: pure argmax
    /// over the member probabilities (no if/else action tree — Boundary 7).
    /// Ties break towards the lowest catalog index.
    pub fn select_subaction_for_core(core: ActionCore, probs: &[f32; N_EXTENDED_ACTIONS]) -> ExtendedAction {
        let group = match core {
            ActionCore::N_OBSERVE => 0usize,
            ActionCore::N_EXPLORE => 1,
            ActionCore::N_CONSOLIDATE => 2,
            ActionCore::N_SUMMON_LLM => 3,
        };
        let mut best: Option<(usize, f32)> = None;
        for (a, &p) in probs.iter().enumerate() {
            if ExtendedAction::from_index(a).core_group() != group {
                continue;
            }
            match best {
                None => best = Some((a, p)),
                Some((_, bv)) if p > bv => best = Some((a, p)),
                _ => {}
            }
        }
        best.map(|(a, _)| ExtendedAction::from_index(a)).unwrap_or(ExtendedAction::Wait)
    }
}

use crate::action::ActionCore;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utility_formula_and_softmax_sum_to_one() {
        let im = IntrinsicMotivation {
            beta: 0.5,
            lambda: 0.3,
            mu: 0.2,
            temperature: 0.7,
        };
        // Deterministic hand-crafted inputs: one action dominates.
        let inputs = ActionUtilityInputs {
            v_goal: [0.1, 0.2, 0.3, 0.4, 0.5, 0.05, 0.0, 0.15],
            info_gain: [0.5, 0.6, 0.3, 0.4, 0.5, 0.2, 0.3, 0.1],
            risk: [0.0, 0.1, 0.0, 0.05, 0.1, 0.4, 0.5, 0.0],
            cost: [0.0, 0.1, 0.05, 0.1, 0.05, 0.5, 0.6, 0.0],
        };

        let (values, probs) = im.evaluate(&inputs);

        // Analytic check of V(a) = V_goal + beta*I - lambda*R - mu*C.
        for a in 0..N_EXTENDED_ACTIONS {
            let expected = inputs.v_goal[a] + 0.5 * inputs.info_gain[a]
                - 0.3 * inputs.risk[a]
                - 0.2 * inputs.cost[a];
            assert!(
                (values[a] - expected).abs() < 1e-6,
                "V({a}) = {} but expected {expected}",
                values[a]
            );
        }

        // Softmax policy: non-negative and sums to one within 1e-5.
        let total: f32 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "softmax must sum to 1, got {total}");
        for (a, p) in probs.iter().enumerate() {
            assert!(*p >= 0.0 && *p <= 1.0, "prob[{a}] = {p} out of [0,1]");
        }

        // The highest-utility action must carry the highest probability.
        let mut argmax_v = 0usize;
        for a in 1..N_EXTENDED_ACTIONS {
            if values[a] > values[argmax_v] {
                argmax_v = a;
            }
        }
        let mut argmax_p = 0usize;
        for a in 1..N_EXTENDED_ACTIONS {
            if probs[a] > probs[argmax_p] {
                argmax_p = a;
            }
        }
        assert_eq!(argmax_v, argmax_p, "argmax(V) must equal argmax(pi)");
    }

    #[test]
    fn high_risk_suppresses_qwen_and_maps_to_core_evidence() {
        let im = IntrinsicMotivation::default();

        // Baseline: calm governor, moderate goals.
        // Baseline: calm governor, moderate goals.
        let calm = ActionUtilityInputs {
            v_goal: [0.3, 0.2, 0.2, 0.3, 0.2, 0.15, 0.2, 0.25],
            info_gain: [0.4, 0.5, 0.3, 0.3, 0.4, 0.2, 0.3, 0.1],
            risk: [0.0, 0.05, 0.0, 0.0, 0.05, 0.2, 0.3, 0.0],
            cost: [0.0, 0.1, 0.05, 0.1, 0.05, 0.3, 0.4, 0.0],
        };
        let (_, calm_probs) = im.evaluate(&calm);

        // Braked governor: RunCommand / InvokeQwen get deterministically
        // high risk and cost penalties.
        let mut braked = calm;
        braked.risk[ExtendedAction::RunCommand.index()] = 0.95;
        braked.risk[ExtendedAction::InvokeQwen.index()] = 0.95;
        braked.cost[ExtendedAction::RunCommand.index()] = 0.9;
        braked.cost[ExtendedAction::InvokeQwen.index()] = 0.9;
        let (_, braked_probs) = im.evaluate(&braked);

        let qwen = ExtendedAction::InvokeQwen.index();
        let cmd = ExtendedAction::RunCommand.index();
        assert!(
            braked_probs[qwen] < calm_probs[qwen],
            "braked Qwen prob {} must drop below calm {}",
            braked_probs[qwen],
            calm_probs[qwen]
        );
        assert!(
            braked_probs[cmd] < calm_probs[cmd],
            "braked RunCommand prob {} must drop below calm {}",
            braked_probs[cmd],
            calm_probs[cmd]
        );

        // Projection onto the four core channels: mass is conserved and the
        // summon channel loses mass when the summon actions are penalised.
        let (calm_values, _) = im.evaluate(&calm);
        let (braked_values, _) = im.evaluate(&braked);
        let calm_core = IntrinsicMotivation::project_to_core_evidence(&calm_probs, &calm_values);
        let braked_core = IntrinsicMotivation::project_to_core_evidence(&braked_probs, &braked_values);
        let calm_mass: f32 = calm_core.iter().sum();
        let braked_mass: f32 = braked_core.iter().sum();
        assert!(
            (0.8..=1.2).contains(&calm_mass) && (0.8..=1.2).contains(&braked_mass),
            "projected mass must stay bounded near 1.0 (got {calm_mass}, {braked_mass})"
        );
        assert!(
            braked_core[3] < calm_core[3],
            "N_SUMMON_LLM evidence must shrink under braked risk ({} vs {})",
            braked_core[3],
            calm_core[3]
        );
        // Safe channels (observe / explore / consolidate) gain relative mass.
        for i in 0..3 {
            assert!(
                braked_core[i] >= calm_core[i] - 1e-6,
                "safe channel {i} must not lose evidence under braked risk"
            );
        }

        // Sub-action selection is a deterministic argmax within the group.
        let chosen = IntrinsicMotivation::select_subaction_for_core(ActionCore::N_OBSERVE, &braked_probs);
        assert!(
            matches!(chosen, ExtendedAction::Observe | ExtendedAction::Wait),
            "N_OBSERVE must pick an observe-group sub-action, got {chosen:?}"
        );
        let chosen_summon =
            IntrinsicMotivation::select_subaction_for_core(ActionCore::N_SUMMON_LLM, &calm_probs);
        assert!(
            matches!(chosen_summon, ExtendedAction::RunCommand | ExtendedAction::InvokeQwen),
            "N_SUMMON_LLM must pick a summon-group sub-action, got {chosen_summon:?}"
        );
    }

    #[test]
    fn uncertainty_modulation_boosts_exploration_and_clamps_bounds() {
        let im = IntrinsicMotivation::default();
        let base = ActionUtilityInputs {
            v_goal: [0.3; N_EXTENDED_ACTIONS],
            info_gain: [0.5, 0.6, 0.3, 0.4, 0.5, 0.2, 0.3, 0.1],
            risk: [0.0; N_EXTENDED_ACTIONS],
            cost: [0.0; N_EXTENDED_ACTIONS],
        };
        let high = im.build_inputs_with_uncertainty(&base, 0.8);
        // Exploration channels (0, 1, 2, 4) strictly increase and stay <= 1.0.
        for idx in [0, 1, 2, 4] {
            assert!(high.info_gain[idx] > base.info_gain[idx]);
            assert!(high.info_gain[idx] <= 1.0);
        }
        // Non-exploration channels remain unchanged.
        for idx in [3, 5, 6, 7] {
            assert_eq!(high.info_gain[idx], base.info_gain[idx]);
        }
        // Negative / NaN uncertainty must clamp safely to [0.0, 1.0].
        let neg = im.modulate_info_gain_by_uncertainty(base.info_gain, -5.0);
        let nan = im.modulate_info_gain_by_uncertainty(base.info_gain, f32::NAN);
        assert_eq!(neg, base.info_gain);
        assert_eq!(nan, base.info_gain);
    }
}

impl IntrinsicMotivation {
    /// Modulate `info_gain` based on cognitive uncertainty from `WorldModel`.
    ///
    /// High uncertainty (active learning phase) boosts exploration actions
    /// (`Observe=0`, `Explore=1`, `Recall=2`, `SearchKnowledge=4`).
    /// Negative or non-finite uncertainty is clamped to `0.0`.
    pub fn modulate_info_gain_by_uncertainty(
        &self,
        base_info_gain: [f32; N_EXTENDED_ACTIONS],
        wm_uncertainty: f32,
    ) -> [f32; N_EXTENDED_ACTIONS] {
        let unc = if wm_uncertainty.is_finite() {
            wm_uncertainty.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut modulated = base_info_gain;
        for i in 0..N_EXTENDED_ACTIONS {
            if matches!(i, 0 | 1 | 2 | 4) {
                let boost_factor = 1.0 + unc;
                modulated[i] = (base_info_gain[i] * boost_factor).clamp(0.0, 1.0);
            }
        }
        modulated
    }

    /// Build `ActionUtilityInputs` with uncertainty-modulated `info_gain`.
    pub fn build_inputs_with_uncertainty(
        &self,
        base: &ActionUtilityInputs,
        wm_uncertainty: f32,
    ) -> ActionUtilityInputs {
        let modulated_info_gain =
            self.modulate_info_gain_by_uncertainty(base.info_gain, wm_uncertainty);

        ActionUtilityInputs {
            v_goal: base.v_goal,
            info_gain: modulated_info_gain,
            risk: base.risk,
            cost: base.cost,
        }
    }
}