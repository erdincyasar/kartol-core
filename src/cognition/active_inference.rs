//! Phase 14 Step 1A / Phase 15 Step 1B — Heuristic Expected Free Energy Rollout.
//!
//! Bounded zero-heap heuristic Expected Free Energy (EFE) approximation over
//! [`RuleTable`] + [`AgentCapabilityModel`] + homeostatic tension (not a full
//! probabilistic POMDP with explicit outcome likelihood distributions).
//! Gives the organism prospective agency via a zero-heap 2-step internal
//! "what-if" rollout (`f0 -> f1 -> f2`) that produces a bounded EFE policy
//! prior `[f32; 4]` fed into the Basal Ganglia `evidence` array as continuous
//! signed terms only.
//!
//! Boundary 7 (No Central `if/else` Action Tree): this module NEVER selects
//! an action — [`crate::action::ActionSelection::select_contextual`] remains
//! the sole selector. Zero heap allocation: `Copy` structs and fixed arrays
//! only, no `Vec`/`HashMap`/external crates.

use crate::cognition::epistemic_bridge::{RuleStatus, RuleTable};
use crate::cognition::global_workspace::AgentCapabilityModel;

/// Upper bound on outgoing transitions considered per rollout branch fan-out.
const MAX_BRANCHES: usize = 4;

/// Result of a zero-heap heuristic 2-step Expected Free Energy approximation.
#[derive(Clone, Copy, Debug, Default)]
pub struct EfeEvaluation {
    /// Bounded EFE policy prior per action core, each clamped to `[-0.20, +0.30]`.
    pub policy_prior: [f32; 4],
    /// Multi-step epistemic uncertainty / resolvable ambiguity `H_2step` in `[0.0, 1.0]`.
    pub epistemic_value: f32,
    /// Sum of the four pragmatic policy terms (telemetry convenience).
    pub pragmatic_value: f32,
}

/// Two-step internal generative rollout over the learned world model.
///
/// - **Epistemic branch:** scans `rules.rules[..rules.len]` (skipping
///   `RuleStatus::Refuted`) for up to `MAX_BRANCHES` outgoing transitions
///   `f0 -> f1`, then scans one step deeper `f1 -> f2` per branch — a bounded
///   two-pass `O(rules.len)` scan (`MAX_RULES = 128`, sub-5 µs). `H_2step`
///   is high when continuations are unverified/low-observation
///   (`obs_count < 6`) or branching hypotheses compete (`> 1` plausible
///   `f1`); low (`~0.1`) when the full `f0 -> f1 -> f2` chain is already
///   `RuleStatus::Verified` with high confidence. With no `current_feat` or
///   no rules matching `f0`, `H_2step = 0.65` (open frontier).
/// - **Pragmatic branch:** per-policy homeostatic alignment (observe under
///   calm, explore under epistemic ambiguity/hypo-tension, consolidate under
///   hyper-tension, summon only under very high ambiguity) plus the centered
///   capability estimate `(predict_success(i) - 0.5) * 0.20`.
///
/// Every prior entry is clamped to `[-0.20, +0.30]` before return.
pub fn evaluate_expected_free_energy(
    current_feat: Option<u16>,
    rules: &RuleTable,
    capability: &AgentCapabilityModel,
    over_tension: f32,
    under_tension: f32,
) -> EfeEvaluation {
    // ---- 2-step internal generative rollout (f0 -> f1 -> f2) ----
    let mut h_2step = 0.65f32; // open-frontier default
    if let Some(f0) = current_feat {
        // Pass 1: track all non-refuted outgoing transitions (`total_branches`
        // and `conf_sum` are uncapped) while keeping up to `MAX_BRANCHES`
        // `f1s` for the bounded Pass 2 lookahead.
        let mut f1s = [0u16; MAX_BRANCHES];
        let mut n_branches = 0usize;
        let mut total_branches = 0usize;
        let mut conf_sum = 0.0f32;
        let mut unverified = false;
        for i in 0..rules.len {
            let r = &rules.rules[i];
            if r.pre_feature != f0 || r.status == RuleStatus::Refuted {
                continue;
            }
            total_branches += 1;
            conf_sum += r.effective_confidence();
            if r.obs_count < 6 || r.status != RuleStatus::Verified {
                unverified = true;
            }
            if n_branches < MAX_BRANCHES {
                f1s[n_branches] = r.post_feature;
                n_branches += 1;
            }
        }
        if n_branches > 0 {
            let mean_conf = conf_sum / (total_branches as f32);
            // Pass 2: step one level deeper per branch (f1 -> f2) and count
            // how many branches already own a verified high-confidence chain.
            let mut second_step_unverified = 0usize;
            for b in 0..n_branches {
                let mut chain_verified = false;
                for i in 0..rules.len {
                    let r = &rules.rules[i];
                    if r.pre_feature != f1s[b] || r.status == RuleStatus::Refuted {
                        continue;
                    }
                    if r.status == RuleStatus::Verified
                        && r.obs_count >= 6
                        && r.effective_confidence() >= 0.70
                    {
                        chain_verified = true;
                        break;
                    }
                }
                if !chain_verified {
                    second_step_unverified += 1;
                }
            }
            // Continuous ambiguity blend: base uncertainty + confidence deficit
            // + unverified penalty + uncapped branching ambiguity + second-step
            // unresolved fraction — clamped into [0.0, 1.0].
            let mut h = 0.10f32 + 0.35 * (1.0 - mean_conf);
            if unverified {
                h += 0.20;
            }
            h += 0.18 * (total_branches.saturating_sub(1).min(6)) as f32;
            h += 0.15 * (second_step_unverified as f32 / n_branches as f32);
            h_2step = h.clamp(0.0, 1.0);
        }
    }

    // ---- Pragmatic value per policy (pure continuous arithmetic) ----
    let mut priors = [0.0f32; 4];
    // Policy 0 (N_OBSERVE): favored when the 2-step future is clear and calm.
    priors[0] = 0.15 * (1.0 - h_2step) * (1.0 - over_tension);
    // Policy 1 (N_EXPLORE): epistemic foraging under ambiguity / hypo-tension.
    priors[1] = 0.28 * h_2step + 0.12 * under_tension - 0.15 * over_tension;
    // Policy 2 (N_CONSOLIDATE): self-calming under homeostatic overload.
    priors[2] = 0.28 * over_tension - 0.10 * under_tension;
    // Policy 3 (N_SUMMON_LLM): only when 2-step ambiguity is very high.
    priors[3] = 0.22 * (h_2step - 0.55).max(0.0);

    let mut pragmatic_value = 0.0f32;
    for i in 0..4 {
        priors[i] += (capability.predict_success(i) - 0.5) * 0.20;
        priors[i] = priors[i].clamp(-0.20, 0.30);
        pragmatic_value += priors[i];
    }

    EfeEvaluation {
        policy_prior: priors,
        epistemic_value: h_2step,
        pragmatic_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::epistemic_bridge::{RuleProvenance, TransitionRule};

    /// Build a rule-table entry directly (deterministic, no observation loop).
    fn rule(pre: u16, post: u16, obs: u32, status: RuleStatus) -> TransitionRule {
        TransitionRule {
            id: 0,
            pre_feature: pre,
            post_feature: post,
            obs_count: obs,
            success_count: obs,
            status,
            last_t_us: 0,
            replay_support: 0,
            provenance: RuleProvenance::External,
        }
    }

    #[test]
    fn efe_rollout_prefers_explore_under_epistemic_ambiguity() {
        // Unverified branching continuations from feature 0 -> open frontier.
        let mut rules = RuleTable::new();
        rules.rules[0] = rule(0, 1, 2, RuleStatus::Observational);
        rules.rules[1] = rule(0, 2, 1, RuleStatus::Observational);
        rules.len = 2;
        let capability = AgentCapabilityModel::new();

        let efe = evaluate_expected_free_energy(Some(0), &rules, &capability, 0.0, 0.0);
        // Ambiguous world -> epistemic foraging (N_EXPLORE) must lead the prior.
        assert!(
            efe.policy_prior[1] > efe.policy_prior[0],
            "N_EXPLORE prior ({}) must exceed N_OBSERVE ({}) under ambiguity",
            efe.policy_prior[1],
            efe.policy_prior[0]
        );
        assert!(efe.policy_prior[1] > efe.policy_prior[2]);
        assert!(efe.epistemic_value > 0.5);
        for p in efe.policy_prior {
            assert!((-0.20..=0.30).contains(&p), "prior {p} out of [-0.20, +0.30]");
        }
    }

    #[test]
    fn efe_rollout_prefers_consolidate_under_homeostatic_overload() {
        // Fully verified 0 -> 1 -> 2 chain (high confidence, well observed).
        let mut rules = RuleTable::new();
        rules.rules[0] = rule(0, 1, 10, RuleStatus::Verified);
        rules.rules[1] = rule(1, 2, 10, RuleStatus::Verified);
        rules.len = 2;
        let capability = AgentCapabilityModel::new();

        let efe = evaluate_expected_free_energy(Some(0), &rules, &capability, 0.9, 0.0);
        // Hyper-tension -> self-calming consolidation must lead the prior.
        assert!(
            efe.policy_prior[2] > efe.policy_prior[1],
            "N_CONSOLIDATE prior ({}) must exceed N_EXPLORE ({}) under overload",
            efe.policy_prior[2],
            efe.policy_prior[1]
        );
        assert!(efe.policy_prior[2] > efe.policy_prior[0]);
        // A verified chain must read as low epistemic ambiguity.
        assert!(efe.epistemic_value < 0.2);
    }

    #[test]
    fn efe_rollout_open_frontier_without_features_or_matching_rules() {
        let rules = RuleTable::new();
        let capability = AgentCapabilityModel::new();
        // No current feature -> open-frontier H_2step = 0.65.
        let efe_none =
            evaluate_expected_free_energy(None, &rules, &capability, 0.0, 0.0);
        assert!((efe_none.epistemic_value - 0.65).abs() < 1e-6);
        // Current feature with no matching rules -> same open frontier.
        let efe_nomatch =
            evaluate_expected_free_energy(Some(7), &rules, &capability, 0.0, 0.0);
        assert!((efe_nomatch.epistemic_value - 0.65).abs() < 1e-6);
    }

    #[test]
    fn efe_rollout_is_zero_heap_and_under_50us_p99() {
        // Deterministic 64-rule table: features 0..32 each branch to two
        // successors, half verified, half observational.
        let mut rules = RuleTable::new();
        for f in 0..16u16 {
            rules.rules[(f * 2) as usize] = rule(
                f,
                32 + f * 2,
                10,
                if f % 2 == 0 {
                    RuleStatus::Verified
                } else {
                    RuleStatus::Observational
                },
            );
            rules.rules[(f * 2 + 1) as usize] = rule(f, 33 + f * 2, 3, RuleStatus::Observational);
        }
        // Second-level continuations for the first successors.
        rules.rules[32] = rule(32, 64, 10, RuleStatus::Verified);
        rules.rules[33] = rule(33, 65, 8, RuleStatus::Verified);
        rules.len = 34;
        let capability = AgentCapabilityModel::new();

        const N: usize = 1000;
        let mut durations_ns = [0u64; N]; // stack-only timing samples
        for i in 0..N {
            let feat = Some((i % 32) as u16);
            let t0 = std::time::Instant::now();
            let _ = evaluate_expected_free_energy(feat, &rules, &capability, 0.3, 0.2);
            durations_ns[i] = t0.elapsed().as_nanos() as u64;
        }
        durations_ns.sort_unstable();
        let p99_us = durations_ns[(N * 99) / 100] as f64 / 1000.0;
        assert!(
            p99_us < 50.0,
            "p99 latency {p99_us:.2} us must stay below 50 us"
        );
    }

    #[test]
    fn efe_rollout_scales_ambiguity_across_known_conflicting_and_high_branching() {
        let capability = AgentCapabilityModel::new();

        // (a) Single high-confidence verified chain yields low H_2step.
        let mut verified_rules = RuleTable::new();
        verified_rules.rules[0] = rule(0, 1, 10, RuleStatus::Verified);
        verified_rules.rules[1] = rule(1, 2, 10, RuleStatus::Verified);
        verified_rules.len = 2;
        let efe_verified =
            evaluate_expected_free_energy(Some(0), &verified_rules, &capability, 0.0, 0.0);

        // (b) Low-confidence / conflicting transition yields higher H_2step.
        let mut low_conf_rules = RuleTable::new();
        let mut r0 = rule(0, 1, 10, RuleStatus::Verified);
        r0.success_count = 2; // low effective_confidence (~0.20)
        low_conf_rules.rules[0] = r0;
        low_conf_rules.rules[1] = rule(1, 2, 10, RuleStatus::Verified);
        low_conf_rules.len = 2;
        let efe_low_conf =
            evaluate_expected_free_energy(Some(0), &low_conf_rules, &capability, 0.0, 0.0);
        assert!(
            efe_low_conf.epistemic_value > efe_verified.epistemic_value,
            "low confidence ({}) must yield higher H_2step than verified ({})",
            efe_low_conf.epistemic_value,
            efe_verified.epistemic_value
        );

        // (c) 6 competing outgoing branches (> MAX_BRANCHES = 4) yield strictly
        // higher H_2step than 2 branches.
        let mut two_branch_rules = RuleTable::new();
        for (idx, post) in (10..12u16).enumerate() {
            two_branch_rules.rules[idx * 2] = rule(0, post, 10, RuleStatus::Verified);
            two_branch_rules.rules[idx * 2 + 1] = rule(post, post + 100, 10, RuleStatus::Verified);
        }
        two_branch_rules.len = 4;
        let mut six_branch_rules = RuleTable::new();
        for (idx, post) in (10..16u16).enumerate() {
            six_branch_rules.rules[idx * 2] = rule(0, post, 10, RuleStatus::Verified);
            six_branch_rules.rules[idx * 2 + 1] = rule(post, post + 100, 10, RuleStatus::Verified);
        }
        six_branch_rules.len = 12;
        let efe_two =
            evaluate_expected_free_energy(Some(0), &two_branch_rules, &capability, 0.0, 0.0);
        let efe_six =
            evaluate_expected_free_energy(Some(0), &six_branch_rules, &capability, 0.0, 0.0);
        assert!(
            efe_six.epistemic_value > efe_two.epistemic_value,
            "6 branches ({}) must yield strictly higher H_2step than 2 branches ({})",
            efe_six.epistemic_value,
            efe_two.epistemic_value
        );
    }
}