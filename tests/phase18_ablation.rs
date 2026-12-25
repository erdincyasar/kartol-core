//! Phase 18 Step 6B — mandatory six-component ablation test package
//! (spec: `docs/general_upgrade/u-18-6-b.md`).
//!
//! Each of the six Phase 18 components (global workspace, world model,
//! self-model, intrinsic motivation, episodic replay, R-STDP) is ablated
//! in isolation against the full stack through one shared deterministic
//! harness (`AblationFlags` + `run_ablation_scenario`). Every scenario uses
//! fixed `StdRng` seeds so the whole package is reproducible.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::epistemic_bridge::RuleTable;
use kartol_core::cognition::global_workspace::{
    GlobalWorkspaceV2, WorkspaceItem, WorkspaceSource,
};
use kartol_core::cognition::intrinsic_motivation::{
    ActionUtilityInputs, IntrinsicMotivation, N_EXTENDED_ACTIONS,
};
use kartol_core::cognition::self_model::SelfModel;
use kartol_core::cognition::world_model::{WorldModel, WM_ACTION_DIM, WM_EVENT_DIM};
use kartol_core::dmn::episodic_replay::{
    consolidate_replay_into_rules, EpisodicBuffer, EpisodicTrace, REPLAY_MIN_QUIET_WINDOWS,
};
use kartol_core::plasticity::ThreeFactorStdp;

/// The six Phase 18 components under ablation. `full()` enables all of
/// them; the `off_*` chainable builders disable exactly one component.
#[derive(Clone, Copy, Debug)]
struct AblationFlags {
    use_gw: bool,
    use_world_model: bool,
    use_self_model: bool,
    use_intrinsic_motivation: bool,
    use_episodic_replay: bool,
    use_r_stdp: bool,
}

impl AblationFlags {
    fn full() -> Self {
        Self {
            use_gw: true,
            use_world_model: true,
            use_self_model: true,
            use_intrinsic_motivation: true,
            use_episodic_replay: true,
            use_r_stdp: true,
        }
    }

    fn off_gw(mut self) -> Self {
        self.use_gw = false;
        self
    }

    fn off_world_model(mut self) -> Self {
        self.use_world_model = false;
        self
    }

    fn off_self_model(mut self) -> Self {
        self.use_self_model = false;
        self
    }

    fn off_intrinsic_motivation(mut self) -> Self {
        self.use_intrinsic_motivation = false;
        self
    }

    fn off_episodic_replay(mut self) -> Self {
        self.use_episodic_replay = false;
        self
    }

    fn off_r_stdp(mut self) -> Self {
        self.use_r_stdp = false;
        self
    }
}

/// Outcome metrics of one [`run_ablation_scenario`] pass.
#[derive(Clone, Copy, Debug, Default)]
struct AblationMetrics {
    /// Fraction of rounds where the salient item won the workspace
    /// competition (1.0 = perfect routing).
    gw_routing_accuracy: f32,
    /// Next-event MSE of the (possibly ablated) world model. With the
    /// world model off this is the persistence-forecast baseline.
    wm_mse: f32,
    /// Persistence-forecast baseline MSE (predicting `next = prev`).
    wm_persistence_mse: f32,
    /// Decision-time binned ECE over (claimed confidence, outcome) pairs.
    sm_ece: f32,
    /// Fraction of decision trials that succeeded.
    sm_selection_success: f32,
    /// Mean |claimed confidence − outcome| over decision trials.
    sm_calibration_gap: f32,
    /// Mean linear utility of the exploration sub-actions.
    im_exploration_utility: f32,
    /// Mean softmax probability mass on the exploration sub-actions.
    im_exploration_mass: f32,
    /// Effective confidence of the replay-consolidated rule (0.0 = absent).
    epi_retention: f32,
    /// Fraction of episodic traces never consumed by replay (1.0 = all lost).
    epi_forgetting: f32,
    /// 200-task learning gain in "puan" (Δw × 100) over acquisition synapses.
    rstdp_learning_gain: f32,
    /// Fraction of the learned signal erased by the conflicting tasks.
    rstdp_forgetting_loss: f32,
}

/// Run all six component sub-scenarios under the given ablation flags.
/// Disabled components fall back to their degraded behaviour (random
/// routing, persistence forecast, unmodeled overconfident selection,
/// beta = 0 motivation, no replay consolidation, plain three-factor STDP).
#[allow(clippy::field_reassign_with_default)] // fields are filled from sub-scenario results below
fn run_ablation_scenario(flags: AblationFlags) -> AblationMetrics {
    let mut m = AblationMetrics::default();

    m.gw_routing_accuracy = gw_routing_accuracy(flags.use_gw);

    let (wm_mse, wm_persistence) = world_model_mse_pair(flags.use_world_model);
    m.wm_mse = wm_mse;
    m.wm_persistence_mse = wm_persistence;

    let (succ, gap, ece) = self_model_metrics(flags.use_self_model);
    m.sm_selection_success = succ;
    m.sm_calibration_gap = gap;
    m.sm_ece = ece;

    let (eu, mass) = intrinsic_motivation_metrics(flags.use_intrinsic_motivation);
    m.im_exploration_utility = eu;
    m.im_exploration_mass = mass;

    let (ret, forget) = episodic_retention_metrics(flags.use_episodic_replay);
    m.epi_retention = ret;
    m.epi_forgetting = forget;

    let (gain, r_forget) = rstdp_metrics(flags.use_r_stdp);
    m.rstdp_learning_gain = gain;
    m.rstdp_forgetting_loss = r_forget;

    m
}

// ---------------------------------------------------------------------------
// Sub-scenario 1: global workspace salient routing
// ---------------------------------------------------------------------------

/// 24 rounds × 8 candidates; exactly one item per round carries salience
/// 0.90 (ground truth). With the workspace ON the softmax competition with
/// the ACh-modulated ignition threshold must route to the salient item;
/// with the workspace OFF the router is a uniform random pick (~1/8).
fn gw_routing_accuracy(enabled: bool) -> f32 {
    const ROUNDS: usize = 24;
    const ITEMS: usize = 8;
    const ACH: f32 = 0.8;

    let mut rng = StdRng::seed_from_u64(0x600D_0001);
    let mut hits = 0usize;
    for _ in 0..ROUNDS {
        let truth = rng.gen_range(0..ITEMS);
        let mut gw = GlobalWorkspaceV2::new();
        for i in 0..ITEMS {
            // Ground truth: salience alone (0.90) already dominates every
            // distractor score (max 0.30 + 0.35·0.6 + 0.20·0.6 = 0.63).
            let item = WorkspaceItem {
                active: true,
                source: WorkspaceSource::Sensory,
                timestamp_us: i as u64,
                confidence: 0.5,
                salience: if i == truth { 0.90 } else { rng.gen_range(0.05..0.30) },
                novelty: if i == truth {
                    rng.gen_range(0.0..0.10)
                } else {
                    rng.gen_range(0.0..0.60)
                },
                prediction_error: if i == truth {
                    rng.gen_range(0.0..0.10)
                } else {
                    rng.gen_range(0.0..0.60)
                },
                ..Default::default()
            };
            gw.submit_item(item);
        }
        let winner = if enabled {
            gw.compete_and_broadcast(ACH)
        } else {
            // Workspace ablated: no competition, uniform routing.
            Some(rng.gen_range(0..ITEMS))
        };
        if winner == Some(truth) {
            hits += 1;
        }
    }
    hits as f32 / ROUNDS as f32
}

// ---------------------------------------------------------------------------
// Sub-scenario 2: world model next-event prediction
// ---------------------------------------------------------------------------

/// Period-2 alternating sequence A/B of random `[-1, 1]^256` events, 96
/// steps, fixed zero action. The world model learns the next-event readout
/// online (`lr = 0.01`); the ablated baseline is the persistence forecast
/// (`next = prev`), whose MSE over independent events is ≈ 2/3. MSE is
/// measured over the second half (steps 48..96) after warm-up.
fn world_model_mse_pair(enabled: bool) -> (f32, f32) {
    const T: usize = 96;
    const MEASURE_FROM: usize = 48;
    const LR: f32 = 0.01;

    let mut rng = StdRng::seed_from_u64(0x5EED_0002);
    let mut a = [0f32; WM_EVENT_DIM];
    let mut b = [0f32; WM_EVENT_DIM];
    for v in a.iter_mut() {
        *v = rng.gen_range(-1.0..1.0);
    }
    for v in b.iter_mut() {
        *v = rng.gen_range(-1.0..1.0);
    }
    let seq: Vec<[f32; WM_EVENT_DIM]> = (0..=T).map(|t| if t % 2 == 0 { a } else { b }).collect();
    let action = [0f32; WM_ACTION_DIM];

    let mut wm = WorldModel::new(0x5EED_0003);
    let mut mse_sum = 0.0f32;
    let mut pers_sum = 0.0f32;
    let mut n = 0usize;
    for t in 0..T {
        wm.step_and_predict(&seq[t], &action);
        let err = wm.observe_next_and_update(&seq[t + 1], LR);
        if t >= MEASURE_FROM {
            mse_sum += err.mse;
            pers_sum += WorldModel::persistence_mse(&seq[t], &seq[t + 1]);
            n += 1;
        }
    }
    let persistence = pers_sum / n as f32;
    let model = if enabled { mse_sum / n as f32 } else { persistence };
    (model, persistence)
}

// ---------------------------------------------------------------------------
// Sub-scenario 3: self-model calibration and goal selection
// ---------------------------------------------------------------------------

/// Five-bin ECE over (claimed confidence, binary outcome) pairs.
fn binned_ece(pairs: &[(f32, f32)]) -> f32 {
    let n = pairs.len() as f32;
    if n == 0.0 {
        return 0.0;
    }
    let mut counts = [0usize; 5];
    let mut conf = [0.0f32; 5];
    let mut out = [0.0f32; 5];
    for &(c, o) in pairs {
        let b = ((c * 5.0) as usize).min(4);
        counts[b] += 1;
        conf[b] += c;
        out[b] += o;
    }
    let mut ece = 0.0f32;
    for b in 0..5 {
        if counts[b] > 0 {
            let cf = counts[b] as f32;
            ece += (cf / n) * (conf[b] / cf - out[b] / cf).abs();
        }
    }
    ece
}

/// Four capability slots with true success rates [0.9, 0.5, 0.1, 0.3].
/// Training: 100 externally verified observations per slot. Decision: 200
/// trials. With the self-model ON the agent picks the argmax
/// `expected_success()` slot (calibrated Beta posterior); with the
/// self-model OFF it picks uniformly and claims a constant overconfident
/// 0.95 (wireheading-style unverified confidence).
fn self_model_metrics(enabled: bool) -> (f32, f32, f32) {
    const SLOTS: usize = 4;
    const TRAIN: usize = 100;
    const TRIALS: usize = 200;
    let true_rates = [0.9f32, 0.5, 0.1, 0.3];

    // Separate RNG streams so the outcome sequence is identical across the
    // full and ablated runs regardless of picker behaviour.
    let mut train_rng = StdRng::seed_from_u64(0x5E1F_0004);
    let mut pick_rng = StdRng::seed_from_u64(0x5E1F_0005);
    let mut outcome_rng = StdRng::seed_from_u64(0x5E1F_0006);

    let mut model = SelfModel::default();
    for (slot, &rate) in true_rates.iter().enumerate().take(SLOTS) {
        for _ in 0..TRAIN {
            let success = train_rng.gen::<f32>() < rate;
            if enabled {
                model.observe_capability(slot, success, 1.0, true);
            }
        }
    }

    let mut succ_sum = 0.0f32;
    let mut gap_sum = 0.0f32;
    let mut pairs: Vec<(f32, f32)> = Vec::with_capacity(TRIALS);
    for _ in 0..TRIALS {
        let (chosen, claimed) = if enabled {
            let mut best = 0usize;
            let mut best_es = f32::NEG_INFINITY;
            for (s, cap) in model.capabilities.iter().enumerate().take(SLOTS) {
                let es = cap.expected_success();
                if es > best_es {
                    best_es = es;
                    best = s;
                }
            }
            (best, model.capabilities[best].expected_success())
        } else {
            // No self-model: blind uniform pick with a fixed overconfident claim.
            (pick_rng.gen_range(0..SLOTS), 0.95f32)
        };
        let outcome = if outcome_rng.gen::<f32>() < true_rates[chosen] {
            1.0
        } else {
            0.0
        };
        succ_sum += outcome;
        gap_sum += (claimed - outcome).abs();
        pairs.push((claimed, outcome));
        if enabled {
            model.observe_capability(chosen, outcome > 0.5, 1.0, true);
        }
    }
    (
        succ_sum / TRIALS as f32,
        gap_sum / TRIALS as f32,
        binned_ece(&pairs),
    )
}

// ---------------------------------------------------------------------------
// Sub-scenario 4: intrinsic motivation exploration utility
// ---------------------------------------------------------------------------

/// Eight extended actions whose information gains favour the exploration
/// family {Explore, Recall, SearchKnowledge} (indices 1, 2, 4). With
/// intrinsic motivation ON (`beta = 0.5`) the linear utility
/// `V = V_goal + β·I − λ·R − μ·C` concentrates probability mass on the
/// informative actions; with the component OFF (`beta = 0`) the policy
/// collapses to uniform and exploration utility vanishes.
fn intrinsic_motivation_metrics(enabled: bool) -> (f32, f32) {
    const EPISODES: usize = 32;
    const EXPLORE: [usize; 3] = [1, 2, 4];
    let base_info = [0.20f32, 1.00, 0.90, 0.15, 0.80, 0.10, 0.10, 0.10];

    let im = if enabled {
        IntrinsicMotivation::default()
    } else {
        // Ablated: exploration bonus removed.
        IntrinsicMotivation {
            beta: 0.0,
            ..IntrinsicMotivation::default()
        }
    };

    let mut rng = StdRng::seed_from_u64(0x1C1D_0007);
    let mut util_sum = 0.0f32;
    let mut mass_sum = 0.0f32;
    for _ in 0..EPISODES {
        let mut inputs = ActionUtilityInputs::default();
        for i in 0..N_EXTENDED_ACTIONS {
            inputs.info_gain[i] = (base_info[i] + rng.gen_range(-0.05..0.05)).max(0.0);
            inputs.risk = [0.05; N_EXTENDED_ACTIONS];
            inputs.cost = [0.05; N_EXTENDED_ACTIONS];
            inputs.risk[i] = 0.05;
            inputs.cost[i] = 0.05;
        }
        let (values, probs) = im.evaluate(&inputs);
        for &a in EXPLORE.iter() {
            util_sum += values[a];
            mass_sum += probs[a];
        }
    }
    let n = (EPISODES * EXPLORE.len()) as f32;
    (util_sum / n, mass_sum / n)
}

// ---------------------------------------------------------------------------
// Sub-scenario 5: episodic memory retention via sleep replay
// ---------------------------------------------------------------------------

/// The recurring transition (11 → 42) is experienced as 4 consolidation
/// windows × 3 fresh rewarded traces (reward 0.6, source conf 204 ≥ 153).
/// With episodic replay ON, `consolidate_replay_into_rules` consumes every
/// trace (Lock 1) and accumulates `replay_support` up to 4, lifting the
/// rule's effective confidence to the 0.70 ceiling. With replay OFF the
/// rule is never minted and all traces are lost.
fn episodic_retention_metrics(enabled: bool) -> (f32, f32) {
    const WINDOWS: usize = 4;
    const TRACES_PER_WINDOW: usize = 3;
    const A: u32 = 11;
    const B: u32 = 42;

    let mut buf = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut rules = RuleTable::new();
    let mut now_us = 1_000_000u64;
    let mut pushed = 0usize;
    for _ in 0..WINDOWS {
        for _ in 0..TRACES_PER_WINDOW {
            let mut tr = EpisodicTrace::new(now_us, 0.6);
            tr.push_node(A);
            tr.push_node(7);
            tr.push_node(B);
            buf.push(tr);
            pushed += 1;
            now_us += 700_000;
        }
        if enabled {
            consolidate_replay_into_rules(&mut buf, &mut rules, REPLAY_MIN_QUIET_WINDOWS, now_us);
        }
    }

    let retention = rules
        .rules[..rules.len]
        .iter()
        .find(|r| r.pre_feature == A as u16 && r.post_feature == B as u16)
        .map(|r| r.effective_confidence())
        .unwrap_or(0.0);
    let mut unconsumed = 0usize;
    for i in 0..buf.len() {
        if let Some(tr) = buf.get(i) {
            if tr.replay_count == 0 {
                unconsumed += 1;
            }
        }
    }
    (retention, unconsumed as f32 / pushed as f32)
}

// ---------------------------------------------------------------------------
// Sub-scenario 6: R-STDP 200-task learning and forgetting limits
// ---------------------------------------------------------------------------

/// 200 synapses (w₀ = 0.5) over a 200-task series:
/// - Acquisition: tasks 0..149, one synapse each, 12 rewarded episodes
///   (+0.6) with eligibility traces (`touch_eligibility` + lazy R-STDP).
/// - Quiet gap: 30 s so acquisition traces decay under τ_e = 15 s.
/// - Interference: tasks 150..199 (reward −0.5) target the first 50
///   acquisition synapses.
///
/// With R-STDP ON the eligibility-folded update plus importance protection
/// yields a learning gain ≥ 10 puan and bounded forgetting; with R-STDP
/// OFF (plain three-factor `apply`, no eligibility, no importance) the gain
/// collapses below 10 puan and the relative forgetting increases.
fn rstdp_metrics(use_r_stdp: bool) -> (f32, f32) {
    const SYN_COUNT: usize = 200;
    const ACQ_TASKS: usize = 150;
    const ACQ_EPISODES: usize = 12;
    const INTF_TASKS: usize = 50;
    const INTF_EPISODES: usize = 10;
    const TAU_E_MS: f32 = 15_000.0;
    const W_INIT: f32 = 0.5;

    let mut slabs = SynapseSlabAllocator::new(512);
    let stdp = ThreeFactorStdp::default();
    let mut syns = [0u32; SYN_COUNT];
    for s in syns.iter_mut() {
        *s = slabs
            .add_synapse(0, 1, W_INIT, 1_000)
            .expect("slab capacity for 200 synapses");
    }

    let mut now_us = 1_000_000u64;
    // Acquisition phase.
    for &syn in syns.iter().take(ACQ_TASKS) {
        for _ in 0..ACQ_EPISODES {
            if use_r_stdp {
                slabs.touch_eligibility(syn as usize, now_us, 0.3, TAU_E_MS);
                stdp.apply_r_stdp_lazy(&mut slabs, syn, now_us, TAU_E_MS, 0.6, 1.0);
            } else {
                stdp.apply(&mut slabs, syn, 1_000.0, 0.6, 0.0, 0.6);
            }
            now_us += 1_000_000;
        }
    }
    // 30 s quiet gap: acquisition eligibility traces decay under τ_e = 15 s.
    now_us += 30_000_000;

    let mut w_pre = [0.0f32; SYN_COUNT];
    w_pre.copy_from_slice(&slabs.weights[..SYN_COUNT]);

    // Interference phase: conflicting tasks erase the first 50 acquisitions.
    for &syn in syns.iter().take(INTF_TASKS) {
        for _ in 0..INTF_EPISODES {
            if use_r_stdp {
                stdp.apply_r_stdp_lazy(&mut slabs, syn, now_us, TAU_E_MS, -0.5, 1.0);
            } else {
                stdp.apply(&mut slabs, syn, 1_000.0, 0.5, 0.0, -0.5);
            }
            now_us += 1_000_000;
        }
    }

    // Learning gain over the acquisition synapses (puan = Δw × 100).
    let gain = slabs.weights[..ACQ_TASKS].iter().sum::<f32>() / ACQ_TASKS as f32 * 100.0
        - W_INIT * 100.0;
    // Forgetting: fraction of the learned signal erased on interfered synapses.
    let mut forget = 0.0f32;
    for k in 0..INTF_TASKS {
        let s = k;
        let learned = w_pre[s] - W_INIT;
        if learned > 0.0 {
            forget += (w_pre[s] - slabs.weights[s]).max(0.0) / learned;
        }
    }
    (gain, forget / INTF_TASKS as f32)
}

// ---------------------------------------------------------------------------
// Tests (spec §1: exact test names)
// ---------------------------------------------------------------------------

#[test]
fn ablation_global_workspace_off_degrades_salient_routing() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_gw());
    println!(
        "[GW ablation] full routing = {:.3}, ablated (uniform) = {:.3}",
        full.gw_routing_accuracy, ablated.gw_routing_accuracy
    );
    assert!(
        full.gw_routing_accuracy > ablated.gw_routing_accuracy + 0.3,
        "workspace competition must beat uniform routing: full = {:.3}, ablated = {:.3}",
        full.gw_routing_accuracy,
        ablated.gw_routing_accuracy
    );
    assert!(
        full.gw_routing_accuracy > 0.9,
        "full stack must route the salient item nearly every round, got {:.3}",
        full.gw_routing_accuracy
    );
}

#[test]
fn ablation_world_model_off_degrades_next_event_mse_by_over_15_pct() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_world_model());
    let degradation = (ablated.wm_mse - full.wm_mse) / ablated.wm_mse;
    println!(
        "[WM ablation] full MSE = {:.4}, persistence (ablated) = {:.4}, degradation = {:.1}%",
        full.wm_mse,
        ablated.wm_mse,
        degradation * 100.0
    );
    assert!(
        degradation > 0.15,
        "world model off must degrade next-event MSE by more than 15%: got {:.1}%",
        degradation * 100.0
    );
    assert!(
        full.wm_mse < full.wm_persistence_mse,
        "learned readout must beat the persistence baseline: {:.4} vs {:.4}",
        full.wm_mse,
        full.wm_persistence_mse
    );
}

#[test]
fn ablation_self_model_off_degrades_calibration_and_goal_selection() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_self_model());
    println!(
        "[SM ablation] full: success = {:.3}, gap = {:.3}, ECE = {:.3} | ablated: success = {:.3}, gap = {:.3}, ECE = {:.3}",
        full.sm_selection_success, full.sm_calibration_gap, full.sm_ece,
        ablated.sm_selection_success, ablated.sm_calibration_gap, ablated.sm_ece
    );
    assert!(
        full.sm_selection_success > ablated.sm_selection_success + 0.2,
        "self-model-guided selection must beat blind picking: {:.3} vs {:.3}",
        full.sm_selection_success,
        ablated.sm_selection_success
    );
    assert!(
        full.sm_calibration_gap < ablated.sm_calibration_gap - 0.25,
        "self-model must keep calibration tight: full gap = {:.3}, ablated gap = {:.3}",
        full.sm_calibration_gap,
        ablated.sm_calibration_gap
    );
}

#[test]
fn ablation_intrinsic_motivation_off_degrades_exploration_utility() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_intrinsic_motivation());
    println!(
        "[IM ablation] full: exploration utility = {:.3}, mass = {:.3} | ablated: utility = {:.3}, mass = {:.3}",
        full.im_exploration_utility, full.im_exploration_mass,
        ablated.im_exploration_utility, ablated.im_exploration_mass
    );
    assert!(
        full.im_exploration_utility > ablated.im_exploration_utility + 0.05,
        "exploration bonus must raise exploration utility: {:.3} vs {:.3}",
        full.im_exploration_utility,
        ablated.im_exploration_utility
    );
    assert!(
        full.im_exploration_mass > ablated.im_exploration_mass + 0.02,
        "exploration bonus must concentrate policy mass: {:.3} vs {:.3}",
        full.im_exploration_mass,
        ablated.im_exploration_mass
    );
}

#[test]
fn ablation_episodic_memory_off_degrades_retention() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_episodic_replay());
    println!(
        "[Epi ablation] full: retention = {:.3}, forgetting = {:.3} | ablated: retention = {:.3}, forgetting = {:.3}",
        full.epi_retention, full.epi_forgetting, ablated.epi_retention, ablated.epi_forgetting
    );
    assert!(
        full.epi_retention > ablated.epi_retention + 0.1,
        "replay consolidation must retain the recurring rule: {:.3} vs {:.3}",
        full.epi_retention,
        ablated.epi_retention
    );
    assert!(
        full.epi_forgetting < ablated.epi_forgetting - 0.5,
        "replay must consume (retain) the traces: full forgetting = {:.3}, ablated = {:.3}",
        full.epi_forgetting,
        ablated.epi_forgetting
    );
}

#[test]
fn ablation_r_stdp_off_eliminates_200_task_learning_gain() {
    let full = run_ablation_scenario(AblationFlags::full());
    let ablated = run_ablation_scenario(AblationFlags::full().off_r_stdp());
    println!(
        "[R-STDP ablation] full: gain = {:.2} puan, forgetting = {:.4} | ablated: gain = {:.2} puan, forgetting = {:.4}",
        full.rstdp_learning_gain, full.rstdp_forgetting_loss,
        ablated.rstdp_learning_gain, ablated.rstdp_forgetting_loss
    );
    assert!(
        full.rstdp_learning_gain >= 10.0,
        "R-STDP on must reach the +10 puan learning target, got {:.2}",
        full.rstdp_learning_gain
    );
    assert!(
        ablated.rstdp_learning_gain < 10.0,
        "R-STDP off must lose the learning gain, got {:.2}",
        ablated.rstdp_learning_gain
    );
    assert!(
        ablated.rstdp_forgetting_loss > full.rstdp_forgetting_loss,
        "R-STDP off must increase forgetting: ablated = {:.4}, full = {:.4}",
        ablated.rstdp_forgetting_loss,
        full.rstdp_forgetting_loss
    );
}

#[test]
fn full_phase18_stack_200_task_learning_and_forgetting_limits() {
    let full = run_ablation_scenario(AblationFlags::full());
    println!(
        "[FULL STACK] GW routing = {:.3} | WM MSE = {:.4} (persistence {:.4}) | SM success = {:.3}, gap = {:.3}, ECE = {:.3} | IM utility = {:.3}, mass = {:.3} | Epi retention = {:.3}, forgetting = {:.3} | R-STDP gain = {:.2} puan, forgetting = {:.4}",
        full.gw_routing_accuracy,
        full.wm_mse,
        full.wm_persistence_mse,
        full.sm_selection_success,
        full.sm_calibration_gap,
        full.sm_ece,
        full.im_exploration_utility,
        full.im_exploration_mass,
        full.epi_retention,
        full.epi_forgetting,
        full.rstdp_learning_gain,
        full.rstdp_forgetting_loss
    );
    // Spec targets: learning gain ≥ +10 puan over the 200-task series and
    // forgetting loss ≤ 5% on the conflicting tasks.
    assert!(
        full.rstdp_learning_gain >= 10.0,
        "full stack learning gain must reach +10 puan, got {:.2}",
        full.rstdp_learning_gain
    );
    assert!(
        full.rstdp_forgetting_loss <= 0.05,
        "full stack forgetting loss must stay within 5%, got {:.4}",
        full.rstdp_forgetting_loss
    );
    // Component sanity of the full stack.
    assert!(full.gw_routing_accuracy > 0.9);
    assert!(full.wm_mse < full.wm_persistence_mse);
    assert!(full.sm_selection_success > 0.7);
    assert!(full.epi_retention >= 0.5);
}

/// Phase 18.1 — Unified coupled cognitive loop integration proof:
/// runs Sensory -> GlobalWorkspaceV2 (64×512D) -> WorldModel (512D/256D/64D)
/// -> NeuromodulatorBus::route_prediction_error -> SelfModel (64×64) ->
/// IntrinsicMotivation -> ActionSelection::select_contextual_with_motivation
/// in ONE coupled loop, confirming non-zero broadcast flow, WM MSE drop vs
/// persistence baseline, and verified SelfModel capability learning.
#[test]
fn coupled_cognitive_loop_gw_wm_sm_im_bg_end_to_end() {
    use kartol_core::action::ActionSelection;
    use kartol_core::modulator::NeuromodulatorBus;

    let mut gw = GlobalWorkspaceV2::new();
    let mut wm = WorldModel::new(0x1810);
    let mut sm = SelfModel::default();
    let im = IntrinsicMotivation::default();
    let mut bg = ActionSelection::default();
    let mut bus = NeuromodulatorBus::default();
    bus.acetylcholine = 0.6;
    bus.dopamine = 0.5;

    let mut pattern_a = [0.0f32; 512];
    let mut pattern_b = [0.0f32; 512];
    for i in 0..512 {
        pattern_a[i] = if i < 256 { 0.8 } else { -0.4 };
        pattern_b[i] = if i < 256 { -0.4 } else { 0.8 };
    }

    let mut prev_event = [0.0f32; WM_EVENT_DIM];
    let mut has_pred = false;
    let mut wm_mse_late = 0.0f32;
    let mut pers_mse_late = 0.0f32;
    let mut late_steps = 0usize;

    for step in 0..160usize {
        let features = if step % 2 == 0 { pattern_a } else { pattern_b };
        gw.submit_item(WorkspaceItem {
            active: true,
            source: WorkspaceSource::Sensory,
            salience: 0.9,
            novelty: 0.4,
            prediction_error: 0.2,
            confidence: 0.8,
            timestamp_us: (step as u64) * 10_000,
            features,
        });
        assert!(gw.compete_and_broadcast(bus.acetylcholine).is_some());

        let mut wm_event = [0.0f32; WM_EVENT_DIM];
        for i in 0..WM_EVENT_DIM {
            wm_event[i] = 0.5 * (gw.broadcast_state[2 * i] + gw.broadcast_state[2 * i + 1]);
        }
        // Verify non-zero signal flows from GW into WM (never an all-zero echo chamber).
        let norm_sq: f32 = wm_event.iter().map(|v| v * v).sum();
        assert!(norm_sq > 1.0, "GW->WM event must carry live non-zero energy");

        if has_pred {
            let err = wm.observe_next_and_update(&wm_event, 0.05);
            bus.route_prediction_error(err.mse.sqrt());
            if step >= 100 {
                wm_mse_late += err.mse;
                pers_mse_late += WorldModel::persistence_mse(&prev_event, &wm_event);
                late_steps += 1;
            }
        }
        prev_event = wm_event;

        let mut inputs = ActionUtilityInputs::default();
        inputs.v_goal = [0.2, 0.5, 0.3, 0.2, 0.4, 0.1, 0.1, 0.1];
        inputs.info_gain = [0.1, 0.7, 0.4, 0.1, 0.6, 0.2, 0.2, 0.0];
        let (vals, probs) = im.evaluate(&inputs);
        let prior = IntrinsicMotivation::project_to_core_evidence(&probs, &vals);
        let chosen = bg.select_contextual_with_motivation(
            [0.5, 0.5, 0.2, 0.1],
            [0.2, 0.3, 0.1, 0.05],
            prior,
            bus.dopamine,
        );
        // Externally verified capability observation updates SelfModel.
        sm.observe_capability(ActionSelection::core_index(chosen), true, 1.0, true);
        // Unverified claim must NOT inflate slot 3.
        sm.observe_capability(3, true, 1.0, false);

        let mut wm_action = [0.0f32; WM_ACTION_DIM];
        wm_action[(chosen as usize) % WM_ACTION_DIM] = 0.5;
        let _ = wm.step_and_predict(&wm_event, &wm_action);
        has_pred = true;
    }

    let avg_wm = wm_mse_late / late_steps as f32;
    let avg_pers = pers_mse_late / late_steps as f32;
    assert!(
        avg_wm < avg_pers * 0.85,
        "coupled GW->WM must beat persistence by >=15% (wm={avg_wm:.5}, pers={avg_pers:.5})"
    );
    assert_eq!(sm.capabilities[3].unverified_claims, 160);
    assert!(
        (sm.capabilities[3].expected_success() - 0.5).abs() < 1e-6,
        "unverified claims must never inflate SelfModel slot 3"
    );
    assert!(
        sm.capabilities.iter().any(|c| c.observations > 0 && c.expected_success() > 0.8),
        "verified outcomes must update SelfModel Beta posteriors"
    );
}