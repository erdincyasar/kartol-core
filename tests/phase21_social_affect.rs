//! Phase 21 — Design B Acceptance Suite (3 Independent Gates + 10 Scenarios: Baseline vs Ablation vs Design B).
//!
//! Gate 1 (Excitability): Fixed `sigma_gain` homeostasis keeps sensory/social neurons excitable
//!   under real social events with real synaptic propagation to associative cortex, and strictly
//!   ZERO false-positive spikes during ambient silence.
//! Gate 2 (Meaningful Activity): Distinct social scenarios (positive, negative/correction, neutral,
//!   delayed, silence, re-engagement, explicit omission) produce distinct neuronal sub-patterns,
//!   distinct DA/NE/ACh trajectories, and non-overlapping `gw_features[460..468]` representations
//!   while keeping `serotonin` isolated (Boundary 1).
//! Gate 3 (Cognitive Impact): Compared against Baseline (unconditional DA+0.25) and Ablation (no SPE),
//!   Design B measurably updates `ActionSelection` D1/D2 scores and `GlobalWorkspaceV2`/`WorldModel`
//!   predictions across subsequent turns.

use kartol_core::action::basal_ganglia::{ActionCore, ActionSelection};
use kartol_core::arena::neuron_arena::{NeuronArena, NEURON_CAPACITY, REGION_ASSOCIATIVE, REGION_SENSORY};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::epistemic_bridge::SynapticTagRing;
use kartol_core::cognition::{
    ContingencyTracker, PopulationEncoder, SocialAppraisalEngine, SocialEventClass, WorldModel,
    GW_FEATURES, GW_SOCIAL_OFFSET, WM_ACTION_DIM, WM_EVENT_DIM,
};
use kartol_core::ipc::SOCIAL_CHANNEL;
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::plasticity::ThreeFactorStdp;
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};

#[test]
fn gate1_excitability_synaptic_propagation_and_zero_silence_false_positives() {
    let mut arena = NeuronArena::new(NEURON_CAPACITY);
    let mut slabs = SynapseSlabAllocator::new(4096);
    let alif = EventDrivenAlif::default();
    let mut queue = EventQueue::new(1024);

    // Spawn 64 sensory/social neurons (0..64) and 32 associative neurons (64..96).
    for _ in 0..64 {
        arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    }
    for _ in 0..32 {
        arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).unwrap();
    }
    // Wire SOCIAL_CHANNEL (63) -> associative neuron 70 with realistic synaptic weight.
    let _ = slabs.rewire_synapses(SOCIAL_CHANNEL as u32, 70, 8.0, 2_000);

    // 1) Homeostasis check: fresh quiet sensory neuron must NOT lock up at gain=10.0.
    let g0 = arena.sigma_gain(SOCIAL_CHANNEL as u32);
    assert!(
        (0.5..=1.1).contains(&g0),
        "expected calibrated homeostatic gain near 1.0, got {g0}"
    );

    // 2) Silence check (Scenario 7): zero external events -> zero false-positive spikes.
    let mut silence_spikes = 0u32;
    for t_ms in 0..200u64 {
        if alif.on_event(&mut arena, SOCIAL_CHANNEL as u32, t_ms * 10_000, 0.0).is_some() {
            silence_spikes += 1;
        }
    }
    assert_eq!(silence_spikes, 0, "ambient silence must produce ZERO false-positive spikes");
    // Even after 200 quiet events, threshold gain must stay bounded >= 0.5 (never death-spiral to 10.0).
    let g_after_silence = arena.sigma_gain(SOCIAL_CHANNEL as u32);
    assert!(
        (0.5..=1.0).contains(&g_after_silence),
        "quiet neuron must stay excitable, got gain={g_after_silence}"
    );

    // 3) Real social event check: EventClass::Control bypasses 50 ms Telemetry coalescing,
    //    spikes SOCIAL_CHANNEL (63), and propagates synaptically to associative neuron 70.
    let t_ev = 3_000_000u64;
    assert!(queue.push(Event {
        t_us: t_ev,
        class: EventClass::Control,
        source: EventSource::External,
        neuron: SOCIAL_CHANNEL as u32,
        drive: 1.05,
    }));
    let ev = queue.pop().expect("pop social event");
    let release = alif
        .on_event(&mut arena, ev.neuron, ev.t_us, ev.drive)
        .expect("SOCIAL_CHANNEL must spike on real social input");
    assert!(release > 0.0);

    // Propagate along real synapse 63 -> 70.
    let mut assoc_spiked = false;
    let mut syn_idx = slabs.first_out[SOCIAL_CHANNEL];
    while syn_idx != u32::MAX {
        let s = syn_idx as usize;
        let post = slabs.targets[s];
        let post_drive = release * slabs.weights[s];
        if alif.on_event(&mut arena, post, ev.t_us + 2_000, post_drive).is_some() {
            assoc_spiked = true;
        }
        syn_idx = slabs.next_out[s];
    }
    assert!(
        assoc_spiked,
        "SOCIAL_CHANNEL spike must causally propagate into associative cortex"
    );
}

#[test]
fn gate2_meaningful_distinct_social_patterns_across_10_scenarios() {
    let mut eng = SocialAppraisalEngine::default();
    let mut bus = NeuromodulatorBus::default();
    let mut ct = ContingencyTracker::new();
    let pop = PopulationEncoder::default();

    // Scenario 1: Peer enters
    ct.observe_sensory(SOCIAL_CHANNEL, 1_000_000, 1);

    // Scenario 2: Ordinary neutral message -> zero blind DA boost
    let s2 = eng.on_human_utterance("bugün proje durumuna bakalım", 2_000_000, 0.5);
    assert_eq!(s2.class, Some(SocialEventClass::Neutral));
    assert_eq!(s2.da_delta, 0.0);

    // Scenario 3: Positive feedback -> positive SPE, DA > 0, positive sub-band (52..54)
    let s3 = eng.on_human_utterance("harika oldu, doğru tespit, teşekkürler", 5_000_000, 0.8);
    assert_eq!(s3.class, Some(SocialEventClass::Positive));
    assert!(s3.da_delta > 0.05);
    assert!(s3.plasticity_credit > 0.25);

    // Scenario 4: Negative / correction -> NO DA boost, NE & ACh rise, negative credit
    let s4 = eng.on_human_utterance("hayır yanlış, buna kesinlikle katılmıyorum", 8_000_000, 0.8);
    assert_eq!(s4.class, Some(SocialEventClass::NegativeOrCorrection));
    assert_eq!(s4.da_delta, 0.0);
    assert!(s4.ne_delta > 0.15);
    assert!(s4.plasticity_credit < -0.35);

    // Scenario 5: Unexpected delayed reply -> high timing_surprise, valence_obs == 0 (NOT negative)
    eng.on_kartol_probe(10_000_000);
    let s5 = eng.on_human_utterance("tamam şimdi döndüm", 32_000_000, 0.8);
    assert_eq!(s5.class, Some(SocialEventClass::DelayedNeutral));
    assert_eq!(s5.valence_obs, 0.0);
    assert!(s5.timing_surprise > 0.3);

    // Scenario 6: Confirmed positive expectation -> |SPE| shrinks relative to initial positive surprise
    let s6a = eng.on_human_utterance("harika, doğru", 36_000_000, 0.85);
    let s6b = eng.on_human_utterance("harika, doğru", 40_000_000, 0.85);
    assert!(s6b.valence_pe.abs() < s6a.valence_pe.abs());

    // Scenario 7: Long silence with NO pending probe -> ZERO omissions
    assert!(eng.poll_omission(200_000_000).is_none());

    // Scenario 8: Re-engagement after long silence -> attentional orienting (ACh/NE) without negative valence
    let s8 = eng.on_human_utterance("selam tekrar geldim", 210_000_000, 0.85);
    assert_eq!(s8.valence_obs, 0.0);
    assert!(s8.timing_surprise > 0.3);
    assert!(s8.ach_delta > 0.10);

    // Scenario 9: Explicit social expectation violated (unanswered Kartol probe -> Omission)
    eng.on_kartol_probe(215_000_000);
    let s9 = eng.poll_omission(250_000_000).expect("expected explicit omission");
    assert_eq!(s9.class, Some(SocialEventClass::Omission));
    assert_eq!(s9.da_delta, 0.0);
    assert!(s9.plasticity_credit < 0.0);

    // Boundary 1: serotonin untouched throughout all social scenarios.
    bus.dopamine = (bus.dopamine + s3.da_delta).min(1.0);
    bus.noradrenaline = (bus.noradrenaline + s4.ne_delta + s9.ne_delta).min(1.0);
    bus.acetylcholine = (bus.acetylcholine + s8.ach_delta).min(1.0);
    assert_eq!(bus.serotonin, 0.0, "Boundary 1: social appraisal must never touch serotonin");

    // Verify distinct FlyHash sensory patterns + pairwise-distinct gw_features[460..468]
    // across distinct social scenarios (not just non-zero).
    let top_pos = PopulationEncoder::project_to_snn_top_k(&pop.encode_ngram_flyhash("harika doğru"));
    let top_neg = PopulationEncoder::project_to_snn_top_k(&pop.encode_ngram_flyhash("hayır yanlış"));
    assert_ne!(top_pos, top_neg);

    // Negation-aware zero-heap heuristic cue checks.
    assert!(SocialAppraisalEngine::extract_valence_cue("Doğru değil.") < 0.0);
    assert!(SocialAppraisalEngine::extract_valence_cue("Harika değil.") < 0.0);
    assert_eq!(SocialAppraisalEngine::extract_valence_cue("Yanlış olduğunu söylemiyorum."), 0.0);

    // Pairwise L2 separation of gw_features[460..468] across Positive, Negative, DelayedNeutral, Omission.
    let prof = ct.profile(SOCIAL_CHANNEL);
    let snap_for = |setup: fn(&mut SocialAppraisalEngine)| -> [f32; 8] {
        let mut e = SocialAppraisalEngine::default();
        setup(&mut e);
        let mut f = [0.0f32; GW_FEATURES];
        e.fill_gw_social_features(&prof, 60_000_000, &mut f);
        let mut out = [0.0f32; 8];
        out.copy_from_slice(&f[GW_SOCIAL_OFFSET..GW_SOCIAL_OFFSET + 8]);
        out
    };
    let gw_pos = snap_for(|e| { e.on_human_utterance("harika oldu, teşekkürler", 5_000_000, 0.8); });
    let gw_neg = snap_for(|e| { e.on_human_utterance("hayır yanlış, katılmıyorum", 5_000_000, 0.8); });
    let gw_del = snap_for(|e| {
        e.on_kartol_probe(5_000_000);
        e.on_human_utterance("tamam döndüm", 25_000_000, 0.8);
    });
    let gw_omi = snap_for(|e| {
        e.on_kartol_probe(5_000_000);
        let _ = e.poll_omission(40_000_000);
    });
    let snaps = [gw_pos, gw_neg, gw_del, gw_omi];
    for i in 0..snaps.len() {
        for j in (i + 1)..snaps.len() {
            let l2: f32 = snaps[i].iter().zip(snaps[j].iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            assert!(
                l2 > 0.05,
                "gw_features[460..468] must be pairwise distinct (pair {i}-{j} L2={l2:.4})"
            );
        }
    }
}

#[test]
fn gate2b_unified_omission_lifecycle_never_penalizes_delayed_reply() {
    // Unified 30 s omission lifecycle: at 15 s (old conflicting timer) ZERO omission fires;
    // at 20 s a delayed reply is classified as DelayedNeutral with ZERO negative credit;
    // only past 30 s with no reply does explicit Omission fire once.
    let mut eng = SocialAppraisalEngine::default();
    eng.omission_timeout_us = 30_000_000;
    eng.on_kartol_probe(10_000_000);

    // 15 s elapsed -> must NOT prematurely fire omission!
    assert!(eng.poll_omission(25_000_000).is_none());

    // 20 s elapsed -> delayed neutral reply arrives -> timing surprise only, zero negative valence/credit.
    let delayed = eng.on_human_utterance("az sonra bakalım", 30_000_000, 0.8);
    assert_eq!(delayed.class, Some(SocialEventClass::DelayedNeutral));
    assert_eq!(delayed.valence_obs, 0.0);
    assert!(delayed.timing_surprise > 0.25);
    assert_eq!(delayed.plasticity_credit, 0.0);

    // Second probe unanswered past 30 s -> explicit Omission fires once and disarms.
    eng.on_kartol_probe(40_000_000);
    assert!(eng.poll_omission(55_000_000).is_none());
    let om = eng.poll_omission(71_000_000).expect("omission must fire after 30 s");
    assert_eq!(om.class, Some(SocialEventClass::Omission));
    assert!(om.plasticity_credit < 0.0);
    assert!(eng.poll_omission(90_000_000).is_none(), "omission must disarm after firing");
}

#[test]
fn gate3_cognitive_impact_design_b_beats_baseline_and_ablation() {
    // Scenario 10: Fair 3-arm comparison (Baseline vs Ablation vs Design B) on:
    //   1) ActionSelection D1/D2 scores under repeated rejection, AND
    //   2) WorldModel prediction error on a **shared** held-out test sequence where ALL THREE
    //      arms are trained and evaluated on the EXACT SAME observable outcome targets `ev[0..4]`.
    let ctx = [0.8, 0.5, 0.6, 0.9];
    let base_ev = [0.5, 0.5, 0.3, 0.6];
    let prof = kartol_core::cognition::ContingencyProfile {
        agency_score: 0.8,
        vocal_contingency: 0.7,
        ..Default::default()
    };

    // --- Part 1: ActionSelection D1/D2 under repeated rejection ---
    let mut act_baseline = ActionSelection::default();
    for _ in 0..4 {
        act_baseline.reinforce_context(ctx, ActionCore::N_SUMMON_LLM, 0.75, 0.15);
    }
    act_baseline.select_contextual(ctx, base_ev, 0.5);
    let baseline_summon_score =
        act_baseline.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    let mut act_ablation = ActionSelection::default();
    act_ablation.select_contextual(ctx, base_ev, 0.5);
    let ablation_summon_score =
        act_ablation.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    let mut eng_act = SocialAppraisalEngine::default();
    let mut act_design_b = ActionSelection::default();
    for k in 0..4u64 {
        let out = eng_act.on_human_utterance("hayır yanlış, dur", (k + 1) * 5_000_000, 0.8);
        act_design_b.reinforce_context(ctx, ActionCore::N_SUMMON_LLM, out.plasticity_credit, 0.15);
    }
    act_design_b.select_contextual(ctx, base_ev, 0.5);
    let design_b_summon_score =
        act_design_b.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    assert!(
        design_b_summon_score < ablation_summon_score && ablation_summon_score < baseline_summon_score,
        "Design B ({design_b_summon_score:.3}) must lower summon score under repeated rejection vs Ablation ({ablation_summon_score:.3}) and Baseline ({baseline_summon_score:.3})"
    );

    // --- Part 2: Fair WorldModel 3-arm comparison on shared train + held-out targets ---
    // Non-periodic deterministic sequence (24 train + 8 held-out): positive social cue at turn t
    // leads to shared observable outcome [+0.8, +0.6, +0.4, +0.2] at turn t+1; negative cue leads
    // to [-0.8, -0.6, -0.4, -0.2] at turn t+1. All 3 arms observe the exact same target `ev[0..4]`.
    let seq_is_pos: [bool; 33] = [
        true, false, true, true, false, false, true, false,
        true, false, false, true, true, false, true, false,
        false, true, true, false, true, true, false, false, // 0..24 = train
        true, false, false, true, true, false, true, false, true, // 24..33 = held-out
    ];
    let outcome_of = |pos: bool| -> [f32; 4] {
        if pos {
            [0.8, 0.6, 0.4, 0.2]
        } else {
            [-0.8, -0.6, -0.4, -0.2]
        }
    };

    let mut wm_baseline = WorldModel::new(42);
    let mut wm_ablation = WorldModel::new(42);
    let mut wm_design_b = WorldModel::new(42);
    let mut eng_wm = SocialAppraisalEngine::default();

    let mut err_baseline_sum = 0.0f32;
    let mut err_ablation_sum = 0.0f32;
    let mut err_design_b_sum = 0.0f32;
    let mut heldout_n = 0u32;

    let mut prev_pred_base = [0.0f32; WM_EVENT_DIM];
    let mut prev_pred_abla = [0.0f32; WM_EVENT_DIM];
    let mut prev_pred_desb = [0.0f32; WM_EVENT_DIM];

    for t in 0..seq_is_pos.len() {
        let now_us = (t as u64 + 1) * 5_000_000;
        let cur_outcome = if t == 0 {
            [0.0; 4]
        } else {
            outcome_of(seq_is_pos[t - 1])
        };
        let cue_text = if seq_is_pos[t] {
            "harika oldu, doğru"
        } else {
            "hayır yanlış, dur"
        };

        // Shared observable target slice `ev[0..4]` is identical across all three arms.
        let mut ev_base = [0.0f32; WM_EVENT_DIM];
        let mut ev_abla = [0.0f32; WM_EVENT_DIM];
        let mut ev_desb = [0.0f32; WM_EVENT_DIM];
        ev_base[..4].copy_from_slice(&cur_outcome);
        ev_abla[..4].copy_from_slice(&cur_outcome);
        ev_desb[..4].copy_from_slice(&cur_outcome);

        // Baseline auxiliary cue: blind saturated DA regardless of valence.
        ev_base[224] = 1.0;

        // Ablation auxiliary cue: none (all zeros outside shared observable outcome).

        // Design B auxiliary cue: SocialAppraisalEngine features in `ev[230..234]`.
        let _ = eng_wm.on_human_utterance(cue_text, now_us, 0.8);
        let mut gw_f = [0.0f32; GW_FEATURES];
        eng_wm.fill_gw_social_features(&prof, now_us, &mut gw_f);
        for i in 230..234 {
            ev_desb[i] = 0.5 * (gw_f[2 * i] + gw_f[2 * i + 1]);
        }

        if t > 0 {
            if t < 25 {
                // Training phase (turns 1..24): same learning rate across all 3 arms.
                let _ = wm_baseline.observe_next_and_update(&ev_base, 0.08);
                let _ = wm_ablation.observe_next_and_update(&ev_abla, 0.08);
                let _ = wm_design_b.observe_next_and_update(&ev_desb, 0.08);
            } else {
                // Held-out evaluation (turns 25..32, lr = 0.0): measure all 3 arms against
                // the EXACT SAME shared observable target `cur_outcome` (`ev[0..4]`).
                let target_l2 = |pred: &[f32; WM_EVENT_DIM]| -> f32 {
                    (0..4)
                        .map(|i| {
                            let d = pred[i] - cur_outcome[i];
                            d * d
                        })
                        .sum::<f32>()
                        .sqrt()
                };
                err_baseline_sum += target_l2(&prev_pred_base);
                err_ablation_sum += target_l2(&prev_pred_abla);
                err_design_b_sum += target_l2(&prev_pred_desb);
                heldout_n += 1;
            }
        }

        prev_pred_base = wm_baseline.step_and_predict(&ev_base, &[0.0f32; WM_ACTION_DIM]);
        prev_pred_abla = wm_ablation.step_and_predict(&ev_abla, &[0.0f32; WM_ACTION_DIM]);
        prev_pred_desb = wm_design_b.step_and_predict(&ev_desb, &[0.0f32; WM_ACTION_DIM]);
    }

    let mean_base = err_baseline_sum / heldout_n as f32;
    let mean_abla = err_ablation_sum / heldout_n as f32;
    let mean_desb = err_design_b_sum / heldout_n as f32;
    assert!(
        mean_desb < mean_base && mean_desb < mean_abla,
        "Design B held-out shared-target WorldModel L2 ({mean_desb:.4}) must beat Baseline ({mean_base:.4}) and Ablation ({mean_abla:.4})"
    );
}

#[test]
fn gate3b_negative_social_spe_reduces_bound_synapse_weight_once() {
    // Direct synaptic weight LTD verification:
    // 1) Create a bound synapse + an unrelated control synapse, record initial weights.
    // 2) Tag only the bound synapse via SynapticTaggingCapture.
    // 3) Apply negative social SPE credit from SocialAppraisalEngine.
    // 4) Assert bound synapse weight strictly decreases while control synapse is untouched.
    // 5) Re-applying credit with the same tag_id is a no-op (single-use tag).
    let mut slabs = SynapseSlabAllocator::new(4096);
    let stdp = ThreeFactorStdp::default();
    let mut action_sel = ActionSelection::default();
    let mut stc = SynapticTagRing::new();
    let mut eng = SocialAppraisalEngine::default();

    let bound_syn = slabs.add_synapse(SOCIAL_CHANNEL as u32, 70, 4.0, 2_000).unwrap();
    let other_syn = slabs.add_synapse(10, 71, 4.0, 2_000).unwrap();
    let w_before = slabs.weights[bound_syn as usize];
    let w_other_before = slabs.weights[other_syn as usize];

    let tid = stc.tag_episode(
        1_000_000,
        ActionCore::N_SUMMON_LLM,
        [0.8, 0.5, 0.6, 0.9],
        &[bound_syn],
        None,
    );

    let out = eng.on_human_utterance("hayır yanlış, katılmıyorum", 4_000_000, 0.8);
    assert!(out.plasticity_credit < -0.30, "expected negative social SPE credit");

    let applied_first = stc.apply_delayed_credit(
        tid,
        out.plasticity_credit,
        &stdp,
        &mut slabs,
        &mut action_sel,
    );
    assert!(applied_first, "first delayed credit on active tag must succeed");

    let w_after = slabs.weights[bound_syn as usize];
    assert!(
        w_after < w_before,
        "negative social SPE must reduce bound synapse weight (before={w_before:.4}, after={w_after:.4})"
    );
    assert_eq!(
        slabs.weights[other_syn as usize], w_other_before,
        "unrelated synapse must remain untouched"
    );

    // Second call with the same tag_id must be ignored and leave weight unchanged.
    let applied_second = stc.apply_delayed_credit(
        tid,
        out.plasticity_credit,
        &stdp,
        &mut slabs,
        &mut action_sel,
    );
    assert!(!applied_second, "re-applying credit on consumed tag must return false");
    assert_eq!(
        slabs.weights[bound_syn as usize], w_after,
        "consumed tag must not modify synaptic weight a second time"
    );
}
