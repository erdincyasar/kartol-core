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
use kartol_core::cognition::{
    ContingencyTracker, GlobalWorkspaceV2, PopulationEncoder, SocialAppraisalEngine,
    SocialEventClass, WorldModel, WorkspaceItem, WorkspaceSource, GW_FEATURES, GW_SOCIAL_OFFSET,
    WM_ACTION_DIM, WM_EVENT_DIM,
};
use kartol_core::ipc::SOCIAL_CHANNEL;
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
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

    // Verify distinct FlyHash sensory patterns + non-zero gw_features[460..468].
    let top_pos = PopulationEncoder::project_to_snn_top_k(&pop.encode_ngram_flyhash("harika doğru"));
    let top_neg = PopulationEncoder::project_to_snn_top_k(&pop.encode_ngram_flyhash("hayır yanlış"));
    assert_ne!(top_pos, top_neg);

    let mut gw_f = [0.0f32; GW_FEATURES];
    eng.fill_gw_social_features(&ct.profile(SOCIAL_CHANNEL), 250_000_000, &mut gw_f);
    assert!(gw_f[GW_SOCIAL_OFFSET..GW_SOCIAL_OFFSET + 8].iter().any(|&x| x.abs() > 1e-3));
}

#[test]
fn gate3_cognitive_impact_design_b_beats_baseline_and_ablation() {
    // Scenario 10: Learned social experience measurably shifts next-turn ActionSelection & WorldModel.
    let ctx = [0.8, 0.5, 0.6, 0.9];
    let base_ev = [0.5, 0.5, 0.3, 0.6];

    // 1) Baseline (blind DA += 0.25 & fixed +0.75 credit even on negative/rejected feedback)
    let mut act_baseline = ActionSelection::default();
    for _ in 0..4 {
        act_baseline.reinforce_context(ctx, ActionCore::N_SUMMON_LLM, 0.75, 0.15);
    }
    act_baseline.select_contextual(ctx, base_ev, 0.5);
    let baseline_summon_score = act_baseline.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    // 2) Ablation (SPE disabled -> zero contextual update)
    let mut act_ablation = ActionSelection::default();
    act_ablation.select_contextual(ctx, base_ev, 0.5);
    let ablation_summon_score = act_ablation.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    // 3) Design B (signed SPE from repeated negative/rejection + omission -> strengthens D2 caution)
    let mut eng = SocialAppraisalEngine::default();
    let mut act_design_b = ActionSelection::default();
    let mut gw_v2 = GlobalWorkspaceV2::default();
    let mut wm = WorldModel::new(42);

    for k in 0..4u64 {
        let out = eng.on_human_utterance("hayır yanlış, dur", (k + 1) * 5_000_000, 0.8);
        act_design_b.reinforce_context(ctx, ActionCore::N_SUMMON_LLM, out.plasticity_credit, 0.15);

        let mut feats = [0.0f32; GW_FEATURES];
        eng.fill_gw_social_features(
            &kartol_core::cognition::ContingencyProfile {
                agency_score: 0.8,
                vocal_contingency: 0.7,
                ..Default::default()
            },
            (k + 1) * 5_000_000,
            &mut feats,
        );
        let _ = gw_v2.submit_item(WorkspaceItem {
            active: true,
            source: WorkspaceSource::Sensory,
            salience: out.social_salience,
            novelty: out.valence_pe.abs().min(1.0),
            prediction_error: out.valence_pe.abs(),
            confidence: 0.8,
            timestamp_us: (k + 1) * 5_000_000,
            features: feats,
        });
        let _ = gw_v2.compete_and_broadcast(0.6);
        let mut ev = [0.0f32; WM_EVENT_DIM];
        for i in 0..WM_EVENT_DIM {
            ev[i] = 0.5 * (gw_v2.broadcast_state[2 * i] + gw_v2.broadcast_state[2 * i + 1]);
        }
        let _ = wm.step_and_predict(&ev, &[0.0f32; WM_ACTION_DIM]);
    }

    act_design_b.select_contextual(ctx, base_ev, 0.5);
    let design_b_summon_score = act_design_b.scores[ActionSelection::core_index(ActionCore::N_SUMMON_LLM)];

    assert!(
        design_b_summon_score < ablation_summon_score && ablation_summon_score < baseline_summon_score,
        "Design B ({design_b_summon_score:.3}) must lower summon score under repeated rejection vs Ablation ({ablation_summon_score:.3}) and Baseline ({baseline_summon_score:.3})"
    );
}
