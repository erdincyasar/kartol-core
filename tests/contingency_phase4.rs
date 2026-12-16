//! KARTOL-CC v2.4 Faz 4 (Parça 1/2) — Inside-Out Olumsallık (Deney H),
//! Öz / Nesne / Sosyal-Öteki ayrımı, Bağlam-Duyarlı Plastik D1/D2 ve
//! BECCA/CLARION/STC Epistemik Köprü testleri.

use kartol_core::action::{ActionCore, ActionSelection};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::{
    format_epistemic_packet_json, ActionKind, ContingencyTracker, FeatureChunker, RuleStatus,
    RuleTable, SensoryLexicon, SynapticTagRing,
};
use kartol_core::plasticity::stdp_three_factor::ThreeFactorStdp;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[test]
fn test_exp_h_inside_out_contingency_and_social_agency() {
    let mut tracker = ContingencyTracker::new();
    let mut bg = ActionSelection::default();
    let mut rng = StdRng::seed_from_u64(2026);

    let ctx_receptive = [0.0f32, 0.0, 1.0, 0.6];
    let ctx_busy = [1.0f32, 0.8, 0.0, 0.0];
    let probe_evidence = [0.4f32, 0.3, 0.2, 0.45];

    // 80 epochs (2 s each). Channels 0, 1, 2 have ZERO hardcoded labels:
    //  - Channel 0 behaves as Self (immediate fixed echo on any action).
    //  - Channel 1 behaves as an Inanimate noisy clock (fires in background & randomly).
    //  - Channel 2 behaves as a Responsive Social Other (contingent on VocalProbe when receptive).
    for epoch in 0..80usize {
        let t = (epoch as u64) * 2_000_000;
        let is_receptive = epoch % 2 == 0;
        let ctx = if is_receptive {
            ctx_receptive
        } else {
            ctx_busy
        };

        // Explore both actions early so contingency & D1/D2 experience both paths.
        let choice = if epoch < 20 {
            if epoch % 4 < 2 {
                ActionCore::N_SUMMON_LLM
            } else {
                ActionCore::N_OBSERVE
            }
        } else {
            bg.select_contextual(ctx, probe_evidence, 0.5)
        };

        let kind = match choice {
            ActionCore::N_SUMMON_LLM => ActionKind::VocalProbe,
            _ => ActionKind::SaccadeInspect,
        };
        tracker.record_action(kind, t);

        // Channel 0 (Self): immediate 1 ms fixed echo to every motor act.
        tracker.observe_sensory(0, t + 1_000, 0xAA55);

        // Channel 1 (Inanimate noisy clock): fires randomly inside 50% of action windows.
        if rng.gen_bool(0.5) {
            let sig: u64 = rng.gen();
            tracker.observe_sensory(1, t + 120_000, sig);
        }

        // Channel 2 (Social Other): contingent on VocalProbe ONLY during receptive periods.
        let rpe_delta = if is_receptive {
            if choice == ActionCore::N_SUMMON_LLM {
                if rng.gen_bool(0.85) {
                    let sig = (epoch as u64).wrapping_mul(31).wrapping_add(7);
                    tracker.observe_sensory(2, t + 250_000, sig);
                    0.8
                } else {
                    -0.1
                }
            } else {
                0.0
            }
        } else if choice == ActionCore::N_SUMMON_LLM {
            // Busy/absent state: no response, metabolic waste.
            -0.7
        } else {
            // Observing quietly while busy is slightly rewarded.
            0.2
        };

        bg.reinforce_context(ctx, choice, rpe_delta, 0.20);

        // Expire the 1 s action window, then simulate background activity at t + 1.5 s.
        tracker.expire_due(t + 1_200_000);
        tracker.tick_background_window();
        let bg_sig: u64 = rng.gen();
        tracker.observe_sensory(1, t + 1_500_000, bg_sig);
    }

    let p0 = tracker.profile(0);
    let p1 = tracker.profile(1);
    let p2 = tracker.profile(2);

    println!(
        "[EXP-H] ch0(Self)={:?} | ch1(Obj)={:?} | ch2(Social)={:?}",
        p0, p1, p2
    );

    // 1) Channel 0 emerges as Self.
    assert!(p0.self_score > 0.70, "ch0 self_score too low: {}", p0.self_score);
    assert!(p0.self_score > p0.agency_score);
    assert!(p0.self_score > p2.self_score);

    // 2) Channel 1 emerges as Inanimate/Object.
    assert!(
        p1.object_score > 0.70,
        "ch1 object_score too low: {}",
        p1.object_score
    );
    assert!(p1.agency_score < 0.15, "ch1 agency_score too high: {}", p1.agency_score);

    // 3) Channel 2 emerges as Social Other.
    assert!(
        p2.agency_score > 0.45,
        "ch2 agency_score too low: {}",
        p2.agency_score
    );
    assert!(p2.agency_score > p2.self_score);
    assert!(p2.agency_score > p1.agency_score);

    // 4) Emergent social positioning with IDENTICAL evidence & dopamine:
    //    Quiet observation when busy; vocal initiation when receptive.
    let choice_busy = bg.select_contextual(ctx_busy, probe_evidence, 0.5);
    let choice_receptive = bg.select_contextual(ctx_receptive, probe_evidence, 0.5);
    println!(
        "[EXP-H] social positioning: busy -> {:?}, receptive -> {:?}",
        choice_busy, choice_receptive
    );
    assert_eq!(choice_busy, ActionCore::N_OBSERVE);
    assert_eq!(choice_receptive, ActionCore::N_SUMMON_LLM);
}

#[test]
fn test_becca_clarion_lexicon_grounding_and_stc_credit() {
    let mut lexicon = SensoryLexicon::new();
    lexicon.bind(4, b"src/governor/mod.rs", libc::IN_MODIFY, 1_000);
    lexicon.bind(9, b"tests/regime_phase3.rs", libc::IN_MODIFY, 2_000);
    lexicon.bind(12, b"Cargo.toml", libc::IN_MODIFY, 3_000);

    // BECCA feature chunker: promote (4 -> 9) as f1 and (9 -> 12) as f2.
    let mut chunker = FeatureChunker::new();
    let mut f1 = None;
    let mut f2 = None;
    let mut t = 10_000u64;
    for _ in 0..4 {
        let _ = chunker.observe_sensory_spike(4, t, 500_000, 3);
        t += 50_000;
        if let Some(id) = chunker.observe_sensory_spike(9, t, 500_000, 3) {
            f1 = Some(id);
        }
        t += 50_000;
        if let Some(id) = chunker.observe_sensory_spike(12, t, 500_000, 3) {
            f2 = Some(id);
        }
        t += 1_000_000;
    }
    let f1 = f1.expect("f1 feature should promote");
    let f2 = f2.expect("f2 feature should promote");
    assert_ne!(f1, f2);

    // CLARION RER RuleTable: record 8 matching transitions (f1 -> f2) -> Verified.
    let mut rules = RuleTable::new();
    let mut rule_id = 0u16;
    for i in 0..8u64 {
        rule_id = rules.record_outcome(f1, f2, true, t + i * 100_000);
    }
    assert_eq!(rules.rules[rule_id as usize].status, RuleStatus::Verified);

    // STC SynapticTagRing: delayed credit targets ONLY tagged synapse, leaving control untouched.
    let mut slabs = SynapseSlabAllocator::new(64);
    let s_tagged = slabs.add_synapse(4, 9, 2.0, 1_000).unwrap();
    let s_other = slabs.add_synapse(1, 2, 2.0, 1_000).unwrap();

    let mut stc = SynapticTagRing::new();
    let mut bg = ActionSelection::default();
    let stdp = ThreeFactorStdp::default();
    let ctx = [0.0, 0.2, 0.9, 0.5];
    let tag_id = stc.tag_episode(t, ActionCore::N_EXPLORE, ctx, &[s_tagged], Some(rule_id));

    // Simulate unrelated time passing before delayed confirmation arrives.
    assert!(stc.apply_delayed_credit(tag_id, 0.9, &stdp, &mut slabs, &mut bg));
    assert!(
        slabs.weights[s_tagged as usize] > 2.0,
        "tagged synapse weight should increase"
    );
    assert_eq!(
        slabs.weights[s_other as usize], 2.0,
        "untagged synapse must remain untouched"
    );
    // Double-application of same tag returns false (already consumed).
    assert!(!stc.apply_delayed_credit(tag_id, 0.9, &stdp, &mut slabs, &mut bg));

    // Cold-path grounded epistemic packet JSON formatting.
    let tracker = ContingencyTracker::new();
    let packet = format_epistemic_packet_json(t, 2.75, &lexicon, &tracker, &chunker, &rules);
    println!("[PHASE4-BRIDGE] packet ({} B): {}", packet.len(), packet);
    assert!(packet.len() <= 8192);
    assert!(packet.starts_with('{') && packet.ends_with('}'));
    assert!(packet.contains("src/governor/mod.rs"));
    assert!(packet.contains("tests/regime_phase3.rs"));
    assert!(packet.contains("Verified"));
}
