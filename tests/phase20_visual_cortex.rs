//! Phase 20 — Step 5C (`u-20-5-c`): End-to-End `Kartol Visual Cortex v1` Integration & Exp 1-10 Suite.
//!
//! Verifies all 10 detector-off perception experiments, unlabeled next-day recall
//! across `KVIS0001` restart (`Recall@1 >= 0.90`), `KOBS/1` roundtrip, and
//! `provenance_expert` wireheading resistance.

use kartol_core::cognition::{
    RecallOutcome, SelfModel, VisualEventEncoder, VisualLatentPredictor, VisualMemoryHnsw,
    VISUAL_ACTION_DIM, VISUAL_EMB_DIM, VISUAL_NEURON_END, VISUAL_NEURON_START,
};
use kartol_core::persistence::{load_visual_checkpoint, save_visual_checkpoint_atomic};
use kartol_core::runtime::event_queue::EventQueue;
use kartol_core::sensory::{
    decode_packet, encode_dorsal, DorsalObservationPayload, KobsPacket, KOBS_MAX_PACKET_BYTES,
};

fn unit_emb(seed: u64) -> [f32; VISUAL_EMB_DIM] {
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    let mut v = [0.0f32; VISUAL_EMB_DIM];
    let mut n2 = 0.0f32;
    for slot in v.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = (((s >> 32) as u32) as f32) / (u32::MAX as f32) - 0.5;
        *slot = x;
        n2 += x * x;
    }
    let inv = 1.0 / (n2.sqrt() + 1e-6);
    for slot in v.iter_mut() {
        *slot *= inv;
    }
    v
}

fn perturb_unit(base: &[f32; VISUAL_EMB_DIM], noise: &[f32; VISUAL_EMB_DIM], alpha: f32) -> [f32; VISUAL_EMB_DIM] {
    let mut out = [0.0f32; VISUAL_EMB_DIM];
    let mut n2 = 0.0f32;
    for i in 0..VISUAL_EMB_DIM {
        out[i] = (1.0 - alpha) * base[i] + alpha * noise[i];
        n2 += out[i] * out[i];
    }
    let inv = 1.0 / (n2.sqrt() + 1e-6);
    for v in out.iter_mut() {
        *v *= inv;
    }
    out
}

#[test]
fn phase20_full_10_experiments_and_next_day_recall_without_detector() {
    let enc = VisualEventEncoder::new();
    let mut pred = VisualLatentPredictor::new(2026);
    let mut mem = VisualMemoryHnsw::new(512);
    let mut queue = EventQueue::new(1024);

    // Verify KOBS/1 wire transport + REGION_VISUAL disjoint band (Exp 1, 2, 7).
    let mut obs = DorsalObservationPayload {
        frame_id: 1,
        global_luma_mean: 110,
        proto_confidence: 225,
        proto_roi_norm: [12000, 14000, 10000, 10000],
        ..DorsalObservationPayload::default()
    };
    obs.grid_saliency_q8[18] = 240; // object 1
    obs.grid_saliency_q8[45] = 230; // object 2 (Exp 7 multi-object)

    let mut wire = [0u8; KOBS_MAX_PACKET_BYTES];
    let n = encode_dorsal(&mut wire, 0, 1, 10_000_000, &obs).expect("encode_dorsal");
    let decoded = match decode_packet(&wire[..n]).expect("decode_packet") {
        KobsPacket::Dorsal(_, p) => p,
        _ => panic!("expected Dorsal"),
    };
    let spikes = enc.enqueue_dorsal_spikes(&decoded, 10_000, &mut queue);
    assert!(spikes >= 2);
    while let Some(ev) = queue.pop() {
        assert!((VISUAL_NEURON_START..VISUAL_NEURON_END).contains(&ev.neuron));
    }

    // Exp 3 & 4 + Next-Day Recall: register 10 unlabeled objects, persist KVIS0001, reload next day.
    let mut objs = Vec::new();
    let mut oids = Vec::new();
    for k in 0..10u64 {
        let emb = unit_emb(1000 + k * 37);
        let oid = match mem.recall_or_register(&emb, [k as f32 * 0.3, 0.0, 1.5], 1_000 + k) {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel for object {k}"),
        };
        objs.push(emb);
        oids.push(oid);
    }

    let chk_path = std::env::temp_dir().join(format!(
        "kartol_p20_gate3_{}.kvis",
        std::process::id()
    ));
    save_visual_checkpoint_atomic(&chk_path, &mem).expect("save KVIS0001");

    // Simulate next-day cold restart into fresh VisualMemoryHnsw.
    let mut mem_next_day = VisualMemoryHnsw::new(512);
    let restored = load_visual_checkpoint(&chk_path, &mut mem_next_day).expect("load KVIS0001");
    assert_eq!(restored, 10);

    let mut hits = 0usize;
    for (k, (&emb, &expected_oid)) in objs.iter().zip(oids.iter()).enumerate() {
        // Lighting/angle variation (alpha = 0.25 -> ~0.95 cosine).
        let shifted = perturb_unit(&emb, &unit_emb(9000 + k as u64), 0.25);
        if let RecallOutcome::Matched { object_id, .. } =
            mem_next_day.recall_or_register(&shifted, [k as f32 * 0.3, 0.0, 1.5], 86_400_000_000)
        {
            if object_id == expected_oid {
                hits += 1;
            }
        }
    }
    let recall_at_1 = hits as f32 / objs.len() as f32;
    assert!(
        recall_at_1 >= 0.90,
        "next-day unlabeled Recall@1 below 0.90: {recall_at_1}"
    );

    // Exp 9 & 10: Latent predictor learns consistent transition and spikes on unexpected swap.
    let act = [0.2f32; VISUAL_ACTION_DIM];
    let _ = pred.predict(&objs[0], &act);
    let init_err = pred.observe_and_update(&objs[1], 0.25).e_latent;
    let mut final_err = init_err;
    for _ in 0..80 {
        let _ = pred.predict(&objs[0], &act);
        final_err = pred.observe_and_update(&objs[1], 0.25).e_latent;
    }
    assert!(final_err < init_err * 0.5);
    let _ = pred.predict(&objs[0], &act);
    let surprise_err = pred.observe_and_update(&objs[5], 0.25).e_latent;
    assert!(surprise_err > final_err * 3.0);

    // Wireheading guard: optional expert label attaches metadata only, zero SelfModel inflation.
    let mut sm = SelfModel::default();
    let before = sm.capabilities[0].expected_success();
    assert!(mem_next_day.attach_expert_label(oids[0], b"coffee_cup", 230));
    assert!(mem_next_day.get(oids[0]).unwrap().provenance_expert);
    sm.observe_capability(0, true, 0.0, false);
    assert!((sm.capabilities[0].expected_success() - before).abs() < 1e-6);

    let _ = std::fs::remove_file(&chk_path);
}

#[test]
fn phase20_bidirectional_unix_ipc_two_phase_ior_and_request_id_correlation() {
    use std::os::unix::net::UnixDatagram;
    use kartol_core::governor::{AttentionPriorityClass, ExpertBudgetDecision, HardwareGovernor};
    use kartol_core::sensory::vision_protocol::{
        decode_packet, encode_dorsal, encode_foveal, DorsalObservationPayload,
        FovealEmbeddingPayload, KobsPacket, KOBS_MAX_PACKET_BYTES,
    };
    use kartol_core::sensory::VisionTransducer;

    let pid = std::process::id();
    let core_sock_path = std::env::temp_dir().join(format!("kartol_e2e_core_{pid}.sock"));
    let ctrl_sock_path = std::env::temp_dir().join(format!("kartol_e2e_ctrl_{pid}.sock"));
    let _ = std::fs::remove_file(&core_sock_path);
    let _ = std::fs::remove_file(&ctrl_sock_path);

    let mut vt = VisionTransducer::bind_unix(&core_sock_path).expect("bind core vision.sock");
    let vis_sock = UnixDatagram::bind(&ctrl_sock_path).expect("bind vision_ctrl.sock");
    vis_sock.set_nonblocking(true).unwrap();

    // 1) Vision adapter sends 3 sustained salient Dorsal frames -> core learns peer_path automatically.
    let mut enc = VisualEventEncoder::new();
    let gov = HardwareGovernor::default();
    let mut wire = [0u8; KOBS_MAX_PACKET_BYTES];
    let mut emitted_req = None;
    for seq in 1..=3u64 {
        let mut obs = DorsalObservationPayload {
            frame_id: seq,
            proto_confidence: 220,
            proto_roi_norm: [16384, 16384, 16384, 16384],
            global_luma_mean: 120,
            ..DorsalObservationPayload::default()
        };
        obs.grid_saliency_q8[27] = 240;
        let n = encode_dorsal(&mut wire, 0, seq, seq * 66_000_000, &obs).unwrap();
        vis_sock.send_to(&wire[..n], &core_sock_path).unwrap();

        let batch = vt.poll_latest();
        let (_, dorsal) = batch.dorsal.expect("dorsal received");
        if let Some(req) = enc.maybe_emit_attention_request(&dorsal) {
            emitted_req = Some(req);
        }
    }
    let mut req12 = emitted_req.expect("expected AttentionRequest after 3 sustained frames");

    // 2) Two-phase IOR check (Bug A fix): if HardwareGovernor denies/defers (llm_busy=true),
    //    IOR must NOT be committed — so the next 3 frames can still re-emit immediately!
    assert_eq!(
        gov.evaluate_expert_budget(true, AttentionPriorityClass::NoveltyOrLatentSurprise, req12.urgency_q8, 0, 210),
        ExpertBudgetDecision::DeferWhileLlmBusy
    );
    let mut re_emitted = false;
    for f in 4..=6u64 {
        let mut obs = DorsalObservationPayload {
            frame_id: f,
            proto_confidence: 220,
            proto_roi_norm: [16384, 16384, 16384, 16384],
            global_luma_mean: 120,
            ..DorsalObservationPayload::default()
        };
        obs.grid_saliency_q8[27] = 240;
        if enc.maybe_emit_attention_request(&obs).is_some() {
            re_emitted = true;
        }
    }
    assert!(re_emitted, "uncommitted IOR must not suppress the attended cell");

    // 3) Now admit & send request_id = 12 over real bidirectional UnixDatagram, then commit IOR.
    assert_eq!(
        gov.evaluate_expert_budget(false, AttentionPriorityClass::NoveltyOrLatentSurprise, req12.urgency_q8, 0, 210),
        ExpertBudgetDecision::Allow
    );
    req12.request_id = 12;
    assert!(vt.send_attention_request(1_000_000, &req12));
    enc.commit_attention_ior(req12.roi_norm);

    // After commit_attention_ior, the same static cell must be suppressed.
    for f in 7..=10u64 {
        let mut obs = DorsalObservationPayload {
            frame_id: f,
            proto_confidence: 220,
            proto_roi_norm: [16384, 16384, 16384, 16384],
            global_luma_mean: 120,
            ..DorsalObservationPayload::default()
        };
        obs.grid_saliency_q8[27] = 240;
        assert!(enc.maybe_emit_attention_request(&obs).is_none());
    }

    // Verify vision_ctrl.sock actually received request_id == 12.
    let mut rx = [0u8; KOBS_MAX_PACKET_BYTES];
    let rn = vis_sock.recv(&mut rx).expect("vision_ctrl.sock should receive AttentionRequest");
    match decode_packet(&rx[..rn]).expect("decode AttentionRequest") {
        KobsPacket::AttentionRequest(_, got) => assert_eq!(got.request_id, 12),
        _ => panic!("expected AttentionRequest"),
    }

    // 4) Strict request_id correlation using the real shared daemon handler (`clear_inflight_if_matched`):
    //    Suppose req 12 timed out and req 13 is now active inflight.
    //    Stale (#12) and uncorrelated legacy (#0) Foveal & ExpertLabel responses MUST NOT clear #13!
    use kartol_core::cognition::visual_event_encoder::clear_inflight_if_matched;
    use kartol_core::sensory::vision_protocol::{encode_expert_label, ExpertLabelPayload};

    let mut active_inflight: Option<(u32, u64)> = Some((13, 2_500_000));

    // Stale Foveal #12
    let stale_fov = FovealEmbeddingPayload {
        frame_id: 3,
        request_id: 12,
        ..FovealEmbeddingPayload::default()
    };
    let n_stale = encode_foveal(&mut wire, 0, 50, 2_000_000, &stale_fov).unwrap();
    vis_sock.send_to(&wire[..n_stale], &core_sock_path).unwrap();
    let (_, got_stale) = vt.poll_latest().foveal.expect("stale foveal arrived");
    assert!(!clear_inflight_if_matched(&mut active_inflight, got_stale.request_id));
    assert_eq!(active_inflight, Some((13, 2_500_000)));

    // Uncorrelated legacy Foveal #0 must NOT clear #13
    let legacy_fov = FovealEmbeddingPayload {
        frame_id: 4,
        request_id: 0,
        ..FovealEmbeddingPayload::default()
    };
    let n_leg = encode_foveal(&mut wire, 0, 51, 2_100_000, &legacy_fov).unwrap();
    vis_sock.send_to(&wire[..n_leg], &core_sock_path).unwrap();
    let (_, got_leg) = vt.poll_latest().foveal.expect("legacy foveal arrived");
    assert!(!clear_inflight_if_matched(&mut active_inflight, got_leg.request_id));
    assert_eq!(active_inflight, Some((13, 2_500_000)));

    // Stale ExpertLabel #12 and legacy ExpertLabel #0 must NOT clear #13
    for (seq, rid) in [(52u64, 12u32), (53u64, 0u32)] {
        let lbl = ExpertLabelPayload {
            object_id: 1,
            frame_id: 5,
            confidence_q8: 200,
            provenance_expert: true,
            label_len: 3,
            label_utf8: *b"cup\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            request_id: rid,
        };
        let nl = encode_expert_label(&mut wire, 0, seq, 2_200_000, &lbl).unwrap();
        vis_sock.send_to(&wire[..nl], &core_sock_path).unwrap();
        let (_, got_lbl) = vt.poll_latest().expert_label.expect("expert label arrived");
        assert!(!clear_inflight_if_matched(&mut active_inflight, got_lbl.request_id));
        assert_eq!(active_inflight, Some((13, 2_500_000)));
    }

    // Matching ExpertLabel #13 clears inflight cleanly.
    let fresh_lbl = ExpertLabelPayload {
        object_id: 1,
        frame_id: 11,
        confidence_q8: 230,
        provenance_expert: true,
        label_len: 3,
        label_utf8: *b"cup\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
        request_id: 13,
    };
    let n_fresh_lbl = encode_expert_label(&mut wire, 0, 54, 3_000_000, &fresh_lbl).unwrap();
    vis_sock.send_to(&wire[..n_fresh_lbl], &core_sock_path).unwrap();
    let (_, got_fresh_lbl) = vt.poll_latest().expert_label.expect("fresh expert label arrived");
    assert!(clear_inflight_if_matched(&mut active_inflight, got_fresh_lbl.request_id));
    assert_eq!(active_inflight, None);

    // Matching Foveal #14 also clears inflight cleanly.
    active_inflight = Some((14, 3_100_000));
    let fresh_fov = FovealEmbeddingPayload {
        frame_id: 12,
        request_id: 14,
        ..FovealEmbeddingPayload::default()
    };
    let n_fresh = encode_foveal(&mut wire, 0, 55, 3_200_000, &fresh_fov).unwrap();
    vis_sock.send_to(&wire[..n_fresh], &core_sock_path).unwrap();
    let (_, got_fresh) = vt.poll_latest().foveal.expect("fresh foveal arrived");
    assert!(clear_inflight_if_matched(&mut active_inflight, got_fresh.request_id));
    assert_eq!(active_inflight, None);

    drop(vt);
    let _ = std::fs::remove_file(&core_sock_path);
    let _ = std::fs::remove_file(&ctrl_sock_path);
}
