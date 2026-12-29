//! Phase 20 — Step 2B (`u-20-2-b`): Detector-off SNN + WorldModel Dorsal Experiments (1, 2, 6, 8, 10).

use kartol_core::arena::neuron_arena::{
    NeuronArena, DEFAULT_PARTITION_SIZE, REGION_ACTION, REGION_ASSOCIATIVE, REGION_HOMEOSTATIC,
    REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY};
use kartol_core::cognition::{
    ensure_visual_neuron_band, VisualEventEncoder, WorldModel, GW_FEATURES, VISUAL_NEURON_END,
    VISUAL_NEURON_START, WM_ACTION_DIM, WM_EVENT_DIM,
};
use kartol_core::runtime::event_queue::EventQueue;
use kartol_core::sensory::DorsalObservationPayload;

fn build_visual_core() -> (NeuronArena, SynapseSlabAllocator, VisualEventEncoder, WorldModel) {
    let mut arena = NeuronArena::new(DEFAULT_PARTITION_SIZE);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    for _ in 0..64 {
        arena.spawn_neuron(REGION_SENSORY, true, false);
    }
    for _ in 0..256 {
        arena.spawn_neuron(REGION_ASSOCIATIVE, true, false);
    }
    for _ in 0..32 {
        arena.spawn_neuron(REGION_HOMEOSTATIC, true, false);
    }
    for _ in 0..32 {
        arena.spawn_neuron(REGION_ACTION, true, false);
    }
    let spawned = ensure_visual_neuron_band(&mut arena, &mut slabs);
    assert_eq!(spawned, 128);
    (arena, slabs, VisualEventEncoder::new(), WorldModel::new(2026))
}

fn obs_to_wm_event(enc: &VisualEventEncoder, obs: &DorsalObservationPayload) -> [f32; WM_EVENT_DIM] {
    let mut gw = [0.0f32; GW_FEATURES];
    enc.fill_gw_visual_features(obs, &mut gw);
    let mut ev = [0.0f32; WM_EVENT_DIM];
    for i in 0..WM_EVENT_DIM {
        ev[i] = 0.5 * (gw[2 * i] + gw[2 * i + 1]);
    }
    ev
}

#[test]
fn exp1_and_exp10_new_object_and_repeated_pattern_prediction_error() {
    let (_arena, _slabs, enc, mut wm) = build_visual_core();
    let mut q = EventQueue::new(1024);
    let act = [0.0f32; WM_ACTION_DIM];

    // Train WorldModel on a quiet background for 80 steps (adaptation).
    let quiet = DorsalObservationPayload {
        global_luma_mean: 100,
        ..DorsalObservationPayload::default()
    };
    let quiet_ev = obs_to_wm_event(&enc, &quiet);
    let mut last_quiet_pe = 0.0f32;
    for step in 0..80u64 {
        let _ = wm.step_and_predict(&quiet_ev, &act);
        last_quiet_pe = wm.observe_next_and_update(&quiet_ev, 0.05).mse;
        let _ = enc.enqueue_dorsal_spikes(&quiet, step * 33_000, &mut q);
    }

    // Exp 1: New object appears -> WorldModel PE spikes strongly and REGION_VISUAL spikes fire.
    let mut new_obj = DorsalObservationPayload {
        global_luma_mean: 100,
        proto_confidence: 230,
        proto_roi_norm: [20000, 20000, 12000, 12000],
        frame_id: 81,
        ..DorsalObservationPayload::default()
    };
    new_obj.grid_saliency_q8[27] = 245;
    new_obj.grid_saliency_q8[28] = 220;
    let obj_ev = obs_to_wm_event(&enc, &new_obj);

    let _ = wm.step_and_predict(&quiet_ev, &act);
    let spike_pe = wm.observe_next_and_update(&obj_ev, 0.05).mse;
    assert!(
        spike_pe > last_quiet_pe * 3.0 + 1e-4,
        "Exp 1 failed: PE did not spike on new object (quiet={last_quiet_pe}, obj={spike_pe})"
    );

    let mut q2 = EventQueue::new(512);
    let n_spikes = enc.enqueue_dorsal_spikes(&new_obj, 81 * 33_000, &mut q2);
    assert!(n_spikes >= 2);
    while let Some(ev) = q2.pop() {
        assert!((VISUAL_NEURON_START..VISUAL_NEURON_END).contains(&ev.neuron));
    }

    // Exp 10: Repeated exposure to the same object reduces prediction error (adaptation),
    // and sudden reversal/disappearance spikes PE again.
    let mut adapted_pe = spike_pe;
    for _ in 0..80 {
        let _ = wm.step_and_predict(&obj_ev, &act);
        adapted_pe = wm.observe_next_and_update(&obj_ev, 0.05).mse;
    }
    assert!(
        adapted_pe < spike_pe * 0.5,
        "Exp 10 adaptation failed: adapted={adapted_pe} vs initial={spike_pe}"
    );

    let _ = wm.step_and_predict(&obj_ev, &act);
    let break_pe = wm.observe_next_and_update(&quiet_ev, 0.05).mse;
    assert!(
        break_pe > adapted_pe * 2.5,
        "Exp 10 break failed: break_pe={break_pe} vs adapted_pe={adapted_pe}"
    );
}
