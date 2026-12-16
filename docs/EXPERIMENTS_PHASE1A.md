# KARTOL-CC v2.4 — Phase 1A Verification Experiments (`tests/experiments.rs`)

All six experiments were executed on `commit f38a077` via `cargo test -- --nocapture` with **6/6 PASS** and **0 compiler warnings**.

---

## Summary Table

| ID | Test Function | Control / Baseline | Experimental Condition | Observed Result | Verdict |
|---|---|---|---|---|---|
| **Exp A** | `test_exp_a_endogenous_and_epilepsy_gate` | 0 external input, 16 pacemaker neurons, 60 s (`SO = 1.5 Hz`, `Spindle = 12 Hz`) | STD off (`u_se = 0.0`), `DentateGate.enabled = false`, 100 Hz unscaled drive | Control: `8.42 Hz` (809 waves, in `1.0..=15.0 Hz`); Epilepsy: `100.0 Hz` (`> 80 Hz`) | **PASS** |
| **Exp B** | `test_exp_b_temporal_sequence_learning` | Initial weights `w(A->B) = w(B->C) = 0.0` | 50 trials of `A -> B -> C` + delayed dopamine (`1.0`) | `w(A->B) = 50.000`, `w(B->C) = 50.000`; stimulating `A` alone yields `B +1`, `C +1` | **PASS** |
| **Exp C** | `test_exp_c_dmn_associative_replay` | Zero external input during replay | `EpisodicBuffer` traces `A(10) -> X(20)` and `X(20) -> B(30)` | `1` link (`10 -> 30`) synthesized; `hypo[20] > 0.0` | **PASS** |
| **Exp D** | `test_exp_d_neurogenesis_capacity` | Fixed topology: 8 stimuli, 4 output neurons | Neurogenesis enabled (`pred_err = 1.0`, `mean_mu = 0.9 > 0.75`) | Fixed error `0.50` $\rightarrow$ Neurogenesis error `0.00` | **PASS** |
| **Exp E** | `test_exp_e_lesion_tolerance_diaschisis` | 100-neuron ring baseline (`rate_pre = 1.00`) | 20% `despawn_neuron` + diaschisis threshold rise $\rightarrow$ homeostatic scaling + STDP | `1.00` $\rightarrow$ `0.00` (post-lesion) $\rightarrow$ `1.00` (recovery, `w_sum = 51.00`) | **PASS** |
| **Exp F** | `test_exp_f_intrinsic_goal_noisy_tv` | Zero-evidence control (`choice != N_EXPLORE`) | Learnable pattern channel (dopamine `1.0`) vs. random noise channel (dopamine `0.0`) | `w_pat = 1.00 > w_noisy = 0.00`; selection: `ActionCore::N_EXPLORE` | **PASS** |

---

## Detailed Protocol & Observations

### Exp A — Endogenous Rhythm & Epilepsy Gate
- **Hypothesis:** With zero external input over 60 s, `EndogenousPacemaker` sustains physiological firing (`1.0..=15.0 Hz`); disabling STD (`u_se = 0.0`) and `DentateGate` under high-rate drive causes epileptic runaway (`> 80 Hz`).
- **Result:** Control fired at `8.42 Hz` across 809 discrete internal waves; epilepsy condition reached `100.0 Hz` (`> r_seizure = 80.0 Hz`).

### Exp B — Temporal Sequence Learning (`A -> B -> C`) & Phase 1B Calibration Finding
- **Hypothesis:** Repeated `A -> B -> C` pairings with delayed dopamine strengthen `A -> B` and `B -> C` via `ThreeFactorStdp`, enabling `A` alone to evoke `C`.
- **Result:** Both weights grew to `50.000` and stimulating `A` alone triggered `B (+1)` and `C (+1)`.
- **Calibration Finding (Driver for Phase 1B):** Because Phase 1A uses additive three-factor STDP without a hard/soft upper bound, 50 repetitions with `e_ij = 100.0` drove weights to `50.000`. Phase 1B will introduce soft multiplicative bounds `(w_max - w)` (see [MATHEMATICS.md](MATHEMATICS.md#42-soft-bounded-stdp-extension-planned--phase-1b)) to prevent long-horizon saturation.

### Exp C — DMN Associative Replay
- **Hypothesis:** Offline `run_dmn_replay_step` merges episodes sharing intermediate node `X` (`A -> X`, `X -> B`) into an associative link `A -> B` and accumulates hypothesis evidence on `X`.
- **Result:** Produced `AssocLink { from: 10, to: 30 }` and `hypo[20] > 0.0` with zero external input.

### Exp D — Silent-Synapse Neurogenesis Capacity
- **Hypothesis:** On an over-capacity 8-stimulus task with 4 initial outputs, silent-synapse neurogenesis (`mature = false` $\rightarrow$ eligibility accumulation $\rightarrow$ `evaluate_neurogenesis`) lowers error below a fixed-topology control.
- **Result:** Control error `0.50` vs. neurogenesis error `0.00`; all 4 spawned young neurons matured cleanly.

### Exp E — Lesion Tolerance & Diaschisis Recovery
- **Hypothesis:** Removing 20% of active neurons via `despawn_neuron` plus diaschisis threshold elevation collapses activity, and homeostatic threshold adaptation + dopaminergic STDP restores surviving-neuron activity (`>= 0.95` of baseline).
- **Result:** Surviving-neuron firing rate dropped from `1.00` to `0.00` post-lesion and recovered to `1.00` after homeostatic adjustment and STDP.

### Exp F — Intrinsic Goal & Noisy-TV Resistance
- **Hypothesis:** Presenting a random noise channel alongside a learnable pattern channel drives `ThreeFactorStdp` and `ActionSelection` to prefer `ActionCore::N_EXPLORE` on the learnable channel rather than random noise.
- **Result:** `w_pat = 0.99999934` vs. `w_noisy = 0.0`; `ActionSelection::select` chose `ActionCore::N_EXPLORE` (whereas the zero-learning control did not).
