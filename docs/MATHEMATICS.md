# KARTOL-CC v2.4 — Mathematical Specification (`kartol-core`)

Every equation below is mapped directly to the exact struct fields and constants implemented in `src/`. Planned Phase 1B extensions are explicitly marked.

---

## 1. Event-Driven ALIF + Tsodyks-Markram STD (`src/neuron/ed_alif.rs`)

State updates occur strictly on event arrival at time $t_{\text{us}}$ (no fixed $\Delta t = 1\text{ ms}$ loop). Elapsed time in milliseconds is:

$$\Delta t_{\text{ms}} = \begin{cases} 0 & \text{if } t_{\text{last}} = \text{u64::MAX} \\ \dfrac{t_{\text{us}} - t_{\text{last}}}{1000} & \text{otherwise} \end{cases}$$

### 1.1 Analytic Exponential Leak & Resource Recovery
Using `EventDrivenAlif` parameters (`v_rest = 0.0`, `v_reset = 0.0`, `theta0 = 1.0`, `delta_theta = 0.05`, `u_se = 0.15`, `tau_v_ms = 20.0`, `tau_theta_ms = 1e5`, `tau_s_ms = 20.0`, `tau_rec_ms = 500.0`):

$$v \leftarrow v_{\text{rest}} + (v - v_{\text{rest}}) \, e^{-\Delta t_{\text{ms}} / \tau_v} + \text{drive}$$

$$\theta \leftarrow \theta_0 + (\theta - \theta_0) \, e^{-\Delta t_{\text{ms}} / \tau_\theta}$$

$$s_{\text{trace}} \leftarrow s_{\text{trace}} \, e^{-\Delta t_{\text{ms}} / \tau_s}$$

$$x_{\text{resource}} \leftarrow 1 - (1 - x_{\text{resource}}) \, e^{-\Delta t_{\text{ms}} / \tau_{\text{rec}}}$$

### 1.2 Refractory Period, Spike Condition & Presynaptic Depression
If $t_{\text{spike}} \neq \text{u64::MAX}$ and $t_{\text{us}} - t_{\text{spike}} < t_{\text{ref\_us}}$ (`t_ref_us = 2_000` µs = 2 ms), the neuron cannot spike.

Otherwise, with regional branching-rate gain $g = \text{sigma\_gain}(\text{id})$:

$$\text{spiked} \iff v \ge \theta \cdot g$$

When `spiked` is true:
$$\text{release} = u_{\text{se}} \cdot x_{\text{resource}}, \qquad x_{\text{resource}} \leftarrow x_{\text{resource}} - \text{release}$$
$$v \leftarrow v_{\text{reset}}, \qquad \theta \leftarrow \theta + \Delta\theta, \qquad s_{\text{trace}} \leftarrow s_{\text{trace}} + 1$$

Outgoing synaptic current to a downstream target is scaled as $I_{\text{out}} = w \cdot \text{release}$. If `arena.is_mature(id)` is `false` (silent-synapse young neuron), `on_event` returns `None` and emits no outgoing signal.

---

## 2. Regional Branching-Ratio ($\sigma$) Homeostasis (`src/arena/neuron_arena.rs`)

Target branching ratio per region:

$$\sigma_{\text{target}}(r) = \begin{cases} 0.98 & \text{if } r = \text{REGION\_ASSOCIATIVE}\ (1) \\ 0.70 & \text{otherwise} \end{cases}$$

EMA update (`sigma_alpha = 0.02`) and clamped threshold gain:

$$\sigma_{\text{est}} \leftarrow \sigma_{\text{est}} + \alpha_\sigma \bigl(\mathbb{I}[\text{spiked}] - \sigma_{\text{est}}\bigr)$$

$$g = \operatorname{clamp}\!\left(\frac{\sigma_{\text{target}}(r)}{\max(\sigma_{\text{est}}, 10^{-3})},\; 0.1,\; 10.0\right)$$

---

## 3. Dentate Gate Feed-Forward Barrier (`src/gate/dentate_gate.rs`)

Decoupled from `serotonin`. Given source-cluster firing rate $r_{\text{in}}$ (Hz) and defaults `r_th = 30.0`, `kappa = 5.0`, `r_seizure = 80.0`:

$$\text{gain}(r_{\text{in}}) = \begin{cases} 1.0 & \text{if } \neg\text{enabled} \\ 0.0 & \text{if } r_{\text{in}} > r_{\text{seizure}} \\ \dfrac{1}{1 + \exp\!\bigl((r_{\text{in}} - r_{\text{th}})/\kappa\bigr)} & \text{otherwise} \end{cases}$$

Filtered inter-cluster current: $I_{\text{filtered}} = I \cdot \text{gain}$.

---

## 4. Three-Factor STDP, Metaplasticity & Silent-Synapse Neurogenesis (`src/plasticity/stdp_three_factor.rs`)

### 4.1 Soft-Bounded Three-Factor STDP (Phase 1B — Implemented)
With `eta = 0.01`, `beta = 0.3`, `w_max = 20.0`, `tau_mu_ms = 5_000.0`:

$$M_{\text{eff}} = \text{dopamine} - \beta \cdot \text{noradrenaline}, \qquad \Delta w_{\text{raw}} = \eta \cdot M_{\text{eff}} \cdot e_{ij} \cdot (1 - \mu_{ij})$$

$$\Delta w_{ij} = \begin{cases} \Delta w_{\text{raw}} \cdot \max\!\left(0,\; 1 - \dfrac{w_{ij}}{w_{\max}}\right) & \text{if } \Delta w_{\text{raw}} \ge 0 \\ \Delta w_{\text{raw}} \cdot \max\!\left(0,\; \dfrac{w_{ij}}{w_{\max}}\right) & \text{if } \Delta w_{\text{raw}} < 0 \end{cases}$$

$$w_{ij} \leftarrow \max(0,\; w_{ij} + \Delta w_{ij}), \qquad \mu_{ij} \leftarrow \mu_{ij} \, e^{-\Delta t_{\text{ms}} / \tau_\mu}$$

### 4.2 Multiplicative Synaptic Scaling (`apply_multiplicative_scaling`, Phase 1B — Implemented)
During consolidation (`N_CONSOLIDATE`), for each active presynaptic neuron $i$ whose outgoing weight sum $S_i = \sum_{s:\,\text{source}(s)=i} w_s$ exceeds `target_sum`:

$$w_s \leftarrow w_s \cdot \frac{\text{target\_sum}}{S_i} \quad \forall\, s \text{ with } \text{source}(s) = i$$

This preserves relative synaptic weight ratios while preventing long-horizon saturation (zero heap allocation).

### 4.3 Silent-Synapse Neurogenesis Gate
- **Spawn condition (`maybe_spawn_neurogenesis`):** $\text{prediction\_error} \ge \text{prediction\_error\_threshold}\ (0.5)$ **AND** $\bar{\mu} > \text{MU\_NEUROGENESIS\_GATE}\ (0.75)$ $\implies$ `spawn_neuron(REGION_ASSOCIATIVE, mature = false, is_pacemaker = false)`.
- **Evaluation (`evaluate_neurogenesis`):** If $\sum_{s:\,\text{target}(s)=\text{id}} e_s \ge \text{contribution\_threshold}\ (0.1)$, call `set_mature(id, true)`; otherwise call `despawn_neuron(id)`.

### 4.4 Four-Factor Astrocyte Gating (`AstrocyteGate`, Phase 7A — AGMP-inspired, Implemented)

Inspired by the astrocyte-mediated metaplasticity model of AGMP (Frontiers in Neuroscience, 2026), a fourth
plasticity factor $a_i \in [0, 1]$ tracks each neuron's recent spike history on a slow timescale
($\tau_{\text{astro}} = 30\,000\ \text{ms}$). Zero heap allocation: a fixed `state: [f32; 512]` slab.

- **Spike charge (`on_spike`):** $a_i \leftarrow \min(1.0,\; a_i + 0.04)$.
- **Slow decay (`decay_all`):** $a_i \leftarrow a_i \cdot e^{-\Delta t_{\text{ms}} / \tau_{\text{astro}}}$.
- **Plasticity gate (`plasticity_gate`):** $g_i = \text{clamp}(1 - 0.85 \cdot a_i,\; 0.15,\; 1.0)$ — consistently
  active neurons suppress their own plasticity (anti-catastrophic-forgetting); quiet or newly born neurons stay at $g_i = 1.0$.
- **Gated update (`apply_astrocyte_gated`):** identical soft-bounded three-factor formula as §4.1, scaled by the
  presynaptic gate: $\Delta w_{ij} \leftarrow g_i \cdot \Delta w_{ij}$.
- **Metaplasticity lock:** whenever $|\Delta w_{ij}| > 0.002$, the synapse accumulates a real metaplasticity lock
  **before** the slow relaxation of §4.1: $\mu_{ij} \leftarrow \min(0.95,\; \mu_{ij} + 0.08)$, then
  $\mu_{ij} \leftarrow \mu_{ij}\, e^{-\Delta t_{\text{ms}} / \tau_\mu}$ as usual.
- **Telemetry (`mean_alive_metaplasticity`):** $\bar{\mu} = \frac{1}{|\text{alive}|}\sum_{s\,\in\,\text{alive}} \mu_s$
  ($0.0$ when no synapse is alive); reported live as the `mean_mu` field of the daemon heartbeat.

### 4.5 Behavioral Timescale Synaptic Plasticity (`BtspRule`, Phase 7B — BTSP-inspired, Implemented)

Inspired by dendritic plateau–potentiation BTSP (Madar et al., Journal of Neuroscience, Nov 2025),
`src/plasticity/btsp.rs` binds pre/post activity separated by 1–4 s — a delay classic millisecond STDP cannot
bridge in one shot. Zero heap allocation: the eligibility trace lives in the existing `slabs.eligibility` SoA slab.

- **Eligibility stamp (`mark_presynaptic_spike`):** for every alive synapse $s$ with $\text{source}(s) = i$:
  $e_s \leftarrow \min(2.0,\; e_s + \text{strength})$ (the daemon stamps $\text{strength} = 0.5$ per mature spike).
- **Slow decay (`decay_eligibility`):** $e_s \leftarrow e_s \cdot e^{-\Delta t_{\text{ms}} / \tau_{\text{elig}}}$ with
  $\tau_{\text{elig}} = 3\,000\ \text{ms}$ (applied once per ~160 ms cognitive cycle, $\Delta t_{\text{ms}} = 160$).
- **Plateau trigger (`apply_plateau`):** fires only when $|\pi| \ge \theta_{\text{plateau}}\ (0.65)$; otherwise
  returns 0 and leaves all weights untouched.
- **One-shot remodeling:** for every alive synapse with $e_s > 0.05$:
  $$g_s = \max(0,\; 1 - \mu_s) \cdot g_{\text{astro}}(i), \qquad \Delta w_{\text{raw}} = \eta \cdot \pi \cdot e_s \cdot g_s$$
  with $\eta = 0.25$, then the same soft bound as §4.1 with $w_{\max} = 20$:
  $\Delta w = \Delta w_{\text{raw}} \cdot \max(0,\, 1 - w/w_{\max})$ (or $\cdot \max(0,\, w/w_{\max})$ when
  $\Delta w_{\text{raw}} < 0$), and $w \leftarrow \max(0,\, w + \Delta w)$.
- **Trace consumption & metaplasticity:** whenever $|\Delta w| > 0.01$:
  $\mu_s \leftarrow \min(0.95,\; \mu_s + 0.05)$; in either case the trace is partially consumed:
  $e_s \leftarrow 0.25 \cdot e_s$. The daemon counts remodeled synapses per plateau as the `btsp_updates`
  heartbeat field of `daemon.jsonl`.

### 4.6 True Temporal Causal STDP — Analytic `pre_trace` / `post_trace` (Phase 11 Step 1B — Implemented)

Instead of blindly passing a hardcoded $e_{ij} = 2.0$ on every presynaptic spike, the pre-allocated
`arena.pre_trace` / `arena.post_trace` arrays carry genuine temporal causality with **analytic**
exponential integration (Boundary 3 — no fixed $\Delta t = 1\,\text{ms}$ stepping).

- **Trace stamping & decay (`EventDrivenAlif::on_event`, `tau_s = 20\,\text{ms}`):** with the already-computed
  $e_s = e^{-\Delta t_{\text{ms}} / \tau_s}$,
  $$\text{pre\_trace}_i \leftarrow \text{pre\_trace}_i \cdot e_s, \qquad \text{post\_trace}_i \leftarrow \text{post\_trace}_i \cdot e_s$$
  plus $+1.0$ on each somatic spike (both traces are written back on the refractory path too).
- **Analytic readback (`decayed_pre_trace` / `decayed_post_trace`):** for a neuron last active at
  $t_{\text{last}}$ (never fired: $t_{\text{last}} = u64::\text{MAX} \Rightarrow 0.0$):
  $$\text{pre\_trace}_i(t) = \text{pre\_trace}_i \cdot e^{-\Delta t_{\text{ms}} / \tau_{\text{stdp}}}, \qquad \tau_{\text{stdp}} = 20\,\text{ms}$$
- **Causal STDP (`ThreeFactorStdp::on_spike_causal_stdp`):** gated on $\text{dopamine} > 0.15$ and a mature
  spiking neuron; zero heap, $O(\text{in\_degree} + \text{out\_degree})$ via the Step 1A intrusive
  `first_in` / `first_out` adjacency lists (each walk capped at 16 steps):
  - **LTP over incoming synapses** ($s \in \text{first\_in}[j]$, $i = \text{source}(s)$): if the decayed
    $\text{pre\_trace}_i(t_j) > 0.02$ (i.e. $i$ fired shortly **before** $j$), then
    $$e_{ij}^{\text{LTP}} = \min(2.2 \cdot \text{pre\_trace}_i,\; 3.0) > 0$$
    applied through `apply_astrocyte_gated` with the presynaptic gate $g_i$.
  - **Anti-causal LTD over outgoing synapses** ($s \in \text{first\_out}[i]$, $j = \text{target}(s)$): skipping
    synchronous spikes ($t_{\text{spike}}(j) = t_i$), if the decayed $\text{post\_trace}_j(t_i) > 0.05$
    ($j$ fired shortly **before** $i$), then
    $$e_{ij}^{\text{LTD}} = -\min(0.45 \cdot \text{post\_trace}_j,\; 1.0) < 0$$
    applied through `apply_astrocyte_gated` with the spiking neuron's gate $g_i$. The bound is deliberately
    gentle so causal bursts still net-potentiate.
- **Daemon / trainer wiring:** the blind `e_{ij} = 2.0` propagation update was removed from both
  `kartol-daemon.rs` and `kartol-train.rs`; the periodic `tick_count % 8` housekeeping now relaxes
  metaplasticity with $e_{ij} = 0.0$ instead of randomly inflating weights.

### 4.7 80/20 Dale's Law E/I Lateral Inhibition & NMDA `s_trace` Working Memory (Phase 12 Step 1A — Implemented)

The main `NeuronArena` grows from a purely excitatory wave-blur into an E/I-balanced cortical
microcircuit with lateral competition and multi-hundred-millisecond reverberating working memory,
with **zero change to the `KRTLCHK2` binary format**.

- **Deterministic Dale's Law split (`NeuronArena::is_inhibitory`):** non-pacemaker associative
  neurons at $\text{id} \ge 80$ with $\text{id} \bmod 5 = 4$ ($\approx 20\%$) are GABAergic inhibitory
  interneurons. Stored conductances stay $w_s \ge 0.0$ — inhibition is a *sign at propagation time*,
  not a negative weight:
  $$\text{sign} = \begin{cases} -0.60 & \text{if } \text{is\_inhibitory}(i) \\ +1.0 & \text{otherwise} \end{cases}, \qquad I_{\text{post}} = \text{sign} \cdot r \cdot w_s \cdot 10.0$$
  where $r$ is the Tsodyks-Markram release. `DentateGate::filter` is linear ($I \cdot g$, $g \in [0,1]$),
  so negative (inhibitory) currents pass through signed and the epileptic $< 80\,\text{Hz}$ safety stays intact.
- **Reversal-potential floor:** inhibitory drive ($I_{\text{drive}} \le 0$) is applied directly and the
  membrane is clamped at the biological reversal potential:
  $$v \leftarrow \max(v,\; -1.5)$$
  so inhibition can never drive $v$ to $-\infty$.
- **NMDA slow working-memory trace (`s_trace`, $\tau_{\text{NMDA}} = 180\,\text{ms}$):** the hitherto unused
  `arena.s_trace` array is now a bounded NMDA-like conductance with its own slow window (the $20\,\text{ms}$
  $\tau_s$ window stays reserved for the causal STDP traces). On every event arrival:
  $$s_i \leftarrow s_i \cdot e^{-\Delta t_{\text{ms}} / 180}, \qquad \text{carry}_i = g_{\text{NMDA}} \cdot \min(s_i,\; 2.5), \quad g_{\text{NMDA}} = 0.10$$
  and for **excitatory associative** neurons ($\text{region} = \text{ASSOC} \wedge \neg\,\text{is\_inhibitory}$) with
  $I_{\text{drive}} > 0$ the carry-over is added to the membrane:
  $$v = v_{\text{rest}} + (v_i - v_{\text{rest}})\, e^{-\Delta t_{\text{ms}} / \tau_v} + I_{\text{drive}} + \text{carry}_i$$
  `s_trace` is stamped $+1.0$ on each somatic spike, so cell assemblies hold recent context across
  inter-event gaps. **Boundary 3 preserved:** the trace only decays exponentially *on event arrival* —
  zero background current when no events arrive.

---

## 5. $O(1)$ Hawkes Intensity & Welford Surprise Pre-Filter (`src/modulator/bus.rs`)

- **Hawkes intensity (`hawkes_event`):** With `hawkes_base = 0.1`, `hawkes_alpha = 0.01` ($\text{ms}^{-1}$), `hawkes_beta = 0.5`:
  $$\text{accum} \leftarrow \text{accum} \cdot e^{-\Delta t_{\text{ms}} \cdot \alpha_H} + 1, \qquad \lambda_H = \text{hawkes\_base} + \beta_H \cdot \text{accum}$$
- **Welford online z-score (`surprise_zscore`):** Tracks running mean $\bar{x}_n$ and $M_{2,n}$ in $O(1)$ time and $O(1)$ memory; $z = (x - \bar{x}_n) / \sqrt{M_{2,n}/(n-1)}$. Passes pre-filter iff $z > z_{\text{thresh}}$. Identical repeated inputs collapse $z \to 0$ after warmup, so monotonous single-channel spam can no longer drive dopamine.
- **Selective learning-progress dopamine (Phase 10 Step 2A, `EpistemicSignal::learning_dopamine_delta`):** Dopamine is added only for amplitude surprise passing the Welford pre-filter ($z > 1.2$, $+0.08$) and for epistemic transitions $\Delta_{\text{DA}}^{\text{LP}}$:
  $$\Delta_{\text{DA}}^{\text{LP}} = \begin{cases} 0 & \text{if } e_{\text{pred}} > 0 \text{ or } o > 0 \text{ (refuted/omitted — Noisy-TV resistant)} \\ 0.12 & \text{if } e_{\text{pred}} = 0,\ o = 0,\ u < 0.85 \text{ (confirmed mastery)} \\ 0.07 & \text{else (unrefuted novel-discovery spark)} \end{cases}$$
  with prediction error $e_{\text{pred}}$, omission $o$ and uncertainty $u$. Refuted random transitions raise epistemic error / noradrenaline but never dopamine; coherent multi-step bursts of unrefuted novelty can cross `REPLAY_MIN_DOPAMINE = 0.35`. Zero heap allocation (`#[inline]` pure function).
- **Decoupled per-channel decay (`tick_decoupled`, Phase 8):** each cognitive channel relaxes with its own exponential factor:
  $$x_i \leftarrow x_i \cdot e^{-\Delta t_{\text{ms}} / \tau_i}$$
  with per-channel time constants $\tau_{\text{DA}} = 1.5\,\text{s}$ (`TAU_DOPAMINE_MS = 1_500`), $\tau_{\text{NE}} = 3.0\,\text{s}$ (`TAU_NORADRENALINE_MS = 3_000`), $\tau_{\text{ACh}} = 5.0\,\text{s}$ (`TAU_ACETYLCHOLINE_MS = 5_000`) and $\tau_{\text{5-HT}} = 20.0\,\text{s}$ (`TAU_SEROTONIN_MS = 20_000`). The legacy shared-$\tau$ `tick(dt_ms, tau_ms)` is kept unchanged for backward compatibility; zero heap allocation.

---

## 6. Basal Ganglia D1/D2 Action Competition (`src/action/basal_ganglia.rs`)

For $i \in \{\text{N\_OBSERVE}, \text{N\_EXPLORE}, \text{N\_CONSOLIDATE}, \text{N\_SUMMON\_LLM}\}$ with `d1_weights = [1.0, 0.8, 0.4, 0.6]` and `d2_weights = [0.2, 0.2, 0.8, 0.6]`:

$$\text{score}_i = \text{evidence}_i + d_{1,i} \cdot \text{dopamine} - d_{2,i} \cdot (1 - \text{dopamine})$$

$$\text{choice} = \arg\max_i \text{score}_i$$

## 7. Two-Step Active Inference Expected Free Energy Rollout (`src/cognition/active_inference.rs`)

A zero-heap prospective prior over the four Basal Ganglia policies, computed
from a bounded 2-step generative rollout $f_0 \to f_1 \to f_2$ over the
CLARION `RuleTable` (two-pass scan, $\le 4$ branches, `MAX_RULES = 128`).

**Epistemic ambiguity.** With $n$ plausible outgoing continuations of $f_0$,
$u$ unverified branches, and $v$ unverified second steps:

$$H_{2\text{step}} = \mathrm{clamp}\left(0.10 + 0.30\,u + 0.25\,(n - 1) + 0.10\,v,\ 0,\ 1\right)$$

A branch is *verified* only when `obs_count >= 6`, status is `Verified`, and
`effective_confidence() >= 0.70`; with no current feature or no matching
rule the frontier is open: $H_{2\text{step}} = 0.65$.

**Policy prior.** With capability term $c_i = (\text{cap}_i - 0.5) \cdot 0.20$
and homeostatic tensions $\tau_{over}, \tau_{under} \in [0, 1]$:

$$
\begin{aligned}
p_0 &= 0.15\,(1 - H_{2\text{step}})(1 - \tau_{over}) + c_0 \\
p_1 &= 0.28\,H_{2\text{step}} + 0.12\,\tau_{under} - 0.15\,\tau_{over} + c_1 \\
p_2 &= 0.28\,\tau_{over} - 0.10\,\tau_{under} + c_2 \\
p_3 &= 0.22\,\max(H_{2\text{step}} - 0.55,\ 0) + c_3
\end{aligned}
$$

each finally clamped to $[-0.20, +0.30]$. The daemon adds
$\max(p_i, 0)$ to BG evidence slot $i$ as a purely continuous term —
$\arg\max_i \text{score}_i$ in §6 remains the sole selector (Boundary 7),
and $p_3$ is only injected while the LLM summon gate is open.


---

## Phase 20 Step 3A — 4-Stage Geometric Parallax vs. Dynamic Object Separation

1. **Rolling-Shutter Gyro Compensation:** $R_i = R_{\text{imu}}\!\left(t_0 + t_d + \frac{y_i}{H} t_r\right)$
2. **Pure Rotation Guard ($\|\mathbf{t}\| < t_{\min}$):** $H_R = K R_i K^{-1}$, $\mathbf{r}_i = \mathbf{p}_i^{t+1} - \pi(H_R \tilde{\mathbf{p}}_i^t)$
3. **Sampson Epipolar Distance:** $E = [\mathbf{t}]_\times R_i$, $F = K^{-\top} E K^{-1}$, $d_{\text{Sampson}}^2 = \frac{((\tilde{\mathbf{p}}_i^{t+1})^\top F \tilde{\mathbf{p}}_i^t)^2}{(F\tilde{\mathbf{p}}_i^t)_x^2 + (F\tilde{\mathbf{p}}_i^t)_y^2 + (F^\top \tilde{\mathbf{p}}_i^{t+1})_x^2 + (F^\top \tilde{\mathbf{p}}_i^{t+1})_y^2}$
4. **Metric-Scale 3D Reprojection & TTC:** $\hat{Z}_i = a d_i^{-1} + b$, $e_i^{\text{3D}} = \|\mathbf{p}_i^{t+1} - \pi(K(R_i \mathbf{X}_i + \mathbf{t}))\|_2$
