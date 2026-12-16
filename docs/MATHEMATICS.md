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

### 4.1 Phase 1A Three-Factor Update
With `eta = 0.01`, `beta = 0.3`, `tau_mu_ms = 5_000.0`:

$$M_{\text{eff}} = \text{dopamine} - \beta \cdot \text{noradrenaline}$$

$$w_{ij} \leftarrow w_{ij} + \eta \cdot M_{\text{eff}} \cdot e_{ij} \cdot (1 - \mu_{ij})$$

$$\mu_{ij} \leftarrow \mu_{ij} \, e^{-\Delta t_{\text{ms}} / \tau_\mu}$$

### 4.2 Soft-Bounded STDP Extension *(Planned — Phase 1B)*
Motivated by `Exp B` unbounded additive growth (`w = 50.0`), Phase 1B introduces soft multiplicative bounds ($w \in [w_{\min}, w_{\max}]$):

$$\Delta w_{ij} = \begin{cases} \eta \, M_{\text{eff}} \, e_{ij} \, (1 - \mu_{ij}) \, (w_{\max} - w_{ij}) & \text{if } M_{\text{eff}} \cdot e_{ij} \ge 0 \\ \eta \, M_{\text{eff}} \, e_{ij} \, (1 - \mu_{ij}) \, (w_{ij} - w_{\min}) & \text{if } M_{\text{eff}} \cdot e_{ij} < 0 \end{cases}$$

### 4.3 Silent-Synapse Neurogenesis Gate
- **Spawn condition (`maybe_spawn_neurogenesis`):** $\text{prediction\_error} \ge \text{prediction\_error\_threshold}\ (0.5)$ **AND** $\bar{\mu} > \text{MU\_NEUROGENESIS\_GATE}\ (0.75)$ $\implies$ `spawn_neuron(REGION_ASSOCIATIVE, mature = false, is_pacemaker = false)`.
- **Evaluation (`evaluate_neurogenesis`):** If $\sum_{s:\,\text{target}(s)=\text{id}} e_s \ge \text{contribution\_threshold}\ (0.1)$, call `set_mature(id, true)`; otherwise call `despawn_neuron(id)`.

---

## 5. $O(1)$ Hawkes Intensity & Welford Surprise Pre-Filter (`src/modulator/bus.rs`)

- **Hawkes intensity (`hawkes_event`):** With `hawkes_base = 0.1`, `hawkes_alpha = 0.01` ($\text{ms}^{-1}$), `hawkes_beta = 0.5`:
  $$\text{accum} \leftarrow \text{accum} \cdot e^{-\Delta t_{\text{ms}} \cdot \alpha_H} + 1, \qquad \lambda_H = \text{hawkes\_base} + \beta_H \cdot \text{accum}$$
- **Welford online z-score (`surprise_zscore`):** Tracks running mean $\bar{x}_n$ and $M_{2,n}$ in $O(1)$ time and $O(1)$ memory; $z = (x - \bar{x}_n) / \sqrt{M_{2,n}/(n-1)}$. Passes pre-filter iff $z > z_{\text{thresh}}$.

---

## 6. Basal Ganglia D1/D2 Action Competition (`src/action/basal_ganglia.rs`)

For $i \in \{\text{N\_OBSERVE}, \text{N\_EXPLORE}, \text{N\_CONSOLIDATE}, \text{N\_SUMMON\_LLM}\}$ with `d1_weights = [1.0, 0.8, 0.4, 0.6]` and `d2_weights = [0.2, 0.2, 0.8, 0.6]`:

$$\text{score}_i = \text{evidence}_i + d_{1,i} \cdot \text{dopamine} - d_{2,i} \cdot (1 - \text{dopamine})$$

$$\text{choice} = \arg\max_i \text{score}_i$$
