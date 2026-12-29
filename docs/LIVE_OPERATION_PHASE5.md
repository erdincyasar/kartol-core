# LIVE_OPERATION_PHASE5 — Live `Qwen4-35B-A3B` Run Guide

Target hardware: **AMD Ryzen 7 7735HS + NVIDIA RTX 4060 Laptop (8 GB VRAM) + 48 GB DDR5**, Pop!_OS 22.04.
Runs across three terminals: `llama-server` → `kartol-daemon` → `kartol-room`.

---

## Terminal 1 — `llama-server` (`Qwen4-35B-A3B`)

```bash
llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -ngl 999 -fa -ctk q8_0 -ctv q8_0 \
  -ot "blk\..*exps\..*=CPU"
```

- `-ot "blk\..*exps\..*=CPU"`: pushes MoE expert layers to CPU; attention/shared layers stay in VRAM → fits the 8 GB budget.
- `-ctk q8_0 -ctv q8_0`: KV cache q8_0 quantization (VRAM savings).
- Send `enable_thinking: false` (on the client side); the `LlmOrgan` parser is resilient to `<thinking>` leaks, but it should stay disabled on the client.
- Verification: `curl -s http://127.0.0.1:8080/health` → `{"status":"ok"}`.

## Terminal 2 — `kartol-daemon`

Full autonomous mode:

```bash
./target/release/kartol-daemon \
  --watch ~/kartol-watch \
  --checkpoint /tmp/kartol.chk \
  --checkpoint-secs 30 \
  --room \
  --llm-endpoint 127.0.0.1:8080 \
  --llm-model qwen4-35b \
  --llm-api-key "$OPENAI_API_KEY"
```

> **Task 09:** If `--llm-model` is not given, the default `qwen4-35b-a3b` is used (can also be provided via the
> `KARTOL_LLM_MODEL` environment variable). If `--llm-api-key` is never given, the key is looked up in the order
> `KARTOL_LLM_API_KEY` → `OPENAI_API_KEY`; if neither exists, requests go out without a key (llama-server/Ollama
> compatibility). The key is only ever written to the `Authorization: Bearer` HTTP header; it is never leaked
> into any log, JSONL output, or error message. Verification: `test_llm_organ_bearer_auth_header_optional`.

> **Phase 7A telemetry (`mean_mu`):** the `daemon.jsonl` heartbeat now carries a `mean_mu` field — the mean
> metaplasticity across all alive synapses (`mean_alive_metaplasticity`). Together with `active_neurons` it makes
> the live four-factor loop observable: astrocyte-gated STDP (`apply_astrocyte_gated`, gate $0.15..=1.0$,
> $\tau_{\text{astro}} = 30\ \text{s}$) accumulates metaplasticity locks on reinforced synapses, and silent-synapse
> neurogenesis (spawn gate: prediction error $\ge 0.5$ AND $\bar{\mu} > 0.75$; 10 s evaluation window on a
> zero-heap 8-slot young-neuron queue) grows or prunes `active_neurons` live. A rising `mean_mu` followed by a
> rising `active_neurons` is the signature of a healthy neurogenesis episode.

> **Phase 7B telemetry (`btsp_updates`):** the `daemon.jsonl` heartbeat now carries a `btsp_updates` field — the
> cumulative count of synapses remodeled by behavioral-timescale plasticity (BTSP). Mature spikes stamp a slow
> eligibility trace ($\tau_{\text{elig}} = 3\,000\ \text{ms}$, capped at 2.0); dendritic plateaus — genuine
> epistemic prediction errors $\ge 0.65$ or delayed human social feedback (0.85) — bind that trace in one shot
> ($\eta = 0.25$, gated by $(1-\mu)\cdot$ astrocyte gate, soft $w_{\max} = 20$ bound), and the trace partially
> decays on the ~160 ms cognitive cycle. A steadily rising `btsp_updates` alongside `mean_mu` is the signature of
> seconds-scale event binding — e.g., a human reply crediting an utterance the daemon made seconds earlier.

> **Phase 8 workspace telemetry (`workspace_focus` / `internal_state`):** the `daemon.jsonl` heartbeat now carries
> `workspace_focus` (winning WTA channel: `social`, `epistemic_transition`, `omission_sweep`, or `dmn_replay`),
> `workspace_salience`, and `internal_state` (`da:{DA}/ne:{NE}/ach:{ACh}/ht:{5-HT}/z:{surprise_z}` compact form). The
> same fields appear in the cold-path `telemetry_summary` sent with each `LlmRequest` as
> `WORKSPACE_FOCUS={winner}:{salience},INTERNAL_STATE=da:.../ne:.../ach:.../ht:.../z:...`. The four-channel
> Winner-Take-All global workspace (`src/cognition/global_workspace.rs`) lets social, epistemic, omission, and DMN
> salience compete for the endogenous-curiosity summon; formatting happens only on the cold path, never in the SNN
> hot loop. See `docs/COGNITIVE_ARCHITECTURE_PHASE8.md` (Step 2B).

> **Tool-call observability (`tool_calls` + `[tools=N]`):** the `daemon.jsonl` heartbeat now carries a cumulative
> `tool_calls` field — the total number of tool calls executed by `LlmOrgan` across all completed LLM turns. In
> addition, when a turn used at least one tool, its `evidence_summary` is prefixed with `[tools=N] ` before being
> logged to `insights.jsonl` and broadcast to the room (`tool_prefixed_summary`, `src/ipc/room_socket.rs`), so the
> live log immediately shows whether real tools executed on that turn — no public API changed. On the neurogenesis
> side, despawned young neurons no longer leak: `reclaim_neuron_synapses` zeroes every incident synapse slot the
> moment `evaluate_neurogenesis` prunes an immature neuron (see `docs/NEUROPLASTICITY_PHASE7.md`).

> **Organ-to-SNN experiential feedback & embodied `N_EXPLORE` (Phase 10 Step 3A):** every completed LLM turn with a
> non-empty `evidence_summary` is re-encoded through the daemon's own `PopulationEncoder`; the Top-4 projected
> neurons (`n % 62`, confidence-scaled drive `4.0..8.0`, 5 ms staggered `EventClass::Control` volley) are pushed
> back into the SNN as `EventSource::Internal` sensory-echo spikes. The sensory-feature gate admits both external
> sensory spikes (`0..64`) and internal sensory-echo spikes (`0..62`) so STDP, `FeatureChunker`, `RuleTable`, and
> `EpisodicBuffer` genuinely learn from the organ's discoveries while `last_sensory_neuron` and `ContingencyTracker`
> remain strictly external-only (preventing self-echo from being misattributed as an external human/object event).
> Endogenous turns also close their own STC credit loop immediately on verdict (`Supported` positive, `Refuted`
> negative delayed credit); human-initiated summons still wait for the human reply via `pending_vocal_tag`.
> Meanwhile `ActionCore::N_EXPLORE` acts directly on the neural body: one discrete internal probe into the
> highest-uncertainty associative target (or deterministic rotation), a gentle acetylcholine nudge, and
> `ActiveSynapseRing` → `SynapticTagRing` tagging — fully offline with zero LLM dependency. Verification:
> `pick_exploration_target_stays_in_associative_region_and_rotates`.

> **Sticky VRAM exemption (`ea19b82`):** When `--llm-endpoint` is provided, `HardwareGovernor.regime_b_sticky`
> is enabled and the ~7.5 GB Regime B VRAM exemption stays fixed for the entire run: because of the shared
> `llama-server`'s VRAM, the core is not locked back into `Braked` after an LLM response returns.
> The GPU thermal brake (`>= 92 C`) and CPU/RAM protections continue to be enforced strictly as before.
> The `can_enter_regime_b` admission gate applies the same exemption: while `regime_b_active` is true, the
> free-VRAM check is skipped (shared VRAM is already resident); the Braked and thermal gates always apply.
> Verification: `tests/governor_sticky.rs` (4 tests) + `src/governor/mod.rs` unit tests.

> **Autonomous Discovery & `policy.conf` (Task 12):** By default, `kartol-daemon` runs with full open
> autonomous discovery (`daily_budget = 0` = unlimited locally by default; `max_tool_steps = 12`, `http_timeout = 60 s`,
> `wall_timeout = 180 s`), and accumulates endogenous curiosity even when `--watch` is empty so insights
> continue flowing into `insights.jsonl`. Endogenous curiosity summons are rate-limited by a refractory
> cooldown (`--curiosity-cooldown-secs <N>`, default 45; `0` = off): after an autonomous summon, the
> accumulated `curiosity_evidence` decays while the cooldown elapses (`CURIOSITY_DECAY_COOLDOWN = 0.85`;
> outside cooldown the calibrated gentle idle decay is `CURIOSITY_DECAY_IDLE = 0.994` per ~160 ms cognitive
> cycle). Since Faz 3B it is purely
> event-driven (prediction errors / omissions from the `EpistemicPredictionEngine`, transition/omission gain
> `EPISTEMIC_TRANSITION_GAIN = 0.70`; DMN replay sparks add `0.08 × min(n_links, 4)` and episodic traces are
> recorded every `DMN_TRACE_SPIKE_STRIDE = 4` spikes) and never grows from
> idle wall-clock time, so silent rooms cannot trigger summon
> cascades. Human room messages bypass the cooldown and summon immediately. To add optional path/command/budget restrictions, create
> `~/.config/kartol/policy.conf` (auto-loaded) or pass `--policy <PATH>`. Ready-to-copy template:
> [docs/policy.conf.example](policy.conf.example). Verification: `tests/policy_discovery_phase5.rs` (3 tests;
> full suite total: 46 tests).

> **ROOM_CONTEXT visibility:** Before each LLM session the worker extracts `peer_present` and `room_event`
> from the telemetry summary and `uptime_s` (`t_us / 1_000_000`) from the epistemic packet, then appends a
> compact line to the user message: `\nROOM_CONTEXT=peer_present=<bool>,room_event=<val>,uptime_s=<secs>`.
> The public `run_session` API is unchanged; the context variant is an internal helper. LLM session failures
> (offline / protocol errors) are now logged to stderr (`daemon.err.log`) as `warn: llm session failed: ...`.

> **Retry-once human-message protection & natural `PeerEntered` initiative:** A human utterance whose in-flight summon fails transiently (timeout / backoff / offline / protocol error) is restored exactly once onto the pending queue (`inflight_human_msg` + `human_msg_retried`), so a single LLM failure never drops the user's message; on success the safety copy is cleared. When a peer connects, `PeerEntered` bumps `curiosity_evidence` (`+1.35`, capped at 2.2) and overrides the endogenous refractory cooldown for the intrinsic summon (`endogenous_summon_allowed`), so Kartol reacts naturally to a human walking into the room — event-driven only, no scripted `if/else` greetings.
>
> **PeerEntered D1/D2 calibration (`+1.35`):** the bump is calibrated so the endogenous summon evidence reaches `0.05 + (1.35 − 0.45) × 1.4 = 1.31`, cleanly beating `N_OBSERVE`'s `0.95` (`0.55` evidence + `0.40` base advantage) through the strict D1/D2 evidence competition — no action-selection override anywhere. (The previous `+0.85` only reached `0.61` and could never clear the threshold.) Additionally, while an LLM call is still in flight (`llm_busy`) with `peer_just_entered` set, a non-`Braked` governor and a live worker, `curiosity_evidence` is **preserved** across the cognitive cycle instead of being wiped to `0.0` (`preserve_curiosity_while_busy`), so a peer arriving during the startup bootstrap summon keeps its social drive until the next idle cycle can compete. Verification: `src/bin/kartol-daemon.rs` unit tests `peer_entered_bump_clears_n_observe_threshold_via_d1_d2`, `curiosity_preserved_while_llm_busy_with_peer_entry_in_flight`, `curiosity_wipe_resumes_once_peer_entry_flag_cleared`.

> **Stage A → Stage B message-role invariant (Qwen4 HTTP 400 fix):** when Stage A returns non-empty assistant text with no tool calls, `LlmOrgan` appends that assistant turn **and immediately closes the conversation with a `"user"` turn** (`"Now package YOUR own response as Kartol (first-person Turkish) into ONLY the strict JSON object (verdict, confidence, utterance, evidence_summary). Never refer to yourself as 'the agent' or critique yourself in the third person."`) before sending the Stage B verdict request. The first-person phrasing prevents Stage B from degenerating into a third-person QA judge critiquing Stage A (which produced silent `utterance: ""` replies swallowed into `insights.jsonl`). Strict chat templates — notably the Qwen4 Jinja template in `llama-server` — reject a conversation that ends on an `"assistant"` turn with `HTTP 400 Bad Request`; this invariant guarantees the Stage B payload's last message is always `"role":"user"`. **Human-reply safety:** if Stage B still returns an empty utterance while a human message was in flight, the session falls back to Stage A's own text (sanitized, truncated to 2048 bytes), so a human request is never silently swallowed. The invariant is **universal**: right before Stage B, `run_session_with_context` checks whether the last message already starts with `{"role":"user",` and appends the same first-person packaging turn if the conversation ends on an `"assistant"` or `"tool"` message (e.g. Stage A exited after exhausting `max_tool_steps` or hitting the wall timeout mid-tool-rounds) — without duplicating an existing user turn. Verification: `stage_b_payload_ends_with_user_turn_after_text_only_stage_a`, `stage_b_closes_with_user_turn_after_tool_calls_exhaust_steps` (local mock HTTP server, no real `llama-server` required).

> **Stage A tool-calling fixes & prompt priority:** Stage A now sends `"chat_template_kwargs":{"enable_thinking":false},"reasoning_format":"none"` and `max_tokens: 1024` (previously thinking was enabled with a 512-token cap, so Qwen4 burned its budget on hidden reasoning and missed `tool_calls`). When a human utterance is present, `HUMAN_IN_ROOM=<msg>` rides at the **very top** of the Stage A user content — before `ROOM_CONTEXT`, `EXPLORE_ROOTS`, `RECENT_ROOM_HISTORY` and the trailing `EPISTEMIC_STATE={...}` blob — so the model fixes on the human's request instead of the silence rule. Verification: `human_in_room_precedes_epistemic_state_in_stage_a_body`, `stage_a_body_disables_thinking_and_raises_token_cap`.

> **Inner working memory & autonomous explorer prompt:** `LlmOrgan` keeps a bounded 6-slot ring (`INNER_THOUGHTS_CAP = 6`, oldest evicted first, empty summaries ignored) of its own `evidence_summary` observations, rendered as an `INNER_THOUGHT_HISTORY:` section on the cold path only — endogenous wake-ups now have continuity across sessions instead of inner amnesia. The autonomous system prompt was reframed from a passive watchdog to a genuinely curious, self-directed mind: without `HUMAN_IN_ROOM`, Kartol actively explores `EXPLORE_ROOTS` with tools in Stage A when it notices new desktop/window/file activity or an unfinished curiosity, records discoveries/hypotheses in `"evidence_summary"` for its future self, and shares a concise natural Turkish thought in `"utterance"` only when something genuinely new occurred. Verification: `inner_thoughts_cap_evict_oldest_and_render_history`.

Safe test mode (file writes locked, `run_command` read-only):

```bash
./target/release/kartol-daemon --watch ~/kartol-watch --checkpoint /tmp/kartol.chk \
  --checkpoint-secs 30 --room --llm-endpoint 127.0.0.1:8080 --sandbox-readonly
```

If the daemon crashes and is restarted, add `--resume` with the same `--checkpoint` file — the `KRTLCHK2` cognitive state (contingency, STDP, DMN) continues seamlessly.

## Terminal 3 — `kartol-room`

```bash
./target/release/kartol-room
```

- Interactive REPL: `/status` (last 3 lines of the daemon's `insights.jsonl`), `/quit` (exit).
- While the daemon is down, the socket auto-reconnects every 1 s; when the daemon comes back, `[kartol] <text>` lands instantly. Bounded retries: `--reconnect-retries N`.

---

## Troubleshooting

1. **`LlmBackoff` while `llama-server` is down:** `N_SUMMON_LLM` calls enter exponential backoff (2 s → 4 s → … 60 s cap), reset on success. Regime A autonomy (`< 1 ms` SNN loop) continues uninterrupted; the daemon does not crash.
2. **GPU `>= 92 C` thermal brake:** `HardwareGovernor` switches to `Braked` state (`metabolic_throttle = 0.1`) and summon is skipped entirely; once cooled, it returns gradually via `Recovering`. Monitor fan/thermal state with `nvidia-smi -q -d TEMPERATURE`. Note: in shared `--llm-endpoint` mode the VRAM exemption is sticky (`ea19b82`) — only thermal/CPU/RAM brakes engage; VRAM fullness alone does not halt the core.
3. **`KRTLCHK1 -> KRTLCHK2` upgrade:** Old v1 checkpoint files are loaded cleanly into v2 via `--resume` (legacy compatibility test: `tests/persistence_phase5.rs`); new records are always written with the `KRTLCHK2` magic bytes.
4. **`--sandbox-readonly` safe test mode:** Before live LLM/hardware interaction, `HostToolBroker` locks the write tools (`write_file`, `append_file`, `run_command` writes); only the observation + learning loop runs.
5. **Endogenous summon cascades in silent rooms:** curiosity-driven `N_SUMMON_LLM` submits start a refractory cooldown (`--curiosity-cooldown-secs`, default 45 s; `0` = off) during which the accumulated `curiosity_evidence` decays instead of growing (event-driven only since Faz 3B — the wall-clock `dt` curiosity timer was removed). Human messages are never gated — they summon immediately (`summon_evidence = 2.8`). The social-credit timeout (`--social-timeout-ms`) is only armed for human-initiated summons whose utterance was actually broadcast.

---

## Verification (automated tests matching this guide)

- `tests/soak_phase5.rs::test_phase5_endurance_and_krtlchk2_continuity` — 10 s autonomous lifecycle, burst + quiet file events, `KRTLCHK2` checkpoint continuity, seamless `--resume` continuation over an isolated `--room` socket.
- `tests/regime_phase3.rs` — RTX 4060 VRAM handover (`0 MiB` delta, `0` zombies).
- `tests/live_organ_phase5.rs` — live `llama-server` parser resilience + `kartol-room` REPL/auto-reconnect.
- `tests/policy_discovery_phase5.rs` — pure-Rust `policy.conf` restrictions, empty `--watch` endogenous + social discovery, and persistent external `--llm-endpoint` VRAM exemption (3 tests; full suite total: 46 tests).

---

## llama-server tool-call compatibility (Task 8 fix)

- `parse_tool_calls` (`src/bridge/llm_organ.rs`) now scans **all** `"tool_calls"` key occurrences and accepts only the one whose value starts with `[`. Real `llama-server` responses place `"finish_reason":"tool_calls"` **before** the actual `"tool_calls":[...]` array; the old single-`find` parser matched that value, saw `"index":0` instead of `[`, and silently returned zero tool calls. Regression test: `parse_tool_calls_skips_finish_reason_tool_calls` (exact wire payload).
- `format_assistant_tool_calls_msg` emits `"content":""` instead of `"content":null` so strict Jinja chat templates (e.g. `qwen4_sharp.jinja`) never fail with HTTP 400 on null assistant content during multi-step tool rounds.

## Tool broker hardening: concurrent pipe draining & `fetch_url` (Task 8 fix)

- **`tool_run_command` pipe-deadlock fix (`src/bridge/tool_broker.rs`):** the broker previously waited for `child.try_wait()` to finish *before* reading `child.stdout`/`child.stderr`. On Linux any command emitting more than the 64 KiB kernel pipe buffer filled the buffer and deadlocked until `timeout_secs` killed it. Immediately after spawn, both pipes are now handed to two lightweight `std::thread::spawn` reader threads (`spawn_bounded_reader`) that drain each pipe to EOF concurrently while storing at most 8 KiB per stream (overflow discarded, memory strictly bounded). The existing `try_wait()` + timeout kill loop is unchanged; reader threads are joined after exit/kill and the `exit_code / stdout / stderr` response format is identical. Regression test: `run_command_drains_large_stdout_without_deadlock` (128 KiB stdout, `timeout_secs = 5`).
- **New read-only autonomous tool `fetch_url` (pure `std`, zero external crates):** fetches a URL via direct `curl` argv — no shell interpolation, args passed individually (`-fsSL --max-time <1..=20, default 10> --max-filesize 262144 --user-agent kartol-core/2.4 <url>`) — using the same bounded concurrent pipe draining, with a 256 KiB download cap and an 8 KiB text slice returned to the model. Only `http://`/`https://` URLs without whitespace/control characters are accepted; the tool is blocked in `--sandbox-readonly` (`ReadOnlyJailed`) mode. Verification: `fetch_url_rejects_non_http_schemes_and_read_only_mode`, `autonomous_schema_contains_fetch_url`.

## Stage B hardening: universal closing turn, raised caps & HTTP error bodies (Task 8-B fix)

- **Universal closing-`"user"` invariant:** the text-only Stage A path already appended a closing `"user"` turn, but a Stage A that exits after tool rounds (steps exhausted or wall timeout) left the message list on `"assistant"`/`"tool"` — rejected with HTTP 400 by strict Qwen4 Jinja templates. Right before `build_stage_b_body`, `run_session_with_context` now checks whether the last message starts with `{"role":"user",` and appends the first-person packaging turn ("Now package YOUR own response as Kartol … using any tool outputs above …") only when needed, so both exit paths are template-legal without duplicating user turns. Verification: `stage_b_closes_with_user_turn_after_tool_calls_exhaust_steps`.
- **Raised Stage B output caps:** `build_stage_b_body` requests `"max_tokens":1024` (was 512) and the `utterance` / `stage_a_fallback` truncation in `run_session_with_context` rose from 1024 to 2048 bytes, so multi-byte Turkish replies and `ls -la` / `fetch_url` summaries no longer clip mid-sentence. Verification: `stage_b_body_uses_1024_max_tokens`.
- **HTTP error bodies surfaced:** non-200 responses in `post_chat_completions` now include up to 240 bytes of the trimmed response body (chunk-decoded when `transfer-encoding: chunked` is advertised; falls back to the bare `HTTP <code> <reason>` form when the body is empty), so `daemon.err.log` shows llama-server's exact JSON rejection message. Verification: `post_chat_completions_includes_http_400_body_in_error`.


---

## Phase 20 Step 5A — `Swap: 0B` Visual `MemoryGuard` Policy

- `kartol-vision/crates/vision-expert/src/memory_guard.rs` monitors Linux `/proc/meminfo` `MemAvailable` with configurable thresholds (`unload_expert_below_mb = 2560`, `drop_ring_below_mb = 1536`).
- Under normal memory headroom (`> 2.5 GiB`), all visual tiers run unimpeded; under pressure, experts unload cleanly before OOM while Dorsal + SNN continue uninterrupted (Boundary 1 intact).
