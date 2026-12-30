# KARTOL-CC v2.4 — Phase 20: `Kartol Visual Cortex v1` Architecture & Embodiment Guide

This document is the canonical reference for **Phase 20 (`Kartol Visual Cortex v1`)**: Kartol's hardware-independent biological visual perception, 3D geometry, unlabeled episodic visual memory, and robotic embodiment architecture.

> **Core Principle:** Kartol is the cognitive subject; external detectors and VLMs are optional experts invoked only on Kartol's own epistemic uncertainty. All `kartol-core` hot-loop paths remain **pure Rust (3 crates: `libc`, `rand`, `rand_chacha`)**, **zero-heap**, and **0 MB additional VRAM**.

---

## 1. Hardware-Independent Binary Protocol (`KOBS/1`) — Step 20-1A

Defined in `src/sensory/vision_protocol.rs` and consumed via `src/sensory/vision_transducer.rs`:

- **Envelope:** Fixed 32-byte little-endian header (`magic = "KOBS"`, `version = 1`, `msg_type`, `flags`, `payload_len`, IEEE `CRC32`, `sequence`, `timestamp_ns`), maximum datagram size `512` bytes.
- **Message Types:**
  - `1 = DorsalObservation` (`132 B` payload): `8×8` retino-topic saliency/time-surface/motion grid (`[u8; 64]`), `32` TTC/ToF proximity sectors, 6-DoF ego-motion Q15, gaze Q15, dominant proto-object ROI, luma mean, confidence, `frame_id`.
  - `2 = FovealEmbedding` (`416 B` payload): `384D INT8` quantized embedding (`DINOv2 ViT-S/14` / `RepViT`), per-vector scale, 3D position estimate, ROI, `frame_id`.
  - `3 = ExpertLabel` (`52 B` payload): `object_id`, `frame_id`, confidence, `provenance_expert` flag, UTF-8 label (`<= 32 B`).
  - `4 = AttentionRequest` (`20 B` legacy / `24 B` extended payload, both backward-compatible): top-down saccade / `FovealEncode` / `EdgeMask` / `SemanticExpert` / `GazeShift` command from `kartol-core`, extended with `expert_mask` (`YOLOX / DINOv2 / FACE_ID / VLM`), `modality_id` (`Vision / Audition / Touch`), and monotonic `request_id`.
  - `5 = HealthTelemetry` (`12 B` payload): adapter FPS, dropped frames, RSS MB, temperature, GPU duty cycle.
- **Transport (`VisionTransducer`):** Non-blocking bidirectional `UnixDatagram` (`vision.sock` ↔ `vision_ctrl.sock` auto-learned via `recv_from`, Linux PC / Android Standalone) or `UdpSocket` (Tethered Wi-Fi/USB). Drains into a single `[u8; 512]` stack buffer with **latest-frame-wins** semantics (`sequence > last_seq`) and zero heap allocation.

---

## 2. `REGION_VISUAL` (`384..512`), `VisualEventEncoder` & Daemon Wiring — Step 20-1B

- **Dedicated Visual Neuron Band (`src/arena/neuron_arena.rs`):** `REGION_VISUAL = 4` occupies `[384, 512)` (128 neurons), strictly disjoint from text/inotify (`0..64`), associative/DMN (`64..320`), homeostatic (`320..352`), and action (`352..384`).
  - `384..448`: 8×8 retino-topic dorsal saliency / time-surface / ego-compensated motion.
  - `448..480`: 32 TTC / ToF proximity sectors.
  - `480..512`: 6-DoF signed ego-motion, 2D signed gaze, proto-object ROI & luma summary.
- **Global Workspace Channel (`src/cognition/global_workspace.rs`):** `WorkspaceChannel::VisualPerception = 4` added without altering legacy `0..3` discriminants.
- **Attention Persistence & 8×8 IOR (`src/cognition/visual_event_encoder.rs`):** `VisualEventEncoder::maybe_emit_attention_request` suppresses single-frame flashes (`ATTENTION_SUSTAIN_FRAMES = 3`) and applies a zero-heap `[u8; 64]` 8×8 Inhibition-of-Return / habituation cooldown (~4 s at 15 FPS) so static scenes never cause request storms while novel regions respond immediately.
- **Single-Authority Resource Arbitration (`src/governor/mod.rs`):** `HardwareGovernor::evaluate_expert_budget` gates heavy sensory experts using `SafetyMachine`, `llm_busy`, `inflight_experts`, and `AttentionPriorityClass` (`SafetyOrNewHuman`, `NoveltyOrLatentSurprise`, `RoutineRefresh`) without touching serotonin (Boundary 1). Routine and latent-surprise requests defer while Qwen4 is busy (`llm_busy == true`) and dispatch as soon as the turn completes.
- **Privacy Lock, Checkpoint Compatibility & Calibrated Telemetry (`src/bin/kartol-daemon.rs`):** `--vision-sock <PATH>` defaults to `None` (OFF). When enabled on a legacy 384-neuron `KRTLCHK6` checkpoint, `ensure_visual_neuron_band` deterministically spawns `384..512` with sparse projections into `80..320` without altering any legacy weights. `LIVE_VISUAL_CORTEX(...)` reports calibrated light bands (`very_dark/dim/optimal/bright/overexposed`), percentage confidence, and naturally learned Hebbian identities.

---

## 3. Portable Capture Layer (`kartol-vision`: `vision-contract` & `vision-linux`) — Step 20-2A

- **Zero-FFmpeg / Zero-OpenCV Linux V4L2 (`vision-linux/src/capture_v4l2.rs`):** Negotiates `NV12` first, falling back cleanly to native `YUYV` (`640×480` on `ACER HD User Facing`), using `V4L2_MEMORY_MMAP` (`4` buffers) and exponential backoff on `EBUSY`.
- **Zero-RGB Hot Path (`vision-linux/src/yuv_ring.rs`):** Pre-allocated 4-slot YUV Ring Buffer (`~2.5 MiB`) extracts `160×120` 8-bit luma directly via stride reads and computes integer Laplacian variance (`sharpness.rs`). YUV→RGB conversion happens only on demand for the sharpest ROI crop within `max_age_ns`.

---

## 4. Biological Dorsal Fast Path (`vision-dorsal`) — Step 20-2B

- **Log-Luminance Exponential Time-Surface (`time_surface.rs`):** Pre-allocated `[f32; 256]` log LUT, CPC+SNN adaptive low-light threshold (`global_luma_mean < 45`), global mean-log-delta cancellation (suppresses illumination steps in Experiment 6), and `τ = 60 ms` ON/OFF time-surface pooled into 8×8 cells.
- **V2 Border-Ownership Proto-Object Grouper (`proto_object.rs`):** Weber-contrast normalized 4-orientation edge energy with slow stationary background EMA (`α = 0.001`), keeping stationary objects visible without any detector (Experiment 8).
- **Detector-Off Verification (`tests/phase20_dorsal.rs` & `vision-dorsal`):** Experiments 1, 2, 6, 8, and 10 verified end-to-end with zero detector/VLM.

---

## 5. Pure-Rust 3D VIO & 4-Stage Parallax Separation (`vision-vio`) — Step 20-3A

- **MIT-Compatible 3D Geometry:** Pure-Rust `vision-vio` (zero GPL-3.0 SLAM dependencies) implements the 4-stage static-parallax vs. dynamic-object filter:
  1. Row-wise rolling-shutter gyro compensation `R_i = R_imu(t_0 + t_d + (y_i/H) t_r)`.
  2. Pure rotation guard (`||t|| < t_min`) via `H_R = K R K^-1`.
  3. Translation regime Sampson epipolar distance (`E = [t]_× R`, `F = K^-T E K^-1`).
  4. Metric-scale 3D reprojection (`MetricDepthAligner`: `Z_hat = a * d_inv + b` aligned via VIO/ToF/encoders) catching objects approaching directly along the epipolar line and populating `ttc_tof_sectors_q8` (neurons `448..480`).

---

## 6. Ventral Latent World Model, Multi-Prototype `VisualMemoryHnsw` & `KVIS0001` — Step 20-4A

- **`VisualLatentPredictor` (`src/cognition/visual_latent.rs`):** Pre-allocated zero-heap `384 -> 128 -> 384` + 8D ego-motion/gaze predictor computing cosine latent prediction error `e_latent = 1 - cos(z_actual, z_hat)` with PCL iSTDP surprise suppression.
- **`VisualMemoryHnsw` & Natural Hebbian Identity Binding (`src/cognition/visual_memory.rs`):** Pure-Rust `384D INT8` multi-prototype episodic visual memory (up to 4 view/lighting prototypes per `ProtoObjectId`), enabling unlabeled object permanence and next-day recall (`DEFAULT_RECALL_THRESHOLD = 0.82`). `CrossModalIdentityBinder` naturally binds recurring single-person visual clusters to conversational peers via Cross-Situational Hebbian co-occurrence (no explicit registration commands; ignores ambiguous multi-person scenes). Optional expert labels carry `provenance_expert = true` without granting self-reward.
- **`KVIS0001` Sidecar & Identity Persistence (`src/persistence/visual_checkpoint.rs`):** Atomic `temp + rename` persistence (`visual_memory.kvis` with FNV-1a 64-bit checksum + `visual_identities.tsv`), automatically loaded on startup and saved periodically and on graceful shutdown; completely decoupled from `KRTLCHK1..6`.

---

## 7. Event-Triggered Foveal & Face Identity Worker (`vision-runtime` & `vision-foveal`) — Step 20-4B

- **High-Quality CPU ONNX Stack (`vision-runtime/src/dinov2_sface.rs`):** Shared process-wide `ort` singleton (`0 MB VRAM`, `2` threads, `nice +10`) combining **DINOv2 ViT-S/14** (Apache-2.0, 83 MB, 384D) with **YuNet** (MIT/Apache-2.0, 228 KB) + **SFace** (Apache-2.0, 37 MB, 128D face identity) — selectively invoked via `AttentionRequest::expert_mask`. Includes ViT quantization cosine gate (`>= 0.98`) and SD845 `MNN OpenCL` / `NCNN Vulkan` FFI bindings.
- **Latest-Request-Wins Foveal Worker (`vision-foveal/src/foveal_worker.rs`):** Single-slot `Mutex<Option<FovealJob>> + Condvar` worker sleeps at `0% CPU` on static scenes and overwrites any unstarted stale job so old frames are never processed; outputs L2-normalized `384D INT8` `FovealEmbeddingPayload` over `KOBS/1`.
- **Async Class-Agnostic Segmentation (`edgetam_async.rs`):** `EdgeTAM` (Apache-2.0) runs strictly asynchronously on `Novel` objects or grasp-contour requests.

---

## 8. Event-Triggered Semantic Expert Gateway & `Swap: 0B` `MemoryGuard` — Step 20-5A

- **Permissive Expert Tier (`vision-expert`):** Strictly event-triggered **YOLOX-S** (Apache-2.0, 35 MB, 40.5 mAP, 2 threads, 0 MB VRAM, 0 disk snapshots, 0 automatic Qwen calls) / `NanoDet-Plus` / `DEIM-D-FINE-N` with region-based IOR + short `1.5 s` same-region cooldown, plus optional PC-only VLM fallback. Live steady-state measurement: `~1.0% CPU` at `15.1 FPS` Dorsal with all 4 ONNX models resident (`~392 MB RSS`, `0%` idle expert CPU).
- **Configurable `Swap: 0B` `MemoryGuard`:** Samples `/proc/meminfo` `MemAvailable`; `< 2.5 GiB` unloads experts, `< 1.5 GiB` switches to dorsal-only; never touches `serotonin` (Boundary 1) and never restricts Kartol under normal free RAM.
- **Wireheading Lock (`kartol-daemon.rs`):** `ExpertLabel` packets attach `provenance_expert = true` metadata to `VisualMemoryHnsw` without granting self-reward or raising `SelfModel` confidence.

---

## 9. Android SD845 Embodiment & ESP32-S3 Spinal Cord — Step 20-5B

- **`vision-android` & `native/android-ndk/camera_bridge.cpp`:** CameraX `YUV_420_888` `planes[0]` Y-plane extraction respecting `rowStride`/`pixelStride`, `ThermalGuard` (`> 43°C` step-down, `> 47°C` critical pause, `<= 25%` GPU duty), and 3-second Tethered↔Standalone failover (`ModeSwitcher`) using the exact same `kartol-core` binary.
- **`vision-body-esp32`:** Fixed 20-byte CRC16 motor/servo frame, deterministic `450 ms` watchdog emergency stop, cliff ToF halt, and front `VL53L0X` ToF safety (`< 150 mm` normal, `< 60 mm` at `<= 0.15` speed in `GRASP_APPROACH`).

---

## 10. `KCC-GATE-3` Visual Cortex Acceptance Suite — Step 20-5C

- **Integration Suite (`tests/phase20_visual_cortex.rs`):** Verifies detector-off Experiments 1–10, `KOBS/1` roundtrip, `REGION_VISUAL` disjoint neuron band, next-day unlabeled object recall (`Recall@1 = 1.0 >= 0.90`) across `KVIS0001` cold restart, latent predictor adaptation & surprise spike, and `provenance_expert` wireheading resistance.
- **Automated Gate (`tools/eval/kcc_gate_3_vision.py`):** 12 mandatory zero-tolerance checks (`12/12 PASS`, exit `0`, `0 MB VRAM`, `0` GPL/AGPL license violations).
