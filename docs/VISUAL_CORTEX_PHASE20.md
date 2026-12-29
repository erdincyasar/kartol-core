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
  - `4 = AttentionRequest` (`20 B` payload): top-down saccade / `FovealEncode` / `EdgeMask` / `SemanticExpert` / `GazeShift` command from `kartol-core`.
  - `5 = HealthTelemetry` (`12 B` payload): adapter FPS, dropped frames, RSS MB, temperature, GPU duty cycle.
- **Transport (`VisionTransducer`):** Non-blocking `UnixDatagram` (Linux PC / Android Standalone) or `UdpSocket` (Tethered Wi-Fi/USB). Drains into a single `[u8; 512]` stack buffer with **latest-frame-wins** semantics (`sequence > last_seq`) and zero heap allocation.
