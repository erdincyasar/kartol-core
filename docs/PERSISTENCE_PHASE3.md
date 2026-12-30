# KARTOL-CC v2.4 — Phase 3 (Part 1) Atomic Persistence & Crash Recovery

This document specifies the pure-Rust binary checkpointing subsystem (`src/persistence/checkpoint.rs`) and its integration with `kartol-daemon` (`commit 318eaa3`, **13/13 tests PASS**).

---

## 1. Wire Format (`KRTLCHK1`, Little-Endian)

No external serialization crates are used. Every multi-byte integer and IEEE-754 float is encoded in little-endian order.

### 1.1 Header (`36 bytes`)
| Offset | Size | Field | Description |
|---|---|---|---|
| `0` | `8 B` | `magic` | Fixed magic bytes `b"KRTLCHK1"` (`CHECKPOINT_MAGIC`) |
| `8` | `4 B` | `version` | Format version `u32 = 1` (`CHECKPOINT_VERSION`) |
| `12` | `8 B` | `t_us` | Monotonic simulation timestamp in microseconds (`u64`) |
| `20` | `8 B` | `payload_len` | Exact payload byte length (`u64`) |
| `28` | `8 B` | `checksum` | 64-bit FNV-1a checksum computed over the raw payload bytes |

### 1.2 Payload Sections
1. **`NeuronArena`:** `NEURON_CAPACITY`, `partition_size`, 3 bitsets (`active_mask`, `mature_mask`, `pacemaker_mask`), 7 `f32` SoA arrays (`v`, `theta`, `s_trace`, `x_resource`, `sigma_est`, `pre_trace`, `post_trace`), `t_last`, `t_spike`, `region_id`, `spike_count`. On load, `rebuild_free_list_and_count()` reconstructs the free-list and `active_count` directly from `active_mask` with zero heap allocation.
2. **`SynapseSlabAllocator`:** `capacity`, `sources`, `targets`, `weights`, `eligibility`, `metaplasticity`, `delays_us`, `alive`. On load, `rebuild_free_slots_and_count()` reconstructs `free_slots` and `alive_count`.
3. **`NeuromodulatorBus`:** `dopamine`, `noradrenaline`, `acetylcholine`, `serotonin`, Hawkes parameters/accumulator (`hawkes_base`, `hawkes_alpha`, `hawkes_beta`, `hawkes_lambda`, `accum`, `last_event_us`), and Welford surprise statistics (`s_count`, `s_mean`, `s_m2`).
4. **`EpisodicBuffer`:** Logical entry count `len` followed by `len` `EpisodicTrace` records (`t_us`, `nodes[8]`, `n_nodes`, `reward`) in oldest-to-newest order.

---

## 2. Atomic Write & Crash-Recovery Guarantees

- **Write Protocol (`save_checkpoint_atomic`):**
  1. Serialize payload and compute 64-bit FNV-1a checksum.
  2. Write header + payload to `<path>.tmp`.
  3. Call `File::sync_all()` to flush data and metadata to durable storage.
  4. Atomically `std::fs::rename("<path>.tmp", "<path>")` over the target path.
  5. If power loss or crash occurs mid-write, the previous `<path>` remains intact.
- **Validation-Before-Mutation (`load_checkpoint`):**
  - Verifies `magic`, `version`, `payload_len`, and `fnv1a_64(payload) == checksum` **before** mutating any field of `arena`, `slabs`, `bus`, or `dmn`.
  - Returns typed `CheckpointError` (`Io`, `InvalidMagic`, `UnsupportedVersion`, `Truncated`, `ChecksumMismatch`, `CapacityMismatch`) without panicking.

---

## 3. Daemon Integration & Quiet-Period Consolidation

- **`--checkpoint <PATH>`** & **`--checkpoint-secs <u64>`** (default `60` s): Periodically saves checkpoints on the cold path and always writes a final atomic checkpoint on graceful shutdown (`SIGINT`/`SIGTERM` or `--duration-secs`).
- **`--resume`:** Restores core state from `--checkpoint <PATH>` on startup and continues `t_us` monotonically (warns and starts fresh if the file does not exist; exits non-zero if corrupted).
- **Quiet-Period Weight Balance:** After 2 consecutive report windows with zero new `inotify` events, `kartol-daemon` triggers `apply_multiplicative_scaling(&arena, &mut slabs, 16.0)` to prevent upward weight drift during silent periods while preserving burst `N_EXPLORE` responsiveness.

---

## 4. Verified Phase 3.1 Test Results (`tests/persistence_phase3.rs`)

| Test | Verification | Observed Result | Verdict |
|---|---|---|---|
| `test_checkpoint_roundtrip_and_corruption_guard` | Atomic save (no `.tmp` left), full state roundtrip, `< 1000 ms` load gate, 1-byte flip rejection | Load time: **`58 ms`**; exact field equality; 1-byte flip returns `CheckpointError::ChecksumMismatch` with target arena untouched | **PASS** |
| `test_daemon_checkpoint_and_resume_lifecycle` | 2 s run with `--checkpoint` + 10 file events $\rightarrow$ 2 s `--resume` run | `run1 last_t_ms = 1502` $\rightarrow$ `run2 first_t_ms = 2502`; exit `0`; healthy `firing_hz` | **PASS** |

---

## 5. Phase 3.2 Extension: Offline GPU Worker, Dynamic NVML & Regime A $\leftrightarrow$ B Handoff (`commit d5f8ce0`)

- **Checkpoint-Backed Offline Worker (`src/bin/kartol-gpu-worker.rs`):** Accepts `--checkpoint <PATH>` to load a `KRTLCHK1` snapshot, run batch `apply_multiplicative_scaling` + `prune_weak_synapses(0.05)`, and atomically save it back via `save_checkpoint_atomic`.
- **Dynamic NVML (`src/sensory/nvml_observer.rs`):** Loads `libnvidia-ml.so.1` via `libc::dlopen`/`dlsym` (zero external crates, zero heap in `sample()`, graceful `None` fallback). Feeds `HardwareGovernor::update_gpu` (`>= 85 C` Warning, `>= 92 C` Braked) and `can_enter_regime_b(min_free_vram_bytes)` without touching `serotonin`. With `regime_b_sticky` set (daemon shares `--llm-endpoint`), the ~7.5 GB Regime B VRAM exemption stays open for the whole run (`ea19b82`).
- **Regime Manager (`src/regime/mod.rs`):** Enforces deterministic `SIGTERM` + `wait()` (fallback `SIGKILL` + `wait()`) on `kartol-gpu-worker` before admitting Regime B.
- **Verified RTX 4060 Hardware Results (`tests/regime_phase3.rs`, 15/15 PASS):**
  - Live NVML: `total = 8188 MiB`, `used = 382 MiB`, `free = 7805 MiB`, `temp = 36 C`.
  - 50 consecutive Regime A (`--probe-cuda` 32 MiB VRAM) $\leftrightarrow$ B handovers: `after_5 = 7805 MiB`, `after_50 = 7805 MiB`, **`delta = 0 MiB`**, 0 zombie processes.

## Phase 5 (In Progress): KRTLCHK2 Cognitive Codec
`ContingencyTracker` ve `SensoryLexicon` için saf Rust little-endian ikili codec (`encode_binary` / `decode_binary`) eklendi; dış crate yok, sıcak yollar (zero-heap) değişmedi. Birim testler (`cognition::contingency::tests`: roundtrip + truncated-buffer) 2/2 PASS.
`FeatureChunker`, `RuleTable`, `SynapticTagRing` (epistemic bridge) ve `ActionSelection` (D1/D2 bağlamsal matrisler) için aynı little-endian ikili codec'ler eklendi; `select` matematiği ve sıcak döngü değişmedi. Roundtrip + truncated-buffer testleri PASS.

## Phase 5 (Tamamlandı): KRTLCHK2 Atomik Checkpoint v2 Formatı

- **Format (`KRTLCHK2`, version 2):** 36 baytlık başlık (`CHECKPOINT_MAGIC_V2 = b"KRTLCHK2"`, `CHECKPOINT_VERSION_V2 = 2`, `t_us`, `payload_len`, `fnv1a_64(payload)`) + payload: mevcut v1 çekirdek payload'ı (NeuronArena, SynapseSlabAllocator, NeuromodulatorBus, EpisodicBuffer) + sırasıyla `contingency`, `lexicon`, `chunker`, `rules`, `tags`, `action_selection` `encode_binary` çıktıları. `SynapticTagRing::decode_binary`, `n_synapses <= MAX_TAG_SYNAPSES` sınır denetimi uygular (`truncated` hatası ile olası bozuk payload paniklerini engeller). Yazma yolu aynı: `<path>.tmp` + `sync_all()` + atomik `rename()`.
- **API:** `save_checkpoint_v2_atomic(path, t_us, arena, slabs, bus, dmn, CognitiveStateRef)` ve `load_checkpoint_v2(path, arena, slabs, bus, dmn, CognitiveStateMut)`. v2 yüklemesinde 6 bilişsel yapı önce geçici değişkenlere çözülür; hepsi hatasız çözülüp `cursor == payload.len()` olunca hedef struct'lara atanır. Bozuk checksum / kırpılmış veri / geçersiz magic durumunda hedef struct'lara hiç dokunulmaz.
- **Geriye dönük uyumluluk:** `load_checkpoint_v2`, `KRTLCHK1` (version 1) dosyaları kabul eder: çekirdek durum yüklenir, `cog` alanlarına dokunulmadan `Ok(t_us)` döner.
- **Doğrulanmış test sonuçları (`tests/persistence_phase5.rs`, 4/4 PASS):**
  - `test_krtlchk2_roundtrip_and_speed`: çekirdek + 6 bilişsel yapı roundtrip'i (`.tmp` kalmadı), ölçülen yükleme süresi **`43–45 ms`** (< 1000 ms eşiği).
  - `test_krtlchk2_corruption_guard`: payload'da 1 bayt flip → `CheckpointError::ChecksumMismatch`, hedefler bozulmadı.
  - `test_krtlchk2_loads_legacy_v1_cleanly`: `save_checkpoint_atomic` (KRTLCHK1) dosyası `load_checkpoint_v2` ile temiz yüklendi, `cog` default kaldı.
  - `test_daemon_krtlchk2_resume_preserves_cognition`: daemon `--checkpoint` ile 2 sn çalıştı → dosya ilk 8 baytı `KRTLCHK2`; `load_checkpoint_v2` (2048 slab kapasitesi) ile `SensoryLexicon`'da sıfırdan farklı kayıt doğrulandı; `--resume` çalıştırması exit `0` ve `t_ms` monoton devam (`run1 son = 1500` → `run2 ilk = 2501`).

### Adım 4 (Tamamlandı): `kartol-daemon` `--checkpoint` / `--resume` KRTLCHK2 Bağlantısı

- `src/bin/kartol-daemon.rs` periyodik kayıt (`--checkpoint-secs`), kapanış kaydı ve `--resume` yüklemesi artık `save_checkpoint_v2_atomic` / `load_checkpoint_v2` kullanıyor; 6 Faz 4 bilişsel yapısı (`ContingencyTracker`, `SensoryLexicon`, `FeatureChunker`, `RuleTable`, `SynapticTagRing`, `ActionSelection`) `CognitiveStateRef` / `CognitiveStateMut` ile bağlanıyor.
- Bilişsel yapı tanımları `--resume` bloğunun üstüne taşındı; dosya yoksa uyarı + temiz başlama, bozuksa non-zero çıkış davranışı aynen korundu. Kayıt her zamanki gibi soğuk yolda; sıcak döngüye heap tahsisi eklenmedi.
- **Task 2 (checkpoint amnesia giderildi):** `EpistemicPredictionEngine` artık kendi kopya `RuleTable`'ını taşımıyor; tüm metodları (`observe_transition`, `step`, `uncertainty_for`, `best_match`) çağıranın tek yetkili `RuleTable`'ı üzerinde çalışıyor. Böylece `--resume` ile KRTLCHK2'den yüklenen `RuleTable` kuralları `EpistemicPredictionEngine` tarafından yeniden öğrenme gerekmeden anında görünür (restart'lar arası kalıcı).

## Phase 5 (Tamamlandı): LLM Organ Parser Dayanıklılığı ve Regime B Backoff

- **`sanitize_llm_json_payload` (`src/bridge/llm_organ.rs`, `3998f52` + `<think>` düzeltmesi):** Ham LLM çıktısından `<think>...</think>` bloklarını (içlerinde süslü parantez geçse bile), ```json çitlerini ve prosa metnini temizleyip yalnızca `{`..`}` JSON dilimini döndürür; panic yok, bozuk girdide `None`/hata yolu. `tests/live_organ_phase5.rs` 6/6 PASS (sanitizer, HTTP 503 no-panic, malformed JSON + `<think>` leak, `kartol-room` interactive/status, `kartol-room` reconnect resend, daemon offline backoff).
- **`LlmBackoff` + `Braked` guard (`src/regime/mod.rs`, `64bf0ec`):** Her `N_SUMMON_LLM` çağrısını üstel backoff ile kapılar (2 s → 4 s → … 60 s tavan, başarıda sıfırlanır); `HardwareGovernor` `Braked` (termal/RAM) iken summon tamamen atlanır. Regime A otonomisi `< 1 ms` sıcak döngüde kesintisiz.

## Phase 14 (Tamamlandı): KRTLCHK3 Tam Kendi-Model Sürekliliği

- **Format (`KRTLCHK3`, version 3):** `CHECKPOINT_MAGIC_V3 = b"KRTLCHK3"`, `CHECKPOINT_VERSION_V3 = 3`. Payload: birebir v2 payload'ı (çekirdek + 6 Faz 4 bilişsel yapı) + sırasıyla `MetacognitiveMonitor` (iç içe `AgentCapabilityModel` dahil, 40 baytlık little-endian codec), `AstrocyteGate` (astrocyte trace'leri + `tau_astro_ms`) ve `EpistemicPredictionEngine` `encode_binary` çıktıları. Yeni codec'ler: `AgentCapabilityModel::encode_binary/decode_binary`, `MetacognitiveMonitor::encode_binary/decode_binary`, `AstrocyteGate::encode_binary/decode_binary` (+ `pub fn astrocyte_trace(&self, neuron) -> f32`), `EpistemicPredictionEngine::encode_binary/decode_binary`. Yazma yolu aynı: `<path>.tmp` + `sync_all()` + atomik `rename()`, FNV-1a checksum tüm payload üzerinde.
- **API:** `save_checkpoint_v3_atomic(path, t_us, arena, slabs, bus, dmn, ExtendedCognitiveRef)` ve `load_checkpoint_v3(path, arena, slabs, bus, dmn, ExtendedCognitiveMut)`. `ExtendedCognitiveRef<'a>` / `ExtendedCognitiveMut<'a>` `{cog, metacog, astro, epistemic_engine}` alanlarıyla v2'nin `CognitiveStateRef/Mut`'ını genişletir.
- **Çift yönlü geriye dönük uyumluluk:** `load_checkpoint_v3`, `KRTLCHK1`/`KRTLCHK2` dosyalarını kabul eder (çekirdek + v2 bilişsel yapılar yüklenir, genişletme alanları default kalır); `load_checkpoint_v2` ise v3 dosyalarını kabul eder (tam checksum doğrulanır, yalnızca v2 öneki çözülür, fazladan uzantı baytları yok sayılır). Extension dosyaları değişmez.
- **Daemon bağlantısı:** `kartol-daemon` periyodik/kapanış kayıtları ve `--resume` artık `save_checkpoint_v3_atomic` / `load_checkpoint_v3` kullanıyor; `--resume` sonrası `MetacognitiveMonitor` kalibrasyonu (ECE/Brier/action-outcome EMA), astrocyte trace'leri ve epistemic beklentileri kesintisiz devam ediyor — precision weighting restart'lardan etkilenmiyor.
- **Doğrulanmış test:** `krtlchk3_persists_metacognition_astrocytes_and_stays_v2_compatible` (`src/persistence/checkpoint.rs`).

## Phase 15 (Tamamlandı): KRTLCHK4 Tam Organizma Sürekliliği
- **Format (`KRTLCHK4`, version 4):** v3 payload'ının üzerine `DaemonContinuityState` (`young_neurons: [(u32, u64); 8]`, `young_count`, `epistemic_bootstrapped`, `last_endogenous_summon_us`, `curiosity_evidence`) ve opsiyonel `SequencePredictionOrgan` runtime durumu (`u8` bayrak + `RUNTIME_STATE_BYTES`, `URCN1` ağırlık dosyalarından tamamen ayrı) eklenir. `AstrocyteGate` artık `65_536` nöron kapasitesiyle (`NEURON_CAPACITY`) kaydedilir ve eski `512` nöronlu v3 dosyalarını da geriye dönük çözer.
- **Tam geriye dönük uyumluluk:** `load_checkpoint_v4`, `KRTLCHK1`/`KRTLCHK2`/`KRTLCHK3`/`KRTLCHK4` dosyalarını kabul eder; `load_checkpoint_v2` ve `load_checkpoint_v3` de `KRTLCHK4` dosyalarını tam FNV-1a checksum doğrulamasıyla okur. `kartol-daemon` ve `kartol-train` artık `KRTLCHK4` kullanır.
- **Doğrulanmış test:** `krtlchk4_persists_neurogenesis_queue_curiosity_cooldown_and_urchin_state` (`src/persistence/checkpoint.rs`), `tests/persistence_phase5.rs`, `tests/soak_phase5.rs`.

## Phase 16 Step 1B (Tamamlandı): KRTLCHK5 Bütünlük Uzantısı
- **Format (`KRTLCHK5`, version 5):** v4 payload'ının sonuna sabit boyutlu **666 baytlık** bütünlük uzantısı (`V5_EXT_BYTES`) eklenir:
  1. `FeatureChunker.generation` (`[u16; 128]`, 256 B) + `evicted_count` (`u64`, 8 B)
  2. `RuleTable` provenance uzantısı (`encode_provenance_ext`: 128 kural × (`replay_support: u16` + `provenance: u8`) = 384 B)
  3. İki özellik-zinciri referansı (`last_promoted_feat`, `prev2_promoted_feat`: her biri sabit 5 B = `tag: u8` + `id: u16` + `gen: u16`; resume'da `chunker.generation_of(id)` ile doğrulanır, bayat referanslar `None` yapılır)
  4. `urchin_fingerprint: u64` (8 B; `SequencePredictionOrgan::model_fingerprint()`, FNV-1a over `URCN1` magic + dims + hyperparams + weights). Uyuşmazlıkta yalnızca URCHIN runtime state sıfır bırakılır ve `urchin_fingerprint_mismatch = true` işaretlenir; `RuleTable`/`EpisodicBuffer` korunur.
- **Tam geriye dönük uyumluluk & hata atomikliği:** `load_checkpoint_v5` tüm `KRTLCHK1`..`KRTLCHK5` dosyalarını okur; `load_checkpoint_v2`/`v3`/`v4` de `KRTLCHK5` dosyalarını tam FNV-1a checksum ve `V5_EXT_BYTES` uzunluk doğrulamasıyla kabul eder. Hata durumunda hiçbir hedef yapı veya `V5ResumeTargets` mutasyona uğramaz. `kartol-daemon` ve `kartol-train` artık `KRTLCHK5` kullanır.
- **Doğrulanmış test:** `krtlchk5_persists_generations_provenance_feature_chain_and_urchin_fingerprint` (`src/persistence/checkpoint.rs`), `tests/persistence_phase5.rs`, `tests/soak_phase5.rs`.

## Phase 16 Step 2B (Tamamlandı): Oto-biyografik Bellek Sidecar'ı
- **Format:** `KRTLCHK5` checkpoint ikili formatı DEĞİŞTİRİLMEDİ. `LlmOrgan`'ın `recent_turns` (son 6 tur) ve `inner_thoughts` (son 6 düşünce) kaydı, checkpoint yolunun yanına `<checkpoint_path>.memory` adlı satır-bazlı UTF-8 sidecar dosyasında yazılır: `T\t<rol>\t<metin>` ve `I\t<düşünce>`; alan içindeki `\`, `\n`, `\r`, `\t` karakterleri kaçışlanır.
- **Atomiklik & soğuk yol:** Yazma `<path>.tmp` + `sync_all` + `rename` ile atomiktir ve YALNIZCA soğuk yollarda çalışır (periyodik checkpoint kaydında fire-and-forget, son kapanışta ≤2 sn ack'li senkron kayıt, `--resume` açılışında yükleme); SNN sıcak döngüsünde sıfır ayrılma.
- **Hata toleransı:** Sidecar yoksa veya bozuksa daemon uyarı verir ve boş bellekle sorunsuz devam eder; açılışı asla engellemez.
- **Doğrulanmış test:** `sidecar_roundtrip_reloads_turns_and_thoughts`, `sidecar_missing_file_loads_empty_history_without_error`, `sidecar_corrupt_bytes_warn_and_reset_instead_of_panicking`, `sidecar_skips_malformed_and_unknown_lines`, `sidecar_field_escape_roundtrip_preserves_separators` (`src/bridge/llm_organ.rs`).

## Phase 17 Step 3B (Tamamlandı): `KRTLCHK4/5` İçinde `URCN2` (256 Nöron) Çalışma Durumu Desteği
- **Geriye dönük uyumlu etiket genişletmesi:** `KRTLCHK4` ve `KRTLCHK5` ikili sihirleri (`magic`) ve `V5_EXT_BYTES` (666 B) boyutu DEĞİŞTİRİLMEDİ. URCHIN varlık baytı genişletildi:
  - `0`: URCHIN çalışma durumu yok.
  - `1`: 128-nöronlu `URCN1` çalışma durumu (`SequencePredictionOrgan::RUNTIME_STATE_BYTES`) — mevcut tüm `KRTLCHK4`/`KRTLCHK5` dosyalarıyla bit-birebir uyumlu.
  - `2`: 256-nöronlu `URCN2` çalışma durumu (`SequencePredictionOrgan::RUNTIME_STATE_BYTES_V2`).
- **Uyuşmazlık koruması:** Resume sırasında takılı organın nöron sayısı (`128` vs `256`) kayıtlı etiketle veya `urchin_fingerprint` ile uyuşmazsa çalışma durumu **çözülmez**, organ temiz sıfır durumunda bırakılır, `V5ResumeTargets.urchin_fingerprint_mismatch = true` işaretlenir ve bilişsel yapılar (`RuleTable`/`EpisodicBuffer`) bozulmadan korunur.
- **Doğrulanmış test:** `krtlchk5_persists_urcn2_256_runtime_state_and_detects_neuron_mismatch` (`src/persistence/checkpoint.rs`), `tests/persistence_phase5.rs`.

## Phase 18 Step 3A (Tamamlandı): Sinaps Kapasitesi Uyumluluğu

`DEFAULT_SYNAPSE_CAPACITY` Phase 18 Step 3A ile `16_384` → `1_048_576`'a yükseltildi. `KRTLCHK1..5` checkpoint'lerinde slab verisi artık **değişmez binary layout** ile yazılmaya devam eder; uyumluluk yükleyicide `saved_slab_cap` üzerinden sağlanır:

- **Kabul kuralı:** `saved_slab_cap <= slabs.capacity` olan tüm checkpoint'ler yüklenir. Prefixed (`[..saved_slab_cap]`) alanlar checkpoint'ten geri yüklenir, kuyruk yuvalar (`saved_slab_cap..capacity`) için `alive`, `weights`, `eligibility`, `metaplasticity`, `delays_us` ve `last_elig_us` sıfırlanır, ardından `rebuild_free_slots_and_count()` çağrılır. Yalnızca `saved_slab_cap > slabs.capacity` durumunda `CheckpointError::CapacityMismatch` döner.
- **DMN uzunluk ofseti:** `dmn_len_off` artık kaydedilmiş `saved_slab_cap` üzerinden hesaplanır, böylece eski kapasiteli dosyaların uzunluk alanları doğru konumlanır.
- **`last_elig_us`:** Lazy eligibility decay için yalnızca çalışma zamanı durumudur; `KRTLCHK1..5` binary layout'una **dâhil değildir** ve checkpoint'e yazılmaz/muhafaza edilmez. Yüklenen slablarda `last_elig_us` sıfırlanır (ilk erişimde doğal decay ile hesaplanır).
- **Doğrulanmış test:** `legacy_16384_krtlchk5_loads_into_1048576_slabs` (`src/persistence/checkpoint.rs`) — 16_384 kapasiteli eski checkpoint, 1_048_576 kapasiteli yeni slab'a sorunsuz yüklenir (prefixed değerler korunur, kuyruk sıfırlanır, serbest liste yeniden kurulur); 4_096 kapasiteli daha dar bir slab'a yüklenmesi `CapacityMismatch` ile reddedilir.

## Phase 18 Step 6A (Tamamlandı): `KRTLCHK6` — Faz 18 Özne Durumu (WorldModel + SelfModel)
- **Format (`KRTLCHK6`, version 6):** v5 payload'ının sonuna sabit boyutlu Faz 18 özne uzantısı eklenir: `u64 wm_len` + WorldModel binary + `u64 sm_len` + SelfModel binary. Yükleyici/kaydedici tarafında `Phase18SubjectMut<'_>` / `Phase18SubjectRef<'_>` sarmalayıcıları bağlanır. `CHECKPOINT_MAGIC_V6 = b"KRTLCHK6"`, `CHECKPOINT_VERSION_V6 = 6`.
- **Tam geriye dönük uyumluluk & hata atomikliği:** `load_checkpoint_v6` tüm `KRTLCHK1..KRTLCHK6` dosyalarını okur; eski dosyalarda WorldModel/SelfModel taze varsayılanlarda kalır. `load_checkpoint_v2`/`v3`/`v4`/`v5` de `KRTLCHK6` dosyalarını tam FNV-1a checksum doğrulamasıyla kabul eder (Faz 18 kuyruğu yok sayılır). Yazma aynı `.tmp` + `sync_all` + `rename` atomik yolunu kullanır (`save_checkpoint_v6_atomic`); `kartol-daemon` artık `KRTLCHK6` yazar.
- **Doğrulanmış test:** `krtlchk6_roundtrips_world_and_self_model_and_reads_v5` (`src/persistence/checkpoint.rs`), `tests/persistence_phase5.rs`, `tests/soak_phase5.rs` (sihirli bayt assert'leri `KRTLCHK6`'ya güncellendi).


---

## Phase 20 Step 4A — `KVIS0001` Visual Episodic Memory Sidecar

- `src/persistence/visual_checkpoint.rs` persists `VisualMemoryHnsw` (`384D INT8` multi-prototype `ProtoObjectId` records) in a separate atomic `KVIS0001` sidecar file (`visual_memory.kvis`, protected by an FNV-1a 64-bit checksum), alongside `visual_identities.tsv` for naturally learned `CrossModalIdentityBinder` Hebbian peer links. Both auto-load on startup and save atomically on periodic checkpoints and graceful shutdown.
- `KRTLCHK1..6` binary layout is unchanged; missing or corrupted `KVIS0001` sidecars never corrupt or block loading core SNN checkpoints.
