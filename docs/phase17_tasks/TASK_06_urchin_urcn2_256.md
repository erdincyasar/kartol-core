# TASK 06 — URCHIN `URCN2` (256 Nöron), Olay-Akışlı Eğitim ve `< 0.5 ms/token` Bütçesi

## 1. Görev Özeti ve Tek Hedef
Mevcut 128 nöronlu **`URCN1`** ağırlık formatı ve **`KRTLCHK1..5`** checkpoint geriye dönük uyumluluğunu **%100 koruyarak**:
1. `SequencePredictionOrgan` içine zero-heap (`step_token` içinde sıfır heap tahsisi) ve CPU `< 0.5 ms/token` (`< 500 µs/token`) bütçesinde **256 nöronlu `URCN2`** desteği ekle (`205` uyarıcı / `51` baskılayıcı Dale Yasası).
2. `src/persistence/checkpoint.rs` içinde `URCN1` (128 nöron, etiket `1`) + `URCN2` (256 nöron, etiket `2`) çalışma durumlarını mevcut `KRTLCHK4`/`KRTLCHK5` dosyalarını bozmadan sakla ve geri yükle.
3. `tools/urchin/export_urcn1.py` ve `tools/urchin/train_urchin.py` içine `--neurons {128,256}` (`URCN2` ihracı) ve ham ansiklopedi yerine **olay-akışlı eğitim modu (`--event-stream <train_events.jsonl>`)** ekle.

**Kapsam dışı (YAPMA):**
- `NeuronArena` (ALIF çekirdeği) yapısına veya `URCN1` ikili düzenine dokunma.
- `Cargo.toml` içine yeni crate ekleme.

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- **Zero-Heap `step_token`:** `v_exc`, `v_res`, `spikes`, `prev_v_exc` sabit boyutlu yığın dizileri `[f32; URCHIN_MAX_NEURONS]` / `[u8; URCHIN_MAX_NEURONS]` (`URCHIN_MAX_NEURONS = 256`) olarak tutulur; `step_token` içinde `Vec` veya `Box` tahsisi **kesinlikle yasaktır**. `w_lat` (tıpkı `embed` ve `w_dec` gibi) yalnızca yükleme/oluşturma anında bir kez `Vec<f32>` olarak ayrılır.
- **CPU Hız Bütçesi:** Release derlemede 256 nöron + `vocab_size = 256` için p99 `step_token` gecikmesi `< 500 µs` (`< 0.5 ms/token`).
- **%100 Geriye Dönük Uyumluluk:** Tüm mevcut `URCN1` (128 nöron) testleri (`phase9_urchin_equiv`) ve tüm `KRTLCHK1..5` checkpoint testleri tek satır bozulmadan geçmelidir.
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`); `src/` içinde sıfır `SELF_*` etiketi; Boundary 1 & Boundary 7 korunur.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`src/cognition/sequence_organ.rs`**
   - Satır `22-33`: Sabitler — `URCHIN_NEURONS = 128` ve `URCHIN_EXCITATORY = 102` aynen kalır; yanına ekle:
     ```rust
     pub const URCHIN_NEURONS_V2: usize = 256;
     pub const URCHIN_EXCITATORY_V2: usize = 205; // ~80% Dale's Law
     pub const URCHIN_MAX_NEURONS: usize = 256;
     pub const URCN2_MAGIC: [u8; 8] = *b"URCN2\0\0\0";
     pub const URCN2_HEADER_LEN: usize = URCN1_HEADER_LEN;
     ```
   - Satır `55-100`: `struct SequencePredictionOrgan` — `pub n_neurons: usize`, `pub n_excitatory: usize` ekle; `pub w_lat: Vec<f32>` yap; çalışma dizilerini `[f32; URCHIN_MAX_NEURONS]` ve `[u8; URCHIN_MAX_NEURONS]` yap.
   - Satır `111-165`: `new_small_deterministic(vocab_size, seed)` (128 nöron, geriye dönük uyumlu) + `new_small_deterministic_with_neurons(vocab_size, n_neurons, seed)`.
   - Satır `170-305`: `enforce_dale_law`, `prev_softmax_prob`, `step_token` — sabit `URCHIN_NEURONS` yerine `let n = self.n_neurons;` ve `0..n` dilimleriyle çalış (yığın scratch `let mut drive = [0.0f32; URCHIN_MAX_NEURONS]; let mut lat = [0.0f32; URCHIN_MAX_NEURONS];`).
   - Satır `315-342`: `model_fingerprint()` — `n_neurons == 128` iken `URCN1_MAGIC` ile mevcut hash'i **bit-birebir** koru; `n_neurons == 256` iken `URCN2_MAGIC` ve `n_neurons = 256` kullan.
   - Satır `344-454`: `save_urcn1` / `load_urcn1` (128 nöron, aynen korunur) + `save_urcn2` / `load_urcn2` (256 nöron destekli) + `load_urcn_auto(path)` (`URCN1` veya `URCN2` magic'ine göre otomatik yükler).
   - Satır `456-532`: `RUNTIME_STATE_BYTES` (128 nöron sabiti korunur) + `RUNTIME_STATE_BYTES_V2` (256 nöron sabiti) + `runtime_state_bytes(&self) -> usize`, `encode_runtime_state` (yalnızca `0..self.n_neurons` yazar) ve `decode_runtime_state` (yalnızca `0..self.n_neurons` okur, kalan `n..URCHIN_MAX_NEURONS` sıfırlanır).
2. **`src/persistence/checkpoint.rs`**
   - Satır `413-421` (`save_checkpoint_v4_atomic`) ve `469-477` (`save_checkpoint_v5_atomic`):
     - `u.n_neurons == 128` ise varlık baytı `1u8`, `u.n_neurons == 256` ise `2u8` yaz + `u.encode_runtime_state(&mut payload)`.
   - Satır `867-885` (`load_checkpoint_internal`):
     - `let urchin_tag = cog_bytes[cur];` — `0`: yok; `1`: `RUNTIME_STATE_BYTES` (128 nöron); `2`: `RUNTIME_STATE_BYTES_V2` (256 nöron); diğer değer: `CheckpointError::Truncated`.
   - Satır `978-996`: `has_urchin_state` restorasyonunda yüklenen `u.n_neurons` ile `urchin_tag` uyuşmuyorsa (ör. 128 kayıtlı ama 256 organ takılı) fingerprint mismatch bayrağını set edip temiz organı koru (panikleme/bozma!).
3. **`src/bin/kartol-daemon.rs`**
   - Satır `734`: `SequencePredictionOrgan::load_urcn1(path)` çağrısını `SequencePredictionOrgan::load_urcn_auto(path)` yap (böylece `--urchin-weights` hem `URCN1` hem `URCN2` yükler).
4. **`tools/urchin/export_urcn1.py`**
   - `URCN2_MAGIC = b"URCN2\0\0\0"`, `write_urcn2(...)`, `reference_step_token` / `fresh_state` / `build_deterministic_model` / `make_test_fixture` fonksiyonlarına opsiyonel `n_neurons=128` parametresi ve CLI'ye `--neurons {128,256}` bayrağı ekle.
5. **`tools/urchin/train_urchin.py`**
   - `--neurons {128,256}` (varsayılan `128`): `128` için `write_urcn1`, `256` için `write_urcn2` çağır; Dale ayrımı `n_exc = 102 if n == 128 else 205`.
   - `--event-stream <PATH>` (mevcut `--text-file` / `--db` ile karşılıklı dışlayıcı gruba 3. kaynak olarak ekle): `train_events.jsonl` satırlarını (JSON `text`/`label`/`event` alanlarından deterministik olay akışı dizisi üreterek, son %10 doğrulama ayrımıyla) yükleyen `load_corpus_from_event_stream(path)` fonksiyonunu ekle (stdlib-only, `torch` olmadan test edilebilir).
6. **`tests/phase9_urchin_equiv.rs`**
   - Mevcut `URCN1` testini koruyarak `python_rust_urchin_urcn2_256_equivalence` testini ekle.

---

## 4. Adım Adım Uygulama Talimatı
1. `src/cognition/sequence_organ.rs` içinde `SequencePredictionOrgan` yapısını yukarıdaki zero-heap tasarıma geçir (`w_lat: Vec<f32>`, yığın dizileri `[f32; URCHIN_MAX_NEURONS]`).
2. `URCN2` ikili düzeni `URCN1` ile **birebir aynı başlık ve ağırlık sırasını** kullanır, yalnızca magic `b"URCN2\0\0\0"` ve `n_neurons` alanı `256` (veya `128`) olur:
   - Header (`36` bayt): `<8sIIIffff` (`magic`, `vocab_size`, `n_neurons`, `settle_steps`, `alpha_exc`, `alpha_ref`, `v_th`, `w_reset`)
   - Body: `w_lat` (`n*n` sütun-öncelikli), `embed` (`V*n`), `w_dec` (`V*n`), `b_dec` (`V`).
3. `src/persistence/checkpoint.rs` içinde etiket `1` (128 nöron) ve etiket `2` (256 nöron) ayrımını uygula; `V5_EXT_BYTES` değişmez, tüm mevcut `KRTLCHK1..5` testleri aynen geçer.
4. `tools/urchin/export_urcn1.py` ve `tools/urchin/train_urchin.py` dosyalarına `256` nöron ve `--event-stream` desteğini ekle (eski CLI çağrıları varsayılan `128` ile %100 uyumlu kalır).

---

## 5. Yazılacak Testler
1. **`src/cognition/sequence_organ.rs` (`mod tests`):**
   - `urcn2_256_roundtrip_dale_law_and_auto_loader`: `save_urcn2` → `load_urcn2` ve `load_urcn_auto` bit-birebir çıkarım + Dale Yasası (`0..205 >= 0`, `205..256 <= 0`).
   - `urcn2_256_step_token_meets_sub_500us_cpu_budget`: `vocab_size = 256`, `n_neurons = 256` ile 256 adım ölçer; release modda p99 `< 500 µs` (`#[cfg(not(debug_assertions))]` altında `< 500.0`, debug'da `< 5000.0` ile deterministik geçiş).
2. **`src/persistence/checkpoint.rs` (`mod tests`):**
   - `krtlchk5_persists_urcn2_256_runtime_state_and_detects_neuron_mismatch`: 256 nöronlu URCHIN durumunu `KRTLCHK5` ile kaydedip geri yükler; ardından 128 nöronlu organla yüklerken `urchin_fingerprint_mismatch == true` olduğunu ve paniklemediğini doğrular.
3. **`tests/phase9_urchin_equiv.rs`:**
   - `python_rust_urchin_urcn2_256_equivalence`: `export_urcn1.py --make-test-fixture --neurons 256` çıktısı ile Rust `load_urcn_auto` arasında %100 `predicted_token`, `spike_count` ve `< 1e-4` `confidence` eşitliğini kanıtlar.
4. **`tools/knowledge/test_knowledge.py`:**
   - `test_urchin_event_stream_loader_reads_jsonl`: `train_urchin.load_corpus_from_event_stream` fonksiyonunun sahte `train_events.jsonl` dosyasını `torch` olmadan okuyup train/val ayrımı yaptığını doğrular.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
cargo test --release --lib cognition::sequence_organ -- --nocapture
cargo test --release --lib persistence::checkpoint -- --nocapture
cargo test --release --test phase9_urchin_equiv -- --nocapture
cargo test --release --test persistence_phase5 -- --nocapture
python3 -m unittest tools/knowledge/test_knowledge.py -v
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_06` satırını `[x]` yap.
   - `AGENTS.md` içinde `sequence_organ` / `checkpoint` / doğrulama bilgilerini güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add src/cognition/sequence_organ.rs src/persistence/checkpoint.rs src/bin/kartol-daemon.rs tools/urchin/export_urcn1.py tools/urchin/train_urchin.py tests/phase9_urchin_equiv.rs tools/knowledge/test_knowledge.py docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(urchin): add zero-heap 256-neuron URCN2 format, event-stream training, and KRTLCHK5 support"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_07_forecast_ledger_and_graduation_gate.md`** görevine geç.
