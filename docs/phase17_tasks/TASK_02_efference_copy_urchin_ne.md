# TASK 02 — URCHIN Efference Copy ve Kontrollü Noradrenalin / Epistemik Hata Bağlantısı

## 1. Görev Özeti ve Tek Hedef
`src/bin/kartol-daemon.rs` içinde iki eksik bağlantıyı kapat:
1. **Efference Copy:** Kartol'un kendi ürettiği `utterance` / `evidence_summary` çıktılarının URCHIN bağlamına (`seq_organ`) geri beslenmesi, ancak bu öz-üretimin harici sürpriz (`workspace`, `last_epistemic_err`, `bus.noradrenaline`) sayılmaması.
2. **Harici URCHIN Sürpriz Bağlantısı:** Harici duyusal girdilerden (`inotify` etiketi, `HumanUtterance`, legacy `FeatureId`) dönen URCHIN `prediction_error` sinyalinin sınırlı ve kontrollü bir ölçekle `last_epistemic_err` ve `bus.noradrenaline` akışına bağlanması.

**Kapsam dışı (YAPMA):**
- `src/cognition/sequence_organ.rs` formatını veya nöron sayısını değiştirme (o `TASK_06` konusudur).
- `bus.serotonin` veya `HardwareGovernor` akışına dokunma (Boundary 1).
- `ActionSelection::select_contextual` dışında `if/else` eylem seçimi ekleme (Boundary 7).

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- SNN hot loop'ta sıfır heap tahsisi (`feed_urchin_efference_copy` ve `apply_external_urchin_surprise` %100 zero-heap, saf fonksiyonlar olmalıdır).
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`).
- `src/` içinde sıfır `SELF_*` etiketi.
- Boundary 1: URCHIN `prediction_error` **yalnızca** `last_epistemic_err` ve `bus.noradrenaline` (bilişsel uyarılma) sürer; `serotonin` ve `HardwareGovernor`'a kesinlikle dokunmaz.
- Boundary 7: Eylem rekabeti yalnızca `ActionSelection::select_contextual` üzerinden gider.
- `KRTLCHK1..5` ve `URCN1` geriye dönük uyumluluğu korunur.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`src/bin/kartol-daemon.rs`**
   - Satır `451-464`: `fn feed_urchin_utf8_bytes(organ: &mut SequencePredictionOrgan, bytes: &[u8]) -> f32` — hemen altına iki yeni saf, zero-heap yardımcı fonksiyon ekle:
     - `fn feed_urchin_efference_copy(organ: &mut SequencePredictionOrgan, utterance: &str, evidence_summary: &str)`
     - `fn apply_external_urchin_surprise(peak_err: f32, last_epistemic_err: &mut f32, bus: &mut NeuromodulatorBus)`
   - Satır `1269-1275`: `inotify` harici olayında `seq_organ` besleme bloğu — `apply_external_urchin_surprise` çağrısını buraya bağla.
   - Satır `1350-1360`: `RoomInbound::HumanUtterance(text)` içinde `seq_organ` besleme bloğu — `apply_external_urchin_surprise` çağrısını buraya bağla.
   - Satır `1431-1508`: `LlmOutcome::Completed(v)` bloğu — Kartol'un kendi `clean` (`v.utterance`) ve `v.evidence_summary` çıktıları kesinleştikten sonra `if let Some(organ) = seq_organ.as_mut() { feed_urchin_efference_copy(organ, &clean_or_empty, &v.evidence_summary); }` çağrısını ekle.
   - Satır `1730-1740`: Legacy non-256 `FeatureId` besleme bloğu — `apply_external_urchin_surprise(organ_pred.prediction_error, &mut last_epistemic_err, &mut bus)` çağrısını buraya da bağla.
   - Satır `2575-2725`: `#[cfg(test)] mod tests` — mevcut `feed_urchin_utf8_bytes_matches_turkish_utf8_and_ignores_non256` testinin yanına yeni birim testlerini ekle.

---

## 4. Adım Adım Uygulama Talimatı
1. **`feed_urchin_efference_copy` yardımcı fonksiyonunu yaz (zero-heap):**
   ```rust
   /// Phase 17: Efference copy — Kartol'un kendi ürettiği utterance ve
   /// evidence_summary baytlarını URCHIN bağlamına besler; dönen prediction_error
   /// bilerek atılır (öz-üretim harici sürpriz / noradrenalin tetiklemez).
   fn feed_urchin_efference_copy(
       organ: &mut SequencePredictionOrgan,
       utterance: &str,
       evidence_summary: &str,
   ) {
       if organ.vocab_size != 256 {
           return;
       }
       let utt = utterance.trim();
       if !utt.is_empty() {
           let _ = feed_urchin_utf8_bytes(organ, utt.as_bytes());
       }
       let ev = evidence_summary.trim();
       if !ev.is_empty() {
           let _ = feed_urchin_utf8_bytes(organ, ev.as_bytes());
       }
   }
   ```
2. **`apply_external_urchin_surprise` yardımcı fonksiyonunu yaz (zero-heap, sınırlı/kontrollü):**
   - Eşik: `const URCHIN_SURPRISE_FLOOR: f32 = 0.20;` (düşük rutin tahmin hatası gürültüsünü filtrele).
   - Eğer `!peak_err.is_finite() || peak_err <= URCHIN_SURPRISE_FLOOR` ise hiçbir şey yapma (`return`).
   - Epistemik hata katkısı sınırlı olsun:
     ```rust
     let clamped = peak_err.clamp(0.0, 1.0);
     let epistemic_term = ((clamped - URCHIN_SURPRISE_FLOOR) * 0.45).clamp(0.0, 0.35);
     *last_epistemic_err = last_epistemic_err.max(epistemic_term);
     let ne_boost = ((clamped - URCHIN_SURPRISE_FLOOR) * 0.18).clamp(0.0, 0.15);
     bus.noradrenaline = (bus.noradrenaline + ne_boost).clamp(0.0, 1.0);
     ```
   - Dikkat: `bus.serotonin` kesinlikle değiştirilmez; `epistemic_term <= 0.35` olduğu için tek bir URCHIN hatası tek başına kontrolsüz nörogenez patlamasına yol açmaz.
3. **Harici giriş noktalarına bağla:**
   - Satır `1269-1275` (`inotify` etiketi): `if peak_err > 0.0` bloğu içinde `workspace.submit(...)` yanına `apply_external_urchin_surprise(peak_err, &mut last_epistemic_err, &mut bus);` ekle.
   - Satır `1350-1360` (`HumanUtterance`): aynı şekilde `apply_external_urchin_surprise(peak_err, &mut last_epistemic_err, &mut bus);` ekle.
   - Satır `1730-1740` (legacy non-256): `if organ_pred.prediction_error > 0.0` bloğu içinde `apply_external_urchin_surprise(organ_pred.prediction_error, &mut last_epistemic_err, &mut bus);` ekle.
4. **Efference copy çağrısını `LlmOutcome::Completed(v)` içine bağla:**
   - Satır `1476-1508` civarında `clean` (filtrelenmiş `v.utterance`, boş veya dejenere ise `""`) hesaplandıktan hemen sonra:
     ```rust
     if let Some(organ) = seq_organ.as_mut() {
         feed_urchin_efference_copy(organ, efference_utt, &v.evidence_summary);
     }
     ```
   - Burada `efference_utt`: `v.utterance.trim().is_empty()` ise `""`, aksi halde `sanitize_room_utterance(&v.utterance)` sonucu (dejenere filtrelendiyse `""`).
   - Efference copy çağrısı **asla** `workspace.submit`, `last_epistemic_err` veya `bus.noradrenaline` güncellemez!

---

## 5. Yazılacak Testler (`src/bin/kartol-daemon.rs` → `mod tests`)
1. `efference_copy_advances_urchin_context_without_external_surprise`:
   - 256-vocab `SequencePredictionOrgan` + sıfır `last_epistemic_err` + varsayılan `NeuromodulatorBus` oluştur.
   - `feed_urchin_efference_copy(&mut organ, "Sistem normal çalışıyor", "telemetry ok")` çağır.
   - `organ.last_predicted.is_some()` olduğunu doğrula (bağlam ilerledi), ancak `last_epistemic_err == 0.0` ve `bus.noradrenaline` değişmedi (ve `bus.serotonin` değişmedi).
2. `external_urchin_surprise_modulates_epistemic_err_and_ne_boundedly`:
   - `peak_err = 0.15` (eşik altı) → `last_epistemic_err` ve `bus.noradrenaline` değişmez.
   - `peak_err = 0.95` → `last_epistemic_err` artar ama `<= 0.35`, `bus.noradrenaline` artar ama artış `<= 0.15`, `bus.serotonin` değişmez.
   - `peak_err = f32::NAN` veya `f32::INFINITY` → paniklemez, durumu bozmaz.
   - `last_epistemic_err` zaten `0.80` ise `apply_external_urchin_surprise` onu aşağı çekmez (`max` korur).

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
cargo test --bin kartol-daemon -- --nocapture
cargo test --test phase9_urchin_equiv -- --nocapture
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_02` satırını `[x]` yap.
   - `AGENTS.md` içinde doğrulama test sayısını gerekirse güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add src/bin/kartol-daemon.rs docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(daemon): add URCHIN efference copy and bounded NE surprise coupling"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_03_tool_broker_hybrid_search.md`** görevine geç.
