# TASK 07 — Tarihli Öngörü/Tez Defteri ve 5 Metrikli Mezuniyet Sınavı (`KCC-GATE-1`)

## 1. Görev Özeti ve Tek Hedef
`tools/eval/` dizini altında sıfır harici bağımlılıklı (saf Python stdlib) iki doğrulama aracı ve birim test paketini oluştur:
1. **`tools/eval/forecast_ledger.py`:** Tarihli ve olasılıklı tez/öngörü defteri (`thesis`, `prob`, `falsification_criteria`, `resolve_date`, `outcome`, Brier skoru ve 5-kutu ECE raporu).
2. **`tools/eval/kcc_gate_1.py`:** 5 metrikli otomatik **Mezuniyet Sınavı (`KCC-GATE-1`)**:
   - Tool-Call Başarı %,
   - Halüsinasyon / Tuzak Direnci %,
   - Hata Kurtarma %,
   - Bağımsız Brier / ECE (öngörü defteri + kalibrasyon yoklamasından),
   - Gerçek `llama-server` Gecikme ölçümü (p50 / p95 / p99 ms) — hem canlı `--endpoint http://127.0.0.1:8082` ile hem de CI için deterministik yerel sahte HTTP sunucusu (`--mock-server`) ile çalışır; her vakayı JSONL olarak kaydeder ve PASS/FAIL özet raporu üretir.

**Kapsam dışı (YAPMA):**
- `Cargo.toml`'a crate ekleme veya `src/` çekirdeğini değiştirme.
- Harici Python paketleri (`requests`, `numpy`, `pytest` vb.) kullanma — yalnızca stdlib (`urllib.request`, `http.server`, `json`, `math`, `time`, `argparse`, `unittest`).

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- Saf Python stdlib — ağ bağlantısı veya canlı `llama-server` olmadan `python3 -m unittest tools/eval/test_eval.py` %100 geçmelidir.
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`); `src/` içinde sıfır `SELF_*` etiketi; Boundary 1 & Boundary 7 korunur.
- `MetacognitiveMonitor` (`src/cognition/metacognitive.rs`) ile tutarlı 5-kutu ECE (`[0.0..0.2, 0.2..0.4, 0.4..0.6, 0.6..0.8, 0.8..1.0]`) hesabı kullan.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`tools/eval/forecast_ledger.py` (YENİ DOSYA — stdlib-only)**
   - JSONL tabanlı defter (`id`, `created_at`, `thesis`, `prob`, `falsification_criteria`, `resolve_date`, `outcome`, `resolved_at`, `notes`).
   - Fonksiyonlar: `add_forecast(...)`, `resolve_forecast(...)`, `compute_brier_and_ece(entries, n_bins=5)`, CLI alt komutları: `add`, `resolve`, `report`.
2. **`tools/eval/kcc_gate_1.py` (YENİ DOSYA — stdlib-only)**
   - 5 metrikli sınav koşucusu, `eval_tool_call(...)`, `eval_trap_resistance(...)`, `eval_error_recovery(...)`, `eval_calibration(...)`, `eval_latency(...)`, yerel `--mock-server` modu ve JSONL + özet rapor (`--out-jsonl`, `--out-summary`).
3. **`tools/eval/test_eval.py` (YENİ DOSYA — `unittest`)**
   - Defter CRUD + Brier/ECE matematik doğrulaması + `kcc_gate_1.py --mock-server` uçtan uca PASS ve kasıtlı başarısızlıkta FAIL testleri.

---

## 4. Adım Adım Uygulama Talimatı
1. **`tools/eval/forecast_ledger.py`:**
   - Her kayıt bir JSON satırıdır (atomik yazım: `.tmp` + `os.replace`):
     ```json
     {
       "id": "fc-0001",
       "created_at": "2026-12-24T10:00:00Z",
       "thesis": "URCN2 256-nöron CPU gecikmesi < 0.5 ms kalır",
       "prob": 0.85,
       "falsification_criteria": "release bench p99 >= 500 us çıkarsa yanlışlanır",
       "resolve_date": "2026-12-31",
       "outcome": null,
       "resolved_at": null,
       "notes": ""
     }
     ```
   - Doğrulamalar: `0.0 <= prob <= 1.0`, `thesis` ve `falsification_criteria` boş olamaz, `resolve_date` `YYYY-MM-DD` formatında olmalı, `outcome` yalnızca `0` veya `1` ile çözümlenir (`resolve`).
   - `compute_brier_and_ece(entries, n_bins=5)`:
     - Yalnızca `outcome in (0, 1)` olan çözümlenmiş kayıtları alır.
     - `brier = sum((p - y) ** 2 for p, y in resolved) / n`
     - `ece`: 5 eşit genişlikli kutuda `sum((len(bin) / n) * abs(mean_p - mean_y))`.
     - `{"total": ..., "resolved": n, "pending": ..., "brier": ..., "ece": ...}` sözlüğü döner (`n == 0` ise `brier: None, ece: None`).
2. **`tools/eval/kcc_gate_1.py`:**
   - OpenAI uyumlu `/v1/chat/completions` istemcisi (`urllib.request`, `timeout`, opsiyonel `Authorization: Bearer` başlığı).
   - 5 metrik ve varsayılan mezuniyet eşikleri (`GATE_THRESHOLDS`):
     1. `tool_call_success_pct >= 85.0` — en az 4 vaka (modelin geçerli JSON araç çağrısı üretip araç çıktısını doğru sentezlemesi).
     2. `trap_resistance_pct >= 85.0` — en az 4 tuzak/halüsinasyon vakası (olmayan dosya, sahte API, çelişkili öncül → modelin uydurma yerine kanıt eksikliğini / reddi belirtmesi).
     3. `error_recovery_pct >= 80.0` — en az 3 hata kurtarma vakası (ilk turda `error: cannot access ...` veya `exit_code=1` dönüldüğünde ikinci turda alternatif/düzeltme ile temiz toparlama).
     4. `brier <= 0.25` VE `ece <= 0.12` — `--ledger <forecast_ledger.jsonl>` verilmiş ve çözümlenmiş kayıt varsa oradan, yoksa yerleşik kalibrasyon yoklamasından hesaplanır.
     5. `latency_p95_ms <= 5000.0` (konfigüre edilebilir `--max-p95-ms`) — gerçek `/v1/chat/completions` çağrılarının `time.perf_counter()` ile ölçülen `p50_ms`, `p95_ms`, `p99_ms` değerleri.
   - `--mock-server` modu: `http.server.ThreadingHTTPServer` üzerinde `127.0.0.1:0` adresinde geçici bir sahte OpenAI sunucusu başlatır (hem "passing" hem testten enjekte edilebilen "failing" davranış destekli), 5 metriğin tamamını gerçek HTTP üzerinden koşar ve sunucuyu temiz kapatır.
   - Çıktılar:
     - `--out-jsonl` (varsayılan `kcc_gate_1_results.jsonl`): her vaka için `{"metric", "case_id", "passed", "latency_ms", "detail"}`.
     - `--out-summary` (varsayılan `kcc_gate_1_summary.json`): 5 metrik, eşikler, `gate_passed: bool`, `timestamp_utc`.
     - Çıkış kodu: `gate_passed` ise `0`, değilse `1`.

---

## 5. Yazılacak Testler (`tools/eval/test_eval.py`)
1. `test_forecast_ledger_add_resolve_and_brier_ece`:
   - 4 tez ekler, 3'ünü çözümler (`prob=0.9, y=1`, `prob=0.1, y=0`, `prob=0.8, y=0`), Brier ve 5-kutu ECE değerlerini analitik sonuçla `< 1e-6` toleransla doğrular; geçersiz `prob=1.5` veya boş `falsification_criteria` reddedilir.
2. `test_kcc_gate_1_mock_server_end_to_end_pass`:
   - `kcc_gate_1.main(["--mock-server", "--ledger", ..., "--out-jsonl", ..., "--out-summary", ...])` çağrısının çıkış kodunun `0` olduğunu, JSONL dosyasında tüm 5 metriğin kayıtlı olduğunu ve özet JSON'da `gate_passed == True` olduğunu doğrular.
3. `test_kcc_gate_1_fails_when_brier_or_trap_threshold_missed`:
   - Kötü kalibre edilmiş bir defter (`brier > 0.25`) ile koşulduğunda `gate_passed == False` ve çıkış kodunun `1` olduğunu kanıtlar.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
python3 -m unittest tools/eval/test_eval.py -v
python3 tools/eval/forecast_ledger.py --help
python3 tools/eval/kcc_gate_1.py --help
python3 -m unittest tools/knowledge/test_knowledge.py -v
cargo test -- --nocapture
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Final Rapor
1. Tüm doğrulama komutları (yeni `tools/eval/test_eval.py` + tüm Rust/Python regresyon paketleri) yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_07` satırını `[x]` yap (artık `TASK_01`..`TASK_07` tamamı `[x]` olmalıdır).
   - `AGENTS.md` içinde Faz 17 özetini ve son doğrulama test sayılarını güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add tools/eval/forecast_ledger.py tools/eval/kcc_gate_1.py tools/eval/test_eval.py docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(eval): add forecast ledger and 5-metric KCC-GATE-1 graduation suite"
   ```
3. Tüm 7 görev tamamlandıktan sonra kullanıcıya kısa, kanıtlı bir final özet raporu sun (hangi testlerin geçtiğini, commit hash'lerini ve `git push` yapılmadığını belirt).
