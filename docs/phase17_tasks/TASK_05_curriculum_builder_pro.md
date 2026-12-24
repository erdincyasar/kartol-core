# TASK 05 — `pro-curriculum` 65M–100M Token Müfredat Oluşturucu (`build_knowledge.py` + `cloud_pilot_runner.py`)

## 1. Görev Özeti ve Tek Hedef
Mevcut 1M token `--hf-pilot` profilini (`HF_PILOT_SOURCES`) **hiç bozmadan**, Kaggle `2×T4` üzerinde `65M–100M` token üretecek yeni lisans-temiz, `parquet`-streaming **`pro-curriculum`** müfredatını ekle:
- 6 doğrulanmış HuggingFace veri seti (`HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `project-numina/NuminaMath-CoT`, `rLLM/rLLM-FinQA-Dataset`, `sharick008/convfinqa`, `Agent-Ark/Toucan-1.5M`) + Kartol'un kendi `src/` (`.rs`) ve `docs/` (`.md`) kod/dokümantasyonu,
- SHA-256 tam kopya + stdlib-only 64-bit SimHash yakın-kopya (near-duplicate) temizliği,
- Gerçek `token_counter` (`tiktoken` veya `estimate` fallback) değerinin doğrudan `chunks.token_est` sütununa ve manifest'e yazılması.

**Mimari Çelişki Notu (Kaynak Koddan Doğrulandı):**
- `tools/knowledge/cloud_pilot_runner.py:153` içinde `--profile` bayrağı halihazırda **donanım profili** (`auto|local-gpu|kaggle-2xt4|cpu`) için kullanılmaktadır.
- Çakışmayı önlemek için:
  - `build_knowledge.py` tarafında `--profile` (`choices=["hf-pilot", "pro-curriculum"]`, varsayılan `None`; `--hf-pilot` geriye dönük uyumlu alias olarak kalır),
  - `cloud_pilot_runner.py` tarafında `--mode` (`choices=["offline-dry-run", "hf-pilot", "pro-curriculum"]`) eklenir; böylece `--mode pro-curriculum --profile kaggle-2xt4 --max-tokens 80000000` temizce birlikte çalışır!

**Kapsam dışı (YAPMA):**
- Rust `src/` dosyalarına veya `Cargo.toml`'a dokunma.
- `datasets`, `tiktoken` veya `torch` için zorunlu top-level import ekleme (tümü lazy-import kalmalıdır; CI stdlib-only çalışır).

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- Saf Python stdlib CI uyumluluğu: `python3 -m unittest tools/knowledge/test_knowledge.py` ağ bağlantısı, `datasets`, `tiktoken` veya `torch` olmadan %100 geçmelidir.
- Eski `HF_PILOT_SOURCES` ve `--hf-pilot` / `--mode hf-pilot` sözleşmesi %100 korunur.
- `Cargo.toml` değiştirilmez; `src/` altında `SELF_*` etiketi yoktur.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`tools/knowledge/build_knowledge.py`**
   - Satır `46-71`: `HF_PILOT_SOURCES` — dokunma; hemen altına `PRO_CURRICULUM_SOURCES` listesini ekle (her kaynak için `(share, lang, label, repo_id, config_name, license_str, schema_kind)` 7-li demet).
   - Satır `134-183`: `sha256_of`, `chunk_text`, `token_est` — buraya stdlib-only `simhash64(text: str) -> int`, `hamming_distance64(a: int, b: int) -> int` ve sabit bellekli `NearDedupIndex` (bantlı LSH / 4×16-bit bucket + Hamming eşiği `<= 3`) ekle.
   - Satır `239-265`: `insert_document(..., token_counter=token_est, near_dedup: NearDedupIndex | None = None)` — `chunks.token_est` sütununa `token_counter(chunk)` yaz (eski çağrılar varsayılan `token_est` ile %100 uyumlu kalır) ve `near_dedup` verildiyse yakın-kopya dokümanları atla.
   - Satır `276-315`: `ingest_local_dir` — yanına `ingest_self_repo(conn, repo_root, ...)` ekle (`src/**/*.rs` ve `docs/**/*.md` dosyalarını deterministic sırayla, `target/` ve `.git/` hariç, `license="MIT"`, `source="kartol-self:<relpath>"` olarak içeri alır).
   - Satır `334-598`: `ingest_stream_source` ve `ingest_hf_pilot` — çok-şemalı satır çıkarıcı `extract_row_text(row: dict, schema_kind: str) -> str | None` ekle ve `ingest_hf_sources(conn, sources, ...)` genelleyici fonksiyonunu yaz (`ingest_hf_pilot` bunun ince sarmalayıcısı olsun).
   - Satır `726-865`: `main()` — `--profile {hf-pilot,pro-curriculum}`, `--include-self-repo <PATH>`, `--near-dedup` (veya `pro-curriculum`'da varsayılan açık, `--no-near-dedup` ile kapatılabilir) bayraklarını ekle.
2. **`tools/knowledge/cloud_pilot_runner.py`**
   - Satır `142-158`: `--mode` seçeneklerine `"pro-curriculum"` ekle; `--max-tokens` varsayılanı `hf-pilot` için `1_000_000`, `pro-curriculum` için `80_000_000` (kullanıcı açıkça `--max-tokens` vermediyse).
   - Satır `210-235`: `args.mode == "pro-curriculum"` için `build_cmd += ["--profile", "pro-curriculum", "--max-tokens", str(eff_max_tokens), "--include-self-repo", repo_root]` ekle.
   - Satır `268-285`: `pilot_manifest.json` içindeki `sources` listesini seçilen moda göre (`bk.PRO_CURRICULUM_SOURCES` veya `bk.HF_PILOT_SOURCES`) doldur.
3. **`tools/knowledge/test_knowledge.py`**
   - Satır `323-370` ve `495-526`: mevcut HF kaynak ve profil testlerinin yanına yeni `pro-curriculum` birim testlerini ekle.

---

## 4. Adım Adım Uygulama Talimatı
1. **`PRO_CURRICULUM_SOURCES` (lisans-temiz, pay toplamı = `1.00`, Kaggle `2×T4` `parquet`-streaming):**
   ```python
   PRO_CURRICULUM_SOURCES = [
       (0.28, "en", "fineweb-edu",     "HuggingFaceFW/fineweb-edu",   "sample-10BT",   "ODC-By-1.0", "text"),
       (0.24, "tr", "fineweb-2-tr",    "HuggingFaceFW/fineweb-2",     "tur_Latn",      "ODC-By-1.0", "text"),
       (0.16, "en", "numinamath-cot",  "project-numina/NuminaMath-CoT", None,          "Apache-2.0", "qa_cot"),
       (0.12, "en", "rllm-finqa",      "rLLM/rLLM-FinQA-Dataset",     None,            "MIT",        "finqa"),
       (0.10, "en", "convfinqa",       "sharick008/convfinqa",        None,            "MIT",        "finqa"),
       (0.10, "en", "toucan-tool",     "Agent-Ark/Toucan-1.5M",       None,            "Apache-2.0", "messages"),
   ]
   ```
2. **Çok-şemalı `extract_row_text(row: dict, schema_kind: str) -> str | None`:**
   - `"text"`: `row.get("text")` veya `row.get("content")`.
   - `"qa_cot"`: `problem`/`question` + `solution`/`answer` alanlarını `Problem:\n...\n\nSolution:\n...` biçiminde birleştir.
   - `"finqa"`: `pre_text`/`context`/`table`/`post_text` + `question`/`query` + `answer`/`final_answer` alanlarını (liste ise `"\n".join(map(str, ...))`) temiz metne dönüştür.
   - `"messages"`: `messages` veya `conversations` listesini (`role`/`from` + `content`/`value`) satır satır diyalog metnine çevir; yoksa `text`/`prompt`+`response` dene.
3. **Stdlib-only `NearDedupIndex` (64-bit SimHash + 4×16-bit bant):**
   - `simhash64(text)`: normalize edilmiş küçük harfli kelime 3-gram'ları (veya kelimeler) üzerinden `hashlib.blake2b(tok.encode("utf-8"), digest_size=8)` ile 64-bit ağırlık vektörü oluşturur.
   - `NearDedupIndex(max_hamming=3, max_entries=500_000)`: 4 adet 16-bit bant sözlüğü ile adayları $O(1)$'e yakın bulur; herhangi bir adayda `(h ^ cand).bit_count() <= max_hamming` ise `True` (yakın kopya) döner ve eklemez; değilse kaydedip `False` döner.
4. **Kartol Öz-Korpüsü (`ingest_self_repo`):**
   - `repo_root/src` altındaki `.rs` ve `repo_root/docs` altındaki `.md` dosyalarını sıralı olarak okur, `normalize_text` uygular, `token_counter` ile gerçek token sayısını hesaplar ve `insert_document(..., source=f"kartol-self:{rel}", lang=detect_lang(text), license_="MIT")` ile ekler.
5. **Gerçek token sayımı:**
   - `insert_document` içinde `token_counter(chunk)` kullan; `main()` özetinde `token_count_mode` + toplam token sayısını (`SUM(token_est)`) raporla.
   - `cloud_pilot_runner.py` içinde `--mode pro-curriculum` seçildiğinde `--max-tokens` verilmemişse `80_000_000` kullan ve `pilot_manifest.json` içine `near_dedup_skipped` veya kaynak listesini yaz.

---

## 5. Yazılacak Testler (`tools/knowledge/test_knowledge.py`)
1. `test_pro_curriculum_sources_weights_licenses_and_schemas`:
   - `PRO_CURRICULUM_SOURCES` pay toplamının `abs(sum - 1.0) < 1e-6` olduğunu, tüm repo ID'lerinin beklenen 6 veri setini içerdiğini ve lisansların boş olmadığını doğrular.
2. `test_extract_row_text_handles_all_curriculum_schemas`:
   - `"text"`, `"qa_cot"`, `"finqa"` ve `"messages"` sahte satırlarının tamamından temiz birleşik metin çıkarıldığını doğrular.
3. `test_near_dedup_catches_minor_edit_and_keeps_distinct_docs`:
   - Neredeyse aynı iki uzun paragraftan ikincisinin `NearDedupIndex` tarafından elendiğini, farklı konudaki dokümanın geçtiğini doğrular.
4. `test_ingest_self_repo_and_real_token_counter`:
   - Geçici `src/a.rs` + `docs/b.md` dizininde `ingest_self_repo` çağırır, özel `token_counter` ile `chunks.token_est` değerlerinin birebir eşleştiğini doğrular.
5. `test_cloud_pilot_runner_accepts_pro_curriculum_mode`:
   - `cloud_pilot_runner` CLI ayrıştırıcısının `--mode pro-curriculum --profile kaggle-2xt4` kombinasyonunu çakışmasız kabul ettiğini doğrular.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
python3 -m unittest tools/knowledge/test_knowledge.py -v
python3 tools/knowledge/build_knowledge.py --help
python3 tools/knowledge/cloud_pilot_runner.py --help
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_05` satırını `[x]` yap.
   - `AGENTS.md` içinde `tools/knowledge` test sayısını güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add tools/knowledge/build_knowledge.py tools/knowledge/cloud_pilot_runner.py tools/knowledge/test_knowledge.py docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(knowledge): add 65M-100M pro-curriculum builder with near-dedup and self-repo ingest"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_06_urchin_urcn2_256.md`** görevine geç.
