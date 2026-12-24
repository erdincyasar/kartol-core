# TASK 03 — `tool_broker.rs` Üzerinden 0 MB VRAM Hibrit Arama (FTS5 + 384D RRF)

## 1. Görev Özeti ve Tek Hedef
`tools/knowledge/query_knowledge.py` içinde zaten mevcut olan FTS5 BM25 + 384D kosinüs RRF hibrit aramasını **katı 0 MB VRAM kuralını koruyarak** (`--device cpu` + `CUDA_VISIBLE_DEVICES=""`) `src/bridge/tool_broker.rs` içindeki `search_knowledge` aracından opsiyonel/güvenli fallback ile etkinleştir.

**Kapsam dışı (YAPMA):**
- `dynamic_knowledge.db` ekleme (o `TASK_04` konusudur).
- Yeni Rust crate ekleme veya Rust içinden Python/ONNX FFI bağlama.
- Canlı sorguda GPU/CUDA kullanma (0 MB VRAM kırmızı çizgidir).

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- **0 MB VRAM:** `query_knowledge.py` varsayılan `--device cpu` kullanır ve CPU modunda `sentence_transformers` import edilmeden önce `CUDA_VISIBLE_DEVICES=""` ayarlanır. `tool_broker.rs` de `python3` alt sürecine her zaman `.env("CUDA_VISIBLE_DEVICES", "")` verir.
- **Güvenli Fallback:** `sentence-transformers` yüklü değilse veya model çevrimdışı önbellekte yoksa hata verip çökmeden sessizce FTS5-only aramaya düşer (exit code 0).
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`).
- `src/` içinde sıfır `SELF_*` etiketi; Boundary 1 ve Boundary 7 korunur.
- `search_knowledge` her iki politikada (`Autonomous` ve `ReadOnlyJailed`) salt-okunur çalışmaya devam eder.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`tools/knowledge/query_knowledge.py`**
   - Satır `168-186`: `def embed_query(model_name: str, query: str) -> list[float] | None:` — şu an satır `183`'te `SentenceTransformer(model_name)` çağrısı CUDA'yı otomatik seçiyor! Bunu `device: str = "cpu"` alacak şekilde düzelt.
   - Satır `230-265`: `main()` argüman ayrıştırıcısı — `--device` (`choices=["cpu", "auto"]`, `default="cpu"`) bayrağını ekle.
   - Satır `270-280`: `embed_query(args.embed_model, args.query, device=args.device)` çağrısını güncelle.
2. **`src/bridge/tool_broker.rs`**
   - Satır `156-176`: `"search_knowledge"` argüman ayrıştırma — opsiyonel `"mode"` (`"hybrid"` veya `"fts"`, varsayılan `"hybrid"`) alanını oku.
   - Satır `468-550`: `fn tool_search_knowledge(&self, query: &str, limit: u64, lang: Option<&str>) -> String` — imzaya `hybrid: bool` ekle, `KARTOL_KNOWLEDGE_EMBED_MODEL` ortam değişkeni ayarlıysa ve `hybrid == true` ise `--embed-model <model> --device cpu` geçir, her zaman `.env("CUDA_VISIBLE_DEVICES", "")` set et; hibrit modda zaman aşımını `12` sn (saf FTS5 için `5` sn) yap.
   - Satır `620-629`: `tools_schema_json` — her iki politika şemasında `search_knowledge` açıklamasını ve opsiyonel `"mode":{"type":"string","enum":["hybrid","fts"]}` parametresini geçerli JSON olarak güncelle.
   - Satır `985-1116`: `#[cfg(test)] mod tests` — hibrit env / fallback testini ekle.
3. **`tools/knowledge/test_knowledge.py`**
   - Satır `197-247`: mevcut hibrit RRF testinin yanına `--device cpu` varsayılanı ve eksik paket / hatalı model fallback testini ekle.

---

## 4. Adım Adım Uygulama Talimatı
1. **`tools/knowledge/query_knowledge.py` (0 MB VRAM garantisi):**
   - `embed_query(model_name: str, query: str, device: str = "cpu") -> list[float] | None` imzasına güncelle.
   - Eğer `device == "cpu"` ise, `from sentence_transformers import SentenceTransformer` satırından **önce** `os.environ["CUDA_VISIBLE_DEVICES"] = ""` yap.
   - Model yükleme ve `encode` çağrısını `try ... except Exception as exc:` içine al: `ImportError` veya çevrimdışı/disk hatasında `stderr`'a tek satır `warning:` yazıp `return None` dön (böylece `main()` otomatik olarak FTS5-only aramaya düşer ve `exit 0` döner).
   - `SentenceTransformer(model_name, device=device)` olarak çağır (`device == "auto"` ise `device=None` geçirilebilir).
   - CLI'ye `--device` (`choices=["cpu", "auto"]`, `default="cpu"`) ekle.
2. **`src/bridge/tool_broker.rs` (`tool_search_knowledge` hibrit desteği):**
   - `"search_knowledge"` dalında opsiyonel `mode`:
     ```rust
     let hybrid = extract_json_str(args_json, "mode")
         .map(|m| !m.eq_ignore_ascii_case("fts"))
         .unwrap_or(true);
     ```
   - `tool_search_knowledge(&self, query: &str, limit: u64, lang: Option<&str>, hybrid: bool) -> String` içinde:
     - `let embed_model = if hybrid { std::env::var("KARTOL_KNOWLEDGE_EMBED_MODEL").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) } else { None };`
     - `cmd.env("CUDA_VISIBLE_DEVICES", "");` — **her zaman** (FTS5 ve hibrit her ikisinde de).
     - Eğer `let Some(ref model) = embed_model` ise: `cmd.arg("--embed-model").arg(model).arg("--device").arg("cpu");`
     - Zaman aşımı: `let timeout_secs = if embed_model.is_some() { 12 } else { 5 };`
   - `tools_schema_json` içindeki her iki politikada `search_knowledge` tanımına `"mode":{"type":"string","enum":["hybrid","fts"]}` ekle (JSON şekil doğrulama testi `tools_schema_json_both_policies_are_valid_json` bunu test edecektir).

---

## 5. Yazılacak Testler
1. **`tools/knowledge/test_knowledge.py`:**
   - `test_query_embed_model_defaults_to_cpu_and_falls_back_cleanly`:
     - `query_knowledge.main(["--db", db_path, "--query", "...", "--embed-model", "nonexistent-local-model-xyz", "--device", "cpu"])` çağrısının `0` döndürdüğünü, FTS5 sonucu ürettiğini ve `CUDA_VISIBLE_DEVICES == ""` set ettiğini kanıtlar.
2. **`src/bridge/tool_broker.rs` (`mod tests`):**
   - `search_knowledge_hybrid_env_falls_back_gracefully_without_gpu`:
     - `ENV_LOCK` altında geçici FTS5 DB oluşturur, `KARTOL_KNOWLEDGE_DB` ve `KARTOL_KNOWLEDGE_EMBED_MODEL="nonexistent-model-xyz"` set eder.
     - `b.execute_tool("search_knowledge", r#"{"query":"snn telemetry","mode":"hybrid"}"#)` çağrısının hata vermeden FTS5 sonucunu döndürdüğünü doğrular.
     - `mode="fts"` çağrısının da çalıştığını doğrular ve her iki env değişkenini temizler.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
python3 -m unittest tools/knowledge/test_knowledge.py -v
cargo test --lib bridge::tool_broker -- --nocapture
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_03` satırını `[x]` yap.
   - `AGENTS.md` içinde `bridge` / `search_knowledge` veya test sayısını gerekirse güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add tools/knowledge/query_knowledge.py src/bridge/tool_broker.rs tools/knowledge/test_knowledge.py docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(knowledge): enable CPU-only 0-VRAM hybrid RRF search in tool_broker"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_04_dynamic_knowledge_db.md`** görevine geç.
