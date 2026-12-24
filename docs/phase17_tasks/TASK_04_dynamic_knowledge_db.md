# TASK 04 — Yazılabilir `dynamic_knowledge.db`, Birleşik Arama ve `N_CONSOLIDATE` Budaması

## 1. Görev Özeti ve Tek Hedef
Statik salt-okunur `knowledge.db`'ye hiç dokunmadan, yazılabilir **`dynamic_knowledge.db`** (SQLite FTS5; zorunlu alanlar: `source`, `created_at`, `ttl_secs`, `confidence`, `superseded_by`) katmanını ekle:
1. `tools/knowledge/dynamic_knowledge.py` (stdlib-only) ile ekleme (`add`), arama (`search`) ve bayat kayıt budama (`prune`).
2. `tools/knowledge/query_knowledge.py` + `src/bridge/tool_broker.rs` üzerinden `search_knowledge` aracının `[ÇEKİRDEK]` ve `[DİNAMİK · YYYY-MM-DD · TTL=... · güven=...]` sonuçlarını birleşik döndürmesi (+ `Autonomous` modda `record_dynamic_knowledge` aracı).
3. `src/bin/kartol-daemon.rs` içindeki `ActionCore::N_CONSOLIDATE` dalında bayat (`expired`) kayıtların **non-blocking ve oran-sınırlı** budanması.

**Kapsam dışı (YAPMA):**
- Statik `knowledge.db` dosyasına yazma işlemi ekleme (`?mode=ro` kuralı mutlak).
- SNN hot loop'u bloke eden senkron `Command::output()` çağrısı ekleme.
- Yeni Rust crate ekleme.

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- SNN hot loop'ta sıfır heap tahsisi ve **sıfır bloklama**: `N_CONSOLIDATE` içindeki budama çağrısı en fazla 300 s'de bir kez ve non-blocking `Option<std::process::Child>` (`try_wait()` ile zombi temizliği) üzerinden çalışır.
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`).
- `src/` içinde sıfır `SELF_*` etiketi; Boundary 1 & Boundary 7 korunur.
- `ReadOnlyJailed` modda `search_knowledge` çalışır (salt-okunur okuma), `record_dynamic_knowledge` **yasaktır**.
- **0 MB VRAM:** Tüm dinamik DB çağrıları saf stdlib Python (`sqlite3`).
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`tools/knowledge/dynamic_knowledge.py` (YENİ DOSYA — yalnızca Python stdlib)**
   - Tablo şeması (`dynamic_entries` + `dynamic_fts`), `add`, `search`, `prune` CLI alt komutları ve Python fonksiyonları.
2. **`tools/knowledge/query_knowledge.py`**
   - Satır `230-309`: `--dynamic-db <PATH>` opsiyonel CLI argümanı ekle; statik sonuçları `[ÇEKİRDEK]`, dinamik sonuçları `[DİNAMİK · YYYY-MM-DD · TTL=... · güven=...]` etiketiyle birleşik döndür.
3. **`src/bridge/tool_broker.rs`**
   - Satır `156-188`: `"search_knowledge"` ve `"record_dynamic_knowledge"` (ReadOnlyJailed ve `allow_write=false` korumalı) yönlendirmesi.
   - Satır `468-550`: `tool_search_knowledge` — `KARTOL_DYNAMIC_KNOWLEDGE_DB` (veya `~/.local/state/kartol/dynamic_knowledge.db`) varsa `--dynamic-db` geçir; statik DB yoksa bile dinamik DB varsa aramaya devam et!
   - Yeni metot `tool_record_dynamic_knowledge(...)` ve `tools_schema_json` (`Autonomous` şemasına `record_dynamic_knowledge` ekle).
4. **`src/bin/kartol-daemon.rs`**
   - Satır `2153-2158`: `ActionCore::N_CONSOLIDATE` dalı — 300 s cooldown + non-blocking `Option<std::process::Child>` ile `dynamic_knowledge.py prune` tetikle (yalnızca `dynamic_knowledge.db` dosyası mevcutsa).
5. **`tools/knowledge/test_knowledge.py`**
   - Dinamik DB ekleme, TTL dolumu, `superseded_by` bastırma, birleşik `[ÇEKİRDEK]` + `[DİNAMİK]` çıktı ve `prune` testleri.

---

## 4. Adım Adım Uygulama Talimatı
1. **`tools/knowledge/dynamic_knowledge.py` dosyasını oluştur (stdlib-only):**
   - Varsayılan yol: `DEFAULT_DYNAMIC_DB = os.path.join(os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")), "kartol", "dynamic_knowledge.db")`.
   - SQLite şeması (WAL modu):
     ```sql
     CREATE TABLE IF NOT EXISTS dynamic_entries(
         id            INTEGER PRIMARY KEY,
         text          TEXT NOT NULL,
         source        TEXT NOT NULL,
         lang          TEXT NOT NULL DEFAULT 'tr',
         created_at    INTEGER NOT NULL,
         ttl_secs      INTEGER NOT NULL,
         confidence    REAL NOT NULL,
         superseded_by INTEGER DEFAULT NULL
     );
     CREATE VIRTUAL TABLE IF NOT EXISTS dynamic_fts USING fts5(
         text, content='dynamic_entries', content_rowid='id', tokenize='unicode61'
     );
     ```
   - `add_entry(conn, text, source, ttl_secs=86400, confidence=0.7, lang="tr", supersedes=None, now=None) -> int`:
     - `confidence` değerini `[0.0, 1.0]` aralığına, `ttl_secs` değerini `>= 60` aralığına sıkıştır.
     - Satırı ekle + `dynamic_fts` içine ekle; `supersedes` verildiyse eski satırın `superseded_by = new_id` güncelle.
   - `search_dynamic(conn, query, limit=5, lang=None, now=None)`:
     - Yalnızca aktif kayıtları getir: `superseded_by IS NULL AND (created_at + ttl_secs) > ?` (`now = int(time.time())`).
     - FTS5 BM25 + `LIKE` fallback (aynı `query_knowledge.sanitize_query` desenini kullan).
   - `prune_expired(conn, now=None) -> int`:
     - `DELETE FROM dynamic_entries WHERE (created_at + ttl_secs) <= ? OR superseded_by IS NOT NULL`
     - Eğer silinen satır `> 0` ise `INSERT INTO dynamic_fts(dynamic_fts) VALUES('rebuild')` çalıştır.
   - CLI alt komutları: `add`, `search`, `prune` (`--db`, `--now` test determinizmi için).
2. **`tools/knowledge/query_knowledge.py` birleşik arama:**
   - `--dynamic-db` (opsiyonel) argümanını ekle.
   - Eğer `--db` yoksa VE (`--dynamic-db` yoksa veya diskte mevcut değilse) `"knowledge base not initialized ..."` yazıp `0` dön.
   - Statik `knowledge.db` varsa mevcut akışla sorgula ve her satırı şu biçimde etiketle:
     `[1] [ÇEKİRDEK] (lang=tr, source=..., score=...) <snippet>`
   - `--dynamic-db` diskte mevcutsa `?mode=ro` ile aç, aktif (süresi dolmamış ve `superseded_by IS NULL`) kayıtları ara ve şu biçimde etiketle:
     `[k] [DİNAMİK · YYYY-MM-DD · TTL=3600s · güven=0.85] (lang=tr, source=..., score=...) <snippet>`
     (`YYYY-MM-DD`: `time.strftime("%Y-%m-%d", time.gmtime(created_at))`, `TTL`: `max(0, created_at + ttl_secs - now)`).
   - Birleştirme: statik ve dinamik sonuçları `limit` sınırına kadar (ör. dinamiklerden en fazla `max(1, limit // 2)` ve kalanı çekirdekten veya skora göre dengeli) birleştirip 1'den başlayarak numarala.
   - **Geriye uyumluluk:** `--dynamic-db` verilmediğinde veya dosya yokken mevcut testlerin beklediği `(lang=..., source=..., score=...)` alanları korunur (`[ÇEKİRDEK]` etiketi satırda `[1]`'den sonra yer alır; mevcut `test_knowledge.py` ve `tool_broker.rs` testlerinin hepsinin yeşil kaldığını doğrula!).
3. **`src/bridge/tool_broker.rs`:**
   - `resolve_dynamic_db_path() -> PathBuf`: `KARTOL_DYNAMIC_KNOWLEDGE_DB` varsa onu, yoksa `$HOME/.local/state/kartol/dynamic_knowledge.db` döndür.
   - `tool_search_knowledge`: `dyn_path.exists()` ise `cmd.arg("--dynamic-db").arg(&dyn_path)` ekle. Statik DB yoksa ama `dyn_path.exists()` ise yine `query_knowledge.py`'yi çağır.
   - Yeni `record_dynamic_knowledge` aracı (yalnızca `ToolPolicy::Autonomous` ve `policy_config.allow_write == true`):
     - Parametreler: `text` (zorunlu), `source` (zorunlu), `ttl_secs` (opsiyonel, varsayılan `86400`), `confidence` (opsiyonel, varsayılan `0.7`), `lang` (opsiyonel, varsayılan `"tr"`).
     - `tools/knowledge/dynamic_knowledge.py add` çağrısını doğrudan `Command::new("python3")` argv ile (kabuk interpolasyonu olmadan, 5 sn zaman aşımı, `CUDA_VISIBLE_DEVICES=""`) çalıştırır.
   - `tools_schema_json(ToolPolicy::Autonomous)` içine `record_dynamic_knowledge` şemasını ekle (`ReadOnlyJailed` şemasına **ekleme**).
4. **`src/bin/kartol-daemon.rs` (`N_CONSOLIDATE` budama kancası):**
   - Ana döngü öncesi (soğuk başlangıç):
     - `let mut last_dyn_prune_us: u64 = 0;`
     - `let mut dyn_prune_child: Option<std::process::Child> = None;`
     - `const DYN_PRUNE_INTERVAL_US: u64 = 300_000_000;` (300 sn)
   - Her bilişsel döngüde `if let Some(ref mut ch) = dyn_prune_child { if matches!(ch.try_wait(), Ok(Some(_)) | Err(_)) { dyn_prune_child = None; } }` ile biten çocuğu zombi bırakmadan topla.
   - `ActionCore::N_CONSOLIDATE` kolunda (satır `2153`):
     - Eğer `dyn_prune_child.is_none() && now_us.saturating_sub(last_dyn_prune_us) >= DYN_PRUNE_INTERVAL_US` ise `maybe_spawn_dynamic_prune(&mut last_dyn_prune_us, now_us)` yardımcısını çağır.
     - Yardımcı yalnızca `dynamic_knowledge.db` dosyası diskte mevcutsa ve `tools/knowledge/dynamic_knowledge.py` bulunabiliyorsa `python3 dynamic_knowledge.py prune --db <path>` sürecini `Stdio::null()` ile non-blocking `spawn()` eder.

---

## 5. Yazılacak Testler
1. **`tools/knowledge/test_knowledge.py`:**
   - `test_dynamic_knowledge_add_ttl_supersede_and_prune`:
     - İki kayıt ekler (biri kısa TTL, biri uzun TTL + `supersedes`), aktif aramada eski/bayat kayıtların gizlendiğini, `prune` sonrası kalıcı silindiğini ve FTS5'in sağlam kaldığını doğrular.
   - `test_unified_search_combines_core_and_dynamic_tags`:
     - Hem `knowledge.db` hem `dynamic_knowledge.db` oluşturur, `query_knowledge.main(["--db", ..., "--dynamic-db", ..., "--query", ...])` çıktısında hem `[ÇEKİRDEK]` hem `[DİNAMİK · ` + `TTL=` + `güven=` etiketlerini doğrular.
2. **`src/bridge/tool_broker.rs` (`mod tests`):**
   - `record_and_search_dynamic_knowledge_end_to_end`:
     - `ENV_LOCK` altında `KARTOL_DYNAMIC_KNOWLEDGE_DB` geçici dosya olarak ayarlanır; `ReadOnlyJailed` modda `record_dynamic_knowledge` reddedilir, `Autonomous` modda kayıt eklenir ve `search_knowledge` çıktısında `[DİNAMİK` etiketiyle geri okunur.
3. **`src/bin/kartol-daemon.rs` (`mod tests`):**
   - `dynamic_prune_cooldown_predicate_respects_interval`:
     - Saf bekleme süresi kuralının 300 sn öncesi `false`, sonrası `true` döndüğünü doğrular.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
python3 -m unittest tools/knowledge/test_knowledge.py -v
cargo test --lib bridge::tool_broker -- --nocapture
cargo test --bin kartol-daemon -- --nocapture
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_04` satırını `[x]` yap.
   - `AGENTS.md` içinde `bridge` / `tools/knowledge` ve test sayılarını güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add tools/knowledge/dynamic_knowledge.py tools/knowledge/query_knowledge.py tools/knowledge/test_knowledge.py src/bridge/tool_broker.rs src/bin/kartol-daemon.rs docs/phase17_tasks/README.md AGENTS.md
   git commit -m "feat(knowledge): add writable dynamic_knowledge.db with TTL, unified search, and N_CONSOLIDATE pruning"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_05_curriculum_builder_pro.md`** görevine geç.
