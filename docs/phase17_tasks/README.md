# `kartol-core` Faz 17+ — `Qwen4-35B-A3B` Modüler Uygulama Görev Paketi

Bu dizin, `kartol-core` (`HEAD 6faad04`) kaynak kodu satır satır incelenerek doğrulanmış 7 atomik geliştirme görevini içerir. Her görev dosyası, yerel **`Qwen4-35B-A3B`** geliştirici modelinin tek başına, belirsizliğe düşmeden, bağlam kaybetmeden uygulayıp doğrulayabileceği biçimde tasarlanmıştır.

---

## Çalışma Protokolü (`Qwen4-35B` İçin Zorunlu Akış)

Her görev dosyasında (`TASK_01` → `TASK_07`) sırayla şu döngüyü uygula:

1. **Oku ve Kırmızı Çizgileri Doğrula:** Görev dosyasındaki satır referanslarını ve değişmez kuralları kontrol et; kapsam dışı dosyalara dokunma.
2. **Uygula:** Adım adım talimatları birebir uygula.
3. **Ana Testleri Yaz ve Profesyonel Doğrulama Yap:** Görevde belirtilen tüm yeni birim/entegrasyon testlerini yaz; `cargo test`, `cargo clippy --all-targets --all-features` ve ilgili `python3 -m unittest` komutlarının tamamını **yeşil (0 hata, 0 yeni uyarı)** gör.
4. **Dokümanları Güncelle:**
   - Bu dosyadaki (`docs/phase17_tasks/README.md`) ilgili görevin kutusunu `[ ]` → `[x]` olarak işaretle.
   - `AGENTS.md` içindeki ilgili modül/doğrulama satırlarını (yeni test sayısı, yeni CLI bayrağı veya yeni dosya varsa) kısa ve doğru biçimde güncelle.
5. **Yerel Commit At (ASLA `git push` YAPMA):** Görev dosyasındaki hazır conventional commit mesajı ile yalnızca yerel `git commit` at.
6. **Otomatik Devam Et:** Görev yeşil bittiğinde rutin onay beklemeden doğrudan sıradaki `TASK_XX` dosyasına geç. Yalnızca kaynak kodda gerçek bir çelişki veya çözülemeyen derleme/test engeli çıkarsa dur ve raporla.

---

## Değişmez Mimari Kırmızı Çizgiler (Tüm Görevlerde Geçerli)

- **Zero-Heap SNN Hot Loop:** `NeuronArena`, `SynapseSlabAllocator`, `EventQueue`, `EpisodicBuffer` ve `SequencePredictionOrgan::step_token` sıcak yollarında heap tahsisi (`Vec` büyümesi, `String`, `Box`) **yasaktır**.
- **Bağımlılık Hijyeni (`Cargo.toml`):** Runtime bağımlılıkları en fazla 3 crate olarak kalır (`libc`, `rand`, `rand_chacha`). Yeni Rust crate ekleme.
- **Sıfır `SELF_*` Etiketi:** `src/` altında yeni `SELF_*` etiketi/makrosu ekleme.
- **Boundary 1:** `HardwareGovernor` / `SafetyMachine` ↔ `NeuromodulatorBus.serotonin` kesinlikle ayrıktır; donanım metrikleri asla serotonini sürmez.
- **Boundary 7:** Tek eylem seçicisi `ActionSelection::select_contextual`'dır; merkezi `if/else` eylem ağacı yasaktır.
- **Geriye Dönük Uyumluluk:** `KRTLCHK1..5` checkpoint yükleyicileri ve `URCN1` (128 nöron) ağırlık formatı %100 korunur.
- **0 MB VRAM (Canlı Daemon / Araçlar):** Canlı `kartol-daemon` ve `tool_broker.rs` araç çağrıları GPU/CUDA VRAM kullanamaz.
- **Git Güvenliği:** Yalnızca yerel `git commit` at; **ASLA `git push` yapma**.

---

## Görev İndeksi ve Bağımlılık Sırası

| Durum | Sıra | Görev Dosyası | Dokunulan Dosyalar | Bağımlılık |
|---|---|---|---|---|
| [ ] | 01 | [TASK_01_room_socket_overflow.md](TASK_01_room_socket_overflow.md) | `src/ipc/room_socket.rs`, `src/ipc/mod.rs` | Yok |
| [ ] | 02 | [TASK_02_efference_copy_urchin_ne.md](TASK_02_efference_copy_urchin_ne.md) | `src/bin/kartol-daemon.rs` | Yok |
| [ ] | 03 | [TASK_03_tool_broker_hybrid_search.md](TASK_03_tool_broker_hybrid_search.md) | `tools/knowledge/query_knowledge.py`, `src/bridge/tool_broker.rs`, `tools/knowledge/test_knowledge.py` | Yok |
| [ ] | 04 | [TASK_04_dynamic_knowledge_db.md](TASK_04_dynamic_knowledge_db.md) | `tools/knowledge/dynamic_knowledge.py`, `tools/knowledge/query_knowledge.py`, `src/bridge/tool_broker.rs`, `src/bin/kartol-daemon.rs` | `TASK_03` |
| [ ] | 05 | [TASK_05_curriculum_builder_pro.md](TASK_05_curriculum_builder_pro.md) | `tools/knowledge/build_knowledge.py`, `tools/knowledge/cloud_pilot_runner.py`, `tools/knowledge/test_knowledge.py` | Yok |
| [ ] | 06 | [TASK_06_urchin_urcn2_256.md](TASK_06_urchin_urcn2_256.md) | `src/cognition/sequence_organ.rs`, `src/persistence/checkpoint.rs`, `src/bin/kartol-daemon.rs`, `tools/urchin/export_urcn1.py`, `tools/urchin/train_urchin.py`, `tests/phase9_urchin_equiv.rs` | `TASK_02` |
| [ ] | 07 | [TASK_07_forecast_ledger_and_graduation_gate.md](TASK_07_forecast_ledger_and_graduation_gate.md) | `tools/eval/forecast_ledger.py`, `tools/eval/kcc_gate_1.py`, `tools/eval/test_eval.py` | `TASK_04` |

---

## Mimari İnceleme Notları (`HEAD 6faad04`)

Kaynak kod incelemesinde tespit edilen ve ilgili görev dosyalarında açıkça çözülen kritik noktalar:

1. **`TASK_03` (0 MB VRAM Riski):** `tools/knowledge/query_knowledge.py:183` şu an `SentenceTransformer(model_name)` çağrısını `device` belirtmeden yapıyor (CUDA varsa VRAM ayırır). Görev 03'te `--device cpu` varsayılanı ve `CUDA_VISIBLE_DEVICES=""` koruması zorunlu kılınmıştır.
2. **`TASK_05` (CLI Bayrak Çakışması):** `tools/knowledge/cloud_pilot_runner.py:153` içinde `--profile` bayrağı halihazırda donanım profili (`auto|local-gpu|kaggle-2xt4|cpu`) için kullanılmaktadır. Çakışmayı önlemek için `build_knowledge.py` tarafında `--profile pro-curriculum`, `cloud_pilot_runner.py` tarafında ise `--mode pro-curriculum` kullanılacaktır.
3. **`TASK_06` (`KRTLCHK5` Uyumluluğu):** `src/persistence/checkpoint.rs:877-885` içinde URCHIN çalışma durumu `1` baytlık varlık etiketi + sabit 128-nöron boyutla (`RUNTIME_STATE_BYTES`) okunmaktadır. `URCN2` (256 nöron) için etiket değeri `2` olarak genişletilerek mevcut tüm `KRTLCHK1..5` dosyaları %100 bozulmadan korunur.
