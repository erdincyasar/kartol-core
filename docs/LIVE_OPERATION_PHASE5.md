# LIVE_OPERATION_PHASE5 — Canlı `Qwen4-35B-A3B` Çalıştırma Rehberi

Hedef donanım: **AMD Ryzen 7 7735HS + NVIDIA RTX 4060 Laptop (8 GB VRAM) + 48 GB DDR5**, Pop!_OS 22.04.
Üç terminalde çalışır: `llama-server` → `kartol-daemon` → `kartol-room`.

---

## Terminal 1 — `llama-server` (`Qwen4-35B-A3B`)

```bash
llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -ngl 999 -fa -ctk q8_0 -ctv q8_0 \
  -ot "blk\..*exps\..*=CPU"
```

- `-ot "blk\..*exps\..*=CPU"`: MoE uzman (expert) katmanlarını CPU'ya iter; attention/shared katmanlar VRAM'de kalır → 8 GB bütçesi.
- `-ctk q8_0 -ctv q8_0`: KV cache q8_0 kuantalama (VRAM tasarrufu).
- `enable_thinking: false` gönderin (istemci tarafında); `LlmOrgan` ayrıştırıcısı `<thinking>` sızıntılarına karşı dayanıklıdır ama istemcide kapalı tutulmalı.
- Doğrulama: `curl -s http://127.0.0.1:8080/health` → `{"status":"ok"}`.

## Terminal 2 — `kartol-daemon`

Tam otonom mod:

```bash
./target/release/kartol-daemon \
  --watch ~/kartol-watch \
  --checkpoint /tmp/kartol.chk \
  --checkpoint-secs 30 \
  --room \
  --llm-endpoint 127.0.0.1:8080 \
  --llm-model qwen4-35b \
  --llm-api-key "$OPENAI_API_KEY"
```

> **Görev 09:** `--llm-model` yoksa varsayılan `qwen4-35b-a3b` kullanılır (`KARTOL_LLM_MODEL` ortam
> değişkeniyle de verilebilir). `--llm-api-key` hiç verilmezse anahtar `KARTOL_LLM_API_KEY` →
> `OPENAI_API_KEY` sırasıyla aranır; hiçbiri yoksa istekler anahtarsız gider (llama-server/Ollama
> uyumluluğu). Anahtar yalnızca `Authorization: Bearer` HTTP başlığına yazılır; hiçbir log, JSONL
> çıktısı ya da hata mesajına asla sızdırılmaz. Doğrulama: `test_llm_organ_bearer_auth_header_optional`.

> **Sticky VRAM muafiyeti (`ea19b82`):** `--llm-endpoint` verildiğinde `HardwareGovernor.regime_b_sticky`
> açılır ve ~7.5 GB'lık Regime B VRAM muafiyeti tüm çalışma boyunca sabit kalır: paylaşılan
> `llama-server`'ın VRAM'i yüzünden LLM yanıtı döndükten sonra çekirdek tekrar `Braked`'e kilitlenmez.
> GPU termal freni (`>= 92 C`) ile CPU/RAM korumaları aynen sıkı uygulanmaya devam eder.
> Doğrulama: `tests/governor_sticky.rs` (4 test).

Güvenli test modu (dosya yazma kilitli, `run_command` salt-okunur):

```bash
./target/release/kartol-daemon --watch ~/kartol-watch --checkpoint /tmp/kartol.chk \
  --checkpoint-secs 30 --room --llm-endpoint 127.0.0.1:8080 --sandbox-readonly
```

Daemon çöküp yeniden başlatılırsa aynı `--checkpoint` dosyasıyla `--resume` ekleyin — `KRTLCHK2` bilişsel durumu (kontingency, STDP, DMN) kesintisiz devam eder.

## Terminal 3 — `kartol-room`

```bash
./target/release/kartol-room
```

- Etkileşimli REPL: `/status` (daemon'ın `insights.jsonl` son 3 satırı), `/quit` (çıkış).
- Daemon kapalıyken sokete her 1 sn'de bir otomatik yeniden bağlanır; daemon geri geldiğinde `[kartol] <metin>` anlık düşer. Sınırlı deneme: `--reconnect-retries N`.

---

## Sorun Giderme

1. **`llama-server` kapalıyken `LlmBackoff`:** `N_SUMMON_LLM` çağrıları üstel backoff'a girer (2 s → 4 s → … 60 s tavan), başarıda sıfırlanır. Regime A otonomisi (`< 1 ms` SNN döngüsü) kesintisiz sürer; daemon çökmez.
2. **GPU `>= 92 C` termal fren:** `HardwareGovernor` `Braked` durumuna geçer (`metabolic_throttle = 0.1`) ve summon tamamen atlanır; soğuyunca `Recovering` ile kademeli geri döner. Fan/termal durumu `nvidia-smi -q -d TEMPERATURE` ile izleyin. Not: paylaşılan `--llm-endpoint` modunda VRAM muafiyeti sticky'dir (`ea19b82`) — yalnızca termal/CPU/RAM frenleri devreye girer; VRAM doluluğu tek başına çekirdeği durdurmaz.
3. **`KRTLCHK1 -> KRTLCHK2` yükseltme:** Eski v1 checkpoint dosyaları `--resume` ile temiz şekilde v2'ye yüklenir (legacy uyumluluk testi: `tests/persistence_phase5.rs`); yeni kayıtlar daima `KRTLCHK2` sihirli baytıyla yazılır.
4. **`--sandbox-readonly` güvenli test modu:** Canlı LLM/donanım etkilemeden önce `HostToolBroker` yazma araçlarını (`write_file`, `append_file`, `run_command` yazma) kilitler; yalnızca gözlem + öğrenme döngüsü çalışır.

---

## Doğrulama (bu rehberle eşleşen otomatik testler)

- `tests/soak_phase5.rs::test_phase5_endurance_and_krtlchk2_continuity` — 10 sn'lik otonom yaşam döngüsü, burst + quiet dosya olayları, `KRTLCHK2` checkpoint sürekliliği, izole `--room` soketi üzerinden `--resume` kesintisiz devamı.
- `tests/regime_phase3.rs` — RTX 4060 VRAM devri (`0 MiB` delta, `0` zombie).
- `tests/live_organ_phase5.rs` — canlı `llama-server` parser dayanıklılığı + `kartol-room` REPL/otomatik yeniden bağlanma.