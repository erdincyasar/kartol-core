# TASK 01 — `room_socket.rs` Satır Tamponu Taşması Gözlemlenebilirliği

## 1. Görev Özeti ve Tek Hedef
`src/ipc/room_socket.rs` içindeki 8192 bayt satır tamponu taşmasında (`buf.len() > 8192`) yapılan sessiz `.clear()` davranışını kaldır; yerine gözlemlenebilir taşma sayacı (`dropped_oversize_lines`), parça parça gelen aşırı büyük satırın kuyruğunu yutan güvenli durum bayrağı (`discarding_oversize`) ve hem istemciye/loga (`insights.jsonl` + `stderr`) açık bildirim ekle.

**Kapsam dışı (YAPMA):**
- `RoomServer::poll_inbound(&mut self, out: &mut Vec<RoomInbound>)` imzasını değiştirme.
- `kartol-daemon.rs` veya `kartol-room.rs` protokolüne yeni komut ekleme.
- `MAX_PEERS` veya soket izinlerini (`0o600`) değiştirme.

---

## 2. Değişmez Kurallar (Kırmızı Çizgiler)
- SNN hot loop'ta sıfır heap tahsisi (`room_socket.rs` IPC soğuk yolundadır; mevcut tahsis desenini büyütme).
- `Cargo.toml` en fazla 3 runtime crate (`libc`, `rand`, `rand_chacha`) — yeni crate ekleme.
- `src/` içinde sıfır `SELF_*` etiketi.
- Boundary 1 (`HardwareGovernor` ↔ `serotonin` kesin ayrık) ve Boundary 7 (tek seçici `ActionSelection::select_contextual`) korunur.
- `KRTLCHK1..5` ve `URCN1` geriye dönük uyumluluğu korunur.
- **Yalnızca yerel `git commit` at; ASLA `git push` yapma.**

---

## 3. Dokunulacak Dosyalar ve Tam Satır Referansları
1. **`src/ipc/room_socket.rs`**
   - Satır `15-17`: Sabitler (`SOCIAL_CHANNEL`, `MAX_PEERS`) — buraya `pub const MAX_LINE_BYTES: usize = 8192;` ekle.
   - Satır `53-64`: `struct Peer` ve `struct RoomServer` tanımları:
     ```rust
     struct Peer {
         stream: UnixStream,
         buf: Vec<u8>,
         discarding_oversize: bool,
     }
     pub struct RoomServer {
         sock_path: PathBuf,
         listener: UnixListener,
         peers: Vec<Peer>,
         insights: Option<BufWriter<File>>,
         dropped_oversize_lines: u64,
     }
     ```
   - Satır `93-107`: `RoomServer::bind` (yeni alanı `0` ile başlat) ve accessor metotları (`peer_count`, `socket_path`) — `pub fn dropped_oversize_lines(&self) -> u64` ekle.
   - Satır `111-161`: `RoomServer::poll_inbound` — özellikle satır `116-120` (`Peer` oluşturma) ve satır `133-152` (okuma, satır çıkarma ve `buf.len() > 8192` taşma bloğu).
   - Satır `264-355`: `#[cfg(test)] mod tests` — yeni taşma testlerini buraya ekle.
2. **`src/ipc/mod.rs`**
   - Satır `3-5`: `pub use room_socket::{ ... };` listesine `MAX_LINE_BYTES` sabitini ekle.

---

## 4. Adım Adım Uygulama Talimatı
1. **`MAX_LINE_BYTES` sabitini tanımla:** `src/ipc/room_socket.rs` içine `pub const MAX_LINE_BYTES: usize = 8192;` ekle ve `src/ipc/mod.rs` üzerinden dışa aktar.
2. **`Peer` ve `RoomServer` alanlarını güncelle:**
   - `Peer` içine `discarding_oversize: bool` ekle (yeni peer kabulünde `false`).
   - `RoomServer` içine `dropped_oversize_lines: u64` ekle (`bind` içinde `0`), `#[inline] pub fn dropped_oversize_lines(&self) -> u64 { self.dropped_oversize_lines }` metodunu yaz.
3. **Taşma durum makinesini `poll_inbound` içinde uygula (uç durum: tek bir 20 KiB satırın birden fazla `read()` çağrısına bölünmesi):**
   - `Ok(n)` geldiğinde gelen dilimi (`slice = &tmp[..n]`) işle:
     - Eğer `self.peers[idx].discarding_oversize` ise:
       - `slice` içinde ilk `b'\n'` konumunu ara.
       - Bulunamazsa: tüm `slice` atılır, `discarding_oversize` `true` kalır.
       - Bulunursa (`nl`): `discarding_oversize = false` yap ve kalan `&slice[nl + 1..]` parçasını normal tampona ekle.
     - Normal durumda `self.peers[idx].buf.extend_from_slice(remaining)`.
   - Tamamlanmış satırları `\n` üzerinden çıkar:
     - Eğer bir satırın uzunluğu (`nl`, yani `\n` öncesi) `> MAX_LINE_BYTES` ise: bu satırı `HumanUtterance` olarak **yayınlama**; `dropped_oversize_lines` sayacını artır ve taşma bildirimini gönder (Adım 4).
     - Aksi halde mevcut UTF-8 + `trim()` akışıyla `RoomInbound::HumanUtterance` üret.
   - Döngü sonrasında hâlâ `\n` gelmeden `self.peers[idx].buf.len() > MAX_LINE_BYTES` olduysa:
     - `self.peers[idx].buf.clear();`
     - `self.peers[idx].discarding_oversize = true;`
     - `self.dropped_oversize_lines = self.dropped_oversize_lines.saturating_add(1);`
     - Taşma bildirimini gönder (Adım 4).
4. **Açık bildirim (istemci + `insights.jsonl` + `stderr`):**
   - Özel yardımcı metot yaz: `fn notify_oversize_drop(&mut self, peer_idx: usize, limit: usize)`
   - `eprintln!("[room_socket] warning: dropped oversize line (> {} bytes) from peer #{} (total_dropped={})", limit, peer_idx, self.dropped_oversize_lines);`
   - Sabit JSON sistem çerçevesi oluştur:
     `{"t_ms":0,"from":"system","text":"warning: oversize line (>8192 bytes) dropped"}\n`
   - Çerçeveyi **yalnızca ilgili peer'in** `stream.write_all(...)` akışına yaz (non-blocking olduğu için `WouldBlock` veya geçici hata olursa panikleme, yok say).
   - Eğer `self.insights` `Some(ref mut w)` ise aynı çerçeveyi `insights.jsonl` dosyasına da yaz ve `flush()` et.

---

## 5. Yazılacak Testler (`src/ipc/room_socket.rs` → `mod tests`)
1. `oversize_line_without_newline_increments_counter_notifies_peer_and_discards_tail`:
   - Peer `MAX_LINE_BYTES + 2048` bayt `'a'` gönderir (henüz `\n` yok) → `poll_inbound` çağrılır.
   - `server.dropped_oversize_lines() == 1` ve `inbound` içinde `HumanUtterance` yok.
   - Peer'in okuma tarafında `"from":"system"` ve `"oversize line"` uyarısı alınır; `insights.jsonl` aynı uyarıyı içerir.
   - Ardından peer devam kuyruğu `"tail_garbage\nnormal_msg\n"` gönderir → `poll_inbound` yalnızca `"normal_msg"` üretir (`"tail_garbage"` kesinlikle sızmaz!).
2. `oversize_single_line_with_newline_is_dropped_without_breaking_next_line`:
   - Peer tek seferde `(MAX_LINE_BYTES + 500)` bayt `'x'` + `"\nok_line\n"` gönderir.
   - `server.dropped_oversize_lines() == 1`, `inbound` yalnızca `HumanUtterance("ok_line")` içerir.

---

## 6. Doğrulama Komutları (Çalıştır ve Yeşil Gör)
```bash
cargo test --lib ipc::room_socket -- --nocapture
cargo test --test organ_room_phase4 -- --nocapture
cargo clippy --all-targets --all-features
```

---

## 7. Commit Mesajı, Dokümantasyon ve Otomatik Devam
1. Tüm doğrulama komutları yeşil geçtikten sonra:
   - `docs/phase17_tasks/README.md` içinde `TASK_01` satırını `[x]` yap.
   - `AGENTS.md` içinde `ipc` / doğrulama test sayısını gerekirse güncelle.
2. Yalnızca **yerel** commit at (**ASLA `git push` yapma**):
   ```bash
   git add src/ipc/room_socket.rs src/ipc/mod.rs docs/phase17_tasks/README.md AGENTS.md
   git commit -m "fix(ipc): track and notify oversize line drops in RoomServer"
   ```
3. Commit başarılı olduktan sonra durmadan otomatik olarak **`docs/phase17_tasks/TASK_02_efference_copy_urchin_ne.md`** görevine geç.
