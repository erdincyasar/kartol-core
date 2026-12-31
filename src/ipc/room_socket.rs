//! Shared Unix domain socket (`0o600`) for two-way presence & utterance
//! exchange (`kartol-room` <-> `kartol-daemon`) plus `insights.jsonl` logging.
//!
//! Boundary 7: No `task` or `reward +1/-1` remote-control commands exist here;
//! human presence and utterances arrive strictly as sensory/social events on
//! `SOCIAL_CHANNEL` (63).

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

/// Fixed channel index reserved for social presence/utterances in `ContingencyTracker`.
pub const SOCIAL_CHANNEL: usize = 63;
pub const MAX_PEERS: usize = 8;
/// Maximum accepted line length (in bytes) before the buffer overflow
/// state machine kicks in: oversize lines are dropped, counted, and
/// reported instead of silently leaking trailing garbage.
pub const MAX_LINE_BYTES: usize = 8192;

/// Compute default user-private Unix socket path (`$XDG_RUNTIME_DIR/kartol/kartol.sock`).
pub fn default_socket_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("kartol").join("kartol.sock");
        }
    }
    let euid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/kartol-{}/kartol.sock", euid))
}

/// Prefix an evidence summary with the number of tool calls executed on the
/// LLM turn, so `insights.jsonl` immediately shows whether real tools ran.
/// Returns the summary borrowed unchanged when no tools were used; existing
/// `broadcast_utterance` / `record_insight` signatures stay untouched.
pub fn tool_prefixed_summary<'a>(
    summary: &'a str,
    tool_calls_made: usize,
) -> std::borrow::Cow<'a, str> {
    if tool_calls_made > 0 {
        std::borrow::Cow::Owned(format!("[tools={}] {}", tool_calls_made, summary))
    } else {
        std::borrow::Cow::Borrowed(summary)
    }
}

#[derive(Clone, Debug)]
pub enum RoomInbound {
    PeerEntered,
    PeerLeft,
    HumanUtterance(String),
}

/// Delivery outcome returned by [`RoomServer::broadcast_utterance_verified`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BroadcastDelivery {
    /// Number of connected Unix-socket peers that successfully flushed the frame.
    pub delivered_peers: usize,
    /// Whether the frame was successfully written and flushed to `insights.jsonl`.
    pub wrote_insights: bool,
}

impl BroadcastDelivery {
    /// Returns `true` only when the utterance actually reached at least one
    /// connected peer or was durably flushed to `insights.jsonl`.
    #[inline]
    pub fn is_delivered(&self) -> bool {
        self.delivered_peers > 0 || self.wrote_insights
    }
}

struct Peer {
    stream: UnixStream,
    buf: Vec<u8>,
    /// Set while trailing bytes of a dropped oversize line are being
    /// discarded up to the next `\n`, so multi-chunk oversize lines never
    /// leak their tail as a fake utterance.
    discarding_oversize: bool,
}

/// Non-blocking multi-peer Unix socket server + optional `insights.jsonl` sink.
pub struct RoomServer {
    sock_path: PathBuf,
    listener: UnixListener,
    peers: Vec<Peer>,
    insights: Option<BufWriter<File>>,
    dropped_oversize_lines: u64,
}

impl RoomServer {
    pub fn bind(sock_path: &Path, insights_path: Option<&Path>) -> io::Result<Self> {
        if let Some(parent) = sock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }
        if sock_path.exists() {
            let _ = fs::remove_file(sock_path);
        }

        let listener = UnixListener::bind(sock_path)?;
        fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;

        let insights = match insights_path {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                let f = OpenOptions::new().create(true).append(true).open(p)?;
                Some(BufWriter::new(f))
            }
            None => None,
        };

        Ok(RoomServer {
            sock_path: sock_path.to_path_buf(),
            listener,
            peers: Vec::with_capacity(MAX_PEERS),
            insights,
            dropped_oversize_lines: 0,
        })
    }

    #[inline]
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    #[inline]
    pub fn socket_path(&self) -> &Path {
        &self.sock_path
    }

    /// Total number of oversize (> `MAX_LINE_BYTES`) lines dropped so far.
    #[inline]
    pub fn dropped_oversize_lines(&self) -> u64 {
        self.dropped_oversize_lines
    }

    /// Non-blocking poll for newly arrived peers and newline-delimited utterances.
    pub fn poll_inbound(&mut self, out: &mut Vec<RoomInbound>) {
        // Accept newly entering peers
        loop {
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    if self.peers.len() < MAX_PEERS && stream.set_nonblocking(true).is_ok() {
                        self.peers.push(Peer {
                            stream,
                            buf: Vec::with_capacity(512),
                            discarding_oversize: false,
                        });
                        out.push(RoomInbound::PeerEntered);
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }

        // Drain lines from active peers
        let mut tmp = [0u8; 1024];
        let mut idx = 0usize;
        while idx < self.peers.len() {
            let mut disconnected = false;
            loop {
                match self.peers[idx].stream.read(&mut tmp) {
                    Ok(0) => {
                        disconnected = true;
                        break;
                    }
                    Ok(n) => {
                        let mut slice: &[u8] = &tmp[..n];
                        // Tail-discard state: drop everything up to the first
                        // `\n` so a multi-chunk oversize line never leaks its
                        // trailing garbage as a fake utterance.
                        if self.peers[idx].discarding_oversize {
                            match slice.iter().position(|&b| b == b'\n') {
                                None => {
                                    slice = &[];
                                }
                                Some(nl) => {
                                    self.peers[idx].discarding_oversize = false;
                                    slice = &slice[nl + 1..];
                                }
                            }
                        }
                        if !slice.is_empty() {
                            self.peers[idx].buf.extend_from_slice(slice);
                        }
                        // Extract complete lines
                        while let Some(nl) = self.peers[idx].buf.iter().position(|&b| b == b'\n') {
                            if nl > MAX_LINE_BYTES {
                                // Oversize line: drain and drop it without
                                // emitting a `HumanUtterance`.
                                self.peers[idx].buf.drain(..=nl);
                                self.dropped_oversize_lines =
                                    self.dropped_oversize_lines.saturating_add(1);
                                self.notify_oversize_drop(idx, MAX_LINE_BYTES);
                                continue;
                            }
                            let line_bytes: Vec<u8> = self.peers[idx].buf.drain(..=nl).collect();
                            if let Ok(s) = std::str::from_utf8(&line_bytes) {
                                let trimmed = s.trim();
                                if !trimmed.is_empty() {
                                    let (origin, clean) = match trimmed.strip_prefix("tg:") {
                                        Some(rest) => ("telegram", rest.trim()),
                                        None => ("terminal", trimmed),
                                    };
                                    if !clean.is_empty() {
                                        let t_ms = std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .map(|d| d.as_millis() as u64)
                                            .unwrap_or(0);
                                        self.broadcast_peer_message_except(idx, t_ms, origin, clean);
                                        out.push(RoomInbound::HumanUtterance(clean.to_string()));
                                    }
                                }
                            }
                        }
                        // Still no terminating `\n` and buffer exceeded the
                        // limit: discard the partial line and enter the
                        // tail-discard state until the next `\n` arrives.
                        if self.peers[idx].buf.len() > MAX_LINE_BYTES {
                            self.peers[idx].buf.clear();
                            self.peers[idx].discarding_oversize = true;
                            self.dropped_oversize_lines =
                                self.dropped_oversize_lines.saturating_add(1);
                            self.notify_oversize_drop(idx, MAX_LINE_BYTES);
                        }
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                self.peers.swap_remove(idx);
                out.push(RoomInbound::PeerLeft);
            } else {
                idx += 1;
            }
        }
    }

    /// Broadcast an autonomous utterance from Kartol to all peers and
    /// `insights.jsonl`. The `from` field carries the sender identity so room
    /// clients can label each line (`kartol`, `system`, `insight`, ...).
    pub fn broadcast_utterance(
        &mut self,
        t_ms: u64,
        verdict: &str,
        confidence: f32,
        utterance: &str,
        summary: &str,
    ) {
        let _ = self.broadcast_utterance_verified(t_ms, verdict, confidence, utterance, summary);
    }

    /// Verified variant of [`Self::broadcast_utterance`] that reports how many
    /// peers received the frame and whether `insights.jsonl` flushed cleanly.
    pub fn broadcast_utterance_verified(
        &mut self,
        t_ms: u64,
        verdict: &str,
        confidence: f32,
        utterance: &str,
        summary: &str,
    ) -> BroadcastDelivery {
        let mut frame = String::with_capacity(utterance.len() + summary.len() + 128);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"kartol\",\"verdict\":\"", t_ms);
        push_escaped(&mut frame, verdict);
        let _ = write!(frame, "\",\"confidence\":{:.3},\"text\":\"", confidence);
        push_escaped(&mut frame, utterance);
        frame.push_str("\",\"summary\":\"");
        push_escaped(&mut frame, summary);
        frame.push_str("\"}\n");

        self.write_frame_to_peers_and_insights_verified(frame.as_bytes())
    }

    fn write_frame_to_peers_and_insights(&mut self, bytes: &[u8]) {
        let _ = self.write_frame_to_peers_and_insights_verified(bytes);
    }

    fn write_frame_to_peers_and_insights_verified(&mut self, bytes: &[u8]) -> BroadcastDelivery {
        let mut delivered_peers = 0usize;
        let mut i = 0usize;
        while i < self.peers.len() {
            if self.peers[i].stream.write_all(bytes).is_err()
                || self.peers[i].stream.flush().is_err()
            {
                self.peers.swap_remove(i);
            } else {
                delivered_peers += 1;
                i += 1;
            }
        }

        let wrote_insights = if let Some(ref mut w) = self.insights {
            w.write_all(bytes).is_ok() && w.flush().is_ok()
        } else {
            false
        };

        BroadcastDelivery {
            delivered_peers,
            wrote_insights,
        }
    }

    /// Broadcast a `system` event (peer presence, filtered LLM output, ...) to
    /// all peers and `insights.jsonl` with its own sender header.
    pub fn broadcast_system(&mut self, t_ms: u64, text: &str) {
        let mut frame = String::with_capacity(text.len() + 64);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"system\",\"text\":\"", t_ms);
        push_escaped(&mut frame, text);
        frame.push_str("\"}\n");
        self.write_frame_to_peers_and_insights(frame.as_bytes());
    }

    /// Broadcast an incoming human/peer utterance to all OTHER connected room
    /// peers (`i != sender_idx`) and `insights.jsonl` so messages never echo
    /// back into the terminal that sent them, while Telegram/other clients stay
    /// visible everywhere with their origin tag (`telegram` / `terminal`).
    fn broadcast_peer_message_except(
        &mut self,
        sender_idx: usize,
        t_ms: u64,
        from: &str,
        text: &str,
    ) {
        let mut frame = String::with_capacity(text.len() + from.len() + 64);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"", t_ms);
        push_escaped(&mut frame, from);
        frame.push_str("\",\"text\":\"");
        push_escaped(&mut frame, text);
        frame.push_str("\"}\n");
        let bytes = frame.as_bytes();
        let mut s_idx = sender_idx;
        let mut i = 0usize;
        while i < self.peers.len() {
            if i == s_idx {
                i += 1;
                continue;
            }
            if self.peers[i].stream.write_all(bytes).is_err()
                || self.peers[i].stream.flush().is_err()
            {
                let last = self.peers.len() - 1;
                self.peers.swap_remove(i);
                if s_idx == last {
                    s_idx = i;
                }
            } else {
                i += 1;
            }
        }
        if let Some(ref mut w) = self.insights {
            let _ = w.write_all(bytes);
            let _ = w.flush();
        }
    }

    /// Broadcast an incoming human/peer utterance across all connected room
    /// peers and `insights.jsonl` so messages from Telegram or another client
    /// are visible in every open room terminal.
    pub fn broadcast_peer_message(&mut self, t_ms: u64, from: &str, text: &str) {
        let mut frame = String::with_capacity(text.len() + from.len() + 64);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"", t_ms);
        push_escaped(&mut frame, from);
        frame.push_str("\",\"text\":\"");
        push_escaped(&mut frame, text);
        frame.push_str("\"}\n");
        self.write_frame_to_peers_and_insights(frame.as_bytes());
    }

    /// Notify the offending peer, `insights.jsonl`, and `stderr` that an
    /// oversize line (> `limit` bytes) was dropped from peer `peer_idx`.
    /// Never panics or disconnects solely on a warning write: transient
    /// `WouldBlock`/write errors are ignored.
    fn notify_oversize_drop(&mut self, peer_idx: usize, limit: usize) {
        eprintln!(
            "[room_socket] warning: dropped oversize line (> {} bytes) from peer #{} (total_dropped={})",
            limit,
            peer_idx,
            self.dropped_oversize_lines
        );
        let frame = "{\"t_ms\":0,\"from\":\"system\",\"text\":\"warning: oversize line (>8192 bytes) dropped\"}\n";
        if let Some(peer) = self.peers.get_mut(peer_idx) {
            let _ = peer.stream.write_all(frame.as_bytes());
            let _ = peer.stream.flush();
        }
        if let Some(ref mut w) = self.insights {
            let _ = w.write_all(frame.as_bytes());
            let _ = w.flush();
        }
    }

    /// Record a silent internal insight (endogenous observation) to
    /// `insights.jsonl` only; never broadcast to room peers.
    pub fn record_insight(&mut self, t_ms: u64, verdict: &str, confidence: f32, summary: &str) {
        let mut frame = String::with_capacity(verdict.len() + summary.len() + 96);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"insight\",\"verdict\":\"", t_ms);
        push_escaped(&mut frame, verdict);
        let _ = write!(frame, "\",\"confidence\":{:.3},\"summary\":\"", confidence);
        push_escaped(&mut frame, summary);
        frame.push_str("\"}\n");

        if let Some(ref mut w) = self.insights {
            let _ = w.write_all(frame.as_bytes());
            let _ = w.flush();
        }
    }
}

impl Drop for RoomServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.sock_path);
    }
}

fn push_escaped(out: &mut String, raw: &str) {
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RoomServer, RoomInbound, MAX_LINE_BYTES};
    use std::fs;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;
    use std::time::Duration;

    fn temp_base(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("kartol-room-test-{}-{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn record_insight_writes_file_without_peer_bytes() {
        let base = temp_base("insight");
        let sock = base.join("room.sock");
        let insights = base.join("insights.jsonl");
        let mut server = RoomServer::bind(&sock, Some(&insights)).unwrap();

        // Connect a peer so we can prove `record_insight` sends it nothing.
        let mut peer = UnixStream::connect(&sock).unwrap();
        let mut inbound = Vec::new();
        server.poll_inbound(&mut inbound);
        assert_eq!(server.peer_count(), 1);

        server.record_insight(1234, "SUPPORTED", 0.75, "iç gözlem özeti");

        let text = fs::read_to_string(&insights).unwrap();
        assert!(text.contains("\"from\":\"insight\""), "line: {}", text);
        assert!(text.contains("\"t_ms\":1234"));
        assert!(text.contains("\"verdict\":\"SUPPORTED\""));
        assert!(text.contains("\"confidence\":0.750"));
        assert!(text.contains("iç gözlem özeti"));

        // The connected peer must receive zero bytes.
        peer.set_read_timeout(Some(Duration::from_millis(150))).unwrap();
        let mut buf = [0u8; 64];
        let n = peer.read(&mut buf).unwrap_or(0);
        assert_eq!(n, 0, "record_insight must not broadcast to peers");

        drop(server);
        drop(peer);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn broadcast_utterance_labels_kartol() {
        let base = temp_base("label");
        let sock = base.join("room.sock");
        let insights = base.join("insights.jsonl");
        let mut server = RoomServer::bind(&sock, Some(&insights)).unwrap();

        let mut peer = UnixStream::connect(&sock).unwrap();
        let mut inbound = Vec::new();
        server.poll_inbound(&mut inbound);
        assert_eq!(server.peer_count(), 1);

        server.broadcast_utterance(999, "SUPPORTED", 0.9, "merhaba dünya", "kanıt");

        peer.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        let mut buf = [0u8; 4096];
        let n = peer.read(&mut buf).unwrap_or(0);
        let frame = String::from_utf8_lossy(&buf[..n]);
        assert!(frame.contains("\"from\":\"kartol\""), "frame: {}", frame);
        assert!(frame.contains("merhaba dünya"));

        let log = fs::read_to_string(&insights).unwrap();
        assert!(log.contains("\"from\":\"kartol\""));

        drop(server);
        drop(peer);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn oversize_line_without_newline_increments_counter_notifies_peer_and_discards_tail() {
        let base = temp_base("oversize-no-nl");
        let sock = base.join("room.sock");
        let insights = base.join("insights.jsonl");
        let mut server = RoomServer::bind(&sock, Some(&insights)).unwrap();

        let mut peer = UnixStream::connect(&sock).unwrap();
        let mut inbound = Vec::new();
        server.poll_inbound(&mut inbound);
        assert_eq!(server.peer_count(), 1);

        // Send MAX_LINE_BYTES + 2048 bytes of 'a' with no terminating newline.
        let payload = vec![b'a'; MAX_LINE_BYTES + 2048];
        peer.write_all(&payload).unwrap();
        peer.flush().unwrap();
        server.poll_inbound(&mut inbound);

        assert_eq!(server.dropped_oversize_lines(), 1);
        assert!(
            !inbound
                .iter()
                .any(|m| matches!(m, RoomInbound::HumanUtterance(_))),
            "oversize line must not emit a HumanUtterance: {:?}",
            inbound
        );
        // The offending peer must receive the system warning frame.
        peer.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        let mut rbuf = [0u8; 4096];
        let n = peer.read(&mut rbuf).unwrap_or(0);
        let frame = String::from_utf8_lossy(&rbuf[..n]);
        assert!(frame.contains("\"from\":\"system\""), "frame: {}", frame);
        assert!(frame.contains("oversize line"), "frame: {}", frame);

        // insights.jsonl must log the same warning.
        let log = fs::read_to_string(&insights).unwrap();
        assert!(log.contains("\"from\":\"system\""), "log: {}", log);
        assert!(log.contains("oversize line"), "log: {}", log);

        // Tail garbage followed by a normal line: only the normal line survives.
        inbound.clear();
        peer.write_all(b"tail_garbage\nnormal_msg\n").unwrap();
        peer.flush().unwrap();
        server.poll_inbound(&mut inbound);

        assert_eq!(
            inbound.len(),
            1,
            "tail garbage must be discarded cleanly: {:?}",
            inbound
        );
        assert!(
            matches!(&inbound[0], RoomInbound::HumanUtterance(s) if s == "normal_msg"),
            "expected only HumanUtterance(\"normal_msg\"), got: {:?}",
            inbound
        );

        drop(server);
        drop(peer);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn oversize_single_line_with_newline_is_dropped_without_breaking_next_line() {
        let base = temp_base("oversize-with-nl");
        let sock = base.join("room.sock");
        let insights = base.join("insights.jsonl");
        let mut server = RoomServer::bind(&sock, Some(&insights)).unwrap();

        let mut peer = UnixStream::connect(&sock).unwrap();
        let mut inbound = Vec::new();
        server.poll_inbound(&mut inbound);
        assert_eq!(server.peer_count(), 1);

        // One write: oversize line + newline + a normal line + newline.
        inbound.clear();
        let mut payload = vec![b'x'; MAX_LINE_BYTES + 500];
        payload.push(b'\n');
        payload.extend_from_slice(b"ok_line\n");
        peer.write_all(&payload).unwrap();
        peer.flush().unwrap();
        server.poll_inbound(&mut inbound);

        assert_eq!(server.dropped_oversize_lines(), 1);
        assert_eq!(
            inbound.len(),
            1,
            "only the ok_line utterance must survive: {:?}",
            inbound
        );
        assert!(
            matches!(&inbound[0], RoomInbound::HumanUtterance(s) if s == "ok_line"),
            "expected only HumanUtterance(\"ok_line\"), got: {:?}",
            inbound
        );

        drop(server);
        drop(peer);
        let _ = fs::remove_dir_all(&base);
    }
}
