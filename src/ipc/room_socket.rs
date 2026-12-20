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

struct Peer {
    stream: UnixStream,
    buf: Vec<u8>,
}

/// Non-blocking multi-peer Unix socket server + optional `insights.jsonl` sink.
pub struct RoomServer {
    sock_path: PathBuf,
    listener: UnixListener,
    peers: Vec<Peer>,
    insights: Option<BufWriter<File>>,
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
                        self.peers[idx].buf.extend_from_slice(&tmp[..n]);
                        // Extract complete lines
                        while let Some(nl) = self.peers[idx].buf.iter().position(|&b| b == b'\n') {
                            let line_bytes: Vec<u8> = self.peers[idx].buf.drain(..=nl).collect();
                            if let Ok(s) = std::str::from_utf8(&line_bytes) {
                                let trimmed = s.trim();
                                if !trimmed.is_empty() {
                                    out.push(RoomInbound::HumanUtterance(trimmed.to_string()));
                                }
                            }
                        }
                        if self.peers[idx].buf.len() > 8192 {
                            self.peers[idx].buf.clear();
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
        let mut frame = String::with_capacity(utterance.len() + summary.len() + 128);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"kartol\",\"verdict\":\"", t_ms);
        push_escaped(&mut frame, verdict);
        let _ = write!(frame, "\",\"confidence\":{:.3},\"text\":\"", confidence);
        push_escaped(&mut frame, utterance);
        frame.push_str("\",\"summary\":\"");
        push_escaped(&mut frame, summary);
        frame.push_str("\"}\n");

        let bytes = frame.as_bytes();
        let mut i = 0usize;
        while i < self.peers.len() {
            if self.peers[i].stream.write_all(bytes).is_err()
                || self.peers[i].stream.flush().is_err()
            {
                self.peers.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if let Some(ref mut w) = self.insights {
            let _ = w.write_all(bytes);
            let _ = w.flush();
        }
    }

    /// Broadcast a `system` event (peer presence, filtered LLM output, ...) to
    /// all peers and `insights.jsonl` with its own sender header.
    pub fn broadcast_system(&mut self, t_ms: u64, text: &str) {
        let mut frame = String::with_capacity(text.len() + 64);
        let _ = write!(frame, "{{\"t_ms\":{},\"from\":\"system\",\"text\":\"", t_ms);
        push_escaped(&mut frame, text);
        frame.push_str("\"}\n");

        let bytes = frame.as_bytes();
        let mut i = 0usize;
        while i < self.peers.len() {
            if self.peers[i].stream.write_all(bytes).is_err()
                || self.peers[i].stream.flush().is_err()
            {
                self.peers.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if let Some(ref mut w) = self.insights {
            let _ = w.write_all(bytes);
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
    use super::RoomServer;
    use std::fs;
    use std::io::Read;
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
}
