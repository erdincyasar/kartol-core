//! Phase 20 — Step 1A (`u-20-1-a`): Zero-heap latest-frame-wins `VisionTransducer`.
//!
//! Binds a non-blocking `UnixDatagram` (Linux local / Android standalone) or
//! `UdpSocket` (tethered Wi-Fi/USB) socket and drains all queued `KOBS/1`
//! datagrams into a fixed `[u8; 512]` stack buffer without allocating on the
//! hot loop. For dorsal observations, strictly keeps only the highest valid
//! `sequence` (latest-frame-wins).

use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::os::unix::net::UnixDatagram;
use std::path::{Path, PathBuf};

use crate::sensory::vision_protocol::{
    decode_packet, encode_attention_request, AttentionRequestPayload, DorsalObservationPayload,
    ExpertLabelPayload, FovealEmbeddingPayload, HealthTelemetryPayload, KobsError, KobsHeader,
    KobsPacket, KOBS_MAX_PACKET_BYTES,
};

/// Cumulative transport statistics for `VisionTransducer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionTransducerStats {
    pub rx_valid: u64,
    pub rx_dropped_stale: u64,
    pub rx_bad_checksum: u64,
    pub rx_truncated: u64,
    pub tx_attention_sent: u64,
    pub tx_attention_failed: u64,
}

/// Zero-heap batch returned by [`VisionTransducer::poll_latest`].
#[derive(Clone, Copy, Debug, Default)]
pub struct VisionPollBatch {
    pub dorsal: Option<(KobsHeader, DorsalObservationPayload)>,
    pub foveal: Option<(KobsHeader, FovealEmbeddingPayload)>,
    pub expert_label: Option<(KobsHeader, ExpertLabelPayload)>,
    pub health: Option<(KobsHeader, HealthTelemetryPayload)>,
}

enum VisionSocket {
    Unix {
        sock: UnixDatagram,
        bound_path: PathBuf,
        peer_path: Option<PathBuf>,
    },
    Udp {
        sock: UdpSocket,
        peer_addr: Option<SocketAddr>,
    },
}

/// Non-blocking, zero-heap `KOBS/1` receiver and attention-request sender.
pub struct VisionTransducer {
    socket: VisionSocket,
    rx_buf: [u8; KOBS_MAX_PACKET_BYTES],
    tx_buf: [u8; KOBS_MAX_PACKET_BYTES],
    last_dorsal_seq: u64,
    last_foveal_seq: u64,
    last_expert_seq: u64,
    tx_seq: u64,
    stats: VisionTransducerStats,
}

impl VisionTransducer {
    /// Bind a non-blocking `UnixDatagram` socket at `path` (removes stale socket file if present).
    pub fn bind_unix<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let bound_path = path.as_ref().to_path_buf();
        if bound_path.exists() {
            let _ = std::fs::remove_file(&bound_path);
        }
        let sock = UnixDatagram::bind(&bound_path)?;
        sock.set_nonblocking(true)?;
        Ok(Self {
            socket: VisionSocket::Unix {
                sock,
                bound_path,
                peer_path: None,
            },
            rx_buf: [0u8; KOBS_MAX_PACKET_BYTES],
            tx_buf: [0u8; KOBS_MAX_PACKET_BYTES],
            last_dorsal_seq: 0,
            last_foveal_seq: 0,
            last_expert_seq: 0,
            tx_seq: 0,
            stats: VisionTransducerStats::default(),
        })
    }

    /// Bind a non-blocking `UdpSocket` (e.g. `0.0.0.0:9720` for Tethered Android mode).
    pub fn bind_udp(addr: &str) -> io::Result<Self> {
        let sock = UdpSocket::bind(addr)?;
        sock.set_nonblocking(true)?;
        Ok(Self {
            socket: VisionSocket::Udp {
                sock,
                peer_addr: None,
            },
            rx_buf: [0u8; KOBS_MAX_PACKET_BYTES],
            tx_buf: [0u8; KOBS_MAX_PACKET_BYTES],
            last_dorsal_seq: 0,
            last_foveal_seq: 0,
            last_expert_seq: 0,
            tx_seq: 0,
            stats: VisionTransducerStats::default(),
        })
    }

    /// Set the peer Unix socket path for sending `AttentionRequest` packets back to the adapter.
    pub fn set_unix_peer<P: AsRef<Path>>(&mut self, peer: P) {
        if let VisionSocket::Unix { peer_path, .. } = &mut self.socket {
            *peer_path = Some(peer.as_ref().to_path_buf());
        }
    }

    /// Set the peer UDP address for sending `AttentionRequest` packets back to the adapter.
    pub fn set_udp_peer(&mut self, peer: SocketAddr) {
        if let VisionSocket::Udp { peer_addr, .. } = &mut self.socket {
            *peer_addr = Some(peer);
        }
    }

    /// Drain all pending datagrams non-blockingly and return the newest valid observation(s).
    /// Zero heap allocation on the hot path.
    pub fn poll_latest(&mut self) -> VisionPollBatch {
        let mut batch = VisionPollBatch::default();
        // Bound drain iterations per tick so a flood can never starve the SNN loop.
        for _ in 0..256 {
            let recv_res = match &mut self.socket {
                VisionSocket::Unix { sock, peer_path, .. } => {
                    match sock.recv_from(&mut self.rx_buf) {
                        Ok((n, addr)) => {
                            if let Some(p) = addr.as_pathname() {
                                let should_update = match peer_path.as_deref() {
                                    Some(cur) => cur != p,
                                    None => true,
                                };
                                if should_update {
                                    *peer_path = Some(p.to_path_buf());
                                }
                            }
                            Ok(n)
                        }
                        Err(e) => Err(e),
                    }
                }
                VisionSocket::Udp { sock, peer_addr } => match sock.recv_from(&mut self.rx_buf) {
                    Ok((n, src)) => {
                        if peer_addr.is_none() {
                            *peer_addr = Some(src);
                        }
                        Ok(n)
                    }
                    Err(e) => Err(e),
                },
            };

            let n = match recv_res {
                Ok(n) => n,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            };

            match decode_packet(&self.rx_buf[..n]) {
                Ok(KobsPacket::Dorsal(hdr, payload)) => {
                    if hdr.sequence > self.last_dorsal_seq {
                        if batch.dorsal.is_some() {
                            self.stats.rx_dropped_stale += 1;
                        }
                        self.last_dorsal_seq = hdr.sequence;
                        self.stats.rx_valid += 1;
                        batch.dorsal = Some((hdr, payload));
                    } else {
                        self.stats.rx_dropped_stale += 1;
                    }
                }
                Ok(KobsPacket::Foveal(hdr, payload)) => {
                    if hdr.sequence > self.last_foveal_seq {
                        if batch.foveal.is_some() {
                            self.stats.rx_dropped_stale += 1;
                        }
                        self.last_foveal_seq = hdr.sequence;
                        self.stats.rx_valid += 1;
                        batch.foveal = Some((hdr, payload));
                    } else {
                        self.stats.rx_dropped_stale += 1;
                    }
                }
                Ok(KobsPacket::ExpertLabel(hdr, payload)) => {
                    if hdr.sequence > self.last_expert_seq {
                        self.last_expert_seq = hdr.sequence;
                        self.stats.rx_valid += 1;
                        batch.expert_label = Some((hdr, payload));
                    } else {
                        self.stats.rx_dropped_stale += 1;
                    }
                }
                Ok(KobsPacket::Health(hdr, payload)) => {
                    self.stats.rx_valid += 1;
                    batch.health = Some((hdr, payload));
                }
                Ok(KobsPacket::AttentionRequest(_, _)) => {
                    // Inbound attention requests are ignored by the core.
                }
                Err(KobsError::BadChecksum) => {
                    self.stats.rx_bad_checksum += 1;
                }
                Err(_) => {
                    self.stats.rx_truncated += 1;
                }
            }
        }
        batch
    }

    /// Convenience wrapper returning only the newest dorsal observation.
    pub fn poll_latest_dorsal(&mut self) -> Option<(KobsHeader, DorsalObservationPayload)> {
        self.poll_latest().dorsal
    }

    /// Send a non-blocking top-down `AttentionRequestPayload` back to the vision adapter.
    pub fn send_attention_request(
        &mut self,
        timestamp_ns: u64,
        req: &AttentionRequestPayload,
    ) -> bool {
        self.tx_seq = self.tx_seq.wrapping_add(1);
        let Ok(n) = encode_attention_request(&mut self.tx_buf, 0, self.tx_seq, timestamp_ns, req)
        else {
            self.stats.tx_attention_failed += 1;
            return false;
        };

        let sent = match &self.socket {
            VisionSocket::Unix {
                sock,
                peer_path: Some(peer),
                ..
            } => sock.send_to(&self.tx_buf[..n], peer).is_ok(),
            VisionSocket::Udp {
                sock,
                peer_addr: Some(peer),
            } => sock.send_to(&self.tx_buf[..n], peer).is_ok(),
            _ => false,
        };

        if sent {
            self.stats.tx_attention_sent += 1;
        } else {
            self.stats.tx_attention_failed += 1;
        }
        sent
    }

    pub fn stats(&self) -> VisionTransducerStats {
        self.stats
    }
}

impl Drop for VisionTransducer {
    fn drop(&mut self) {
        if let VisionSocket::Unix { bound_path, .. } = &self.socket {
            let _ = std::fs::remove_file(bound_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensory::vision_protocol::encode_dorsal;
    use std::time::Instant;

    #[test]
    fn vision_transducer_unix_latest_frame_wins_under_burst() {
        let sock_path = format!(
            "/tmp/kartol_vision_test_{}.sock",
            std::process::id()
        );
        let mut rx = VisionTransducer::bind_unix(&sock_path).expect("bind_unix");
        let tx = UnixDatagram::unbound().expect("unbound");

        let mut buf = [0u8; KOBS_MAX_PACKET_BYTES];
        for seq in 1..=20u64 {
            let mut p = DorsalObservationPayload {
                frame_id: seq * 10,
                global_luma_mean: (seq as u8) * 5,
                ..DorsalObservationPayload::default()
            };
            p.grid_saliency_q8[0] = seq as u8;
            let n = encode_dorsal(&mut buf, 0, seq, seq * 1_000_000, &p).expect("encode");
            tx.send_to(&buf[..n], &sock_path).expect("send_to");
        }

        let t0 = Instant::now();
        let got = rx.poll_latest_dorsal().expect("expected latest dorsal");
        let elapsed_us = t0.elapsed().as_micros();

        assert_eq!(got.0.sequence, 20);
        assert_eq!(got.1.frame_id, 200);
        assert_eq!(got.1.grid_saliency_q8[0], 20);
        let st = rx.stats();
        assert_eq!(st.rx_dropped_stale, 19);
        assert_eq!(st.rx_bad_checksum, 0);
        // Average decode+drain per packet well under 5 µs in release (allow generous 5000 µs in debug).
        assert!(elapsed_us < 50_000, "unexpectedly slow drain: {elapsed_us} us");
    }
}
