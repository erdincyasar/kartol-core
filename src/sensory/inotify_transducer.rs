//! Linux `inotify` sensory transducer using raw `libc` syscalls.
//!
//! Translates filesystem events into `EventClass::Telemetry` +
//! `EventSource::External` events mapped via FNV-1a into a sensory neuron
//! range (`REGION_SENSORY`), using a fixed 4 KiB read buffer (zero heap
//! allocation during `poll_into_queue`).

use std::ffi::CString;
use std::io;
use std::mem::size_of;
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};

/// Watch mask: create, modify, delete, move-in, move-out.
const WATCH_MASK: u32 = libc::IN_CREATE
    | libc::IN_MODIFY
    | libc::IN_DELETE
    | libc::IN_MOVED_TO
    | libc::IN_MOVED_FROM;

/// Statistics returned by [`InotifyTransducer::poll_into_queue`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PollStats {
    /// Total raw inotify events read from the kernel.
    pub raw_events: usize,
    /// Events accepted into the `EventQueue`.
    pub enqueued: usize,
    /// Events coalesced (or dropped by full queue) in the 50 ms telemetry window.
    pub coalesced: usize,
    /// Kernel `IN_Q_OVERFLOW` flags observed.
    pub kernel_overflows: usize,
}

/// Non-blocking Linux `inotify` transducer with pre-allocated 4 KiB buffer.
pub struct InotifyTransducer {
    fd: libc::c_int,
    buf: [u8; 4096],
}

impl InotifyTransducer {
    /// Initialize a non-blocking, close-on-exec inotify instance.
    pub fn new() -> io::Result<Self> {
        let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(InotifyTransducer {
            fd,
            buf: [0u8; 4096],
        })
    }

    /// Return the underlying inotify file descriptor for `libc::poll`.
    #[inline]
    pub fn raw_fd(&self) -> libc::c_int {
        self.fd
    }

    /// Add a directory watch (cold setup path).
    pub fn watch_dir(&mut self, path: &Path) -> io::Result<i32> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
        let wd = unsafe { libc::inotify_add_watch(self.fd, c_path.as_ptr(), WATCH_MASK) };
        if wd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(wd)
    }

    /// Drain pending kernel inotify events into `queue` as
    /// `EventClass::Telemetry` + `EventSource::External` (zero heap allocation).
    pub fn poll_into_queue(
        &mut self,
        queue: &mut EventQueue,
        now_us: u64,
        sensory_neuron_range: Range<u32>,
    ) -> PollStats {
        self.poll_into_queue_with_lexicon(queue, now_us, sensory_neuron_range, None)
    }

    /// Drain pending kernel inotify events into `queue` while optionally
    /// binding grounded labels into a pre-allocated [`SensoryLexicon`] (zero heap).
    pub fn poll_into_queue_with_lexicon(
        &mut self,
        queue: &mut EventQueue,
        now_us: u64,
        sensory_neuron_range: Range<u32>,
        mut lexicon: Option<&mut crate::cognition::contingency::SensoryLexicon>,
    ) -> PollStats {
        let mut stats = PollStats::default();
        let span = sensory_neuron_range.end.saturating_sub(sensory_neuron_range.start);
        if span == 0 {
            return stats;
        }
        let header_size = size_of::<libc::inotify_event>();

        loop {
            let n = unsafe {
                libc::read(
                    self.fd,
                    self.buf.as_mut_ptr() as *mut libc::c_void,
                    self.buf.len(),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                let raw = err.raw_os_error().unwrap_or(0);
                if raw == libc::EAGAIN || raw == libc::EWOULDBLOCK {
                    break;
                }
                break;
            }
            if n == 0 {
                break;
            }
            let n = n as usize;
            let mut offset = 0usize;
            while offset + header_size <= n {
                // SAFETY: bounds checked above; `read_unaligned` handles arbitrary alignment.
                let ev: libc::inotify_event = unsafe {
                    core::ptr::read_unaligned(
                        self.buf.as_ptr().add(offset) as *const libc::inotify_event
                    )
                };
                let name_start = offset + header_size;
                let name_len = (ev.len as usize).min(n.saturating_sub(name_start));
                let raw_name = &self.buf[name_start..name_start + name_len];
                let trimmed_len = raw_name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(raw_name.len());
                let name_bytes = &raw_name[..trimmed_len];

                if ev.mask & libc::IN_Q_OVERFLOW != 0 {
                    stats.kernel_overflows += 1;
                } else {
                    stats.raw_events += 1;
                    let h = fnv1a_event_hash(ev.wd, ev.mask, name_bytes);
                    let rel = (h as u32) % span;
                    let neuron = sensory_neuron_range.start + rel;
                    if let Some(ref mut lex) = lexicon {
                        let slot = (rel as usize)
                            % crate::cognition::contingency::LEXICON_SLOTS;
                        lex.bind(slot, name_bytes, ev.mask, now_us);
                    }
                    let accepted = queue.push(Event {
                        t_us: now_us,
                        class: EventClass::Telemetry,
                        source: EventSource::External,
                        neuron,
                        drive: 1.0,
                    });
                    if accepted {
                        stats.enqueued += 1;
                    } else {
                        stats.coalesced += 1;
                    }
                }

                offset = name_start + name_len;
            }
        }

        stats
    }
}

impl Drop for InotifyTransducer {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

/// 64-bit FNV-1a hash over `(wd, mask, name)` bytes.
#[inline]
fn fnv1a_event_hash(wd: i32, mask: u32, name: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in wd.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for b in mask.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in name {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
