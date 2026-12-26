//! Crash-isolated passive X11 desktop sensory transducer.
//!
//! Loads `libX11.so.6` (+ optional `libXss.so.1`) via raw `libc::dlopen`,
//! polls `_NET_ACTIVE_WINDOW` -> `WM_CLASS` / `_NET_WM_NAME` and the
//! screensaver idle time on a background thread, and forwards coalesced
//! zero-heap `DesktopEvent`s through a bounded channel.
//!
//! Privacy: never captures keystrokes, pointer coordinates, or pixels.

use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::time::{Duration, Instant};

pub const LABEL_CAP: usize = 48;
pub const POLL_MS: u64 = 150;
pub const IDLE_THRESHOLD_MS: u64 = 60_000;
pub const COALESCE_WINDOW_MS: u64 = 150;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesktopEventKind {
    WindowFocus,
    IdleChanged,
}

#[derive(Clone, Copy, Debug)]
pub struct DesktopEvent {
    pub kind: DesktopEventKind,
    pub hash: u64,
    pub is_idle: bool,
    pub label: [u8; LABEL_CAP],
    pub label_len: u8,
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl DesktopEvent {
    /// Build an event from a UTF-8 label, truncating on a char boundary within 48 bytes.
    pub fn from_label(kind: DesktopEventKind, label: &str, is_idle: bool) -> Self {
        let mut end = label.len().min(LABEL_CAP);
        while end > 0 && !label.is_char_boundary(end) {
            end -= 1;
        }
        let mut buf = [0u8; LABEL_CAP];
        buf[..end].copy_from_slice(&label.as_bytes()[..end]);
        Self {
            kind,
            hash: fnv1a(label.as_bytes()),
            is_idle,
            label: buf,
            label_len: end as u8,
        }
    }

    pub fn label_str(&self) -> &str {
        std::str::from_utf8(&self.label[..self.label_len as usize]).unwrap_or("")
    }
}

/// Drops unchanged focus hashes / idle states; emits only real transitions.
pub struct EventCoalescer {
    last_focus: Option<u64>,
    last_idle: Option<bool>,
    last_emit: Option<Instant>,
    window: Duration,
}

impl Default for EventCoalescer {
    fn default() -> Self {
        Self::new()
    }
}

impl EventCoalescer {
    pub fn new() -> Self {
        Self {
            last_focus: None,
            last_idle: None,
            last_emit: None,
            window: Duration::from_millis(COALESCE_WINDOW_MS),
        }
    }

    /// Returns `Some(ev)` if `ev` is a real state change.
    pub fn accept(&mut self, ev: DesktopEvent) -> Option<DesktopEvent> {
        self.accept_at(ev, Instant::now())
    }

    pub fn accept_at(&mut self, ev: DesktopEvent, now: Instant) -> Option<DesktopEvent> {
        match ev.kind {
            DesktopEventKind::WindowFocus => {
                if self.last_focus == Some(ev.hash) {
                    return None;
                }
                // Rapid focus flicker inside the window: record, but suppress emission.
                let flicker = self
                    .last_emit
                    .map(|t| now.saturating_duration_since(t) < self.window)
                    .unwrap_or(false)
                    && self.last_focus.is_some();
                self.last_focus = Some(ev.hash);
                if flicker {
                    return None;
                }
            }
            DesktopEventKind::IdleChanged => {
                if self.last_idle == Some(ev.is_idle) {
                    return None;
                }
                self.last_idle = Some(ev.is_idle);
            }
        }
        self.last_emit = Some(now);
        Some(ev)
    }
}

// ---------------- raw X11 FFI (dlopen) ----------------
type Display = libc::c_void;
type Window = libc::c_ulong;
type Atom = libc::c_ulong;

type FnOpen = unsafe extern "C" fn(*const libc::c_char) -> *mut Display;
type FnRoot = unsafe extern "C" fn(*mut Display) -> Window;
type FnIntern = unsafe extern "C" fn(*mut Display, *const libc::c_char, libc::c_int) -> Atom;
#[allow(clippy::type_complexity)]
type FnGetProp = unsafe extern "C" fn(
    *mut Display,
    Window,
    Atom,
    libc::c_long,
    libc::c_long,
    libc::c_int,
    Atom,
    *mut Atom,
    *mut libc::c_int,
    *mut libc::c_ulong,
    *mut libc::c_ulong,
    *mut *mut u8,
) -> libc::c_int;
type FnFree = unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int;
type FnClose = unsafe extern "C" fn(*mut Display) -> libc::c_int;
type XErrorHandler = unsafe extern "C" fn(*mut Display, *mut libc::c_void) -> libc::c_int;
type FnSetErr = unsafe extern "C" fn(XErrorHandler) -> *mut libc::c_void;

/// Non-fatal X11 protocol error handler.
///
/// By default, `libX11` calls `exit(1)` on asynchronous protocol errors such
/// as `BadWindow` when a transient popup/window closes between reading
/// `_NET_ACTIVE_WINDOW` and querying `WM_CLASS` / `_NET_WM_NAME`. Returning 0
/// tells Xlib to ignore the failed request so `XGetWindowProperty` simply
/// returns non-zero and the daemon keeps running.
unsafe extern "C" fn swallow_x11_error(_d: *mut Display, _ev: *mut libc::c_void) -> libc::c_int {
    0
}

#[repr(C)]
struct XssInfo {
    window: Window,
    state: libc::c_int,
    kind: libc::c_int,
    til_or_since: libc::c_ulong,
    idle: libc::c_ulong,
    event_mask: libc::c_ulong,
}
type FnXssQuery = unsafe extern "C" fn(*mut Display, Window, *mut XssInfo) -> libc::c_int;

#[derive(Clone, Copy)]
struct X11Lib {
    open: FnOpen,
    root: FnRoot,
    intern: FnIntern,
    get_prop: FnGetProp,
    free: FnFree,
    close: FnClose,
    set_err: FnSetErr,
    xss: Option<FnXssQuery>,
}
// Function pointers into process-global shared libraries.
unsafe impl Send for X11Lib {}

unsafe fn sym(h: *mut libc::c_void, name: &[u8]) -> *mut libc::c_void {
    libc::dlsym(h, name.as_ptr() as *const libc::c_char)
}

impl X11Lib {
    fn load() -> Option<Self> {
        unsafe {
            let h = libc::dlopen(
                b"libX11.so.6\0".as_ptr() as *const libc::c_char,
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            );
            if h.is_null() {
                return None;
            }
            let s = [
                sym(h, b"XOpenDisplay\0"),
                sym(h, b"XDefaultRootWindow\0"),
                sym(h, b"XInternAtom\0"),
                sym(h, b"XGetWindowProperty\0"),
                sym(h, b"XFree\0"),
                sym(h, b"XCloseDisplay\0"),
                sym(h, b"XSetErrorHandler\0"),
            ];
            if s.iter().any(|p| p.is_null()) {
                libc::dlclose(h);
                return None;
            }
            let set_err = std::mem::transmute::<*mut libc::c_void, FnSetErr>(s[6]);
            // Install the non-fatal X error handler immediately before any X11 requests.
            set_err(swallow_x11_error);
            let hx = libc::dlopen(
                b"libXss.so.1\0".as_ptr() as *const libc::c_char,
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            );
            let xss = if hx.is_null() {
                None
            } else {
                let p = sym(hx, b"XScreenSaverQueryInfo\0");
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut libc::c_void, FnXssQuery>(p))
                }
            };
            Some(Self {
                open: std::mem::transmute::<*mut libc::c_void, FnOpen>(s[0]),
                root: std::mem::transmute::<*mut libc::c_void, FnRoot>(s[1]),
                intern: std::mem::transmute::<*mut libc::c_void, FnIntern>(s[2]),
                get_prop: std::mem::transmute::<*mut libc::c_void, FnGetProp>(s[3]),
                free: std::mem::transmute::<*mut libc::c_void, FnFree>(s[4]),
                close: std::mem::transmute::<*mut libc::c_void, FnClose>(s[5]),
                set_err,
                xss,
            })
        }
    }
}

const ANY_PROPERTY_TYPE: Atom = 0;

/// Reads a property into `out`, returning bytes copied (bounded, no heap).
unsafe fn read_prop(
    lib: &X11Lib,
    d: *mut Display,
    w: Window,
    atom: Atom,
    req_type: Atom,
    out: &mut [u8],
) -> usize {
    let mut actual_type: Atom = 0;
    let mut fmt: libc::c_int = 0;
    let mut n: libc::c_ulong = 0;
    let mut after: libc::c_ulong = 0;
    let mut data: *mut u8 = std::ptr::null_mut();
    let rc = (lib.get_prop)(
        d, w, atom, 0, 64, 0, req_type, &mut actual_type, &mut fmt, &mut n, &mut after, &mut data,
    );
    if rc != 0 || data.is_null() {
        return 0;
    }
    let bytes = match fmt {
        8 => n as usize,
        32 => n as usize * std::mem::size_of::<libc::c_ulong>(),
        16 => n as usize * 2,
        _ => 0,
    };
    let len = bytes.min(out.len());
    std::ptr::copy_nonoverlapping(data, out.as_mut_ptr(), len);
    (lib.free)(data as *mut libc::c_void);
    len
}

struct Session {
    d: *mut Display,
    root: Window,
    a_active: Atom,
    a_name: Atom,
    a_utf8: Atom,
    a_class: Atom,
}

fn run_session(lib: &X11Lib, tx: &SyncSender<DesktopEvent>, stop_on_disconnect: &mut bool) {
    unsafe {
        (lib.set_err)(swallow_x11_error);
        let d = (lib.open)(std::ptr::null());
        if d.is_null() {
            return;
        }
        let s = Session {
            d,
            root: (lib.root)(d),
            a_active: (lib.intern)(d, b"_NET_ACTIVE_WINDOW\0".as_ptr() as _, 0),
            a_name: (lib.intern)(d, b"_NET_WM_NAME\0".as_ptr() as _, 0),
            a_utf8: (lib.intern)(d, b"UTF8_STRING\0".as_ptr() as _, 0),
            a_class: (lib.intern)(d, b"WM_CLASS\0".as_ptr() as _, 0),
        };
        let mut co = EventCoalescer::new();
        let mut label = [0u8; 256];
        loop {
            let mut wbuf = [0u8; 8];
            let n = read_prop(lib, s.d, s.root, s.a_active, ANY_PROPERTY_TYPE, &mut wbuf);
            if n >= std::mem::size_of::<Window>() {
                let win = Window::from_ne_bytes(wbuf);
                if win != 0 {
                    let mut cls = [0u8; 64];
                    let cn = read_prop(lib, s.d, win, s.a_class, ANY_PROPERTY_TYPE, &mut cls);
                    // WM_CLASS = "instance\0class\0" -> use class (second string) if present.
                    let mut parts = cls[..cn].split(|&b| b == 0).filter(|p| !p.is_empty());
                    let first = parts.next().unwrap_or(&[]);
                    let app = parts.next().unwrap_or(first);
                    let mut title = [0u8; 128];
                    let tn = read_prop(lib, s.d, win, s.a_name, s.a_utf8, &mut title);
                    if cn > 0 || tn > 0 {
                        let mut len = 0usize;
                        for &b in app.iter().chain(b":".iter()).chain(title[..tn].iter()) {
                            if len < label.len() {
                                label[len] = b;
                                len += 1;
                            }
                        }
                        let text = match std::str::from_utf8(&label[..len]) {
                            Ok(t) => t,
                            Err(e) => std::str::from_utf8(&label[..e.valid_up_to()]).unwrap_or(""),
                        };
                        let ev = DesktopEvent::from_label(DesktopEventKind::WindowFocus, text, false);
                        if let Some(ev) = co.accept(ev) {
                            if let Err(TrySendError::Disconnected(_)) = tx.try_send(ev) {
                                *stop_on_disconnect = true;
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(q) = lib.xss {
                let mut info: XssInfo = std::mem::zeroed();
                if q(s.d, s.root, &mut info) != 0 {
                    let idle = info.idle as u64 >= IDLE_THRESHOLD_MS;
                    let ev = DesktopEvent::from_label(
                        DesktopEventKind::IdleChanged,
                        if idle { "idle" } else { "active" },
                        idle,
                    );
                    if let Some(ev) = co.accept(ev) {
                        if let Err(TrySendError::Disconnected(_)) = tx.try_send(ev) {
                            *stop_on_disconnect = true;
                            break;
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(POLL_MS));
        }
        (lib.close)(s.d);
    }
}

/// Handle to the background desktop sensory thread.
pub struct DesktopSensoryHandle {
    rx: Receiver<DesktopEvent>,
}

impl DesktopSensoryHandle {
    /// Returns `None` if `DISPLAY` is unset/empty, X11 cannot be loaded, or the display is unreachable.
    pub fn spawn() -> Option<Self> {
        let disp = std::env::var("DISPLAY").ok()?;
        if disp.trim().is_empty() {
            return None;
        }
        let lib = X11Lib::load()?;
        // Probe once: fail fast on headless / invalid display.
        unsafe {
            let d = (lib.open)(std::ptr::null());
            if d.is_null() {
                return None;
            }
            (lib.close)(d);
        }
        let (tx, rx) = sync_channel::<DesktopEvent>(64);
        std::thread::Builder::new()
            .name("kartol-desktop-sensory".into())
            .spawn(move || loop {
                let mut stop = false;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_session(&lib, &tx, &mut stop)
                }));
                let _ = r;
                if stop {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1_000));
            })
            .ok()?;
        Some(Self { rx })
    }

    #[inline]
    pub fn try_recv(&self) -> Option<DesktopEvent> {
        self.rx.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalescer_suppresses_duplicates() {
        let mut c = EventCoalescer::new();
        let t0 = Instant::now();
        let a = DesktopEvent::from_label(DesktopEventKind::WindowFocus, "firefox:a", false);
        let b = DesktopEvent::from_label(DesktopEventKind::WindowFocus, "code:b", false);
        assert!(c.accept_at(a, t0).is_some());
        assert!(c.accept_at(a, t0 + Duration::from_millis(300)).is_none());
        assert!(c.accept_at(b, t0 + Duration::from_millis(600)).is_some());
        let i = DesktopEvent::from_label(DesktopEventKind::IdleChanged, "idle", true);
        let act = DesktopEvent::from_label(DesktopEventKind::IdleChanged, "active", false);
        assert!(c.accept_at(i, t0 + Duration::from_millis(900)).is_some());
        assert!(c.accept_at(i, t0 + Duration::from_millis(1200)).is_none());
        assert!(c.accept_at(act, t0 + Duration::from_millis(1500)).is_some());
    }

    #[test]
    fn from_label_truncates_turkish_utf8() {
        let s = "çğıöşüÇĞİÖŞÜ:şöyle güzel bir pencere başlığı ğğğ";
        let ev = DesktopEvent::from_label(DesktopEventKind::WindowFocus, s, false);
        assert!(ev.label_len as usize <= LABEL_CAP);
        assert!(s.starts_with(ev.label_str()));
        assert!(!ev.label_str().is_empty());
    }

    #[test]
    fn spawn_none_without_display() {
        let prev = std::env::var("DISPLAY").ok();
        std::env::set_var("DISPLAY", "");
        assert!(DesktopSensoryHandle::spawn().is_none());
        std::env::set_var("DISPLAY", ":9999");
        assert!(DesktopSensoryHandle::spawn().is_none());
        match prev {
            Some(v) => std::env::set_var("DISPLAY", v),
            None => std::env::remove_var("DISPLAY"),
        }
    }

    #[test]
    fn bad_window_x11_query_does_not_abort_process() {
        let Some(lib) = X11Lib::load() else {
            return;
        };
        unsafe {
            let d = (lib.open)(std::ptr::null());
            if d.is_null() {
                return;
            }
            let atom = (lib.intern)(d, b"WM_CLASS\0".as_ptr() as _, 0);
            let mut buf = [0u8; 64];
            // Querying a non-existent Window triggers X11 `BadWindow` (opcode 20).
            // Without `XSetErrorHandler`, Xlib calls `exit(1)` and kills the test runner.
            let n = read_prop(&lib, d, 0x7fff_fffe, atom, ANY_PROPERTY_TYPE, &mut buf);
            assert_eq!(n, 0);
            (lib.close)(d);
        }
    }
}
