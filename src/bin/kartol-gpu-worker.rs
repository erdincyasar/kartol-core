//! KARTOL-CC v2.4 Faz 3 — Isolated Child-Process GPU Worker (`kartol-gpu-worker`).
//!
//! Runs exclusively in Regime A. When `RegimeManager` transitions to Regime B
//! (`Qwen4-35B-A3B` / `llama.cpp`), this process receives `SIGTERM` and exits,
//! allowing the OS/driver to reclaim 100% of its CUDA context VRAM.

use std::ffi::c_void;
use std::io::{self, Write};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use kartol_core::arena::neuron_arena::NeuronArena;
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::persistence::{load_checkpoint, save_checkpoint_atomic, CheckpointState};
use kartol_core::plasticity::stdp_three_factor::apply_multiplicative_scaling;

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = handle_signal as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &sa, ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, ptr::null_mut());
    }
}

/// Optional real CUDA driver probe via `dlopen("libcuda.so.1")` (32 MiB VRAM alloc).
struct CudaProbe {
    lib: *mut c_void,
    ctx: *mut c_void,
    dptr: u64,
    fn_mem_free: Option<unsafe extern "C" fn(u64) -> libc::c_int>,
    fn_ctx_destroy: Option<unsafe extern "C" fn(*mut c_void) -> libc::c_int>,
}

impl CudaProbe {
    fn try_init(alloc_bytes: usize) -> Option<Self> {
        type CuInit = unsafe extern "C" fn(libc::c_uint) -> libc::c_int;
        type CuDeviceGet = unsafe extern "C" fn(*mut libc::c_int, libc::c_int) -> libc::c_int;
        type CuCtxCreate =
            unsafe extern "C" fn(*mut *mut c_void, libc::c_uint, libc::c_int) -> libc::c_int;
        type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> libc::c_int;
        type CuMemFree = unsafe extern "C" fn(u64) -> libc::c_int;
        type CuCtxDestroy = unsafe extern "C" fn(*mut c_void) -> libc::c_int;

        unsafe {
            let lib = libc::dlopen(
                b"libcuda.so.1\0".as_ptr() as *const libc::c_char,
                libc::RTLD_LAZY,
            );
            if lib.is_null() {
                eprintln!("warn: libcuda.so.1 not found; running gpu-worker in CPU-worker mode");
                return None;
            }
            let s_init = libc::dlsym(lib, b"cuInit\0".as_ptr() as *const libc::c_char);
            let s_dev = libc::dlsym(lib, b"cuDeviceGet\0".as_ptr() as *const libc::c_char);
            let s_ctx = libc::dlsym(lib, b"cuCtxCreate_v2\0".as_ptr() as *const libc::c_char);
            let s_alloc = libc::dlsym(lib, b"cuMemAlloc_v2\0".as_ptr() as *const libc::c_char);
            let s_free = libc::dlsym(lib, b"cuMemFree_v2\0".as_ptr() as *const libc::c_char);
            let s_destroy = libc::dlsym(lib, b"cuCtxDestroy_v2\0".as_ptr() as *const libc::c_char);

            if s_init.is_null() || s_dev.is_null() || s_ctx.is_null() || s_alloc.is_null() {
                libc::dlclose(lib);
                return None;
            }

            let cu_init: CuInit = core::mem::transmute(s_init);
            let cu_device_get: CuDeviceGet = core::mem::transmute(s_dev);
            let cu_ctx_create: CuCtxCreate = core::mem::transmute(s_ctx);
            let cu_mem_alloc: CuMemAlloc = core::mem::transmute(s_alloc);
            let fn_mem_free: Option<CuMemFree> = if s_free.is_null() {
                None
            } else {
                Some(core::mem::transmute(s_free))
            };
            let fn_ctx_destroy: Option<CuCtxDestroy> = if s_destroy.is_null() {
                None
            } else {
                Some(core::mem::transmute(s_destroy))
            };

            if cu_init(0) != 0 {
                libc::dlclose(lib);
                return None;
            }
            let mut dev: libc::c_int = 0;
            if cu_device_get(&mut dev, 0) != 0 {
                libc::dlclose(lib);
                return None;
            }
            let mut ctx: *mut c_void = ptr::null_mut();
            if cu_ctx_create(&mut ctx, 0, dev) != 0 || ctx.is_null() {
                libc::dlclose(lib);
                return None;
            }
            let mut dptr: u64 = 0;
            if cu_mem_alloc(&mut dptr, alloc_bytes) != 0 {
                if let Some(destroy) = fn_ctx_destroy {
                    let _ = destroy(ctx);
                }
                libc::dlclose(lib);
                return None;
            }

            Some(CudaProbe {
                lib,
                ctx,
                dptr,
                fn_mem_free,
                fn_ctx_destroy,
            })
        }
    }
}

impl Drop for CudaProbe {
    fn drop(&mut self) {
        unsafe {
            if self.dptr != 0 {
                if let Some(f) = self.fn_mem_free {
                    let _ = f(self.dptr);
                }
                self.dptr = 0;
            }
            if !self.ctx.is_null() {
                if let Some(f) = self.fn_ctx_destroy {
                    let _ = f(self.ctx);
                }
                self.ctx = ptr::null_mut();
            }
            if !self.lib.is_null() {
                libc::dlclose(self.lib);
                self.lib = ptr::null_mut();
            }
        }
    }
}

fn main() -> io::Result<()> {
    install_signal_handlers();

    let mut checkpoint: Option<PathBuf> = None;
    let mut probe_cuda = false;
    let mut hold_until_signal = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--checkpoint" => {
                if let Some(p) = args.next() {
                    checkpoint = Some(PathBuf::from(p));
                }
            }
            "--probe-cuda" => probe_cuda = true,
            "--hold-until-signal" => hold_until_signal = true,
            _ => {}
        }
    }

    // Optional real CUDA context + 32 MiB VRAM allocation.
    let _cuda_guard = if probe_cuda {
        CudaProbe::try_init(32 * 1024 * 1024)
    } else {
        None
    };

    // Optional offline batch consolidation + weak-synapse pruning on checkpoint.
    if let Some(ref chk_path) = checkpoint {
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(2048);
        let mut bus = NeuromodulatorBus::default();
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

        if let Ok(t_us) = load_checkpoint(chk_path, &mut arena, &mut slabs, &mut bus, &mut dmn) {
            let _ = apply_multiplicative_scaling(&arena, &mut slabs, 16.0);
            let _ = slabs.prune_weak_synapses(0.05);
            let state = CheckpointState {
                t_us,
                arena: &arena,
                slabs: &slabs,
                bus: &bus,
                dmn: &dmn,
            };
            save_checkpoint_atomic(chk_path, &state)?;
        }
    }

    if hold_until_signal {
        let mut out = io::stdout();
        out.write_all(b"READY\n")?;
        out.flush()?;
        while !SHUTDOWN.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    Ok(())
}
