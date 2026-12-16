//! Dynamic NVML GPU telemetry observer via raw `libc::dlopen`/`dlsym`.
//!
//! Zero external crates, zero heap allocation in `sample()`, and safe
//! graceful fallback (`None`) on hosts without an NVIDIA driver/GPU.
//! Boundary 1: GPU metrics feed ONLY [`crate::governor::HardwareGovernor`],
//! never `NeuromodulatorBus` or `serotonin`.

use std::ffi::c_void;
use std::ptr;

const NVML_SUCCESS: libc::c_int = 0;
const NVML_TEMPERATURE_GPU: libc::c_uint = 0;

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

type NvmlDevice = *mut c_void;
type FnInit = unsafe extern "C" fn() -> libc::c_int;
type FnShutdown = unsafe extern "C" fn() -> libc::c_int;
type FnGetHandle = unsafe extern "C" fn(libc::c_uint, *mut NvmlDevice) -> libc::c_int;
type FnGetMem = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> libc::c_int;
type FnGetTemp = unsafe extern "C" fn(NvmlDevice, libc::c_uint, *mut libc::c_uint) -> libc::c_int;

/// GPU telemetry snapshot (zero-heap Copy struct).
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMetrics {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
    pub temp_c: u32,
}

/// Dynamic NVML observer holding a `dlopen` handle and resolved function pointers.
pub struct NvmlObserver {
    lib_handle: *mut c_void,
    device: NvmlDevice,
    fn_shutdown: FnShutdown,
    fn_get_mem: FnGetMem,
    fn_get_temp: FnGetTemp,
}

// SAFETY: NVML device handles and function pointers are thread-safe to query.
unsafe impl Send for NvmlObserver {}
unsafe impl Sync for NvmlObserver {}

impl NvmlObserver {
    /// Dynamically load `libnvidia-ml.so.1` (fallback `libnvidia-ml.so`),
    /// initialize NVML, and acquire GPU 0. Returns `None` if unavailable.
    pub fn new() -> Option<Self> {
        unsafe {
            let mut handle = libc::dlopen(
                b"libnvidia-ml.so.1\0".as_ptr() as *const libc::c_char,
                libc::RTLD_LAZY,
            );
            if handle.is_null() {
                handle = libc::dlopen(
                    b"libnvidia-ml.so\0".as_ptr() as *const libc::c_char,
                    libc::RTLD_LAZY,
                );
            }
            if handle.is_null() {
                return None;
            }

            let sym_init = libc::dlsym(handle, b"nvmlInit_v2\0".as_ptr() as *const libc::c_char);
            let sym_shutdown =
                libc::dlsym(handle, b"nvmlShutdown\0".as_ptr() as *const libc::c_char);
            let sym_get_handle = libc::dlsym(
                handle,
                b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr() as *const libc::c_char,
            );
            let sym_get_mem = libc::dlsym(
                handle,
                b"nvmlDeviceGetMemoryInfo\0".as_ptr() as *const libc::c_char,
            );
            let sym_get_temp = libc::dlsym(
                handle,
                b"nvmlDeviceGetTemperature\0".as_ptr() as *const libc::c_char,
            );

            if sym_init.is_null()
                || sym_shutdown.is_null()
                || sym_get_handle.is_null()
                || sym_get_mem.is_null()
                || sym_get_temp.is_null()
            {
                libc::dlclose(handle);
                return None;
            }

            let fn_init: FnInit = core::mem::transmute(sym_init);
            let fn_shutdown: FnShutdown = core::mem::transmute(sym_shutdown);
            let fn_get_handle: FnGetHandle = core::mem::transmute(sym_get_handle);
            let fn_get_mem: FnGetMem = core::mem::transmute(sym_get_mem);
            let fn_get_temp: FnGetTemp = core::mem::transmute(sym_get_temp);

            if fn_init() != NVML_SUCCESS {
                libc::dlclose(handle);
                return None;
            }

            let mut device: NvmlDevice = ptr::null_mut();
            if fn_get_handle(0, &mut device) != NVML_SUCCESS || device.is_null() {
                let _ = fn_shutdown();
                libc::dlclose(handle);
                return None;
            }

            Some(NvmlObserver {
                lib_handle: handle,
                device,
                fn_shutdown,
                fn_get_mem,
                fn_get_temp,
            })
        }
    }

    /// Sample GPU VRAM and temperature (zero heap allocation).
    pub fn sample(&self) -> Option<GpuMetrics> {
        unsafe {
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            if (self.fn_get_mem)(self.device, &mut mem) != NVML_SUCCESS {
                return None;
            }
            let mut temp: libc::c_uint = 0;
            if (self.fn_get_temp)(self.device, NVML_TEMPERATURE_GPU, &mut temp) != NVML_SUCCESS {
                return None;
            }
            Some(GpuMetrics {
                total_bytes: mem.total,
                used_bytes: mem.used,
                free_bytes: mem.free,
                temp_c: temp,
            })
        }
    }
}

impl Drop for NvmlObserver {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fn_shutdown)();
            if !self.lib_handle.is_null() {
                libc::dlclose(self.lib_handle);
                self.lib_handle = ptr::null_mut();
            }
        }
    }
}
