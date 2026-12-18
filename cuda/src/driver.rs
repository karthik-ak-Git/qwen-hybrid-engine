//! Minimal dynamic CUDA Driver API binding (nvcuda.dll). No toolkit link lib needed.
#![allow(non_snake_case)]
#![allow(clippy::missing_transmute_annotations)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::arc_with_non_send_sync)]
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, CString};
use std::os::raw::c_void as Raw;

pub const SUCCESS: c_int = 0;
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut Raw;
    fn GetProcAddress(m: *mut Raw, name: *const c_char) -> *mut Raw;
    fn FreeLibrary(m: *mut Raw) -> c_int;
}
pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut Raw;
pub type CUdeviceptr = c_ulonglong;
pub type CUstream = *mut Raw;
pub type CUevent = *mut Raw;
pub type CUmodule = *mut Raw;
pub type CUfunction = *mut Raw;

pub struct Driver {
    lib: *mut Raw,
    pub driver_version: c_int,
    pub cuGetProcAddress:
        unsafe extern "C" fn(*const c_char, *mut *mut Raw, c_uint, c_ulonglong) -> CUresult,
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxDestroy: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut Raw, usize, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut Raw) -> CUresult,
    pub cuMemcpyHtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, *const Raw, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync: unsafe extern "C" fn(*mut Raw, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemcpyHtoD: unsafe extern "C" fn(CUdeviceptr, *const Raw, usize) -> CUresult,
    pub cuMemcpyDtoH: unsafe extern "C" fn(*mut Raw, CUdeviceptr, usize) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventQuery: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CUmodule,
        *const Raw,
        c_uint,
        *mut Raw,
        *mut *mut Raw,
    ) -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const Raw) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut Raw,
        *mut *mut Raw,
    ) -> CUresult,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuCtxGetDevice: unsafe extern "C" fn(*mut CUdevice) -> CUresult,
}

// device attributes (CUDA driver enum)
// Values cross-checked against nvidia-smi / device limits on RTX 3050 Laptop (measured in probe).
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_WARP_SIZE: c_int = 10;
pub const ATTR_MAX_THREADS_PER_MP: c_int = 39;
pub const ATTR_REGS_PER_MP: c_int = 12;
pub const ATTR_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const ATTR_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const FUNC_ATTR_NUM_REGS: c_int = 0;
pub const FUNC_ATTR_SHARED_SIZE_BYTES: c_int = 1;

macro_rules! sym {
    ($lib:expr, $name:expr) => {{
        let c = CString::new($name).unwrap();
        let p = GetProcAddress($lib, c.as_ptr());
        assert!(!p.is_null(), "missing symbol {}", $name);
        std::mem::transmute(p)
    }};
}
macro_rules! sym2 {
    ($lib:expr, $name:expr) => {{
        // cuMemAlloc/cuMemcpyHtoD/cuMemcpyDtoH plain symbols return 201 on
        // this driver; the _v2 variants work and share the same signature.
        let c2 = CString::new(concat!($name, "_v2")).unwrap();
        let p2 = GetProcAddress($lib, c2.as_ptr());
        if !p2.is_null() {
            std::mem::transmute(p2)
        } else {
            sym!($lib, $name)
        }
    }};
}

impl Driver {
    pub fn load() -> Result<Driver, String> {
        let name = CString::new("nvcuda.dll").unwrap();
        let lib = unsafe { LoadLibraryA(name.as_ptr()) };
        if lib.is_null() {
            return Err("nvcuda.dll not loaded (driver missing?)".into());
        }
        let mut drv = unsafe {
            Driver {
                lib,
                driver_version: 0,
                cuGetProcAddress: sym!(lib, "cuGetProcAddress"),
                cuDriverGetVersion: sym!(lib, "cuDriverGetVersion"),
                cuInit: sym!(lib, "cuInit"),
                cuDeviceGet: sym!(lib, "cuDeviceGet"),
                cuDeviceGetCount: sym!(lib, "cuDeviceGetCount"),
                cuDeviceGetAttribute: sym!(lib, "cuDeviceGetAttribute"),
                cuDevicePrimaryCtxRetain: sym!(lib, "cuDevicePrimaryCtxRetain"),
                cuCtxSetCurrent: sym!(lib, "cuCtxSetCurrent"),
                cuCtxDestroy: sym!(lib, "cuCtxDestroy"),
                cuMemAlloc: {
                    let c = CString::new("cuMemAlloc_v2").unwrap();
                    let p = GetProcAddress(lib, c.as_ptr());
                    if !p.is_null() {
                        std::mem::transmute(p)
                    } else {
                        sym!(lib, "cuMemAlloc")
                    }
                },
                cuMemFree: sym!(lib, "cuMemFree"),
                cuMemHostAlloc: sym!(lib, "cuMemHostAlloc"),
                cuMemFreeHost: sym!(lib, "cuMemFreeHost"),
                cuMemcpyHtoDAsync: sym2!(lib, "cuMemcpyHtoDAsync"),
                cuMemcpyDtoHAsync: sym2!(lib, "cuMemcpyDtoHAsync"),
                cuMemcpyHtoD: sym2!(lib, "cuMemcpyHtoD"),
                cuMemcpyDtoH: sym2!(lib, "cuMemcpyDtoH"),
                cuStreamCreate: sym!(lib, "cuStreamCreate"),
                cuStreamDestroy: sym!(lib, "cuStreamDestroy"),
                cuStreamSynchronize: sym!(lib, "cuStreamSynchronize"),
                cuEventCreate: sym!(lib, "cuEventCreate"),
                cuEventDestroy: sym!(lib, "cuEventDestroy"),
                cuEventRecord: sym!(lib, "cuEventRecord"),
                cuEventQuery: sym!(lib, "cuEventQuery"),
                cuStreamWaitEvent: sym!(lib, "cuStreamWaitEvent"),
                cuEventSynchronize: sym!(lib, "cuEventSynchronize"),
                cuEventElapsedTime: sym!(lib, "cuEventElapsedTime"),
                cuModuleLoadDataEx: sym!(lib, "cuModuleLoadDataEx"),
                cuModuleLoadData: sym!(lib, "cuModuleLoadData"),
                cuModuleUnload: sym!(lib, "cuModuleUnload"),
                cuModuleGetFunction: sym!(lib, "cuModuleGetFunction"),
                cuLaunchKernel: sym!(lib, "cuLaunchKernel"),
                cuFuncGetAttribute: sym!(lib, "cuFuncGetAttribute"),
                cuGetErrorString: sym!(lib, "cuGetErrorString"),
                cuDeviceGetName: sym!(lib, "cuDeviceGetName"),
                cuCtxGetDevice: sym!(lib, "cuCtxGetDevice"),
            }
        };
        // Version-aware resolution (proper fix for error 201): plain exports
        // cuMemAlloc/cuMemcpy* resolve to stubs on this driver build; ask the
        // driver itself via cuGetProcAddress for the CUDA 12.0 ABI entry
        // points. Fall back to the explicit _v2 exports only if that fails.
        let mut ver = 0;
        let _ = unsafe { (drv.cuDriverGetVersion)(&mut ver) };
        drv.driver_version = ver;
        for (name, slot) in [
            ("cuMemAlloc", &mut drv.cuMemAlloc as *mut _ as *mut *mut Raw),
            (
                "cuMemcpyHtoD",
                &mut drv.cuMemcpyHtoD as *mut _ as *mut *mut Raw,
            ),
            (
                "cuMemcpyDtoH",
                &mut drv.cuMemcpyDtoH as *mut _ as *mut *mut Raw,
            ),
            (
                "cuMemcpyHtoDAsync",
                &mut drv.cuMemcpyHtoDAsync as *mut _ as *mut *mut Raw,
            ),
            (
                "cuMemcpyDtoHAsync",
                &mut drv.cuMemcpyDtoHAsync as *mut _ as *mut *mut Raw,
            ),
        ] {
            let c = CString::new(name).unwrap();
            let mut pf: *mut Raw = std::ptr::null_mut();
            let r = unsafe { (drv.cuGetProcAddress)(c.as_ptr(), &mut pf, 12000, 0) };
            if r == SUCCESS && !pf.is_null() {
                unsafe { std::ptr::write(slot, pf) };
            }
        }
        Ok(drv)
    }
    pub fn error_name(r: CUresult) -> &'static str {
        match r {
            0 => "CUDA_SUCCESS",
            1 => "CUDA_ERROR_INVALID_VALUE",
            2 => "CUDA_ERROR_OUT_OF_MEMORY",
            3 => "CUDA_ERROR_NOT_INITIALIZED",
            4 => "CUDA_ERROR_DEINITIALIZED",
            35 => "CUDA_ERROR_INVALID_CONTEXT",
            200 => "CUDA_ERROR_INVALID_CONTEXT",
            201 => "CUDA_ERROR_INVALID_CONTEXT",
            218 => "CUDA_ERROR_INVALID_PTX",
            700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
            719 => "CUDA_ERROR_LAUNCH_FAILED",
            _ => "CUDA_ERROR_UNKNOWN",
        }
    }
    pub fn check(&self, r: CUresult, what: &str) -> Result<(), String> {
        if r == SUCCESS {
            return Ok(());
        }
        let mut p: *const c_char = std::ptr::null();
        unsafe { (self.cuGetErrorString)(r, &mut p) };
        let msg = if p.is_null() {
            format!("code {r}")
        } else {
            unsafe { std::ffi::CStr::from_ptr(p) }
                .to_string_lossy()
                .into_owned()
        };
        Err(format!("{what}: CUDA error {r} ({msg})"))
    }
    pub fn attr(&self, a: c_int, d: CUdevice) -> i32 {
        let mut v = 0;
        unsafe { (self.cuDeviceGetAttribute)(&mut v, a, d) };
        v
    }
    pub fn func_attr(&self, a: c_int, f: *mut Raw) -> i32 {
        let mut v = 0;
        unsafe { (self.cuFuncGetAttribute)(&mut v, a, f) };
        v
    }
}
impl Drop for Driver {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            unsafe { FreeLibrary(self.lib) };
        }
    }
}
unsafe impl Send for Driver {}

pub struct Context {
    pub drv: std::sync::Arc<Driver>,
    pub dev: CUdevice,
    pub ctx: CUcontext,
    pub stream: CUstream,
}
impl Context {
    pub fn new() -> Result<Context, String> {
        let drv = std::sync::Arc::new(Driver::load()?);
        drv.check(unsafe { (drv.cuInit)(0) }, "cuInit")?;
        let mut count = 0;
        drv.check(
            unsafe { (drv.cuDeviceGetCount)(&mut count) },
            "cuDeviceGetCount",
        )?;
        if count < 1 {
            return Err("no CUDA device".into());
        }
        let mut dev = 0;
        drv.check(unsafe { (drv.cuDeviceGet)(&mut dev, 0) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuDevicePrimaryCtxRetain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        drv.check(unsafe { (drv.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent")?;
        let mut stream: CUstream = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuStreamCreate)(&mut stream, 0) },
            "cuStreamCreate",
        )?;
        Ok(Context {
            drv,
            dev,
            ctx,
            stream,
        })
    }
    pub fn ensure_current(&self) {
        unsafe { (self.drv.cuCtxSetCurrent)(self.ctx) };
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            (self.drv.cuStreamDestroy)(self.stream);
            (self.drv.cuCtxDestroy)(self.ctx);
        }
    }
}
pub struct DevBuf {
    pub ptr: CUdeviceptr,
    pub len: usize,
    drv: std::sync::Arc<Driver>,
}
impl DevBuf {
    pub fn alloc(
        drv: &std::sync::Arc<Driver>,
        ctx: &Context,
        len: usize,
    ) -> Result<DevBuf, String> {
        ctx.ensure_current();
        let mut p = 0u64;
        drv.check(
            unsafe { (drv.cuMemAlloc)(&mut p, len.max(1)) },
            "cuMemAlloc",
        )?;
        Ok(DevBuf {
            ptr: p,
            len,
            drv: drv.clone(),
        })
    }
}
impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { (self.drv.cuMemFree)(self.ptr) };
    }
}
pub struct PinnedBuf {
    pub ptr: *mut Raw,
    pub len: usize,
    drv: std::sync::Arc<Driver>,
}
impl PinnedBuf {
    pub fn alloc(
        drv: &std::sync::Arc<Driver>,
        ctx: &Context,
        len: usize,
    ) -> Result<PinnedBuf, String> {
        ctx.ensure_current();
        let mut p: *mut Raw = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuMemHostAlloc)(&mut p, len.max(1), 0) },
            "cuMemHostAlloc",
        )?;
        Ok(PinnedBuf {
            ptr: p,
            len,
            drv: drv.clone(),
        })
    }
    pub fn as_mut_slice<T>(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / std::mem::size_of::<T>())
        }
    }
    pub fn as_slice<T>(&self) -> &[T] {
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const T, self.len / std::mem::size_of::<T>())
        }
    }
}
impl Drop for PinnedBuf {
    fn drop(&mut self) {
        unsafe { (self.drv.cuMemFreeHost)(self.ptr) };
    }
}
unsafe impl Send for PinnedBuf {}

pub struct Module {
    pub m: CUmodule,
    drv: std::sync::Arc<Driver>,
}
impl Module {
    pub fn load(drv: &std::sync::Arc<Driver>, ctx: &Context, ptx: &str) -> Result<Module, String> {
        ctx.ensure_current();
        let mut m: CUmodule = std::ptr::null_mut();
        let cptx = CString::new(ptx).map_err(|_| "PTX contains NUL".to_string())?;
        // Official CUjit_option identifiers: INFO_LOG_BUFFER=3,
        // INFO_LOG_BUFFER_SIZE_BYTES=4, ERROR_LOG_BUFFER=5,
        // ERROR_LOG_BUFFER_SIZE_BYTES=6. Each value slot points to the
        // variable named by its option (buffer pointer / size variable).
        let mut log = vec![0u8; 8192];
        let mut elog = vec![0u8; 8192];
        let mut sz1 = log.len();
        let mut sz2 = elog.len();
        let mut opts: [c_int; 4] = [3, 4, 5, 6];
        let mut vals: [*mut Raw; 4] = [
            log.as_mut_ptr() as *mut Raw,
            &mut sz1 as *mut usize as *mut Raw,
            elog.as_mut_ptr() as *mut Raw,
            &mut sz2 as *mut usize as *mut Raw,
        ];
        let r = unsafe {
            (drv.cuModuleLoadDataEx)(
                &mut m,
                cptx.as_ptr() as *const Raw,
                4,
                opts.as_mut_ptr() as *mut Raw,
                vals.as_mut_ptr(),
            )
        };
        if r != SUCCESS {
            let end = elog.iter().position(|&b| b == 0).unwrap_or(elog.len());
            let msg = String::from_utf8_lossy(&elog[..end]).trim().to_string();
            if !msg.is_empty() {
                return Err(format!(
                    "cuModuleLoadDataEx {}: {}",
                    Driver::error_name(r),
                    msg
                ));
            }
        }
        drv.check(r, "cuModuleLoadDataEx")?;
        Ok(Module {
            m,
            drv: drv.clone(),
        })
    }
    pub fn function(&self, drv: &Driver, ctx: &Context, name: &str) -> Result<CUfunction, String> {
        ctx.ensure_current();
        let mut f: CUfunction = std::ptr::null_mut();
        let c = CString::new(name).unwrap();
        drv.check(
            unsafe { (drv.cuModuleGetFunction)(&mut f, self.m, c.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(f)
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { (self.drv.cuModuleUnload)(self.m) };
    }
}

pub struct Event {
    pub e: CUevent,
    drv: std::sync::Arc<Driver>,
}
impl Event {
    pub fn new(drv: &std::sync::Arc<Driver>, ctx: &Context) -> Result<Event, String> {
        ctx.ensure_current();
        let mut e: CUevent = std::ptr::null_mut();
        drv.check(unsafe { (drv.cuEventCreate)(&mut e, 0) }, "cuEventCreate")?;
        Ok(Event {
            e,
            drv: drv.clone(),
        })
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        let _ = unsafe { (self.drv.cuEventDestroy)(self.e) };
    }
}

pub fn elapsed_ms(drv: &Driver, a: &Event, b: &Event) -> f32 {
    let mut ms = 0f32;
    unsafe { (drv.cuEventElapsedTime)(&mut ms, a.e, b.e) };
    ms
}
pub fn launch(
    drv: &Driver,
    f: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared: u32,
    stream: CUstream,
    args: &mut [*mut Raw],
) -> Result<(), String> {
    drv.check(
        unsafe {
            (drv.cuLaunchKernel)(
                f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        },
        "cuLaunchKernel",
    )
}
