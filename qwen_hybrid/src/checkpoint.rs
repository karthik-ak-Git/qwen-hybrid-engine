use crate::safetensors::{TensorIndex, TensorInfo};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// Window size for shard mappings. Only a few windows are resident at once,
/// bounding both process commit charge and working set (the previous
/// whole-shard mappings committed the entire 19.4 GB checkpoint).
#[cfg(windows)]
const WINDOW_LEN: u64 = 256 << 20;
#[cfg(windows)]
const WINDOW_CACHE_CAP: usize = 3;

/// Resident mapped-window count. Default 3 (CLI/memory-bound mode);
/// serve mode raises it via QWEN_WINDOW_CACHE_CAP so dense weights stay
/// mapped across tokens instead of re-faulting from SSD every token.
#[cfg(windows)]
fn window_cache_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("QWEN_WINDOW_CACHE_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(WINDOW_CACHE_CAP)
            .clamp(1, 32)
    })
}
#[cfg(windows)]
const ALLOC_GRANULARITY: u64 = 65536;

struct Shard {
    filename: String,
    #[cfg(windows)]
    async_file: Option<File>,
    index: TensorIndex,
    file: Mutex<File>,
}

/// Static direct-access metadata for one tensor in a checkpoint shard.
///
/// The index is intentionally independent of residency. A future V3 planner
/// can update residency and active-buffer ownership without changing the
/// immutable checkpoint map.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorAccess {
    pub filename: String,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
    pub format: &'static str,
    pub name: String,
    pub shard_id: usize,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub shape: Vec<u64>,
    pub dtype: crate::safetensors::DType,
    pub alignment_bytes: u64,
}

/// One mapped window of one shard file (Windows).
#[cfg(windows)]
struct WindowMapping {
    _reservation: crate::memory::Reservation,
    shard_id: usize,
    start: u64,
    len: usize,
    base: usize,
    map_handle: usize,
}

#[cfg(windows)]
impl WindowMapping {
    fn map(file: &File, shard_id: usize, start: u64, len: usize, file_len: u64) -> Option<Self> {
        const FILE_MAP_READ: u32 = 0x0001;
        const PAGE_READONLY: u32 = 0x02;
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileMappingA(
                file: *mut std::ffi::c_void,
                attributes: *const std::ffi::c_void,
                protect: u32,
                max_size_high: u32,
                max_size_low: u32,
                name: *const u8,
            ) -> *mut std::ffi::c_void;
            fn MapViewOfFile(
                map: *mut std::ffi::c_void,
                access: u32,
                offset_high: u32,
                offset_low: u32,
                num_bytes: usize,
            ) -> *mut std::ffi::c_void;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        use std::os::windows::io::AsRawHandle;
        if len == 0 {
            return None;
        }
        let reservation = crate::memory::MAPPED.reserve(len as u64)?;
        let handle = unsafe {
            CreateFileMappingA(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                (file_len >> 32) as u32,
                file_len as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return None;
        }
        let base = unsafe {
            MapViewOfFile(
                handle,
                FILE_MAP_READ,
                (start >> 32) as u32,
                start as u32,
                len,
            )
        };
        if base.is_null() {
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }
        Some(Self {
            _reservation: reservation,
            shard_id,
            start,
            len,
            base: base as usize,
            map_handle: handle as usize,
        })
    }
}

#[cfg(windows)]
impl Drop for WindowMapping {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn UnmapViewOfFile(base: *const std::ffi::c_void) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        unsafe {
            UnmapViewOfFile(self.base as *const std::ffi::c_void);
            CloseHandle(self.map_handle as *mut std::ffi::c_void);
        }
    }
}

pub struct Checkpoint {
    shards: Vec<Shard>,
    tensors: HashMap<String, (usize, TensorInfo)>,
    #[cfg(windows)]
    windows: Mutex<Vec<WindowMapping>>,
}

impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self, String> {
        let mut paths = fs::read_dir(root)
            .map_err(|e| format!("reading checkpoint directory: {e}"))?
            .map(|entry| entry.map(|entry| entry.path()).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        paths.retain(|path| path.extension().is_some_and(|ext| ext == "safetensors"));
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no Safetensors shards in {}", root.display()));
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        for path in paths {
            let mut file =
                File::open(&path).map_err(|e| format!("opening {}: {e}", path.display()))?;
            crate::profile::record_file_open();
            let index = TensorIndex::read(&mut file)
                .map_err(|e| format!("indexing {}: {e}", path.display()))?;
            let shard_id = shards.len();
            for (name, tensor) in index.iter() {
                index
                    .data_start
                    .checked_add(tensor.offset)
                    .and_then(|s| s.checked_add(tensor.nbytes))
                    .filter(|&end| end <= index.data_start + index.data_len)
                    .ok_or_else(|| format!("invalid shard extent for {name}"))?;
                if tensors
                    .insert(name.to_string(), (shard_id, tensor.clone()))
                    .is_some()
                {
                    return Err(format!("tensor {name} appears in multiple shards"));
                }
            }
            shards.push(Shard {
                filename: path
                    .file_name()
                    .ok_or("missing shard filename")?
                    .to_string_lossy()
                    .into_owned(),
                #[cfg(windows)]
                async_file: if std::env::var_os("QWEN_OVERLAPPED").is_some() {
                    use std::os::windows::fs::OpenOptionsExt;
                    let handle = std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED)
                        .open(&path)
                        .map_err(|e| e.to_string())?;
                    crate::profile::record_file_open();
                    Some(handle)
                } else {
                    None
                },
                index,
                file: Mutex::new(file),
            });
        }

        Ok(Self {
            shards,
            tensors,
            #[cfg(windows)]
            windows: Mutex::new(Vec::new()),
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|(_, tensor)| tensor)
    }

    /// Return a deterministic, shard-aware tensor index for V3 planning.
    pub fn weight_index(&self) -> Vec<TensorAccess> {
        let mut entries: Vec<_> = self
            .tensors
            .iter()
            .map(|(name, (shard_id, tensor))| {
                let id = |marker: &str| name.split_once(marker)?.1.split('.').next()?.parse().ok();
                let expert = id(".experts.");
                let byte_offset = self.shards[*shard_id].index.data_start + tensor.offset;
                TensorAccess {
                    filename: self.shards[*shard_id].filename.clone(),
                    layer: id("layers."),
                    expert,
                    format: match (expert, name.rsplit('.').next()) {
                        (Some(_), Some("merged_weight")) => "colibri-int4",
                        (Some(_), Some("qs")) => "colibri-scales",
                        _ => "native",
                    },
                    name: name.clone(),
                    shard_id: *shard_id,
                    byte_offset,
                    byte_length: tensor.nbytes,
                    shape: tensor.shape.clone(),
                    dtype: tensor.dtype,
                    alignment_bytes: 1 << byte_offset.trailing_zeros().min(6),
                }
            })
            .collect();
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        entries
    }

    pub fn read_indexed(&self, entry: &TensorAccess, out: &mut [u8]) -> Result<(), String> {
        let (id, start, len) = self.tensor_location(&entry.name)?;
        let shard = &self.shards[id];
        if (id, start, len) != (entry.shard_id, entry.byte_offset, entry.byte_length)
            || entry.filename != shard.filename
            || len != out.len() as u64
        {
            return Err("inconsistent tensor extent".into());
        }
        let mut file = shard.file.lock().map_err(|_| "shard lock poisoned")?;
        file.seek(SeekFrom::Start(start))
            .and_then(|_| file.read_exact(out))
            .map_err(|e| e.to_string())
    }

    pub(crate) fn overlapped(&self) -> bool {
        #[cfg(windows)]
        return self.shards[0].async_file.is_some();
        #[cfg(not(windows))]
        false
    }

    pub(crate) fn expert_bytes(&self, name: &str, out: &mut [u8]) -> Result<(), String> {
        #[cfg(windows)]
        if self.overlapped() {
            use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
            use windows_sys::Win32::{
                Foundation::ERROR_IO_PENDING,
                Storage::FileSystem::ReadFile,
                System::{
                    Threading::CreateEventW,
                    IO::{GetOverlappedResult, OVERLAPPED},
                },
            };
            let (shard, offset, len) = self.tensor_location(name)?;
            if len != out.len() as u64 || len > u32::MAX as u64 {
                return Err("invalid expert read length".into());
            }
            let file = self.shards[shard]
                .async_file
                .as_ref()
                .unwrap()
                .as_raw_handle();
            // A separate event per outstanding operation is required when
            // concurrent reads share one persistent overlapped shard handle.
            let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if event.is_null() {
                return Err(std::io::Error::last_os_error().to_string());
            }
            let event = unsafe { OwnedHandle::from_raw_handle(event) };
            let mut op = OVERLAPPED {
                hEvent: event.as_raw_handle(),
                ..Default::default()
            };
            op.Anonymous.Anonymous.Offset = offset as u32;
            op.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
            let mut count = 0;
            // The worker keeps op, event and the exclusive destination alive
            // through completion, even when another worker fails.
            unsafe {
                if ReadFile(
                    file,
                    out.as_mut_ptr(),
                    len as u32,
                    std::ptr::null_mut(),
                    &mut op,
                ) == 0
                {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() != Some(ERROR_IO_PENDING as i32) {
                        return Err(err.to_string());
                    }
                }
                if GetOverlappedResult(file, &op, &mut count, 1) == 0 {
                    return Err(std::io::Error::last_os_error().to_string());
                }
            }
            if count as u64 != len {
                return Err("short expert read".into());
            }
            return Ok(());
        }
        self.with_tensor_bytes(name, |data| out.copy_from_slice(data))
    }

    fn tensor_location(&self, name: &str) -> Result<(usize, u64, u64), String> {
        let (shard_id, tensor) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} is not in this checkpoint"))?;
        let start = self.shards[*shard_id]
            .index
            .data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| format!("tensor {name} file offset overflows"))?;
        Ok((*shard_id, start, tensor.nbytes))
    }

    /// Call `f` with this tensor's payload slice. On Windows the slice
    /// borrows a bounded mapped window; the window cache lock is held for
    /// the duration of `f`, so `f` must not access this checkpoint.
    /// Returns whatever `f` returns.
    #[allow(clippy::needless_return)]
    pub fn with_tensor_bytes<R>(
        &self,
        name: &str,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, String> {
        let (shard_id, abs_start, nbytes) = self.tensor_location(name)?;
        #[cfg(windows)]
        {
            let mut windows = self
                .windows
                .lock()
                .map_err(|_| format!("checkpoint window lock is poisoned for {name}"))?;
            let wi = self.window_index_locked(&windows, shard_id, abs_start, abs_start + nbytes);
            let wi = match wi {
                Some(i) => i,
                None => {
                    self.evict_for_mapping(&mut windows);
                    let window = self
                        .create_window(shard_id, abs_start, nbytes)
                        .ok_or_else(|| format!("could not map window for tensor {name}"))?;
                    windows.insert(0, window);
                    0
                }
            };
            if wi != 0 {
                let window = windows.remove(wi);
                windows.insert(0, window);
            }
            let window = &windows[0];
            let offset = (abs_start - window.start) as usize;
            let slice = unsafe {
                std::slice::from_raw_parts((window.base + offset) as *const u8, nbytes as usize)
            };
            crate::profile::record_checkpoint_io(0, nbytes, 0, std::time::Duration::ZERO);
            return Ok(f(slice));
        }
        #[cfg(not(windows))]
        {
            let size = usize::try_from(nbytes)
                .map_err(|_| format!("tensor {name} is too large for this process"))?;
            let mut bytes = vec![0u8; size];
            self.read_tensor_range(name, 0, &mut bytes)?;
            Ok(f(&bytes))
        }
    }

    #[cfg(windows)]
    fn window_index_locked(
        &self,
        windows: &[WindowMapping],
        shard_id: usize,
        range_start: u64,
        range_end: u64,
    ) -> Option<usize> {
        windows.iter().position(|w| {
            w.shard_id == shard_id && w.start <= range_start && range_end <= w.start + w.len as u64
        })
    }

    #[cfg(windows)]
    fn evict_for_mapping(&self, windows: &mut Vec<WindowMapping>) {
        let low =
            crate::profile::system_memory().is_some_and(|m| m.avail_phys_bytes < 1_000_000_000);
        windows.truncate(if low { 0 } else { window_cache_cap() - 1 });
    }

    #[cfg(windows)]
    fn create_window(
        &self,
        shard_id: usize,
        abs_start: u64,
        abs_len: u64,
    ) -> Option<WindowMapping> {
        let shard = &self.shards[shard_id];
        let file_len = shard.index.data_start + shard.index.data_len;
        if file_len == 0 {
            return None;
        }
        let abs_end = abs_start + abs_len;
        let mut win_len = WINDOW_LEN.max(abs_len).min(file_len);
        let align_down = |v: u64| v & !(ALLOC_GRANULARITY - 1);
        let mut win_start = align_down(abs_start.saturating_sub(32 << 20));
        if win_start + win_len < abs_end {
            win_start = align_down(abs_end - win_len);
        }
        if win_start + win_len > file_len {
            win_start = align_down(file_len - win_len);
        }
        if win_start > abs_start {
            win_start = align_down(abs_start);
        }
        // Alignment may have shrunk coverage; extend (still within file).
        win_len = win_len.max(abs_end - win_start).min(file_len - win_start);
        debug_assert!(win_start <= abs_start && abs_end <= win_start + win_len);
        let file = shard.file.lock().ok()?;
        WindowMapping::map(&file, shard_id, win_start, win_len as usize, file_len)
    }

    #[cfg(windows)]
    fn copy_range_windowed(
        &self,
        _name: &str,
        shard_id: usize,
        abs_start: u64,
        out: &mut [u8],
    ) -> Option<()> {
        let mut windows = self.windows.lock().ok()?;
        let abs_end = abs_start + out.len() as u64;
        let wi = match self.window_index_locked(&windows, shard_id, abs_start, abs_end) {
            Some(i) => i,
            None => {
                self.evict_for_mapping(&mut windows);
                let window = self.create_window(shard_id, abs_start, out.len() as u64)?;
                windows.insert(0, window);
                0
            }
        };
        if wi != 0 {
            let window = windows.remove(wi);
            windows.insert(0, window);
        }
        let window = &windows[0];
        let offset = (abs_start - window.start) as usize;
        let slice =
            unsafe { std::slice::from_raw_parts((window.base + offset) as *const u8, out.len()) };
        out.copy_from_slice(slice);
        Some(())
    }

    pub fn read_tensor_range(
        &self,
        name: &str,
        byte_offset: u64,
        out: &mut [u8],
    ) -> Result<usize, String> {
        let (shard_id, abs_start_rel, nbytes) = self.tensor_location(name)?;
        let count = u64::try_from(out.len())
            .map_err(|_| format!("buffer for tensor {name} is too large"))?;
        let end = byte_offset
            .checked_add(count)
            .ok_or_else(|| format!("tensor {name} byte range overflows"))?;
        if end > nbytes {
            return Err(format!("requested range exceeds tensor {name}"));
        }
        let absolute = abs_start_rel
            .checked_add(byte_offset)
            .ok_or("range offset overflow")?;
        let start = Instant::now();
        #[cfg(windows)]
        if self
            .copy_range_windowed(name, shard_id, absolute, out)
            .is_some()
        {
            crate::profile::record_checkpoint_io(
                0,
                out.len() as u64,
                out.len() as u64,
                start.elapsed(),
            );
            return Ok(out.len());
        }
        let shard = &self.shards[shard_id];
        let result = (|| {
            let mut file = shard
                .file
                .lock()
                .map_err(|_| format!("checkpoint shard lock is poisoned for {name}"))?;
            file.seek(SeekFrom::Start(absolute))
                .map_err(|e| e.to_string())?;
            file.read_exact(out)
                .map_err(|e| format!("reading tensor {name}: {e}"))?;
            Ok::<usize, String>(out.len())
        })();
        crate::profile::record_checkpoint_io(
            0,
            result.as_ref().map(|n| *n as u64).unwrap_or(0),
            out.len() as u64,
            start.elapsed(),
        );
        result
    }

    pub fn read_tensor(&self, name: &str, out: &mut [u8]) -> Result<usize, String> {
        let (_, _, nbytes) = self.tensor_location(name)?;
        if (out.len() as u64) < nbytes {
            return Err(format!("buffer for tensor {name} is too small"));
        }
        let start = Instant::now();
        // Copy in one go through read_tensor_range (windowed on Windows).
        let n = nbytes as usize;
        let result = self.read_tensor_range(name, 0, &mut out[..n]);
        match result {
            Ok(read) => {
                crate::profile::record_checkpoint_io(
                    0,
                    read as u64,
                    out.len() as u64,
                    start.elapsed(),
                );
                Ok(read)
            }
            Err(e) => Err(e),
        }
    }
}
