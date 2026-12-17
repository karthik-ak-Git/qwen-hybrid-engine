use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Category {
    CheckpointIo = 0,
    F16Matvec = 1,
    Int4Matvec = 2,
    ExpertSilu = 3,
    Attention = 4,
    RmsNorm = 5,
    /// Subset of F16Matvec: LM-head projection only (not additive).
    LmHead = 6,
    Rope,
    Router,
    Selection,
    Kv,
    Embedding,
    Tokenization,
    Sampling,
    ExpertRead,
    Stream,
    VulkanHost,
    Fence,
    Staging,
    PageRead,
    PageVerify,
    PageAllocate,
    PageDecode,
    PageInstall,
    Qkv,
    Experts,
    SnapshotCopy,
    Cache,
}

const CATEGORY_COUNT: usize = Category::Cache as usize + 1;

pub fn timeline() -> [u64; CATEGORY_COUNT] {
    STATS.with(|s| s.borrow().ns)
}

pub fn trace(start: [u64; CATEGORY_COUNT], position: usize, rows: usize, elapsed: Duration) {
    if std::env::var_os("QWEN_TRACE").is_none() {
        return;
    }
    let mut ns = timeline();
    for (n, old) in ns.iter_mut().zip(start) {
        *n -= old;
    }
    eprintln!(
        "timeline pos={position} rows={rows} us={} spans_us={:?} faults={:?}",
        elapsed.as_micros(),
        ns.map(|n| n / 1000),
        process_page_faults()
    );
}

pub struct Span(Category, Instant);
pub fn span(cat: Category) -> Span {
    Span(cat, Instant::now())
}
impl Drop for Span {
    fn drop(&mut self) {
        add_duration(self.0, self.1.elapsed());
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Stats {
    ns: [u64; CATEGORY_COUNT],
    file_opens: u64,
    file_bytes_read: u64,
    tensor_reads: u64,
    checkpoint_buffer_bytes: u64,
}

thread_local! {
    static STATS: RefCell<Stats> = RefCell::new(Stats::default());
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProfileSnapshot {
    pub checkpoint_io_ms: f64,
    pub f16_matvec_ms: f64,
    pub lm_head_ms: f64,
    pub int4_matvec_ms: f64,
    pub expert_silu_ms: f64,
    pub attention_ms: f64,
    pub rms_norm_ms: f64,
    pub file_opens: u64,
    pub file_bytes_read: u64,
    pub tensor_reads: u64,
    pub checkpoint_buffer_bytes: u64,
}

impl ProfileSnapshot {
    pub fn measured_ms(&self) -> f64 {
        self.checkpoint_io_ms
            + self.f16_matvec_ms
            + self.int4_matvec_ms
            + self.expert_silu_ms
            + self.attention_ms
            + self.rms_norm_ms
    }

    pub fn report(&self) -> String {
        format!(
            "profile_ms checkpoint_io={:.3} f16_matvec={:.3} lm_head={:.3} int4_matvec={:.3} expert_silu={:.3} attention={:.3} rms_norm={:.3} measured_total={:.3}\nprofile_io file_opens={} tensor_reads={} bytes_read_or_mapped={} checkpoint_buffer_bytes={} process_io_read_bytes={:?}\nprofile_memory private_bytes={:?} working_set_bytes={:?} peak_working_set_bytes={:?} committed_pagefile_bytes={:?} page_faults={:?}\nprofile_system memory_load_pct={:?} avail_phys_bytes={:?}",
            self.checkpoint_io_ms,
            self.f16_matvec_ms,
            self.lm_head_ms,
            self.int4_matvec_ms,
            self.expert_silu_ms,
            self.attention_ms,
            self.rms_norm_ms,
            self.measured_ms(),
            self.file_opens,
            self.tensor_reads,
            self.file_bytes_read,
            self.checkpoint_buffer_bytes,
            process_io_read_bytes(),
            process_private_bytes(),
            process_working_set_bytes(),
            process_peak_working_set_bytes(),
            process_pagefile_bytes(),
            process_page_faults(),
            system_memory().map(|info| info.memory_load_pct),
            system_memory().map(|info| info.avail_phys_bytes),
        )
    }
}

pub fn reset() {
    STATS.with(|stats| *stats.borrow_mut() = Stats::default());
}

pub fn snapshot() -> ProfileSnapshot {
    STATS.with(|stats| {
        let stats = stats.borrow();
        let ms = |index: usize| stats.ns[index] as f64 / 1_000_000.0;
        ProfileSnapshot {
            checkpoint_io_ms: ms(Category::CheckpointIo as usize),
            f16_matvec_ms: ms(Category::F16Matvec as usize),
            lm_head_ms: ms(Category::LmHead as usize),
            int4_matvec_ms: ms(Category::Int4Matvec as usize),
            expert_silu_ms: ms(Category::ExpertSilu as usize),
            attention_ms: ms(Category::Attention as usize),
            rms_norm_ms: ms(Category::RmsNorm as usize),
            file_opens: stats.file_opens,
            file_bytes_read: stats.file_bytes_read,
            tensor_reads: stats.tensor_reads,
            checkpoint_buffer_bytes: stats.checkpoint_buffer_bytes,
        }
    })
}

pub fn measure<T>(category: Category, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    add_duration(category, start.elapsed());
    result
}

pub fn add_duration(category: Category, duration: Duration) {
    STATS.with(|stats| {
        stats.borrow_mut().ns[category as usize] += duration.as_nanos() as u64;
    });
}

pub fn record_file_open() {
    STATS.with(|stats| stats.borrow_mut().file_opens += 1);
}

pub fn record_checkpoint_io(opens: u64, bytes_read: u64, buffer_bytes: u64, duration: Duration) {
    STATS.with(|stats| {
        let mut stats = stats.borrow_mut();
        stats.ns[Category::CheckpointIo as usize] += duration.as_nanos() as u64;
        stats.file_opens += opens;
        stats.file_bytes_read += bytes_read;
        stats.tensor_reads += 1;
        stats.checkpoint_buffer_bytes += buffer_bytes;
    });
}

pub fn process_working_set_bytes() -> Option<u64> {
    process_memory_counters().map(|(_, working_set, _, _, _)| working_set)
}

pub fn process_peak_working_set_bytes() -> Option<u64> {
    process_memory_counters().map(|(_, _, peak, _, _)| peak)
}

/// Windows private committed bytes for the current process, if queryable.
pub fn process_private_bytes() -> Option<u64> {
    process_memory_counters().map(|(private, _, _, _, _)| private)
}

/// Committed pagefile-backed bytes (PROCESS_MEMORY_COUNTERS PagefileUsage).
pub fn process_pagefile_bytes() -> Option<u64> {
    process_memory_counters().map(|(_, _, _, pagefile, _)| pagefile)
}

pub fn process_page_faults() -> Option<u64> {
    process_memory_counters().map(|(_, _, _, _, faults)| faults)
}

fn process_memory_counters() -> Option<(u64, u64, u64, u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_page_count: usize,
        }
        #[link(name = "psapi")]
        extern "system" {
            fn GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
            private_page_count: 0,
        };
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok != 0 {
            Some((
                counters.private_page_count as u64,
                counters.working_set_size as u64,
                counters.peak_working_set_size as u64,
                counters.pagefile_usage as u64,
                counters.page_fault_count as u64,
            ))
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SystemMemoryInfo {
    pub memory_load_pct: u32,
    pub total_phys_bytes: u64,
    pub avail_phys_bytes: u64,
}

pub fn system_memory() -> Option<SystemMemoryInfo> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            Some(SystemMemoryInfo {
                memory_load_pct: status.memory_load,
                total_phys_bytes: status.total_phys,
                avail_phys_bytes: status.avail_phys,
            })
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Total bytes read by this process through file I/O since start
/// (GetProcessIoCounters ReadTransferCount).
pub fn process_io_read_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct IoCounters {
            read_operations: u64,
            write_operations: u64,
            other_operations: u64,
            read_transfer_count: u64,
            write_transfer_count: u64,
            other_transfer_count: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcessIoCounters(
                process: *mut std::ffi::c_void,
                counters: *mut IoCounters,
            ) -> i32;
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        let mut counters = IoCounters {
            read_operations: 0,
            write_operations: 0,
            other_operations: 0,
            read_transfer_count: 0,
            write_transfer_count: 0,
            other_transfer_count: 0,
        };
        let ok = unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut counters) };
        if ok != 0 {
            Some(counters.read_transfer_count)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Trim the process working set (mapped file pages can be faulted back
/// from the OS page cache afterwards).
pub fn empty_working_set() -> bool {
    #[cfg(windows)]
    {
        #[link(name = "psapi")]
        extern "system" {
            fn EmptyWorkingSet(process: *mut std::ffi::c_void) -> i32;
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        unsafe { EmptyWorkingSet(GetCurrentProcess()) != 0 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}
