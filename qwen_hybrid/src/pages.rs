//! Immutable F32 KV pages. A layer owns its spill file; cloned prefixes
//! retain their slots until the last reader releases them.
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

const ROWS: usize = 512;

#[test]
#[ignore = "progressive isolated 512-wide KV storage and attention, ~1 GiB temporary disk"]
fn progressive_context() {
    let mut pages = Pages::default();
    pages.enabled = true;
    let mut k = Vec::new();
    let mut v = Vec::new();
    for n in [
        512, 1024, 2048, 4096, 8192, 12288, 16384, 32768, 65536, 131072, 262144,
    ] {
        while pages.rows < n {
            k.resize(ROWS * 512, 0.);
            v.resize(ROWS * 512, 0.);
            for (i, row) in v.chunks_exact_mut(512).enumerate() {
                row.fill(((pages.rows + i) % 2) as f32);
            }
            pages.spill(&mut k, &mut v, 512).unwrap();
        }
        let start = std::time::Instant::now();
        let result = pages.context(&[0.; 4096], &[], &[], 4, 128).unwrap();
        assert!(result.iter().all(|x| (*x - 0.5).abs() < 0.0001));
        eprintln!(
            "kv positions={n} bytes={} single_layer_ms={:.2} peak_ws={:?}",
            n * 4096,
            start.elapsed().as_secs_f64() * 1e3,
            crate::profile::process_peak_working_set_bytes()
        );
    }
}

#[derive(Debug)]
struct Store {
    allocations: Vec<crate::memory::Reservation>,
    file: File,
    free: Vec<u64>,
    next: u64,
}

impl Store {
    fn open() -> std::io::Result<Self> {
        static ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::var_os("QWEN_KV_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "qwen-kv-{}-{}.bin",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            opts.share_mode(0).custom_flags(0x04000000); // FILE_FLAG_DELETE_ON_CLOSE
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&path)?;
        #[cfg(unix)]
        std::fs::remove_file(path)?;
        Ok(Self {
            file,
            free: Vec::new(),
            next: 0,
            allocations: Vec::new(),
        })
    }
}

#[derive(Debug)]
struct Slot {
    store: Arc<Mutex<Store>>,
    offset: u64,
}
impl Drop for Slot {
    fn drop(&mut self) {
        if let Ok(mut store) = self.store.lock() {
            store.free.push(self.offset);
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Pages {
    slots: Vec<(Arc<Slot>, usize)>,
    pub rows: usize,
    pub enabled: bool,
}
impl PartialEq for Pages {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.slots.len() == other.slots.len()
            && self
                .slots
                .iter()
                .zip(&other.slots)
                .all(|((a, n), (b, m))| n == m && Arc::ptr_eq(a, b))
    }
}

fn bytes(data: &[f32]) -> &[u8] {
    // Same-process binary scratch only. Every f32 has four initialized bytes.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

impl Pages {
    pub(crate) fn reset(&mut self) {
        self.slots.clear();
        self.rows = 0;
        self.enabled = true;
    }

    pub(crate) fn materialize(&self, width: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut keys = Vec::with_capacity(self.rows * width);
        let mut values = Vec::with_capacity(self.rows * width);
        self.visit(width, |k, v| {
            keys.extend_from_slice(k);
            values.extend_from_slice(v);
        })?;
        Ok((keys, values))
    }

    pub fn truncate(&mut self, rows: usize) {
        while self.rows > rows {
            let (_, n) = self.slots.last_mut().unwrap();
            let discard = (*n).min(self.rows - rows);
            *n -= discard;
            self.rows -= discard;
            if *n == 0 {
                self.slots.pop();
            }
        }
    }
    pub fn spill(
        &mut self,
        k: &mut Vec<f32>,
        v: &mut Vec<f32>,
        width: usize,
    ) -> std::io::Result<()> {
        let size = ROWS * width;
        while self.enabled && k.len() >= size {
            let store = match self.slots.first() {
                Some((s, _)) => s.store.clone(),
                None => Arc::new(Mutex::new(Store::open()?)),
            };
            let mut state = store.lock().unwrap();
            let offset = if let Some(offset) = state.free.pop() {
                offset
            } else {
                let n = (size * 8) as u64;
                let allocation = crate::memory::SPILL
                    .reserve(n)
                    .ok_or_else(|| std::io::Error::other("KV storage budget exceeded"))?;
                let offset = state.next;
                state.allocations.push(allocation);
                state.next += n;
                offset
            };
            state.file.seek(SeekFrom::Start(offset))?;
            if let Err(err) = state
                .file
                .write_all(bytes(&k[..size]))
                .and_then(|_| state.file.write_all(bytes(&v[..size])))
            {
                state.free.push(offset);
                return Err(err);
            }
            drop(state);
            self.slots.push((Arc::new(Slot { store, offset }), ROWS));
            self.rows += ROWS;
            k.drain(..size);
            v.drain(..size);
        }
        Ok(())
    }

    fn visit(&self, width: usize, mut consume: impl FnMut(&[f32], &[f32])) -> Result<(), String> {
        let size = ROWS * width;
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let (release, reuse) = std::sync::mpsc::sync_channel(2);
            for _ in 0..2 {
                release.send(vec![0f32; size * 2]).unwrap();
            }
            let task = scope.spawn(move || -> std::io::Result<()> {
                for (page, n) in &self.slots {
                    let Ok(mut data) = reuse.recv() else { break };
                    {
                        let mut state = page.store.lock().unwrap();
                        state.file.seek(SeekFrom::Start(page.offset))?;
                        // All bit patterns are valid f32; read_exact before publishing.
                        let buf = unsafe {
                            std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), size * 8)
                        };
                        state.file.read_exact(buf)?;
                    }
                    if tx.send((data, n * width)).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            for (data, count) in rx {
                consume(&data[..count], &data[size..size + count]);
                let _ = release.send(data);
            }
            task.join()
                .map_err(|_| "KV reader failed".to_string())?
                .map_err(|e| e.to_string())
        })
    }

    // Share a page read across the entire causal query batch. Ordered mode
    // keeps the reference reduction order. Online mode changes FP32 rounding.
    pub(crate) fn batch_context(
        &self,
        queries: &[Vec<f32>],
        k: &[f32],
        v: &[f32],
        heads: usize,
        dim: usize,
        online: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        let _timer = crate::profile::span(crate::profile::Category::Attention);
        let width = heads * dim;
        let qheads = queries[0].len() / dim;
        let group = qheads / heads;
        let past = k.len() / width - queries.len();
        let scale = 1.0 / (dim as f32).sqrt();
        let mut out = vec![vec![0.; qheads * dim]; queries.len()];
        let mut max = vec![f32::NEG_INFINITY; queries.len() * qheads];
        let mut sum = vec![0f32; max.len()];
        for pass in 0..if online { 1 } else { 3 } {
            let mut tile = |keys: &[f32], values: &[f32], tail: bool| {
                for base in (0..keys.len() / width).step_by(32) {
                    for h in 0..heads {
                        for (b, q) in queries.iter().enumerate() {
                            let limit = if tail {
                                past + b + 1
                            } else {
                                keys.len() / width
                            };
                            if base >= limit {
                                continue;
                            }
                            let n = 32.min(limit - base);
                            for j in h * group..(h + 1) * group {
                                let i = b * qheads + j;
                                let query = &q[j * dim..(j + 1) * dim];
                                let dst = &mut out[b][j * dim..(j + 1) * dim];
                                let mut scores = [0f32; 32];
                                for (r, s) in scores[..n].iter_mut().enumerate() {
                                    let at = (base + r) * width + h * dim;
                                    *s = query
                                        .iter()
                                        .zip(&keys[at..at + dim])
                                        .map(|(a, x)| a * x)
                                        .sum::<f32>()
                                        * scale;
                                }
                                if pass == 0 {
                                    let old = max[i];
                                    max[i] = scores[..n].iter().copied().fold(old, f32::max);
                                    if !online {
                                        continue;
                                    }
                                    let f = (old - max[i]).exp();
                                    sum[i] *= f;
                                    for x in dst.iter_mut() {
                                        *x *= f;
                                    }
                                }
                                for (r, s) in scores[..n].iter().enumerate() {
                                    let mut p = (*s - max[i]).exp();
                                    if online || pass == 1 {
                                        sum[i] += p;
                                    }
                                    if pass == 1 {
                                        continue;
                                    }
                                    if !online {
                                        p *= sum[i].recip();
                                    }
                                    let at = (base + r) * width + h * dim;
                                    // Contiguous independent lanes allow LLVM SIMD without reassociating QK.
                                    for (o, x) in dst.iter_mut().zip(&values[at..at + dim]) {
                                        *o += p * x;
                                    }
                                }
                            }
                        }
                    }
                }
            };
            self.visit(width, |a, b| tile(a, b, false))?;
            tile(k, v, true);
        }
        if online {
            for (row, d) in out
                .iter_mut()
                .flat_map(|o| o.chunks_exact_mut(dim))
                .zip(sum)
            {
                for x in row {
                    *x /= d;
                }
            }
        }
        if !out.iter().flatten().all(|x| x.is_finite()) {
            return Err("non-finite tiled attention".into());
        }
        Ok(out)
    }

    // Three ordered passes preserve the reference max, denominator, and
    // normalized F32 value accumulation. Online rescaling changes rounding.
    pub fn context(
        &self,
        q: &[f32],
        tail_k: &[f32],
        tail_v: &[f32],
        heads: usize,
        dim: usize,
    ) -> Result<Vec<f32>, String> {
        if self.rows == 0 {
            return crate::attention::gqa_attention(q, tail_k, tail_v, heads, dim)
                .map(|a| a.context);
        }
        let _span = crate::profile::span(crate::profile::Category::Attention);
        let width = heads * dim;
        let count = q.len() / dim;
        let scale = 1. / (dim as f32).sqrt();
        let mut maxima = vec![f32::NEG_INFINITY; count];
        let mut sums = vec![0f32; count];
        let mut out = vec![0f32; q.len()];
        for pass in 0..3 {
            let mut tile = |keys: &[f32], values: &[f32]| {
                for (h, query) in q.chunks_exact(dim).enumerate() {
                    let at = h / (count / heads) * dim;
                    for (k, v) in keys.chunks_exact(width).zip(values.chunks_exact(width)) {
                        let score = query
                            .iter()
                            .zip(&k[at..at + dim])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                        match pass {
                            0 => maxima[h] = maxima[h].max(score),
                            1 => sums[h] += (score - maxima[h]).exp(),
                            _ => {
                                let p = (score - maxima[h]).exp() * sums[h].recip();
                                for (o, x) in
                                    out[h * dim..(h + 1) * dim].iter_mut().zip(&v[at..at + dim])
                                {
                                    *o += p * x;
                                }
                            }
                        }
                    }
                }
            };
            self.visit(width, &mut tile)?;
            tile(tail_k, tail_v);
        }
        if out.iter().any(|x| !x.is_finite()) {
            return Err("non-finite paged attention".into());
        }
        Ok(out)
    }
}

#[test]
fn tiled_causal_gqa() {
    let mut pages = Pages::default();
    pages.reset();
    let data = |n: usize, m: usize| {
        (0..n)
            .map(|i| ((i * m % 307) as f32 - 153.) / 91.)
            .collect::<Vec<_>>()
    };
    let mut k = data(521 * 16, 17);
    let mut v = data(k.len(), 37);
    pages.spill(&mut k, &mut v, 16).unwrap();
    let q: Vec<_> = (1..=6).map(|m| data(64, m)).collect();
    for online in [false, true] {
        let actual = pages.batch_context(&q, &k, &v, 2, 8, online).unwrap();
        for (b, row) in actual.iter().enumerate() {
            let n = (4 + b) * 16;
            let expected = pages.context(&q[b], &k[..n], &v[..n], 2, 8).unwrap();
            if !online {
                assert_eq!(row, &expected);
            }
            assert!(row.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-5));
        }
    }
}
