//! Content-addressed immutable KV pages. Legacy `.kv` snapshots remain
//! readable through `persistent_cache`; this store is used for new writes.
use crate::layer::LayerKvCache;
use crate::persistent_cache::CachedPrefix;
use crate::profile::{span, Category};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const MAGIC: &[u8; 8] = b"QKVMNF03";
const PAGE_MAGIC: &[u8; 8] = b"QKVPAG03";
const VERSION: u32 = 3;
const PAGE_ROWS: usize = 512;
const MANIFEST_HEADER: usize = 40;

#[derive(Clone)]
pub(crate) struct PageStore {
    root: Arc<PathBuf>,
    identity: u64,
    quota: u64,
    lock: Arc<Mutex<()>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PageStoreMetrics {
    pub snapshot_count: u64,
    pub unique_page_count: u64,
    pub referenced_page_count: u64,
    pub manifest_bytes: u64,
    pub logical_kv_bytes: u64,
    pub physical_kv_bytes: u64,
    pub total_physical_bytes: u64,
    pub disk_bytes_saved: u64,
    pub deduplication_ratio: f64,
    pub quota_bytes: u64,
    pub orphan_page_count: u64,
}

impl PageStore {
    pub(crate) fn open(root: &Path, identity: u64, quota: u64) -> Result<Self, String> {
        let root = root.join("pages-v3");
        fs::create_dir_all(root.join("objects"))
            .map_err(|e| format!("create KV page store: {e}"))?;
        Ok(Self {
            root: Arc::new(root),
            identity,
            quota,
            lock: Arc::new(Mutex::new(())),
        })
    }

    pub(crate) fn save(&self, entry: &CachedPrefix, width: usize) -> Result<(), String> {
        let _guard = self
            .lock
            .lock()
            .map_err(|_| "KV page store lock poisoned")?;
        if entry.tokens.is_empty() || entry.layers.is_empty() || width == 0 {
            return Ok(());
        }
        let mut manifest = Vec::new();
        manifest.extend_from_slice(MAGIC);
        manifest.extend_from_slice(&VERSION.to_le_bytes());
        manifest.extend_from_slice(&self.identity.to_le_bytes());
        manifest.extend_from_slice(&(entry.tokens.len() as u64).to_le_bytes());
        manifest.extend_from_slice(&(entry.layers.len() as u32).to_le_bytes());
        manifest.extend_from_slice(&(entry.logits.len() as u32).to_le_bytes());
        manifest.extend_from_slice(&(width as u32).to_le_bytes());
        for token in &entry.tokens {
            manifest.extend_from_slice(&token.to_le_bytes());
        }
        for value in &entry.logits {
            manifest.extend_from_slice(&value.to_le_bytes());
        }
        for (layer, (keys, values)) in entry.layers.iter().enumerate() {
            if keys.len() != values.len() || keys.len() != entry.tokens.len() * width {
                return Err("KV page dimensions do not match snapshot".into());
            }
            let pages = entry.tokens.len().div_ceil(PAGE_ROWS);
            manifest.extend_from_slice(&(pages as u32).to_le_bytes());
            for page in 0..pages {
                let start = page * PAGE_ROWS;
                let rows = (entry.tokens.len() - start).min(PAGE_ROWS);
                let lo = start * width;
                let hi = (start + rows) * width;
                let mut payload = Vec::with_capacity((hi - lo) * 8);
                for value in keys[lo..hi].iter().chain(&values[lo..hi]) {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
                let hash = page_hash(self.identity, layer, start, rows, width, &payload);
                let path = self.root.join("objects").join(hex(&hash));
                if !path.exists() {
                    let tmp = path.with_extension("tmp");
                    let mut file = OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&tmp)
                        .map_err(|e| format!("open KV page: {e}"))?;
                    file.write_all(PAGE_MAGIC)
                        .and_then(|_| file.write_all(&VERSION.to_le_bytes()))
                        .and_then(|_| file.write_all(&self.identity.to_le_bytes()))
                        .and_then(|_| file.write_all(&(layer as u32).to_le_bytes()))
                        .and_then(|_| file.write_all(&(start as u64).to_le_bytes()))
                        .and_then(|_| file.write_all(&(rows as u32).to_le_bytes()))
                        .and_then(|_| file.write_all(&(width as u32).to_le_bytes()))
                        .and_then(|_| file.write_all(&hash))
                        .and_then(|_| file.write_all(&payload))
                        .map_err(|e| format!("write KV page: {e}"))?;
                    file.sync_all().map_err(|e| format!("sync KV page: {e}"))?;
                    if fs::rename(&tmp, &path).is_err() {
                        let _ = fs::remove_file(tmp);
                    }
                }
                manifest.extend_from_slice(&hash);
                manifest.extend_from_slice(&(rows as u32).to_le_bytes());
            }
        }
        let name = format!(
            "{:016x}.manifest",
            snapshot_key(self.identity, &entry.tokens)
        );
        let path = self.root.join(name);
        let tmp = path.with_extension("tmp");
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| format!("open KV manifest: {e}"))?;
        file.write_all(&manifest)
            .map_err(|e| format!("write KV manifest: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("sync KV manifest: {e}"))?;
        fs::rename(tmp, path).map_err(|e| format!("publish KV manifest: {e}"))?;
        self.gc();
        self.enforce_quota();
        Ok(())
    }

    pub(crate) fn restore(
        &self,
        prompt: &[u32],
        width: usize,
        caches: &mut [LayerKvCache],
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>, String> {
        let _guard = self
            .lock
            .lock()
            .map_err(|_| "KV page store lock poisoned")?;
        let mut best: Option<(usize, bool, PathBuf)> = None;
        for item in fs::read_dir(&*self.root).map_err(|e| e.to_string())? {
            let path = item.map_err(|e| e.to_string())?.path();
            if path.extension().and_then(|x| x.to_str()) != Some("manifest") {
                continue;
            }
            let mut file = File::open(&path).map_err(|e| e.to_string())?;
            let mut head = [0u8; MANIFEST_HEADER];
            if file.read_exact(&mut head).is_err()
                || &head[..8] != MAGIC
                || u32::from_le_bytes(head[8..12].try_into().unwrap()) != VERSION
                || u64::from_le_bytes(head[12..20].try_into().unwrap()) != self.identity
            {
                continue;
            }
            let count = u64::from_le_bytes(head[20..28].try_into().unwrap()) as usize;
            if count == 0 || count > 262144 || count < best.as_ref().map_or(0, |x| x.0) {
                continue;
            }
            let mut bytes = vec![0u8; count * 4];
            if file.read_exact(&mut bytes).is_err() {
                continue;
            }
            let common = bytes
                .chunks_exact(4)
                .zip(prompt)
                .take_while(|(a, b)| u32::from_le_bytes((*a).try_into().unwrap()) == **b)
                .count();
            let whole = common == count;
            if common > 0 && best.as_ref().is_none_or(|x| (common, whole) > (x.0, x.1)) {
                best = Some((common, whole, path));
            }
        }
        let Some((common, _, path)) = best else {
            return Ok(None);
        };
        match self.restore_manifest(&path, &prompt[..common], width, caches) {
            Ok(value) => Ok(Some(value)),
            Err(error) => {
                for cache in caches.iter_mut() {
                    cache.begin_restore();
                }
                let _ = fs::remove_file(path);
                eprintln!("[qwen-hybrid prefix-cache] discarded corrupt manifest: {error}");
                Ok(None)
            }
        }
    }

    fn restore_manifest(
        &self,
        path: &Path,
        prompt: &[u32],
        width: usize,
        caches: &mut [LayerKvCache],
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        if path.metadata().map_err(|e| e.to_string())?.len() > 32 << 20 {
            return Err("oversized manifest".into());
        }
        let data = fs::read(path).map_err(|e| e.to_string())?;
        if data.len() < MANIFEST_HEADER || &data[..8] != MAGIC {
            return Err("invalid KV manifest".into());
        }
        let count = u64::from_le_bytes(data[20..28].try_into().unwrap()) as usize;
        let layers = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
        let logits_len = u32::from_le_bytes(data[32..36].try_into().unwrap()) as usize;
        let stored_width = u32::from_le_bytes(data[36..40].try_into().unwrap()) as usize;
        if layers != caches.len()
            || stored_width != width
            || count < prompt.len()
            || count > 262144
            || logits_len > data.len() / 4
            || data[8..12] != VERSION.to_le_bytes()
            || data[12..20] != self.identity.to_le_bytes()
        {
            return Err("KV manifest dimensions incompatible".into());
        }
        let mut at = MANIFEST_HEADER;
        let mut tokens = read_u32s(&data, &mut at, count)?;
        let name = format!("{:016x}.manifest", snapshot_key(self.identity, &tokens));
        if !tokens.starts_with(prompt)
            || path.file_name().and_then(|x| x.to_str()) != Some(name.as_str())
        {
            return Err("KV manifest prefix mismatch".into());
        }
        tokens.truncate(prompt.len());
        let mut logits = read_f32s(&data, &mut at, logits_len)?;
        if count != prompt.len() {
            logits.clear();
        }
        for cache in caches.iter_mut() {
            cache.begin_restore();
        }
        for (layer, cache) in caches.iter_mut().enumerate() {
            let pages = read_u32(&data, &mut at)? as usize;
            if pages != count.div_ceil(PAGE_ROWS) {
                return Err("invalid page count".into());
            }
            let mut restored_rows = 0usize;
            for page in 0..pages {
                let hash = read_fixed::<32>(&data, &mut at)?;
                let rows = read_u32(&data, &mut at)? as usize;
                if rows != (count - page * PAGE_ROWS).min(PAGE_ROWS) {
                    return Err("invalid page rows".into());
                }
                if restored_rows == prompt.len() {
                    continue;
                }
                let take = rows.min(prompt.len() - restored_rows);
                let object = self.root.join("objects").join(hex(&hash));
                let timer = span(Category::PageRead);
                if object.metadata().map_err(|e| e.to_string())?.len()
                    != (72 + rows * width * 8) as u64
                {
                    return Err("invalid page length".into());
                }
                let bytes = fs::read(object).map_err(|e| e.to_string())?;
                drop(timer);
                let timer = span(Category::PageVerify);
                if bytes.len() < 72
                    || &bytes[..8] != PAGE_MAGIC
                    || bytes[40..72] != hash
                    || bytes[8..12] != VERSION.to_le_bytes()
                    || bytes[12..20] != self.identity.to_le_bytes()
                    || bytes[20..24] != (layer as u32).to_le_bytes()
                    || bytes[24..32] != ((page * PAGE_ROWS) as u64).to_le_bytes()
                    || bytes[32..36] != (rows as u32).to_le_bytes()
                    || bytes[36..40] != (width as u32).to_le_bytes()
                {
                    return Err(format!("invalid KV page layer={layer} page={page}"));
                }
                let payload = &bytes[72..];
                if page_hash(self.identity, layer, page * PAGE_ROWS, rows, width, payload) != hash {
                    return Err("KV page checksum mismatch".into());
                }
                let values_per_side = rows.checked_mul(width).ok_or("KV page size overflow")?;
                if payload.len() != values_per_side * 8 {
                    return Err("KV page length mismatch".into());
                }
                drop(timer);
                let timer = span(Category::PageAllocate);
                let mut keys = Vec::with_capacity(values_per_side);
                let mut values = Vec::with_capacity(values_per_side);
                drop(timer);
                let timer = span(Category::PageDecode);
                for chunk in payload[..take * width * 4].chunks_exact(4) {
                    keys.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                for chunk in payload[values_per_side * 4..(values_per_side + take * width) * 4]
                    .chunks_exact(4)
                {
                    values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                drop(timer);
                let _install = span(Category::PageInstall);
                cache.append_restore_page(width, &mut keys, &mut values)?;
                restored_rows += take;
            }
            if restored_rows != prompt.len() {
                return Err("KV manifest page coverage mismatch".into());
            }
            cache
                .finish_restore(width, prompt.len())
                .map_err(|error| format!("layer {layer}: {error}"))?;
        }
        if at != data.len() {
            return Err("trailing manifest data".into());
        }
        Ok((tokens, logits))
    }

    fn gc(&self) {
        let mut referenced = std::collections::HashSet::new();
        if let Ok(entries) = fs::read_dir(&*self.root) {
            for entry in entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("manifest"))
            {
                if let Ok(data) = fs::read(entry.path()) {
                    if data.len() < MANIFEST_HEADER {
                        continue;
                    }
                    let count = u64::from_le_bytes(data[20..28].try_into().unwrap()) as usize;
                    let layers = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
                    let logits = u32::from_le_bytes(data[32..36].try_into().unwrap()) as usize;
                    let mut at = MANIFEST_HEADER
                        .saturating_add(count.saturating_mul(4))
                        .saturating_add(logits.saturating_mul(4));
                    for _ in 0..layers {
                        if at + 4 > data.len() {
                            break;
                        }
                        let pages =
                            u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
                        at += 4;
                        for _ in 0..pages {
                            if at + 36 > data.len() {
                                break;
                            }
                            referenced.insert(hex(&data[at..at + 32]));
                            at += 36;
                        }
                    }
                }
            }
        }
        if let Ok(entries) = fs::read_dir(self.root.join("objects")) {
            for entry in entries.flatten() {
                if entry.path().is_file()
                    && !referenced.contains(&entry.file_name().to_string_lossy().to_string())
                {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }

    fn enforce_quota(&self) {
        if self.quota == u64::MAX {
            return;
        }
        loop {
            if self.metrics().total_physical_bytes <= self.quota {
                break;
            }
            let Some((path, _)) = fs::read_dir(&*self.root).ok().and_then(|entries| {
                entries
                    .flatten()
                    .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("manifest"))
                    .filter_map(|e| Some((e.path(), e.metadata().ok()?.modified().ok()?)))
                    .min_by_key(|(_, time)| *time)
            }) else {
                break;
            };
            let _ = fs::remove_file(path);
            self.gc();
        }
    }

    pub(crate) fn metrics(&self) -> PageStoreMetrics {
        let mut out = PageStoreMetrics {
            quota_bytes: self.quota,
            ..Default::default()
        };
        let mut referenced = std::collections::HashSet::new();
        if let Ok(entries) = fs::read_dir(&*self.root) {
            for entry in entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("manifest"))
            {
                let Ok(data) = fs::read(entry.path()) else {
                    continue;
                };
                out.snapshot_count += 1;
                out.manifest_bytes += data.len() as u64;
                if data.len() < MANIFEST_HEADER {
                    continue;
                }
                let count = u64::from_le_bytes(data[20..28].try_into().unwrap()) as usize;
                let layers = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
                let logits = u32::from_le_bytes(data[32..36].try_into().unwrap()) as usize;
                let width = u32::from_le_bytes(data[36..40].try_into().unwrap()) as usize;
                let mut at = MANIFEST_HEADER
                    .saturating_add(count.saturating_mul(4))
                    .saturating_add(logits.saturating_mul(4));
                for _ in 0..layers {
                    if at + 4 > data.len() {
                        break;
                    }
                    let pages = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
                    at += 4;
                    for _ in 0..pages {
                        if at + 36 > data.len() {
                            break;
                        }
                        referenced.insert(hex(&data[at..at + 32]));
                        out.referenced_page_count += 1;
                        let rows =
                            u32::from_le_bytes(data[at + 32..at + 36].try_into().unwrap()) as usize;
                        out.logical_kv_bytes = out
                            .logical_kv_bytes
                            .saturating_add(rows.saturating_mul(width).saturating_mul(8) as u64);
                        at += 36;
                    }
                }
            }
        }
        out.unique_page_count = fs::read_dir(self.root.join("objects"))
            .map(|entries| entries.flatten().filter(|e| e.path().is_file()).count() as u64)
            .unwrap_or(0);
        out.physical_kv_bytes = fs::read_dir(self.root.join("objects"))
            .map(|entries| {
                entries
                    .flatten()
                    .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                    .sum()
            })
            .unwrap_or(0);
        out.total_physical_bytes = out.physical_kv_bytes + out.manifest_bytes;
        out.orphan_page_count = out
            .unique_page_count
            .saturating_sub(referenced.len() as u64);
        out.disk_bytes_saved = out.logical_kv_bytes.saturating_sub(out.physical_kv_bytes);
        if out.logical_kv_bytes > 0 {
            out.deduplication_ratio = out.disk_bytes_saved as f64 / out.logical_kv_bytes as f64;
        }
        out
    }
}

fn snapshot_key(identity: u64, tokens: &[u32]) -> u64 {
    let mut h = identity;
    for token in tokens {
        h = h.rotate_left(5) ^ u64::from(*token);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn page_hash(
    identity: u64,
    layer: usize,
    start: usize,
    rows: usize,
    width: usize,
    payload: &[u8],
) -> [u8; 32] {
    let mut input = Vec::with_capacity(32 + payload.len());
    input.extend_from_slice(&identity.to_le_bytes());
    input.extend_from_slice(&(layer as u64).to_le_bytes());
    input.extend_from_slice(&(start as u64).to_le_bytes());
    input.extend_from_slice(&(rows as u64).to_le_bytes());
    input.extend_from_slice(&(width as u64).to_le_bytes());
    input.extend_from_slice(payload);
    sha256(&input)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn read_u32(data: &[u8], at: &mut usize) -> Result<u32, String> {
    if *at + 4 > data.len() {
        return Err("truncated KV manifest".into());
    }
    let value = u32::from_le_bytes(data[*at..*at + 4].try_into().unwrap());
    *at += 4;
    Ok(value)
}
fn read_u32s(data: &[u8], at: &mut usize, n: usize) -> Result<Vec<u32>, String> {
    (0..n).map(|_| read_u32(data, at)).collect()
}
fn read_f32s(data: &[u8], at: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    (0..n)
        .map(|_| {
            let x = read_u32(data, at)?;
            Ok(f32::from_bits(x))
        })
        .collect()
}
fn read_fixed<const N: usize>(data: &[u8], at: &mut usize) -> Result<[u8; N], String> {
    if *at + N > data.len() {
        return Err("truncated KV manifest".into());
    }
    let out = data[*at..*at + N].try_into().unwrap();
    *at += N;
    Ok(out)
}

// Compact dependency-free SHA-256 implementation for page identity.
fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut data = input.to_vec();
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for block in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pages_are_written_once() {
        let root = std::env::temp_dir().join(format!("qwen-page-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let store = PageStore::open(&root, 77, u64::MAX).unwrap();
        let make = |second: f32| {
            let mut tokens = (0..1024).collect::<Vec<u32>>();
            let mut keys = vec![0f32; tokens.len() * 2];
            let mut values = vec![0f32; tokens.len() * 2];
            if second != 0.0 {
                tokens[700] = 9000;
                keys[700 * 2] = second;
                values[700 * 2] = second;
            }
            CachedPrefix {
                tokens,
                logits: vec![0.0; 2],
                layers: vec![(keys, values)],
            }
        };
        store.save(&make(0.0), 2).unwrap();
        store.save(&make(1.0), 2).unwrap();
        let objects = fs::read_dir(root.join("pages-v3/objects")).unwrap().count();
        assert_eq!(objects, 3);
        let mut caches = vec![LayerKvCache::paged()];
        let prompt = make(1.0).tokens;
        let restored = store.restore(&prompt, 2, &mut caches).unwrap().unwrap();
        assert_eq!(restored.0.len(), 1024);
        assert_eq!(caches[0].next_position(), 1024);
        let mut changed = prompt[..730].to_vec();
        changed[713] = 42;
        let (ids, logits) = store.restore(&changed, 2, &mut caches).unwrap().unwrap();
        assert_eq!(ids, changed[..713]);
        assert!(logits.is_empty());
        let (k, v) = caches[0].snapshot(2).unwrap();
        assert_eq!(k, make(1.0).layers[0].0[..1426]);
        assert_eq!(v, make(1.0).layers[0].1[..1426]);
        let partial_root =
            std::env::temp_dir().join(format!("qwen-page-partial-{}", std::process::id()));
        let _ = fs::remove_dir_all(&partial_root);
        let partial = PageStore::open(&partial_root, 78, u64::MAX).unwrap();
        let mut entry = make(0.0);
        entry.tokens.truncate(256);
        entry.layers[0].0.truncate(512);
        entry.layers[0].1.truncate(512);
        partial.save(&entry, 2).unwrap();
        let mut partial_cache = vec![LayerKvCache::paged()];
        partial
            .restore(&entry.tokens, 2, &mut partial_cache)
            .unwrap()
            .unwrap();
        assert_eq!(partial_cache[0].next_position(), 256);
        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(partial_root);
    }
}
