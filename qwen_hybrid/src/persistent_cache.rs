//! Small, private, restart-persistent exact-prefix KV cache.
//!
//! Entries are immutable snapshots. The directory itself is the durable
//! prefix index; only headers and token IDs are read during lookup.
use crate::layer::LayerKvCache;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"QWKVCP02";
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 8 + 4 + 8 + 8 + 4 + 4 + 8;

#[derive(Clone, Debug)]
pub(crate) struct CachedPrefix {
    pub tokens: Vec<u32>,
    pub logits: Vec<f32>,
    pub layers: Vec<(Vec<f32>, Vec<f32>)>,
}

#[derive(Clone)]
pub(crate) struct PrefixCache {
    dir: Arc<PathBuf>,
    identity: u64,
    quota: u64,
    page_store: crate::page_store::PageStore,
}

fn hash_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_tokens(identity: u64, tokens: &[u32]) -> u64 {
    let mut h = identity;
    for token in tokens {
        h = hash_bytes(h, &token.to_le_bytes());
    }
    h
}

fn hash_identity(root: &Path, config: &crate::model::ModelConfig) -> u64 {
    let mut h = 0xcbf29ce484222325;
    let text = format!(
        "checkpoint={};config={:?};tokenizer={};template=v1;kv=f32;rope={:?};position={};cache={VERSION};user={};workspace={}",
        root.display(),
        config,
        root.join("tokenizer.json").metadata().and_then(|m| m.modified()).ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs()),
        config.rope_theta,
        config.max_positions,
        std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_default(),
        std::env::current_dir().map_or_else(|_| String::new(), |p| p.display().to_string()),
    );
    h = hash_bytes(h, text.as_bytes());
    if let Ok(entries) = fs::read_dir(root) {
        let mut names: Vec<_> = entries
            .flatten()
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((e.file_name(), m.len()))
            })
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, size) in names {
            h = hash_bytes(h, name.to_string_lossy().as_bytes());
            h = hash_bytes(h, &size.to_le_bytes());
        }
    }
    h
}

impl PrefixCache {
    pub(crate) fn resume_key(&self, tokens: &[u32], config: &str) -> u64 {
        hash_tokens(hash_bytes(self.identity, config.as_bytes()), tokens)
    }
    pub(crate) fn open(root: &Path, config: &crate::model::ModelConfig) -> Result<Self, String> {
        let dir = std::env::var_os("QWEN_PREFIX_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".qwen-prefix-cache"));
        fs::create_dir_all(&dir).map_err(|e| format!("create prefix cache: {e}"))?;
        let identity = hash_identity(root, config);
        let quota = std::env::var("QWEN_PREFIX_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(4096)
            .saturating_mul(1024 * 1024);
        Ok(Self {
            dir: Arc::new(dir),
            identity,
            quota,
            page_store: crate::page_store::PageStore::open(
                &std::env::var_os("QWEN_PREFIX_CACHE_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| root.join(".qwen-prefix-cache")),
                identity,
                quota,
            )?,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn load_longest(&self, prompt: &[u32]) -> Result<Option<CachedPrefix>, String> {
        let mut best: Option<(usize, PathBuf)> = None;
        for entry in fs::read_dir(&*self.dir).map_err(|e| format!("scan prefix cache: {e}"))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().and_then(|x| x.to_str()) != Some("kv") {
                continue;
            }
            let mut file = File::open(&path).map_err(|e| e.to_string())?;
            let mut header = [0u8; HEADER_BYTES];
            if file.read_exact(&mut header).is_err() || &header[..8] != MAGIC {
                continue;
            }
            if u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION
                || u64::from_le_bytes(header[12..20].try_into().unwrap()) != self.identity
            {
                continue;
            }
            let count = u64::from_le_bytes(header[20..28].try_into().unwrap()) as usize;
            if count <= best.as_ref().map_or(0, |x| x.0) || count > prompt.len() {
                continue;
            }
            let mut tokens = vec![0u8; count * 4];
            if file.read_exact(&mut tokens).is_err() {
                continue;
            }
            if tokens
                .chunks_exact(4)
                .zip(prompt)
                .all(|(a, b)| u32::from_le_bytes(a.try_into().unwrap()) == *b)
            {
                best = Some((count, path));
            }
        }
        let Some((_, path)) = best else {
            return Ok(None);
        };
        match read_entry(&path, self.identity) {
            Ok(entry) => Ok(Some(entry)),
            Err(error) => {
                let _ = fs::remove_file(path);
                eprintln!("[qwen-hybrid prefix-cache] discarded corrupt entry: {error}");
                Ok(None)
            }
        }
    }

    /// Restore one layer at a time. The old snapshot format is still used,
    /// but the full body is never materialized in RAM.
    pub(crate) fn restore_longest(
        &self,
        prompt: &[u32],
        width: usize,
        caches: &mut [LayerKvCache],
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>, String> {
        if let Some(result) = self.page_store.restore(prompt, width, caches)? {
            return Ok(Some(result));
        }
        let mut best: Option<(usize, PathBuf)> = None;
        for entry in fs::read_dir(&*self.dir).map_err(|e| format!("scan prefix cache: {e}"))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().and_then(|x| x.to_str()) != Some("kv") {
                continue;
            }
            let mut file = File::open(&path).map_err(|e| e.to_string())?;
            let mut header = [0u8; HEADER_BYTES];
            if file.read_exact(&mut header).is_err() || &header[..8] != MAGIC {
                continue;
            }
            if u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION
                || u64::from_le_bytes(header[12..20].try_into().unwrap()) != self.identity
            {
                continue;
            }
            let count = u64::from_le_bytes(header[20..28].try_into().unwrap()) as usize;
            if count <= best.as_ref().map_or(0, |x| x.0) || count > prompt.len() {
                continue;
            }
            let mut tokens = vec![0u8; count * 4];
            if file.read_exact(&mut tokens).is_err() {
                continue;
            }
            if tokens
                .chunks_exact(4)
                .zip(prompt)
                .all(|(a, b)| u32::from_le_bytes(a.try_into().unwrap()) == *b)
            {
                best = Some((count, path));
            }
        }
        let Some((_, path)) = best else {
            return Ok(None);
        };
        match restore_entry(&path, self.identity, width, caches) {
            Ok(result) => Ok(Some(result)),
            Err(error) => {
                let _ = fs::remove_file(path);
                eprintln!("[qwen-hybrid prefix-cache] discarded corrupt entry: {error}");
                Ok(None)
            }
        }
    }

    pub(crate) fn save_async(&self, entry: CachedPrefix) {
        let this = self.clone();
        std::thread::spawn(move || {
            let width = entry
                .layers
                .first()
                .map_or(0, |(keys, _)| keys.len() / entry.tokens.len().max(1));
            if let Err(e) = this.page_store.save(&entry, width) {
                eprintln!("[qwen-hybrid prefix-cache] page store: {e}");
            }
            // New snapshots use the page store. Existing `.kv` files remain
            // readable as a versioned legacy fallback.
        });
    }

    pub(crate) fn page_metrics(&self) -> crate::page_store::PageStoreMetrics {
        self.page_store.metrics()
    }

    fn save(&self, entry: CachedPrefix) -> Result<(), String> {
        if entry.tokens.is_empty() || entry.layers.is_empty() {
            return Ok(());
        }
        let path = self.dir.join(format!(
            "{:016x}.kv",
            hash_tokens(self.identity, &entry.tokens)
        ));
        let tmp = path.with_extension("tmp");
        let mut body = Vec::new();
        for token in &entry.tokens {
            body.extend_from_slice(&token.to_le_bytes());
        }
        for value in &entry.logits {
            body.extend_from_slice(&value.to_le_bytes());
        }
        for (keys, values) in &entry.layers {
            body.extend_from_slice(&(keys.len() as u64).to_le_bytes());
            for value in keys.iter().chain(values) {
                body.extend_from_slice(&value.to_le_bytes());
            }
        }
        let checksum = hash_bytes(self.identity, &body);
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| format!("open prefix temp: {e}"))?;
        file.write_all(MAGIC)
            .and_then(|_| file.write_all(&VERSION.to_le_bytes()))
            .and_then(|_| file.write_all(&self.identity.to_le_bytes()))
            .and_then(|_| file.write_all(&(entry.tokens.len() as u64).to_le_bytes()))
            .and_then(|_| file.write_all(&(entry.layers.len() as u32).to_le_bytes()))
            .and_then(|_| file.write_all(&(entry.logits.len() as u32).to_le_bytes()))
            .and_then(|_| file.write_all(&checksum.to_le_bytes()))
            .and_then(|_| file.write_all(&body))
            .map_err(|e| format!("write prefix cache: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("sync prefix cache: {e}"))?;
        fs::rename(&tmp, &path).map_err(|e| format!("publish prefix cache: {e}"))?;
        self.enforce_quota();
        Ok(())
    }

    fn enforce_quota(&self) {
        let mut files: Vec<_> = fs::read_dir(&*self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| Some((e.path(), e.metadata().ok()?.modified().ok()?)))
            .collect();
        let mut total: u64 = files
            .iter()
            .filter_map(|(p, _)| p.metadata().ok().map(|m| m.len()))
            .sum();
        files.sort_by_key(|(_, time)| *time);
        for (path, _) in files {
            if total <= self.quota {
                break;
            }
            if let Ok(size) = path.metadata().map(|m| m.len()) {
                let _ = fs::remove_file(path);
                total = total.saturating_sub(size);
            }
        }
    }
}

fn restore_entry(
    path: &Path,
    identity: u64,
    width: usize,
    caches: &mut [LayerKvCache],
) -> Result<(Vec<u32>, Vec<f32>), String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let count = u64::from_le_bytes(header[20..28].try_into().unwrap()) as usize;
    let layer_count = u32::from_le_bytes(header[28..32].try_into().unwrap()) as usize;
    let logits_len = u32::from_le_bytes(header[32..36].try_into().unwrap()) as usize;
    if layer_count != caches.len() || count.checked_mul(width).is_none() {
        return Err("persistent KV dimensions do not match the model".into());
    }
    let expected = u64::from_le_bytes(header[36..44].try_into().unwrap());
    let mut checksum = identity;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        checksum = hash_bytes(checksum, &chunk[..n]);
    }
    if checksum != expected {
        return Err("prefix cache checksum mismatch".into());
    }
    file.seek(std::io::SeekFrom::Start(HEADER_BYTES as u64))
        .map_err(|e| e.to_string())?;
    let mut token_bytes = vec![0u8; count * 4];
    file.read_exact(&mut token_bytes)
        .map_err(|e| e.to_string())?;
    let tokens = token_bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect::<Vec<_>>();
    let logits = read_f32_stream(&mut file, logits_len)?;
    for cache in caches {
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(|e| e.to_string())?;
        let values = u64::from_le_bytes(len.try_into().unwrap()) as usize;
        if values != count * width {
            return Err("persistent KV page width mismatch".into());
        }
        let keys = read_f32_stream(&mut file, values)?;
        let vals = read_f32_stream(&mut file, values)?;
        cache.restore(width, count, keys, vals)?;
    }
    Ok((tokens, logits))
}

fn read_f32_stream(file: &mut File, count: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; count.checked_mul(4).ok_or("prefix cache size overflow")?];
    file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

#[allow(dead_code)]
fn read_entry(path: &Path, identity: u64) -> Result<CachedPrefix, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let count = u64::from_le_bytes(header[20..28].try_into().unwrap()) as usize;
    let layers = u32::from_le_bytes(header[28..32].try_into().unwrap()) as usize;
    let logits_len = u32::from_le_bytes(header[32..36].try_into().unwrap()) as usize;
    let expected = u64::from_le_bytes(header[36..44].try_into().unwrap());
    let mut body = Vec::new();
    file.read_to_end(&mut body).map_err(|e| e.to_string())?;
    if hash_bytes(identity, &body) != expected {
        return Err("prefix cache checksum mismatch".into());
    }
    let mut at = count * 4;
    let read_f32 = |body: &[u8], at: &mut usize, n: usize| -> Result<Vec<f32>, String> {
        let bytes = n.checked_mul(4).ok_or("prefix cache size overflow")?;
        if *at + bytes > body.len() {
            return Err("truncated prefix cache".into());
        }
        let out = body[*at..*at + bytes]
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        *at += bytes;
        Ok(out)
    };
    if at > body.len() {
        return Err("truncated prefix tokens".into());
    }
    let tokens = body[..at]
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let logits = read_f32(&body, &mut at, logits_len)?;
    let mut layer_data = Vec::with_capacity(layers);
    for _ in 0..layers {
        if at + 8 > body.len() {
            return Err("truncated prefix layer".into());
        }
        let n = u64::from_le_bytes(body[at..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let keys = read_f32(&body, &mut at, n)?;
        let values = read_f32(&body, &mut at, n)?;
        layer_data.push((keys, values));
    }
    Ok(CachedPrefix {
        tokens,
        logits,
        layers: layer_data,
    })
}
