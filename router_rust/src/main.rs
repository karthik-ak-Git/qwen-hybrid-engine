//! OpenAI-compatible API server hosting the independent qwen-hybrid engine
//! in-process, with automatic model discovery/loading/switching.
//!
//! Startup order: parse args -> build model registry -> bind socket ->
//! optionally eager-load in a background thread -> serve. The socket is
//! bound before any model initialization, so a port conflict fails fast
//! and cleanly (no GPU allocation, no panic).
//!
//! Model lifecycle is managed by `ModelManager` (states: unloaded,
//! loading, ready, generating, unloading, switching, error). Inference
//! requests resolve their `model` field against the registry, join an
//! in-progress load for that model, or trigger one; only one model is
//! resident at a time. Loading progress is exposed at
//! `GET /v1/loading-status` and as SSE at `GET /v1/loading-events`
//! (never inside chat-completion streams).

use qwen_hybrid::chat::render_chat_with_tools;
use qwen_hybrid::inference::{CpuRuntime, ExpertBackend, SamplingParams};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Model registry

#[derive(Clone, Debug)]
struct ModelEntry {
    id: String,
    path: PathBuf,
    compatible: bool,
}

fn entry_compatible(dir: &Path) -> bool {
    let config_path = dir.join("config.json");
    let Ok(text) = std::fs::read_to_string(&config_path) else {
        return false;
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(v) => v.get("model_type").and_then(Value::as_str) == Some("qwen3_moe"),
        Err(_) => false,
    }
}

fn make_entry(id: &str, path: &str) -> ModelEntry {
    let dir = PathBuf::from(path);
    ModelEntry {
        id: id.to_string(),
        compatible: entry_compatible(&dir),
        path: dir,
    }
}

fn default_model_dir() -> String {
    std::env::var("QWEN3_MODEL_DIR").unwrap_or_else(|_| "./model".to_string())
}

fn parse_registry_file(path: &Path) -> Vec<ModelEntry> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(models) = value.get("models").and_then(Value::as_array) {
        for m in models {
            if let (Some(id), Some(p)) = (
                m.get("id").and_then(Value::as_str),
                m.get("path").and_then(Value::as_str),
            ) {
                out.push(make_entry(id, p));
            }
        }
    } else if let Some(obj) = value.as_object() {
        for (id, p) in obj {
            if let Some(p) = p.as_str() {
                out.push(make_entry(id, p));
            }
        }
    }
    out
}

fn embedded_defaults() -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let qwen3 = std::env::var("QWEN3_MODEL_DIR").unwrap_or_else(|_| default_model_dir());
    if Path::new(&qwen3).is_dir() {
        out.push(make_entry("Qwen3-Coder-30B", &qwen3));
    }
    let qwen4 = std::env::var("QWEN4_MODEL_DIR").unwrap_or_else(|_| "./qwen4-model".to_string());
    if Path::new(&qwen4).is_dir() {
        out.push(make_entry("Qwen4-35B-A3B", &qwen4));
    }
    out
}

fn build_registry(
    registry_arg: Option<&str>,
    model_dir_arg: Option<&str>,
    model_id_arg: &str,
) -> Vec<ModelEntry> {
    let mut entries: Vec<ModelEntry> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |e: ModelEntry, entries: &mut Vec<ModelEntry>| {
        if seen.insert(e.id.clone()) {
            entries.push(e);
        }
    };

    // Explicit --model-dir wins for its ID (backwards compatibility).
    if let Some(dir) = model_dir_arg {
        push(make_entry(model_id_arg, dir), &mut entries);
    }

    let candidates: Vec<PathBuf> = match registry_arg {
        Some(p) => vec![PathBuf::from(p)],
        None => {
            let mut v = vec![PathBuf::from("models.json")];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    v.push(dir.join("models.json"));
                }
            }
            v
        }
    };
    for candidate in &candidates {
        if candidate.is_file() {
            for e in parse_registry_file(candidate) {
                push(e, &mut entries);
            }
            break;
        }
    }
    if entries.is_empty() {
        for e in embedded_defaults() {
            push(e, &mut entries);
        }
    } else {
        // Fill gaps from embedded defaults for models not in the file.
        for e in embedded_defaults() {
            push(e, &mut entries);
        }
    }
    entries
}

// ---------------------------------------------------------------------------
// Model manager (single authoritative state machine)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StateKind {
    Unloaded,
    Loading,
    Ready,
    Generating,
    Unloading,
    Switching,
    Error,
}

impl StateKind {
    fn as_str(&self) -> &'static str {
        match self {
            StateKind::Unloaded => "unloaded",
            StateKind::Loading => "loading",
            StateKind::Ready => "ready",
            StateKind::Generating => "generating",
            StateKind::Unloading => "unloading",
            StateKind::Switching => "switching",
            StateKind::Error => "error",
        }
    }
}

#[derive(Clone, Debug)]
struct LoadingEvent {
    kind: String,
    data: Value,
}

#[derive(Debug)]
enum LoadError {
    Failed(String),
    Timeout,
    Busy,
}

struct ManagerInner {
    state: StateKind,
    requested_model: Option<String>,
    loaded_model: Option<String>,
    phase: String,
    message: String,
    error: Option<String>,
    load_started: Option<Instant>,
    last_load_elapsed_ms: Option<f64>,
    generation_active: bool,
    waiting_requests: usize,
    gpu_allocated_bytes: u64,
    device_name: Option<String>,
    events_log: VecDeque<LoadingEvent>,
    subscribers: Vec<mpsc::SyncSender<LoadingEvent>>,
    event_seq: u64,
}

struct ModelManager {
    progress: qwen_hybrid::inference::ProgressHandle,
    registry: Vec<ModelEntry>,
    default_model: String,
    inner: Mutex<ManagerInner>,
    cond: Condvar,
    engine: Mutex<Option<CpuRuntime>>,
    gpu_enabled: bool,
    load_timeout: Duration,
    max_queued: usize,
}

#[derive(Clone, Debug)]
struct StatusSnapshot {
    state: String,
    requested_model: Option<String>,
    loaded_model: Option<String>,
    phase: String,
    message: String,
    error: Option<String>,
    elapsed_ms: Option<f64>,
    waiting_requests: usize,
    gpu_allocated_bytes: u64,
    device_name: Option<String>,
}

impl ModelManager {
    fn new(
        registry: Vec<ModelEntry>,
        default_model: String,
        gpu_enabled: bool,
        load_timeout: Duration,
        max_queued: usize,
    ) -> Self {
        Self {
            progress: Default::default(),
            registry,
            default_model,
            inner: Mutex::new(ManagerInner {
                state: StateKind::Unloaded,
                requested_model: None,
                loaded_model: None,
                phase: "unloaded".to_string(),
                message: "No model loaded".to_string(),
                error: None,
                load_started: None,
                last_load_elapsed_ms: None,
                generation_active: false,
                waiting_requests: 0,
                gpu_allocated_bytes: 0,
                device_name: None,
                events_log: VecDeque::new(),
                subscribers: Vec::new(),
                event_seq: 0,
            }),
            cond: Condvar::new(),
            engine: Mutex::new(None),
            gpu_enabled,
            load_timeout,
            max_queued,
        }
    }

    fn find_entry(&self, id: &str) -> Option<ModelEntry> {
        self.registry.iter().find(|e| e.id == id).cloned()
    }

    fn emit(inner: &mut ManagerInner, kind: &str, mut data: Value) {
        inner.event_seq += 1;
        let seq = inner.event_seq;
        if let Value::Object(map) = &mut data {
            map.insert("seq".to_string(), json!(seq));
            map.insert("ts".to_string(), json!(unix_now()));
        }
        let event = LoadingEvent {
            kind: kind.to_string(),
            data,
        };
        inner.events_log.push_back(event.clone());
        while inner.events_log.len() > 256 {
            inner.events_log.pop_front();
        }
        inner
            .subscribers
            .retain(|tx| tx.try_send(event.clone()).is_ok());
    }

    fn set_phase(inner: &mut ManagerInner, phase: &str, message: &str) {
        inner.phase = phase.to_string();
        inner.message = message.to_string();
        let model = inner
            .requested_model
            .clone()
            .or_else(|| inner.loaded_model.clone())
            .unwrap_or_default();
        let state = inner.state.as_str().to_string();
        Self::emit(
            inner,
            "model.loading",
            json!({"model": model, "state": state, "phase": phase, "message": message}),
        );
    }

    fn phase_update(&self, phase: &str, message: &str) {
        let mut inner = self.inner.lock().unwrap();
        Self::set_phase(&mut inner, phase, message);
    }

    fn snapshot(&self) -> StatusSnapshot {
        let inner = self.inner.lock().unwrap();
        let elapsed_ms = match inner.state {
            StateKind::Loading | StateKind::Switching | StateKind::Unloading => {
                inner.load_started.map(|t| t.elapsed().as_secs_f64() * 1e3)
            }
            _ => inner.last_load_elapsed_ms,
        };
        StatusSnapshot {
            state: inner.state.as_str().to_string(),
            requested_model: inner.requested_model.clone(),
            loaded_model: inner.loaded_model.clone(),
            phase: inner.phase.clone(),
            message: inner.message.clone(),
            error: inner.error.clone(),
            elapsed_ms,
            waiting_requests: inner.waiting_requests,
            gpu_allocated_bytes: inner.gpu_allocated_bytes,
            device_name: inner.device_name.clone(),
        }
    }

    fn subscribe(&self) -> (Vec<LoadingEvent>, mpsc::Receiver<LoadingEvent>) {
        let (tx, rx) = mpsc::sync_channel::<LoadingEvent>(64);
        let mut inner = self.inner.lock().unwrap();
        let replay: Vec<LoadingEvent> = inner.events_log.iter().cloned().collect();
        inner.subscribers.push(tx);
        (replay, rx)
    }

    fn perform_load(
        &self,
        entry: &ModelEntry,
        deadline: Instant,
    ) -> Result<(CpuRuntime, u64, Option<String>), String> {
        let check_deadline = |phase: &str| -> Result<(), String> {
            if Instant::now() > deadline {
                return Err(format!("model load timed out during {phase}"));
            }
            Ok(())
        };
        self.phase_update("checking_checkpoint_files", "Checking checkpoint files");
        check_deadline("checking_checkpoint_files")?;
        let dir = &entry.path;
        let problems: Vec<String> = {
            let mut v = Vec::new();
            if !dir.is_dir() {
                v.push(format!("checkpoint directory not found: {}", dir.display()));
            } else {
                for required in ["config.json", "tokenizer.json"] {
                    if !dir.join(required).is_file() {
                        v.push(format!("missing {required} in {}", dir.display()));
                    }
                }
                let has_shards = std::fs::read_dir(dir)
                    .map(|mut rd| {
                        rd.any(|e| {
                            e.map(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                                .unwrap_or(false)
                        })
                    })
                    .unwrap_or(false);
                if !has_shards {
                    v.push(format!("no .safetensors shards in {}", dir.display()));
                }
            }
            v
        };
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }

        self.phase_update("validating_checkpoint", "Validating checkpoint metadata");
        check_deadline("validating_checkpoint")?;
        let mut runtime = CpuRuntime::load(dir)
            .map_err(|e| format!("engine rejected checkpoint {}: {e}", dir.display()))?;
        runtime.progress = self.progress.clone();

        let mut allocated = 0u64;
        let mut device_name: Option<String> = None;
        if self.gpu_enabled {
            self.phase_update("initializing_gpu", "Initializing GPU inference backend");
            check_deadline("initializing_gpu")?;
            match runtime.set_expert_backend(ExpertBackend::GpuForce) {
                Ok(()) => {
                    if let Some(stats) = runtime.gpu_stats() {
                        allocated = stats.allocated_bytes;
                    }
                    device_name = runtime.gpu_device_info().map(|info| info.device_name);
                }
                Err(e) => {
                    eprintln!("warning: GPU expert init failed ({e}); continuing on CPU");
                }
            }
        }
        self.phase_update("preparing_model_state", "Preparing model state");
        check_deadline("preparing_model_state")?;
        Ok((runtime, allocated, device_name))
    }

    fn ensure_ready(&self, model_id: &str) -> Result<(), LoadError> {
        let deadline = Instant::now() + self.load_timeout;
        let entry = self
            .find_entry(model_id)
            .ok_or_else(|| LoadError::Failed(format!("unknown model `{model_id}`")))?;

        let mut inner = self.inner.lock().unwrap();
        loop {
            if inner.loaded_model.as_deref() == Some(model_id)
                && matches!(inner.state, StateKind::Ready | StateKind::Generating)
            {
                return Ok(());
            }
            let busy_other = matches!(
                inner.state,
                StateKind::Loading | StateKind::Switching | StateKind::Unloading
            ) || (inner.state == StateKind::Generating
                && inner.loaded_model.as_deref() != Some(model_id));
            if busy_other {
                if inner.waiting_requests >= self.max_queued {
                    return Err(LoadError::Busy);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(LoadError::Timeout);
                }
                inner.waiting_requests += 1;
                let (guard, timeout_result) = self.cond.wait_timeout(inner, remaining).unwrap();
                inner = guard;
                inner.waiting_requests -= 1;
                if timeout_result.timed_out() && inner.loaded_model.as_deref() != Some(model_id) {
                    return Err(LoadError::Timeout);
                }
                continue;
            }
            break;
        }

        // Become the loader/switcher.
        eprintln!("[router] loading model {model_id}...");
        let switching = inner.loaded_model.is_some();
        inner.state = if switching {
            StateKind::Unloading
        } else {
            StateKind::Loading
        };
        inner.requested_model = Some(model_id.to_string());
        inner.load_started = Some(Instant::now());
        inner.error = None;
        Self::set_phase(
            &mut inner,
            if switching {
                "unloading_current_model"
            } else {
                "checking_checkpoint_files"
            },
            if switching {
                "Unloading current model"
            } else {
                "Checking checkpoint files"
            },
        );
        drop(inner);

        if switching {
            // Acquiring the engine lock waits out any active generation.
            let old = { self.engine.lock().unwrap().take() };
            drop(old);
            let mut inner = self.inner.lock().unwrap();
            inner.loaded_model = None;
            inner.gpu_allocated_bytes = 0;
            inner.device_name = None;
            inner.state = StateKind::Switching;
            Self::set_phase(
                &mut inner,
                "checking_checkpoint_files",
                "Checking checkpoint files",
            );
        }

        let load_deadline = Instant::now() + self.load_timeout;
        let started = Instant::now();
        let result = self.perform_load(&entry, load_deadline);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;

        let mut inner = self.inner.lock().unwrap();
        match result {
            Ok((runtime, allocated, device_name)) => {
                {
                    let mut engine = self.engine.lock().unwrap();
                    *engine = Some(runtime);
                }
                inner.loaded_model = Some(model_id.to_string());
                inner.state = StateKind::Ready;
                inner.last_load_elapsed_ms = Some(elapsed_ms);
                inner.gpu_allocated_bytes = allocated;
                inner.device_name = device_name;
                Self::set_phase(&mut inner, "ready", "Model ready");
                inner.phase = "ready".to_string();
                inner.message = "Model ready".to_string();
                let data = json!({"model": model_id, "elapsed_ms": elapsed_ms});
                Self::emit(&mut inner, "model.ready", data);
                self.cond.notify_all();
                Ok(())
            }
            Err(msg) => {
                eprintln!("[router] model load failed for {model_id}: {msg}");
                inner.state = StateKind::Error;
                inner.error = Some(msg.clone());
                inner.phase = "error".to_string();
                inner.message = msg.clone();
                Self::emit(
                    &mut inner,
                    "model.error",
                    json!({"model": model_id, "error": msg}),
                );
                self.cond.notify_all();
                Err(LoadError::Failed(msg))
            }
        }
    }

    fn acquire_generation(
        &self,
        model_id: &str,
    ) -> Result<MutexGuard<'_, Option<CpuRuntime>>, LoadError> {
        loop {
            self.ensure_ready(model_id)?;
            let mut guard = self.engine.lock().unwrap();
            let mut inner = self.inner.lock().unwrap();
            if inner.loaded_model.as_deref() == Some(model_id)
                && matches!(inner.state, StateKind::Ready | StateKind::Generating)
            {
                *self.progress.lock().unwrap() = Default::default();
                if let Some(rt) = guard.as_mut() {
                    rt.disconnected = Default::default();
                }
                inner.state = StateKind::Generating;
                inner.generation_active = true;
                inner.phase = "generating".to_string();
                inner.message = "Generating".to_string();
                return Ok(guard);
            }
            // Model was switched between ensure_ready and locking; retry.
            drop(inner);
            drop(guard);
        }
    }

    fn end_generation(&self) {
        let mut inner = self.inner.lock().unwrap();
        if inner.generation_active {
            inner.generation_active = false;
            if inner.state == StateKind::Generating {
                inner.state = StateKind::Ready;
                inner.phase = "ready".to_string();
                inner.message = "Model ready".to_string();
            }
        }
        self.cond.notify_all();
    }

    fn update_gpu_allocation(&self, runtime: &CpuRuntime) {
        let allocated = runtime.gpu_stats().map(|s| s.allocated_bytes).unwrap_or(0);
        let mut inner = self.inner.lock().unwrap();
        inner.gpu_allocated_bytes = allocated;
    }
}

// ---------------------------------------------------------------------------
// Server state / metrics

#[derive(Default, Clone)]
struct Metrics {
    total_requests: u64,
    total_tokens_generated: u64,
    total_seconds: f64,
    last_tokens_per_sec: f64,
    last_ttft_ms: Option<f64>,
    last_prompt_tokens: usize,
    last_completion_tokens: usize,
    last_cached_tokens: usize,
    last_cache_hits: u64,
    last_cache_misses: u64,
    last_token_ids: Vec<u32>,
    last_text: String,
}

struct ServerState {
    manager: Arc<ModelManager>,
    metrics: Arc<Mutex<Metrics>>,
    max_tokens_cap: usize,
    api_key: Option<String>,
    request_counter: AtomicU64,
}

// ---------------------------------------------------------------------------
// HTTP plumbing (std only, Connection: close semantics)

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

struct BufferedReader {
    buf: Vec<u8>,
}

impl BufferedReader {
    fn fill(&mut self, stream: &mut TcpStream) -> bool {
        let mut chunk = [0u8; 8192];
        match stream.read(&mut chunk) {
            Ok(0) => false,
            Ok(n) => {
                self.buf.extend_from_slice(&chunk[..n]);
                true
            }
            Err(_) => false,
        }
    }

    fn read_request(&mut self, stream: &mut TcpStream) -> Option<Request> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let header_end = loop {
            if let Some(pos) = find_subsequence(&self.buf, b"\r\n\r\n") {
                break pos + 4;
            }
            if self.buf.len() > 65536 {
                return None;
            }
            if !self.fill(stream) {
                return None;
            }
        };
        let head = String::from_utf8_lossy(&self.buf[..header_end]).into_owned();
        let mut lines = head.lines();
        let request_line = lines.next()?;
        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            return None;
        }
        let method = parts[0].to_string();
        let path = parts[1].to_string();
        let mut headers: Vec<(String, String)> = Vec::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        self.buf.drain(..header_end);

        let body = if headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.to_lowercase().contains("chunked")
        }) {
            self.read_chunked(stream)?
        } else {
            let len: usize = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.parse().ok())
                .unwrap_or(0);
            while self.buf.len() < len {
                if !self.fill(stream) {
                    break;
                }
            }
            let take = len.min(self.buf.len());
            let body = self.buf[..take].to_vec();
            self.buf.drain(..take);
            body
        };
        Some(Request {
            method,
            path,
            headers,
            body,
        })
    }

    fn read_exact_vec(&mut self, stream: &mut TcpStream, n: usize) -> Option<Vec<u8>> {
        while self.buf.len() < n {
            if !self.fill(stream) {
                return None;
            }
        }
        let out = self.buf[..n].to_vec();
        self.buf.drain(..n);
        Some(out)
    }

    fn read_chunked(&mut self, stream: &mut TcpStream) -> Option<Vec<u8>> {
        let mut body = Vec::new();
        loop {
            let line_end = loop {
                if let Some(pos) = find_subsequence(&self.buf, b"\r\n") {
                    break pos + 2;
                }
                if !self.fill(stream) {
                    return None;
                }
            };
            let line = String::from_utf8_lossy(&self.buf[..line_end]).into_owned();
            self.buf.drain(..line_end);
            let size_str = line.trim().split(';').next()?.trim();
            let size = usize::from_str_radix(size_str, 16).ok()?;
            if size == 0 {
                return Some(body);
            }
            let chunk = self.read_exact_vec(stream, size)?;
            body.extend_from_slice(&chunk);
            let _ = self.read_exact_vec(stream, 2);
            if body.len() > 64 * 1024 * 1024 {
                return None;
            }
        }
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn write_head(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    content_length: Option<usize>,
) -> bool {
    let mut lines = vec![
        format!("HTTP/1.1 {} {}", status, reason_phrase(status)),
        format!("Content-Type: {content_type}"),
    ];
    if let Some(n) = content_length {
        lines.push(format!("Content-Length: {n}"));
    }
    lines.push("Access-Control-Allow-Origin: *".to_string());
    lines.push("Connection: close".to_string());
    let head = format!("{}\r\n\r\n", lines.join("\r\n"));
    stream.write_all(head.as_bytes()).is_ok()
}

fn serialize(value: &Value) -> String {
    let t = Instant::now();
    let body = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    if std::env::var_os("QWEN_TRACE").is_some() {
        eprintln!(
            "serialize bytes={} ns={}",
            body.len(),
            t.elapsed().as_nanos()
        );
    }
    body
}

fn send_json(stream: &mut TcpStream, status: u16, value: &Value) {
    let body = serialize(value);
    if write_head(stream, status, "application/json", Some(body.len())) {
        let _ = stream.write_all(body.as_bytes());
    }
}

fn error_value(message: &str, ty: &str, code: &str) -> Value {
    json!({"error": {"message": message, "type": ty, "code": code}})
}

fn send_error(stream: &mut TcpStream, status: u16, message: &str, ty: &str, code: &str) {
    send_json(stream, status, &error_value(message, ty, code));
}

fn sse_write(stream: &mut TcpStream, value: &Value) -> bool {
    let line = format!("data: {}\n\n", serialize(value));
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn sse_event(stream: &mut TcpStream, event: &str, value: &Value) -> bool {
    let line = format!("event: {}\ndata: {}\n\n", event, serialize(value));
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

struct Heartbeat(mpsc::Sender<()>, Option<std::thread::JoinHandle<()>>);
impl Heartbeat {
    fn start(writer: Arc<Mutex<TcpStream>>, disconnected: Arc<AtomicBool>) -> Self {
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                rx.recv_timeout(Duration::from_secs(10))
            {
                let mut w = writer.lock().unwrap();
                if w.write_all(b": keepalive\n\n").is_err() || w.flush().is_err() {
                    disconnected.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        Self(tx, Some(handle))
    }
}
impl Drop for Heartbeat {
    fn drop(&mut self) {
        let _ = self.0.send(());
        if let Some(h) = self.1.take() {
            let _ = h.join();
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Tool-call parsing (Qwen XML format produced by the chat template)

#[derive(Clone, Debug, PartialEq)]
struct RawToolCall {
    name: String,
    arguments: Value,
}

fn parse_one_tool_call(block: &str) -> Option<RawToolCall> {
    let fn_start = block.find("<function=")?;
    let name_rest = &block[fn_start + "<function=".len()..];
    let name_end = name_rest.find('>')?;
    let name = name_rest[..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut rest = &name_rest[name_end + 1..];
    while let Some(p_start) = rest.find("<parameter=") {
        let after = &rest[p_start + "<parameter=".len()..];
        let Some(key_end) = after.find('>') else {
            break;
        };
        let key = after[..key_end].trim().to_string();
        let value_start = key_end + 1;
        let Some(v_end_rel) = after[value_start..].find("</parameter>") else {
            break;
        };
        let raw_value = after[value_start..value_start + v_end_rel].trim();
        let value = serde_json::from_str::<Value>(raw_value)
            .unwrap_or_else(|_| Value::String(raw_value.to_string()));
        args.insert(key, value);
        rest = &after[value_start + v_end_rel + "</parameter>".len()..];
    }
    Some(RawToolCall {
        name,
        arguments: Value::Object(args),
    })
}

fn parse_tool_calls(text: &str) -> (String, Vec<RawToolCall>) {
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        match rest.find("<tool_call>") {
            None => {
                content.push_str(rest);
                break;
            }
            Some(start) => {
                content.push_str(&rest[..start]);
                let after_start = &rest[start + "<tool_call>".len()..];
                match after_start.find("</tool_call>") {
                    Some(end_rel) => {
                        let block_end =
                            start + "<tool_call>".len() + end_rel + "</tool_call>".len();
                        let block = &rest[start..block_end];
                        if let Some(call) = parse_one_tool_call(block) {
                            calls.push(call);
                        } else {
                            content.push_str(block);
                        }
                        rest = &rest[block_end..];
                    }
                    None => {
                        content.push_str(&rest[start..]);
                        break;
                    }
                }
            }
        }
    }
    (content, calls)
}

fn partial_tag_suffix_len(text: &str, tag: &str) -> usize {
    let max_check = tag.len().saturating_sub(1).min(text.len());
    for k in (1..=max_check).rev() {
        if text.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Main / startup

fn port_owner_pid(port: u16) -> Option<u32> {
    let output = std::process::Command::new("netstat")
        .args(["-ano", "-p", "TCP"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let needle = format!(":{port} ");
    for line in text.lines() {
        if line.contains("LISTENING") && line.contains(&needle) {
            if let Some(pid) = line.split_whitespace().last() {
                if let Ok(pid) = pid.parse::<u32>() {
                    return Some(pid);
                }
            }
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut port: u16 = 8080;
    let mut host = "127.0.0.1".to_string();
    let mut model_dir: Option<String> = None;
    let mut model_id_arg = "Qwen3-Coder-30B".to_string();
    let mut registry_arg: Option<String> = None;
    let mut gpu_experts = false;
    let mut eager = false;
    let mut api_key: Option<String> = None;
    let mut max_tokens_cap: usize = 4096;
    let mut load_timeout_secs: u64 = 600;
    let mut max_queued: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: colibri-router [--host H] [--port P] [--model-dir DIR] [--model-id ID] [--registry FILE] [--gpu-experts] [--eager] [--api-key KEY] [--max-tokens-cap N] [--load-timeout-secs N] [--max-queued-requests N]");
                return;
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(8080);
            }
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    host = v.clone();
                }
            }
            "--model-dir" => {
                i += 1;
                model_dir = args.get(i).cloned();
            }
            "--model-id" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    model_id_arg = v.clone();
                }
            }
            "--registry" => {
                i += 1;
                registry_arg = args.get(i).cloned();
            }
            "--gpu-experts" => {
                gpu_experts = true;
            }
            "--eager" => {
                eager = true;
            }
            "--api-key" => {
                i += 1;
                api_key = args.get(i).cloned();
            }
            "--max-tokens-cap" => {
                i += 1;
                max_tokens_cap = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(max_tokens_cap);
            }
            "--load-timeout-secs" => {
                i += 1;
                load_timeout_secs = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(load_timeout_secs);
            }
            "--max-queued-requests" => {
                i += 1;
                max_queued = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(max_queued);
            }
            other => {
                eprintln!("unknown argument {other:?}; use --help");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let registry = build_registry(registry_arg.as_deref(), model_dir.as_deref(), &model_id_arg);
    let default_model = if registry.iter().any(|e| e.id == model_id_arg) {
        model_id_arg.clone()
    } else if let Some(first) = registry.iter().find(|e| e.compatible) {
        first.id.clone()
    } else if let Some(first) = registry.first() {
        first.id.clone()
    } else {
        model_id_arg.clone()
    };

    // Bind FIRST, before any model initialization, so port conflicts fail
    // fast and cleanly without touching GPU/CPU resources.
    let listener = match TcpListener::bind((host.as_str(), port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: could not bind {host}:{port}: {e}");
            if e.kind() == std::io::ErrorKind::AddrInUse {
                match port_owner_pid(port) {
                    Some(pid) => eprintln!(
                        "Port {port} is already in use by process {pid}. \
                         Stop that process or start this router with another --port. Exiting without loading any model."
                    ),
                    None => eprintln!(
                        "Port {port} is already in use by another process. \
                         Stop that process or start this router with another --port. Exiting without loading any model."
                    ),
                }
            }
            std::process::exit(2);
        }
    };

    let manager = Arc::new(ModelManager::new(
        registry.clone(),
        default_model.clone(),
        gpu_experts,
        Duration::from_secs(load_timeout_secs),
        max_queued,
    ));
    let state = Arc::new(ServerState {
        manager: Arc::clone(&manager),
        metrics: Arc::new(Mutex::new(Metrics::default())),
        max_tokens_cap,
        api_key,
        request_counter: AtomicU64::new(1),
    });

    eprintln!(
        "qwen-hybrid router listening on http://{}:{}/v1 (default model={}, registered={})",
        host,
        port,
        default_model,
        registry
            .iter()
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    if eager {
        let manager_eager = Arc::clone(&manager);
        let default_eager = default_model.clone();
        std::thread::spawn(move || match manager_eager.ensure_ready(&default_eager) {
            Ok(()) => eprintln!("eager model load complete: {default_eager}"),
            Err(e) => eprintln!("eager model load failed for {default_eager}: {e:?}"),
        });
    }

    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let state = Arc::clone(&state);
                std::thread::spawn(move || {
                    handle_connection(&mut stream, &state);
                });
            }
            Err(e) => eprintln!("Connection error: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Connection handling

const DUMMY_CHAT_HTML: &str = r##"<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Dummy Chat - qwen-hybrid router</title>
<style>body{font-family:system-ui;margin:2em;max-width:760px}textarea{width:100%;height:80px}#out{white-space:pre-wrap;border:1px solid #999;padding:8px;min-height:120px;margin-top:1em}code{background:#eee;padding:1px 4px}</style></head>
<body>
<h1>Dummy chat page</h1>
<p>Send form below mimics an OpenAI-compatible client. The exact JSON it sends is shown under "Last request". Responses stream via SSE.</p>
<textarea id="prompt" placeholder="Type a message, e.g. Hello">Hello</textarea>
<div><button id="send">Send</button> <label><input type="checkbox" id="tools"> with tools</label> <label><input type="checkbox" id="nostream"> non-streaming</label></div>
<div id="out"></div>
<h3>Last request sent by this page</h3><pre id="req"></pre>
<script>
const out = document.getElementById('out');
const reqEl = document.getElementById('req');
async function send() {
  const prompt = document.getElementById('prompt').value;
  const body = {model: 'Qwen3-Coder-30B', messages: [{role: 'user', content: prompt}], max_tokens: 32, stream: !document.getElementById('nostream').checked};
  if (document.getElementById('tools').checked) {
    body.tools = [{type: 'function', function: {name: 'get_weather', description: 'Get current weather for a city', parameters: {type: 'object', properties: {city: {type: 'string', description: 'City name'}}, required: ['city']}}}];
  }
  reqEl.textContent = JSON.stringify(body, null, 2);
  out.textContent = '';
  const resp = await fetch('/v1/chat/completions', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!body.stream) { out.textContent = JSON.stringify(await resp.json(), null, 2); return; }
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 2);
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (payload === '[DONE]') continue;
      const obj = JSON.parse(payload);
      const d = (obj.choices && obj.choices[0] && obj.choices[0].delta) || {};
      if (d.content) out.textContent += d.content;
      if (d.tool_calls) out.textContent += '\n[tool_calls] ' + JSON.stringify(d.tool_calls) + '\n';
    }
  }
}
document.getElementById('send').addEventListener('click', send);
</script>
</body></html>"##;

fn handle_connection(stream: &mut TcpStream, state: &Arc<ServerState>) {
    let mut reader = BufferedReader { buf: Vec::new() };
    let Some(request) = reader.read_request(stream) else {
        return;
    };
    let path_clean = request.path.split('?').next().unwrap_or("").to_string();
    if request.method == "OPTIONS" {
        let _ = stream.write_all(
            b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return;
    }
    eprintln!(
        "[router] {} {} ({} body bytes)",
        request.method,
        path_clean,
        request.body.len()
    );

    if state.api_key.is_some() {
        let expected = format!("Bearer {}", state.api_key.as_deref().unwrap_or(""));
        if request.header("authorization").unwrap_or("") != expected {
            send_error(
                stream,
                401,
                "invalid API key",
                "invalid_request_error",
                "invalid_api_key",
            );
            return;
        }
    }

    match (request.method.as_str(), path_clean.as_str()) {
        ("GET", "/health") => {
            let snap = state.manager.snapshot();
            send_json(
                stream,
                200,
                &json!({"status": "ok", "model": state.manager.default_model, "loaded": snap.loaded_model.is_some(), "state": snap.state}),
            );
        }
        ("GET", "/v1/models") => {
            let snap = state.manager.snapshot();
            let data: Vec<Value> = state
                .manager
                .registry
                .iter()
                .map(|e| {
                    json!({
                        "id": e.id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "qwen-hybrid",
                        "compatible": e.compatible,
                        "loaded": snap.loaded_model.as_deref() == Some(e.id.as_str()),
                    })
                })
                .collect();
            send_json(stream, 200, &json!({"object": "list", "data": data}));
        }
        ("GET", "/v1/loading-status") => {
            let snap = state.manager.snapshot();
            send_json(
                stream,
                200,
                &json!({
                    "state": snap.state,
                    "model": snap.requested_model.clone().or_else(|| snap.loaded_model.clone()).unwrap_or_else(|| state.manager.default_model.clone()),
                    "loaded_model": snap.loaded_model,
                    "phase": snap.phase,
                    "progress": Value::Null,
                    "message": snap.message,
                    "elapsed_ms": snap.elapsed_ms,
                    "error": snap.error,
                    "queued_requests": snap.waiting_requests,
                    "waiting_requests": snap.waiting_requests,
                    "gpu_allocated_bytes": snap.gpu_allocated_bytes,
                    "gpu_device": snap.device_name,
                    "process_memory": {
                        "private_bytes": qwen_hybrid::profile::process_private_bytes(),
                        "working_set_bytes": qwen_hybrid::profile::process_working_set_bytes(),
                        "peak_working_set_bytes": qwen_hybrid::profile::process_peak_working_set_bytes(),
                        "committed_pagefile_bytes": qwen_hybrid::profile::process_pagefile_bytes(),
                    },
                    "registered_models": state.manager.registry.iter().map(|e| json!({"id": e.id, "path": e.path.display().to_string(), "compatible": e.compatible})).collect::<Vec<_>>(),
                }),
            );
        }
        ("GET", "/v1/loading-events") => {
            handle_loading_events(stream, state);
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            match state.manager.find_entry(id) {
                Some(entry) => {
                    let snap = state.manager.snapshot();
                    send_json(
                        stream,
                        200,
                        &json!({"id": entry.id, "object": "model", "created": 0, "owned_by": "qwen-hybrid", "compatible": entry.compatible, "loaded": snap.loaded_model.as_deref() == Some(entry.id.as_str())}),
                    );
                }
                None => send_error(
                    stream,
                    404,
                    "model not found",
                    "invalid_request_error",
                    "model_not_found",
                ),
            }
        }
        ("GET", "/v1/status") => {
            let m = state.metrics.lock().unwrap();
            let snap = state.manager.snapshot();
            let p = *state.manager.progress.lock().unwrap();
            let active = snap.state == "generating";
            let phase = if active && p.generated == 0 {
                "processing_prompt"
            } else {
                snap.phase.as_str()
            };
            send_json(
                stream,
                200,
                &json!({
                    "loaded_model": snap.loaded_model,
                    "state": snap.state,
                    "switching": false,
                    "switch_error": Value::Null,
                    "phase":phase,
                    "kv_storage_reserved_bytes":qwen_hybrid::memory::SPILL.used(),
                    "mapped_window_bytes":qwen_hybrid::memory::MAPPED.used(),
                    "gpu_reserved_bytes":qwen_hybrid::memory::GPU.used(),
                    "processed_prompt_tokens":p.processed,
                    "total_prompt_tokens":p.total,
                    "cached_tokens":p.cached,
                    "generated_tokens":p.generated,
                    "working_set_bytes":qwen_hybrid::profile::process_working_set_bytes(),
                    "peak_working_set_bytes":qwen_hybrid::profile::process_peak_working_set_bytes(),
                    "private_bytes":qwen_hybrid::profile::process_private_bytes(),
                    "gpu_allocated_bytes":snap.gpu_allocated_bytes,
                    "tokens_per_sec":if active {p.tokens_per_sec}else{Some(m.last_tokens_per_sec)},
                    "last_ttft_ms": m.last_ttft_ms,
                    "last_prompt_tokens": m.last_prompt_tokens,
                    "last_completion_tokens": m.last_completion_tokens,
                    "last_cached_tokens": m.last_cached_tokens,
                }),
            );
        }
        ("GET", "/v1/benchmark") => {
            let m = state.metrics.lock().unwrap();
            let snap = state.manager.snapshot();
            send_json(
                stream,
                200,
                &json!({
                    "total_requests": m.total_requests,
                    "total_tokens_generated": m.total_tokens_generated,
                    "total_seconds": m.total_seconds,
                    "avg_tokens_per_sec": if m.total_seconds > 0.0 { m.total_tokens_generated as f64 / m.total_seconds } else { 0.0 },
                    "last_tokens_per_sec": m.last_tokens_per_sec,
                    "last_ttft_ms": m.last_ttft_ms,
                    "loaded_model": snap.loaded_model,
                    "state": snap.state,
                }),
            );
        }
        ("GET", "/v1/tokens") => {
            let m = state.metrics.lock().unwrap();
            send_json(
                stream,
                200,
                &json!({
                    "model": state.manager.default_model,
                    "token_ids": m.last_token_ids,
                    "token_count": m.last_completion_tokens,
                    "text": m.last_text,
                    "usage": {
                        "prompt_tokens": m.last_prompt_tokens,
                        "completion_tokens": m.last_completion_tokens,
                        "total_tokens": m.last_prompt_tokens + m.last_completion_tokens,
                    }
                }),
            );
        }
        ("GET", "/v1/expert-misses") => {
            let m = state.metrics.lock().unwrap();
            send_json(
                stream,
                200,
                &json!({
                    "model": state.manager.default_model,
                    "expert_misses": [],
                    "miss_count": m.last_cache_misses,
                    "cache_hits": m.last_cache_hits,
                }),
            );
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(stream, state, &request);
        }
        ("POST", "/v1/responses") => {
            handle_responses(stream, state, &request);
        }
        ("GET", "/dummy-chat") => {
            let _ = write_head(stream, 200, "text/html", Some(DUMMY_CHAT_HTML.len()));
            let _ = stream.write_all(DUMMY_CHAT_HTML.as_bytes());
        }
        _ => {
            let known_path = matches!(
                path_clean.as_str(),
                "/health"
                    | "/v1/models"
                    | "/v1/loading-status"
                    | "/v1/loading-events"
                    | "/v1/status"
                    | "/v1/benchmark"
                    | "/v1/tokens"
                    | "/v1/expert-misses"
                    | "/v1/chat/completions"
                    | "/v1/responses"
            ) || path_clean.starts_with("/v1/models/");
            if known_path {
                send_error(
                    stream,
                    405,
                    "method not allowed",
                    "invalid_request_error",
                    "method_not_allowed",
                );
            } else {
                send_error(
                    stream,
                    404,
                    "not found",
                    "invalid_request_error",
                    "not_found",
                );
            }
        }
    }
}

fn handle_loading_events(stream: &mut TcpStream, state: &Arc<ServerState>) {
    if !write_head(stream, 200, "text/event-stream", None) {
        return;
    }
    let (replay, rx) = state.manager.subscribe();
    // Current snapshot as an initial state event, then replay, then live.
    let snap = state.manager.snapshot();
    let initial = json!({
        "type": "model.state",
        "state": snap.state,
        "model": snap.requested_model.clone().or_else(|| snap.loaded_model.clone()),
        "phase": snap.phase,
        "message": snap.message,
        "elapsed_ms": snap.elapsed_ms,
    });
    if !sse_event(stream, "model.state", &initial) {
        return;
    }
    for event in &replay {
        if !sse_event(stream, &event.kind, &event.data) {
            return;
        }
    }
    loop {
        match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(event) => {
                if !sse_event(stream, &event.kind, &event.data) {
                    return;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                    return;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn next_request_id(state: &ServerState, prefix: &str) -> String {
    let n = state.request_counter.fetch_add(1, Ordering::SeqCst);
    format!("{prefix}-{n}")
}

fn resolve_model(
    body: &Value,
    state: &Arc<ServerState>,
) -> Result<String, (u16, String, String, String)> {
    match body.get("model") {
        None | Some(Value::Null) => Ok(state.manager.default_model.clone()),
        Some(Value::String(m)) => {
            if state.manager.find_entry(m).is_some() || m == "default" {
                if m == "default" {
                    Ok(state.manager.default_model.clone())
                } else {
                    Ok(m.clone())
                }
            } else {
                Err((
                    404,
                    format!("model `{m}` not found"),
                    "invalid_request_error".into(),
                    "model_not_found".into(),
                ))
            }
        }
        Some(_) => Err((
            400,
            "`model` must be a string".into(),
            "invalid_request_error".into(),
            "invalid_value".into(),
        )),
    }
}

fn finish_reason(completion: usize, max_tokens: usize, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_calls"
    } else if completion >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

#[allow(clippy::too_many_arguments)]
fn record_metrics(
    state: &ServerState,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    token_ids: &[u32],
    text: &str,
    elapsed_secs: f64,
    decode_secs: f64,
    ttft_ms: Option<f64>,
    cache_hits: u64,
    cache_misses: u64,
) {
    let mut m = state.metrics.lock().unwrap();
    m.total_requests += 1;
    m.total_tokens_generated += completion_tokens as u64;
    m.total_seconds += elapsed_secs;
    m.last_tokens_per_sec = if decode_secs > 0.0 {
        completion_tokens.saturating_sub(1) as f64 / decode_secs
    } else {
        0.0
    };
    m.last_ttft_ms = ttft_ms;
    m.last_prompt_tokens = prompt_tokens;
    m.last_completion_tokens = completion_tokens;
    m.last_cached_tokens = cached_tokens;
    m.last_cache_hits = cache_hits;
    m.last_cache_misses = cache_misses;
    m.last_token_ids = token_ids.to_vec();
    m.last_text = text.to_string();
}

fn split_durations(runtime: &CpuRuntime, prompt_tokens: usize, cached: usize) -> (f64, f64) {
    let durations = runtime.token_durations();
    let forwarded_prompt = prompt_tokens.saturating_sub(cached).min(durations.len());
    let prefill_ms: f64 = durations[..forwarded_prompt]
        .iter()
        .map(|d| d.as_secs_f64() * 1e3)
        .sum();
    let decode_ms: f64 = durations[forwarded_prompt.min(durations.len())..]
        .iter()
        .map(|d| d.as_secs_f64() * 1e3)
        .sum();
    (prefill_ms, decode_ms)
}

fn send_load_error(stream: &mut TcpStream, err: &LoadError) {
    match err {
        LoadError::Failed(msg) => send_error(
            stream,
            503,
            &format!("model_load_failed: {msg}"),
            "server_error",
            "model_load_failed",
        ),
        LoadError::Timeout => send_error(
            stream,
            503,
            "model load timed out",
            "server_error",
            "model_load_timeout",
        ),
        LoadError::Busy => send_error(
            stream,
            429,
            "server busy: too many requests waiting for model load",
            "server_error",
            "server_busy",
        ),
    }
}

fn parse_sampling(body: &Value) -> Result<SamplingParams, (u16, String, String, String)> {
    let bad = |msg: &str| {
        (
            400u16,
            msg.to_string(),
            "invalid_request_error".to_string(),
            "invalid_value".to_string(),
        )
    };
    let temperature = match body.get("temperature") {
        None | Some(Value::Null) => 0.0,
        Some(Value::Number(n)) => {
            let t = n.as_f64().unwrap_or(f64::NAN);
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(bad("`temperature` must be between 0 and 2"));
            }
            t
        }
        Some(_) => return Err(bad("`temperature` must be a number")),
    };
    let top_p = match body.get("top_p") {
        None | Some(Value::Null) => 1.0,
        Some(Value::Number(n)) => {
            let p = n.as_f64().unwrap_or(f64::NAN);
            if !p.is_finite() || !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(bad("`top_p` must be in (0, 1]"));
            }
            p
        }
        Some(_) => return Err(bad("`top_p` must be a number")),
    };
    let stop = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(items)) => {
            let mut out = Vec::new();
            for item in items {
                match item.as_str() {
                    Some(v) if !v.is_empty() => out.push(v.to_string()),
                    _ => return Err(bad("`stop` entries must be non-empty strings")),
                }
            }
            if out.len() > 16 {
                return Err(bad("`stop` supports at most 16 sequences"));
            }
            out
        }
        Some(_) => return Err(bad("`stop` must be a string or array of strings")),
    };
    Ok(SamplingParams {
        temperature,
        top_p,
        stop,
    })
}

fn log_request_summary(kind: &str, body: &Value) {
    let keys: Vec<&str> = body
        .as_object()
        .map(|o| o.keys().map(|k| k.as_str()).collect())
        .unwrap_or_default();
    let model = body.get("model").and_then(Value::as_str).unwrap_or("-");
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .or_else(|| body.get("max_output_tokens"))
        .and_then(Value::as_u64);
    let tools_desc: Vec<String> = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    f.get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_default();
    let messages_desc: Vec<String> = body
        .get("messages")
        .or_else(|| body.get("input"))
        .map(|v| match v.as_array() {
            Some(items) => items
                .iter()
                .map(|m| {
                    let role = m.get("role").and_then(Value::as_str).unwrap_or("?");
                    let clen = match m.get("content") {
                        Some(Value::String(t)) => t.chars().count(),
                        Some(Value::Array(parts)) => parts
                            .iter()
                            .filter_map(|part| part.get("text").and_then(Value::as_str))
                            .map(|t| t.chars().count())
                            .sum(),
                        _ => 0,
                    };
                    format!("{role}:{clen}chars")
                })
                .collect(),
            None => vec![format!(
                "string:{}chars",
                v.as_str().map(|t| t.chars().count()).unwrap_or(0)
            )],
        })
        .unwrap_or_default();
    eprintln!(
        "[router] {kind} request keys={keys:?} model={model} stream={stream} max_tokens={max_tokens:?}          temperature={:?} top_p={:?} stop={} tool_choice={:?} tools={tools_desc:?} messages={messages_desc:?}",
        body.get("temperature"),
        body.get("top_p"),
        body.get("stop").is_some(),
        body.get("tool_choice"),
    );
    // Raw capture for offline format inspection (local debugging aid).
    let _ = std::fs::write(
        "last_request.json",
        serde_json::to_string_pretty(body).unwrap_or_default(),
    );
}

fn handle_chat_completions(stream: &mut TcpStream, state: &Arc<ServerState>, request: &Request) {
    let body: Value = match serde_json::from_slice(&request.body) {
        Ok(v) => v,
        Err(e) => {
            send_error(
                stream,
                400,
                &format!("invalid JSON body: {e}"),
                "invalid_request_error",
                "invalid_json",
            );
            return;
        }
    };
    log_request_summary("chat", &body);
    let model = match resolve_model(&body, state) {
        Ok(m) => m,
        Err((status, msg, ty, code)) => {
            send_error(stream, status, &msg, &ty, &code);
            return;
        }
    };
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        send_error(
            stream,
            400,
            "`messages` must be a non-empty array",
            "invalid_request_error",
            "invalid_value",
        );
        return;
    };
    if messages.is_empty() {
        send_error(
            stream,
            400,
            "`messages` must be a non-empty array",
            "invalid_request_error",
            "invalid_value",
        );
        return;
    }
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested_max = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(1024) as usize;
    let max_tokens = requested_max.clamp(1, state.max_tokens_cap.max(1));
    let sampling = match parse_sampling(&body) {
        Ok(v) => v,
        Err((status, msg, ty, code)) => {
            send_error(stream, status, &msg, &ty, &code);
            return;
        }
    };

    let tools: Option<&[Value]> = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|v| v.as_slice());
    let tool_choice: Option<&str> = match body.get("tool_choice") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s == "none" => Some("none"),
        Some(Value::String(s)) if s == "required" => Some("required"),
        Some(Value::String(_)) => None,
        Some(Value::Object(_)) => Some("required"),
        Some(_) => None,
    };
    let prompt = match render_chat_with_tools(messages, tools, tool_choice, true) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e, "invalid_request_error", "invalid_value");
            return;
        }
    };
    let tools_enabled = tools.is_some_and(|t| !t.is_empty()) && tool_choice != Some("none");

    // Automatic loading: joins an in-progress load for this model, loads it
    // if unloaded, or safely switches from another resident model.
    let mut guard = match state.manager.acquire_generation(&model) {
        Ok(g) => g,
        Err(e) => {
            send_load_error(stream, &e);
            return;
        }
    };
    let Some(runtime) = guard.as_mut() else {
        state.manager.end_generation();
        send_error(
            stream,
            503,
            "model not loaded",
            "server_error",
            "model_not_loaded",
        );
        return;
    };
    let req_id = next_request_id(state, "chatcmpl");
    let created = unix_now();
    let req_start = Instant::now();

    // Context check now that the model (and its tokenizer) is ready.
    let prompt_count = match runtime.token_count(&prompt) {
        Ok(n) => {
            if n + max_tokens > runtime.max_positions() {
                let msg = format!(
                    "prompt tokens ({n}) + max_tokens ({max_tokens}) exceed context length ({})",
                    runtime.max_positions()
                );
                state.manager.end_generation();
                send_error(
                    stream,
                    400,
                    &msg,
                    "invalid_request_error",
                    "context_length_exceeded",
                );
                return;
            }
            n
        }
        Err(e) => {
            state.manager.end_generation();
            send_error(stream, 500, &e, "server_error", "engine_error");
            return;
        }
    };

    eprintln!(
        "[router] {req_id} generating model={model} prompt_tokens={} max_tokens={max_tokens} stream={streaming}",
        prompt_count
    );
    if streaming {
        handle_chat_stream(
            stream,
            state,
            runtime,
            &req_id,
            created,
            &model,
            &prompt,
            max_tokens,
            include_usage,
            tools_enabled,
            &sampling,
            req_start,
        );
    } else {
        handle_chat_nonstream(
            stream,
            state,
            runtime,
            &req_id,
            created,
            &model,
            &prompt,
            max_tokens,
            tools_enabled,
            &sampling,
            req_start,
        );
    }
    state.manager.update_gpu_allocation(runtime);
    state.manager.end_generation();
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_nonstream(
    stream: &mut TcpStream,
    state: &Arc<ServerState>,
    runtime: &mut CpuRuntime,
    req_id: &str,
    created: u64,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    tools_enabled: bool,
    sampling: &SamplingParams,
    req_start: Instant,
) {
    let generation = match runtime.generate_with_sampling(prompt, max_tokens, true, sampling) {
        Ok(g) => g,
        Err(e) => {
            send_error(stream, 500, &e, "server_error", "engine_error");
            return;
        }
    };
    let prompt_tokens = runtime.prompt_token_count();
    let (prefill_ms, decode_ms) =
        split_durations(runtime, prompt_tokens, generation.cached_prompt_tokens);
    let (hits, misses) = runtime
        .gpu_stats()
        .map(|s| (s.cache_hits, s.cache_misses))
        .unwrap_or((0, 0));
    let elapsed = req_start.elapsed().as_secs_f64();
    let (content, calls) = if tools_enabled {
        parse_tool_calls(&generation.text)
    } else {
        (generation.text.clone(), Vec::new())
    };
    let finish = finish_reason(generation.token_ids.len(), max_tokens, !calls.is_empty());
    let mut message = json!({"role": "assistant", "content": content});
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(
            calls
                .iter()
                .enumerate()
                .map(|(i, call)| json!({"id": format!("call_{req_id}_{i}"), "type": "function", "function": {"name": call.name, "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into())}}))
                .collect(),
        );
    }
    let usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": generation.token_ids.len(),
        "total_tokens": prompt_tokens + generation.token_ids.len(),
        "prompt_tokens_details": {"cached_tokens": generation.cached_prompt_tokens},
    });
    let response = json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage,
    });
    record_metrics(
        state,
        prompt_tokens,
        generation.cached_prompt_tokens,
        generation.token_ids.len(),
        &generation.token_ids,
        &generation.text,
        elapsed,
        decode_ms / 1000.0,
        None,
        hits,
        misses,
    );
    eprintln!(
        "[router] {req_id} nonstream prompt_tokens={prompt_tokens} cached={} completion={} prefill_ms={prefill_ms:.1} decode_ms={decode_ms:.1} total_ms={:.1}",
        generation.cached_prompt_tokens,
        generation.token_ids.len(),
        elapsed * 1e3
    );
    send_json(stream, 200, &response);
}

struct StreamEmitter<'a> {
    pending: String,
    next_tool_index: usize,
    emitted_calls: Vec<ParsedToolCall>,
    id: &'a str,
    created: u64,
    model: &'a str,
    tools_enabled: bool,
}

#[derive(Clone)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments: String,
}

impl<'a> StreamEmitter<'a> {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    }

    fn write_content(&mut self, stream: &mut TcpStream, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        sse_write(stream, &self.chunk(json!({"content": text}), None))
    }

    fn write_tool_call(&mut self, stream: &mut TcpStream, call: RawToolCall) -> bool {
        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        let parsed = ParsedToolCall {
            id: format!("call_{}_{idx}", self.id),
            name: call.name.clone(),
            arguments: serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into()),
        };
        let frame = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": {"tool_calls": [json!({"index": idx, "id": parsed.id, "type": "function", "function": {"name": parsed.name, "arguments": parsed.arguments}})]}, "finish_reason": Value::Null}],
        });
        self.emitted_calls.push(parsed);
        sse_write(stream, &frame)
    }

    fn on_delta(&mut self, stream: &mut TcpStream, delta: &str) -> bool {
        if !self.tools_enabled {
            return self.write_content(stream, delta);
        }
        self.pending.push_str(delta);
        loop {
            match self.pending.find("<tool_call>") {
                None => {
                    let hold = partial_tag_suffix_len(&self.pending, "<tool_call>");
                    let emit_len = self.pending.len() - hold;
                    if emit_len == 0 {
                        return true;
                    }
                    let content: String = self.pending.drain(..emit_len).collect();
                    return self.write_content(stream, &content);
                }
                Some(start) => {
                    if start > 0 {
                        let content: String = self.pending.drain(..start).collect();
                        if !self.write_content(stream, &content) {
                            return false;
                        }
                    }
                    match self.pending.find("</tool_call>") {
                        Some(rel_end) => {
                            let block_end = rel_end + "</tool_call>".len();
                            let block: String = self.pending.drain(..block_end).collect();
                            if let Some(call) = parse_one_tool_call(&block) {
                                if !self.write_tool_call(stream, call) {
                                    return false;
                                }
                            }
                            continue;
                        }
                        None => return true,
                    }
                }
            }
        }
    }

    fn flush(&mut self, stream: &mut TcpStream) -> bool {
        if self.tools_enabled {
            while let Some(start) = self.pending.find("<tool_call>") {
                if start > 0 {
                    let content: String = self.pending.drain(..start).collect();
                    if !self.write_content(stream, &content) {
                        return false;
                    }
                }
                match self.pending.find("</tool_call>") {
                    Some(rel_end) => {
                        let block_end = rel_end + "</tool_call>".len();
                        let block: String = self.pending.drain(..block_end).collect();
                        if let Some(call) = parse_one_tool_call(&block) {
                            if !self.write_tool_call(stream, call) {
                                return false;
                            }
                        }
                    }
                    None => break,
                }
            }
        }
        if !self.pending.is_empty() {
            let content = std::mem::take(&mut self.pending);
            return self.write_content(stream, &content);
        }
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_stream(
    stream: &mut TcpStream,
    state: &Arc<ServerState>,
    runtime: &mut CpuRuntime,
    req_id: &str,
    created: u64,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    include_usage: bool,
    tools_enabled: bool,
    sampling: &SamplingParams,
    req_start: Instant,
) {
    // SSE heartbeat: comment frames every 10s keep clients with a body
    // idle timeout (e.g. undici in DeepSeek Harness) from aborting during
    // long prefills where no token chunks are produced yet.
    let shared_writer = match stream.try_clone() {
        Ok(cloned) => Arc::new(Mutex::new(cloned)),
        Err(_) => return,
    };
    let heartbeat = Heartbeat::start(shared_writer.clone(), runtime.disconnected.clone());
    if !write_head(
        &mut shared_writer.lock().unwrap(),
        200,
        "text/event-stream",
        None,
    ) {
        return;
    }
    let mut emitter = StreamEmitter {
        pending: String::new(),
        next_tool_index: 0,
        emitted_calls: Vec::new(),
        id: req_id,
        created,
        model,
        tools_enabled,
    };
    let role_frame = emitter.chunk(json!({"role": "assistant", "content": ""}), None);
    if !sse_write(&mut shared_writer.lock().unwrap(), &role_frame) {
        return;
    }
    let mut ttft_ms: Option<f64> = None;
    let mut first_delta_seen = false;
    let generation_result = {
        let emitter_ref = &mut emitter;
        let ttft_ref = &mut ttft_ms;
        runtime.generate_streaming(prompt, max_tokens, true, sampling, &mut |delta: &str| {
            if !first_delta_seen {
                first_delta_seen = true;
                *ttft_ref = Some(req_start.elapsed().as_secs_f64() * 1e3);
            }
            emitter_ref.on_delta(&mut shared_writer.lock().unwrap(), delta)
        })
    };
    let generation = match generation_result {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[router] {req_id} streaming generation failed: {e}");
            return;
        }
    };
    drop(heartbeat);
    let mut stream_guard = shared_writer.lock().unwrap();
    let stream = &mut *stream_guard;
    let _ = emitter.flush(stream);
    let prompt_tokens = runtime.prompt_token_count();
    let (prefill_ms, decode_ms) =
        split_durations(runtime, prompt_tokens, generation.cached_prompt_tokens);
    let (hits, misses) = runtime
        .gpu_stats()
        .map(|s| (s.cache_hits, s.cache_misses))
        .unwrap_or((0, 0));
    let elapsed = req_start.elapsed().as_secs_f64();
    let finish = finish_reason(
        generation.token_ids.len(),
        max_tokens,
        !emitter.emitted_calls.is_empty(),
    );
    let final_frame = emitter.chunk(json!({}), Some(finish));
    let _ = sse_write(stream, &final_frame);
    if include_usage {
        let usage_frame = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generation.token_ids.len(),
                "total_tokens": prompt_tokens + generation.token_ids.len(),
                "prompt_tokens_details": {"cached_tokens": generation.cached_prompt_tokens},
            },
        });
        let _ = sse_write(stream, &usage_frame);
    }
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
    record_metrics(
        state,
        prompt_tokens,
        generation.cached_prompt_tokens,
        generation.token_ids.len(),
        &generation.token_ids,
        &generation.text,
        elapsed,
        decode_ms / 1000.0,
        ttft_ms,
        hits,
        misses,
    );
    eprintln!(
        "[router] {req_id} stream prompt_tokens={prompt_tokens} cached={} completion={} ttft_ms={:.1} prefill_ms={prefill_ms:.1} decode_ms={decode_ms:.1} total_ms={:.1}",
        generation.cached_prompt_tokens,
        generation.token_ids.len(),
        ttft_ms.unwrap_or(0.0),
        elapsed * 1e3
    );
}

// ---------------------------------------------------------------------------
// /v1/responses (basic, distinct from chat completions)

fn responses_messages(body: &Value) -> Result<Vec<Value>, (u16, String)> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(instructions) = body.get("instructions").and_then(Value::as_str) {
        messages.push(json!({"role": "system", "content": instructions}));
    }
    match body.get("input") {
        Some(Value::String(text)) => {
            messages.push(json!({"role": "user", "content": text}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "function_call" {
                    let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                    let arguments = item
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    messages.push(json!({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": item.get("call_id").and_then(Value::as_str).unwrap_or("call_0"), "type": "function", "function": {"name": name, "arguments": arguments}}]
                    }));
                } else if ty == "function_call_output" {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": item.get("call_id").and_then(Value::as_str).unwrap_or("call_0"),
                        "content": item.get("output").and_then(Value::as_str).unwrap_or("")
                    }));
                } else {
                    let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                    let content = match item.get("content") {
                        Some(Value::String(s)) => Value::String(s.clone()),
                        Some(Value::Array(parts)) => {
                            let mut text = String::new();
                            for part in parts {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                            Value::String(text)
                        }
                        _ => Value::String(String::new()),
                    };
                    messages.push(json!({"role": role, "content": content}));
                }
            }
        }
        _ => return Err((400, "`input` must be a string or array".into())),
    }
    if messages.is_empty() {
        return Err((400, "`input` must not be empty".into()));
    }
    Ok(messages)
}

fn handle_responses(stream: &mut TcpStream, state: &Arc<ServerState>, request: &Request) {
    let body: Value = match serde_json::from_slice(&request.body) {
        Ok(v) => v,
        Err(e) => {
            send_error(
                stream,
                400,
                &format!("invalid JSON body: {e}"),
                "invalid_request_error",
                "invalid_json",
            );
            return;
        }
    };
    log_request_summary("responses", &body);
    let model = match resolve_model(&body, state) {
        Ok(m) => m,
        Err((status, msg, ty, code)) => {
            send_error(stream, status, &msg, &ty, &code);
            return;
        }
    };
    let messages = match responses_messages(&body) {
        Ok(m) => m,
        Err((status, msg)) => {
            send_error(
                stream,
                status,
                &msg,
                "invalid_request_error",
                "invalid_value",
            );
            return;
        }
    };
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let requested_max = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(1024) as usize;
    let max_tokens = requested_max.clamp(1, state.max_tokens_cap.max(1));
    let sampling = match parse_sampling(&body) {
        Ok(v) => v,
        Err((status, msg, ty, code)) => {
            send_error(stream, status, &msg, &ty, &code);
            return;
        }
    };
    let prompt = match render_chat_with_tools(&messages, None, None, true) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e, "invalid_request_error", "invalid_value");
            return;
        }
    };

    let mut guard = match state.manager.acquire_generation(&model) {
        Ok(g) => g,
        Err(e) => {
            send_load_error(stream, &e);
            return;
        }
    };
    let Some(runtime) = guard.as_mut() else {
        state.manager.end_generation();
        send_error(
            stream,
            503,
            "model not loaded",
            "server_error",
            "model_not_loaded",
        );
        return;
    };
    match runtime.token_count(&prompt) {
        Ok(n) if n <= runtime.max_positions().saturating_sub(max_tokens) => {}
        Ok(_) => {
            state.manager.end_generation();
            send_error(
                stream,
                400,
                "input and output exceed the model context",
                "invalid_request_error",
                "context_length_exceeded",
            );
            return;
        }
        Err(e) => {
            state.manager.end_generation();
            send_error(stream, 500, &e, "server_error", "engine_error");
            return;
        }
    }
    let resp_id = next_request_id(state, "resp");
    let created = unix_now();
    let req_start = Instant::now();

    eprintln!(
        "[router] {resp_id} generating (responses) model={model} max_tokens={max_tokens} stream={streaming}"
    );
    if streaming {
        let shared_writer = match stream.try_clone() {
            Ok(cloned) => Arc::new(Mutex::new(cloned)),
            Err(_) => {
                state.manager.end_generation();
                return;
            }
        };
        let heartbeat = Heartbeat::start(shared_writer.clone(), runtime.disconnected.clone());
        if !write_head(
            &mut shared_writer.lock().unwrap(),
            200,
            "text/event-stream",
            None,
        ) {
            state.manager.end_generation();
            return;
        }
        let created_frame = json!({
            "type": "response.created",
            "response": {"id": resp_id, "object": "response", "status": "in_progress", "model": model, "created_at": created},
        });
        if !sse_event(
            &mut shared_writer.lock().unwrap(),
            "response.created",
            &created_frame,
        ) {
            state.manager.end_generation();
            return;
        }
        let generation_result = {
            runtime.generate_streaming(&prompt, max_tokens, true, &sampling, &mut |delta: &str| {
                let frame = json!({"type": "response.output_text.delta", "delta": delta});
                sse_event(
                    &mut shared_writer.lock().unwrap(),
                    "response.output_text.delta",
                    &frame,
                )
            })
        };
        let generation = match generation_result {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[router] {resp_id} responses generation failed: {e}");
                state.manager.end_generation();
                return;
            }
        };
        let prompt_tokens = runtime.prompt_token_count();
        let (_, decode_ms) =
            split_durations(runtime, prompt_tokens, generation.cached_prompt_tokens);
        let (hits, misses) = runtime
            .gpu_stats()
            .map(|s| (s.cache_hits, s.cache_misses))
            .unwrap_or((0, 0));
        let usage = json!({
            "input_tokens": prompt_tokens,
            "output_tokens": generation.token_ids.len(),
            "total_tokens": prompt_tokens + generation.token_ids.len(),
            "input_tokens_details": {"cached_tokens": generation.cached_prompt_tokens},
        });
        let completed = json!({
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "status": "completed",
                "model": model,
                "output": [{"type": "message", "id": format!("msg_{resp_id}"), "role": "assistant", "content": [{"type": "output_text", "text": generation.text}]}],
                "output_text": generation.text,
                "usage": usage,
            },
        });
        drop(heartbeat);
        let _ = sse_event(
            &mut shared_writer.lock().unwrap(),
            "response.completed",
            &completed,
        );
        record_metrics(
            state,
            prompt_tokens,
            generation.cached_prompt_tokens,
            generation.token_ids.len(),
            &generation.token_ids,
            &generation.text,
            req_start.elapsed().as_secs_f64(),
            decode_ms / 1000.0,
            None,
            hits,
            misses,
        );
        state.manager.update_gpu_allocation(runtime);
        state.manager.end_generation();
        return;
    }

    let generation = match runtime.generate_with_sampling(&prompt, max_tokens, true, &sampling) {
        Ok(g) => g,
        Err(e) => {
            state.manager.end_generation();
            send_error(stream, 500, &e, "server_error", "engine_error");
            return;
        }
    };
    let prompt_tokens = runtime.prompt_token_count();
    let (_, decode_ms) = split_durations(runtime, prompt_tokens, generation.cached_prompt_tokens);
    let (hits, misses) = runtime
        .gpu_stats()
        .map(|s| (s.cache_hits, s.cache_misses))
        .unwrap_or((0, 0));
    let usage = json!({
        "input_tokens": prompt_tokens,
        "output_tokens": generation.token_ids.len(),
        "total_tokens": prompt_tokens + generation.token_ids.len(),
        "input_tokens_details": {"cached_tokens": generation.cached_prompt_tokens},
    });
    let response = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model,
        "output": [{"type": "message", "id": format!("msg_{resp_id}"), "role": "assistant", "content": [{"type": "output_text", "text": generation.text}]}],
        "output_text": generation.text,
        "usage": usage,
    });
    record_metrics(
        state,
        prompt_tokens,
        generation.cached_prompt_tokens,
        generation.token_ids.len(),
        &generation.token_ids,
        &generation.text,
        req_start.elapsed().as_secs_f64(),
        decode_ms / 1000.0,
        None,
        hits,
        misses,
    );
    state.manager.update_gpu_allocation(runtime);
    state.manager.end_generation();
    send_json(stream, 200, &response);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_tool_call_with_typed_values() {
        let text = "Calling now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse_tool_calls(text);
        assert_eq!(content.trim(), "Calling now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(calls[0].arguments["days"], 3);
    }

    #[test]
    fn plain_text_has_no_tool_calls() {
        let (content, calls) = parse_tool_calls("just text <not a tool>");
        assert_eq!(content, "just text <not a tool>");
        assert!(calls.is_empty());
    }

    #[test]
    fn partial_tag_suffix_is_held_back() {
        assert_eq!(partial_tag_suffix_len("abc<tool_", "<tool_call>"), 6);
        assert_eq!(partial_tag_suffix_len("hello", "<tool_call>"), 0);
        assert_eq!(partial_tag_suffix_len("abc<", "<tool_call>"), 1);
    }

    #[test]
    fn finish_reason_precedence() {
        assert_eq!(finish_reason(5, 5, true), "tool_calls");
        assert_eq!(finish_reason(5, 5, false), "length");
        assert_eq!(finish_reason(3, 5, false), "stop");
    }

    #[test]
    fn registry_compatibility_uses_config_model_type() {
        let dir = std::env::temp_dir().join("qwen-router-compat-test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_moe"}"#).unwrap();
        assert!(entry_compatible(&dir));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
        assert!(!entry_compatible(&dir));
        let _ = std::fs::remove_dir_all(dir);
    }
}
