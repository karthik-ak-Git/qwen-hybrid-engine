#![allow(clippy::manual_split_once, clippy::ptr_arg, clippy::too_many_arguments)]

use qwen_hybrid::chat::render_chat_with_tools;
use qwen_hybrid::gpu::{CachePolicy, CopyOrder, GpuInt4};
use qwen_hybrid::inference::{CpuRuntime, ExpertBackend, SamplingParams};
use qwen_hybrid::kernels::int4_matvec;
use serde_json::{json, Value};
use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen-hybrid: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut mode = "generate".to_string();
    let mut model = None;
    let mut prompt = None;
    let mut max_new_tokens = None;
    let mut profile = false;
    let mut gpu_check = false;
    let mut gpu_experts = false;
    let mut gpu_experts_auto = false;
    let mut trim_working_set = false;
    let mut trim_per_layer = false;
    let mut gpu_cache_slots: Option<usize> = None;
    let mut gpu_cache_policy: Option<qwen_hybrid::gpu::CachePolicy> = None;
    let mut gpu_copy_order: Option<qwen_hybrid::gpu::CopyOrder> = None;
    let mut speculate: Option<usize> = None;
    let mut quantize_dense = false;
    let mut port: u16 = 8080;
    let mut model_id = "Qwen3-Coder-30B".to_string();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("Usage: qwen-hybrid [serve] --model <CHECKPOINT_DIR> [--prompt <TEXT> --max-new-tokens <COUNT>] [--port N] [--model-id ID] [--profile] [--gpu-int4-check] [--gpu-experts|--gpu-experts-auto] [--trim-working-set]");
                println!("GPU: --gpu-cache-slots N --gpu-cache-policy lru|lfu|perlayerlfu|adaptive|demand");
                println!("Environment: QWEN_OVERLAPPED=1 QWEN_PREFILL_ROWS=1..128 RAYON_NUM_THREADS=N QWEN_TRACE=1 QWEN_KV_DIR=path QWEN_WARMUP=0 QWEN_WINDOW_CACHE_CAP=N");
                return Ok(());
            }
            "serve" => mode = "serve".to_string(),
            "--model" => {
                model = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--model requires a value".to_string())?,
                ));
            }
            "--prompt" => {
                prompt = Some(
                    args.next()
                        .ok_or_else(|| "--prompt requires a value".to_string())?,
                );
            }
            "--max-new-tokens" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-new-tokens requires a value".to_string())?;
                max_new_tokens = Some(
                    value
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --max-new-tokens value: {e}"))?,
                );
            }
            "--port" => {
                port = args
                    .next()
                    .ok_or_else(|| "--port requires a value".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --port value: {e}"))?;
            }
            "--model-id" => {
                model_id = args
                    .next()
                    .ok_or_else(|| "--model-id requires a value".to_string())?;
            }
            "--profile" => {
                profile = true;
            }
            "--gpu-int4-check" => {
                gpu_check = true;
            }
            "--gpu-experts" => {
                gpu_experts = true;
            }
            "--gpu-experts-auto" => {
                gpu_experts_auto = true;
            }
            "--trim-working-set" => {
                trim_working_set = true;
            }
            "--trim-working-set-per-layer" => {
                trim_per_layer = true;
            }
            "--gpu-cache-slots" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--gpu-cache-slots requires a value".to_string())?;
                gpu_cache_slots = Some(
                    value
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --gpu-cache-slots value: {e}"))?,
                );
            }
            "--gpu-cache-policy" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--gpu-cache-policy requires a value".to_string())?;
                gpu_cache_policy = Some(match value.as_str() {
                    "lru" => CachePolicy::Lru,
                    "adaptive" => CachePolicy::Adaptive,
                    "demand" => CachePolicy::Demand,
                    "lfu" => CachePolicy::Lfu,
                    "perlayerlfu" => CachePolicy::PerLayerLfu,
                    other => return Err(format!("unknown --gpu-cache-policy {other:?}")),
                });
            }
            "--gpu-copy-order" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--gpu-copy-order requires a value".to_string())?;
                gpu_copy_order = Some(match value.as_str() {
                    "upfront" => CopyOrder::Upfront,
                    "interleaved" => CopyOrder::Interleaved,
                    other => return Err(format!("unknown --gpu-copy-order {other:?}")),
                });
            }
            "--quantize-dense-int8" => {
                quantize_dense = true;
            }
            "--speculate" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--speculate requires a value".to_string())?;
                speculate = Some(
                    value
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --speculate value: {e}"))?,
                );
            }
            other => return Err(format!("unknown argument {other:?}; use --help")),
        }
    }
    if gpu_check {
        return run_gpu_int4_check();
    }
    let model_dir = model.ok_or_else(|| "--model is required".to_string())?;
    let disconnected = AtomicBool::new(false);
    if mode == "serve" {
        return run_serve(
            &model_dir,
            port,
            &model_id,
            gpu_experts,
            gpu_experts_auto,
            gpu_cache_slots,
            gpu_cache_policy,
            gpu_copy_order,
            trim_working_set,
            trim_per_layer,
            quantize_dense,
            disconnected,
        );
    }
    let prompt = prompt.ok_or_else(|| "--prompt is required".to_string())?;
    let max_new_tokens =
        max_new_tokens.ok_or_else(|| "--max-new-tokens is required".to_string())?;
    let wall_start = std::time::Instant::now();
    let mut runtime = CpuRuntime::load(&model_dir)?;
    if let Some(slots) = gpu_cache_slots {
        runtime.set_gpu_cache_slots(slots);
    }
    if let Some(policy) = gpu_cache_policy {
        runtime.set_gpu_cache_policy(policy);
    }
    if let Some(order) = gpu_copy_order {
        runtime.set_gpu_copy_order(order);
    }
    if gpu_experts_auto {
        runtime.set_expert_backend(ExpertBackend::GpuAuto)?;
    } else if gpu_experts {
        runtime.set_expert_backend(ExpertBackend::GpuForce)?;
    }
    if quantize_dense {
        runtime.set_quantize_dense_int8(true)?;
        eprintln!(
            "quantize_dense_int8 build_ms={:.3} resident_bytes={}",
            runtime.quantize_build_ms(),
            runtime.dense_quant_resident_bytes()
        );
    }
    runtime.set_trim_working_set(trim_working_set);
    runtime.set_trim_per_layer(trim_per_layer);
    let load_ms = runtime.load_duration().as_secs_f64() * 1e3;
    let (generation, spec_stats) = match speculate {
        Some(draft_len) => {
            let (generation, stats) =
                runtime.generate_speculative(&prompt, max_new_tokens, draft_len)?;
            (generation, Some(stats))
        }
        None => (runtime.generate(&prompt, max_new_tokens)?, None),
    };
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1e3;
    print!("{}", generation.text);
    if profile {
        eprintln!("profile_ids {:?}", generation.token_ids);
        eprintln!("profile_spans_ns {:?}", qwen_hybrid::profile::timeline());
        let durations = runtime.token_durations();
        let prompt_count = runtime.prompt_token_count().min(durations.len());
        let prefill_ms: f64 = durations[..prompt_count]
            .iter()
            .map(|d| d.as_secs_f64() * 1e3)
            .sum();
        let decode_durations = &durations[prompt_count..];
        let decode_ms: f64 = decode_durations.iter().map(|d| d.as_secs_f64() * 1e3).sum();
        eprintln!(
            "profile_wall load_ms={load_ms:.3} wall_ms={wall_ms:.3} prefill_tokens={prompt_count} prefill_ms={prefill_ms:.3} decode_forwards={} decode_ms={decode_ms:.3} generated_tokens={}",
            decode_durations.len(),
            generation.token_ids.len()
        );
        for (index, duration) in durations.iter().enumerate() {
            eprintln!(
                "profile_token index={index} kind={} ms={:.3}",
                if index < prompt_count {
                    "prefill"
                } else {
                    "decode"
                },
                duration.as_secs_f64() * 1e3
            );
        }
        eprintln!("{}", qwen_hybrid::profile::snapshot().report());
        if !decode_durations.is_empty() {
            let avg_decode_ms = decode_ms / decode_durations.len() as f64;
            eprintln!(
                "profile_throughput steady_decode_tok_per_s={:.3} avg_decode_forward_ms={avg_decode_ms:.3} end_to_end_tok_per_s={:.3}",
                1000.0 / avg_decode_ms,
                generation.token_ids.len() as f64 / (wall_ms / 1000.0)
            );
        }
        if let Some(stats) = spec_stats {
            eprintln!(
                "profile_speculative passes={} draft_tokens={} accepted_tokens={} rejected_tokens={} bonus_tokens={} acceptance_rate={:.4} draft_ms={:.3} verification_ms={:.3} unique_experts={} expert_slots={} reuse_ratio={:.4}",
                stats.passes,
                stats.draft_tokens,
                stats.accepted_tokens,
                stats.rejected_tokens,
                stats.bonus_tokens,
                if stats.draft_tokens > 0 {
                    stats.draft_accepted_tokens as f64 / stats.draft_tokens as f64
                } else {
                    0.0
                },
                stats.draft_ms,
                stats.verification_ms,
                stats.unique_experts,
                stats.expert_slots,
                if stats.expert_slots > 0 {
                    1.0 - stats.unique_experts as f64 / stats.expert_slots as f64
                } else {
                    0.0
                }
            );
        }
        {
            let (cpu_expert_ms, cpu_layers, gpu_expert_ms, gpu_layers) = runtime.expert_totals();
            eprintln!(
                "profile_experts cpu_expert_ms={cpu_expert_ms:.3} cpu_layers={cpu_layers} gpu_expert_ms={gpu_expert_ms:.3} gpu_layers={gpu_layers}"
            );
        }
        if let Some(stats) = runtime.gpu_stats() {
            if std::env::var_os("QWEN_TRACE").is_some() {
                eprintln!(
                    "profile_gpu_intervals compute_span_ms={:.3} inter_submit_gap_ms={:.3}",
                    stats.compute_span_ms, stats.queue_gap_ms
                );
            }
            eprintln!("profile_vulkan timed={} initial_transfer_ms={:.3} remaining_queue_ms={:.3} fence_ms={:.3} lookup_ms={:.3}",stats.timed_batches,stats.upload_ms,stats.gpu_ms-stats.upload_ms,stats.fence_ms,stats.lookup_ms);
            let (cpu_ewma, gpu_ewma) = runtime.expert_ewmas_ms();
            eprintln!(
                "profile_gpu backend={:?} init_ms={:.3} cpu_expert_ewma_ms={cpu_ewma:?} gpu_expert_ewma_ms={gpu_ewma:?} batches={} experts={} dispatches={} host_ms={:.3} staging_ms={:.3} gpu_queue_ms={:.3} bytes_h2d={} bytes_d2h={} resident_expert_bytes={} cache_slots={} cache_resident_bytes={} cache_hits={} cache_misses={} allocated_bytes={} vram_budget_bytes={}",
                runtime.expert_backend(),
                runtime.gpu_init_ms(),
                stats.batches,
                stats.experts,
                stats.dispatches,
                stats.host_ms,
                stats.staging_ms,
                stats.gpu_ms,
                stats.bytes_h2d,
                stats.bytes_d2h,
                stats.resident_expert_bytes,
                stats.cache_slots,
                stats.cache_resident_bytes,
                stats.cache_hits,
                stats.cache_misses,
                stats.allocated_bytes,
                stats.vram_budget_bytes,
            );
            if let Some(info) = runtime.gpu_device_info() {
                eprintln!(
                    "profile_gpu_device name={} type={} dedicated_heap_bytes={} host_heap_bytes={}",
                    info.device_name,
                    info.device_type,
                    info.dedicated_heap_bytes,
                    info.host_heap_bytes
                );
            }
        }
    }
    Ok(())
}

fn run_gpu_int4_check() -> Result<(), String> {
    let input: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) / 9.0).collect();
    let packed: Vec<u8> = (0..16 * 256 / 2).map(|i| ((i * 37) % 251) as u8).collect();
    let scales: Vec<f32> = (0..16 * 4).map(|i| 0.01 + (i % 7) as f32 * 0.013).collect();
    let expected = int4_matvec(&input, &packed, &scales, 16, 64)?;
    let mut gpu = GpuInt4::new()?;
    let info = gpu.device_info();
    let (actual, run) = gpu.run_int4_matvec_timed(&input, &packed, &scales, 16, 64)?;
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    println!(
        "gpu_int4_check device={} type={} max_abs_error={max_error:.3e} gpu_kernel_ms={:?} host_ms={:.3} peak_allocated_bytes={} vram_budget_bytes={} cpu_private_bytes={:?} cpu_working_set_bytes={:?}",
        info.device_name,
        info.device_type,
        run.gpu_ms,
        run.host_ms,
        run.peak_allocated_bytes,
        run.vram_budget_bytes,
        qwen_hybrid::profile::process_private_bytes(),
        qwen_hybrid::profile::process_working_set_bytes(),
    );
    if max_error >= 0.001 {
        return Err(format!(
            "GPU INT4 output diverges from CPU reference: {max_error}"
        ));
    }
    Ok(())
}

fn run_serve(
    model_dir: &PathBuf,
    port: u16,
    model_id: &str,
    gpu_experts: bool,
    gpu_experts_auto: bool,
    gpu_cache_slots: Option<usize>,
    gpu_cache_policy: Option<CachePolicy>,
    gpu_copy_order: Option<CopyOrder>,
    trim_working_set: bool,
    trim_per_layer: bool,
    quantize_dense: bool,
    disconnected: AtomicBool,
) -> Result<(), String> {
    // Keep a bounded mapped-window working set. Prefix-restored requests
    // retain the verified latency path without committing the whole dense
    // checkpoint; callers can raise this experimentally with the env override.
    if std::env::var_os("QWEN_WINDOW_CACHE_CAP").is_none() {
        std::env::set_var("QWEN_WINDOW_CACHE_CAP", "3");
    }
    let mut runtime = CpuRuntime::load(model_dir)?;
    let gpu_dense = std::env::var("QWEN_GPU_DENSE").ok().as_deref() == Some("1");
    if let Some(slots) = gpu_cache_slots {
        runtime.set_gpu_cache_slots(slots);
    } else {
        // Serve default: largest expert cache that fits the exact
        // 2,000,000,000-byte VRAM budget (730 slots ≈ 1.96 GB allocated;
        // the allocator still rejects anything over budget).
        runtime.set_gpu_cache_slots(if gpu_dense { 700 } else { 730 });
    }
    if let Some(policy) = gpu_cache_policy {
        runtime.set_gpu_cache_policy(policy);
    }
    if let Some(order) = gpu_copy_order {
        runtime.set_gpu_copy_order(order);
    }
    if gpu_experts_auto {
        runtime.set_expert_backend(ExpertBackend::GpuAuto)?;
    } else if gpu_experts {
        runtime.set_expert_backend(ExpertBackend::GpuForce)?;
    }
    if gpu_dense {
        let batch = std::env::var("QWEN_DENSE_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
            .clamp(1, 256);
        runtime.set_gpu_dense(true, batch)?;
        eprintln!("[qwen-hybrid serve] experimental GPU dense GEMM enabled, batch={batch}");
    }
    if quantize_dense {
        runtime.set_quantize_dense_int8(true)?;
    }
    runtime.set_trim_working_set(trim_working_set);
    runtime.set_trim_per_layer(trim_per_layer);
    let load_ms = runtime.load_duration().as_secs_f64() * 1e3;

    // Startup warmup: pay the cold-load cost here (GPU expert upload +
    // SSD page faults for dense/expert windows) instead of on the first
    // client request. Two forwards touch every layer's dense weights and
    // ~384 experts/token; KV/history are reset afterwards, caches stay warm.
    // Disable with QWEN_WARMUP=0.
    if std::env::var("QWEN_WARMUP").ok().as_deref() != Some("0") {
        let warm_start = std::time::Instant::now();
        eprintln!("[qwen-hybrid serve] warming up (cold load moved to startup)...");
        let warm_result = (|| -> Result<(), String> {
            runtime.forward_token(9707)?; // "Hello"
            runtime.forward_token(271)?; // "\n\n"-class decode token
            Ok(())
        })();
        runtime.reset();
        match warm_result {
            Ok(()) => eprintln!(
                "[qwen-hybrid serve] warmup done in {:.1}s",
                warm_start.elapsed().as_secs_f64()
            ),
            Err(e) => eprintln!("[qwen-hybrid serve] warmup warning (continuing cold): {e}"),
        }
    }

    eprintln!(
        "[qwen-hybrid serve] model={model_id} loaded in {load_ms:.3} ms, listening on http://127.0.0.1:{port}/v1"
    );

    let listener = TcpListener::bind(format!("127.0.0.1:{port}"))
        .map_err(|e| format!("cannot bind port {port}: {e}"))?;

    runtime.disconnected = Arc::new(AtomicBool::new(false));
    let progress = runtime.progress.clone();
    let shared_runtime = Arc::new(Mutex::new(runtime));
    let shared_model_id = Arc::new(model_id.to_string());
    let _ = &disconnected;

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[qwen-hybrid serve] accept error: {e}");
                continue;
            }
        };
        // Disable Nagle's algorithm so small SSE chunks are sent immediately
        let _ = stream.set_nodelay(true);
        let runtime_arc = shared_runtime.clone();
        let model_id_arc = shared_model_id.clone();
        let progress_arc = progress.clone();
        std::thread::spawn(move || {
            if let Err(e) =
                handle_connection(&mut stream, &runtime_arc, &model_id_arc, &progress_arc)
            {
                eprintln!("[qwen-hybrid serve] request error: {e}");
                let _ = write_all(
                    &mut stream,
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
            let _ = stream.flush();
        });
    }
    Ok(())
}

fn read_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Option<String>), String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("client closed connection".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() > 1_048_576 {
            return Err("request too large".into());
        }
    }
    let header_end = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("no header terminator")?;
    let header = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let body_start = header_end + 4;
    let mut body: Option<String> = None;
    let mut content_length: usize = 0;
    let mut transfer_encoding_chunked = false;
    for line in header.lines() {
        let lower = line.to_lowercase();
        if lower.starts_with("content-length:") {
            if let Some(rest) = line.splitn(2, ':').nth(1) {
                content_length = rest.trim().parse().unwrap_or(0);
            }
        }
        if lower.starts_with("transfer-encoding:") {
            if let Some(rest) = line.splitn(2, ':').nth(1) {
                if rest.trim().to_lowercase().contains("chunked") {
                    transfer_encoding_chunked = true;
                }
            }
        }
    }
    if transfer_encoding_chunked {
        // Read chunks until the terminating 0-length chunk
        let mut body_bytes = Vec::new();
        loop {
            // Read chunk size line
            let mut chunk_line = Vec::new();
            loop {
                let n = stream.read(&mut tmp[..1]).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                chunk_line.push(tmp[0]);
                if chunk_line.windows(2).any(|w| w == b"\r\n") {
                    break;
                }
            }
            let chunk_size_str = String::from_utf8_lossy(&chunk_line)
                .trim_end_matches(&['\r', '\n'][..])
                .trim()
                .to_string();
            let chunk_size = usize::from_str_radix(&chunk_size_str, 16).unwrap_or(0);
            if chunk_size == 0 {
                // Read trailing CRLF
                let _ = stream.read(&mut tmp[..2]);
                break;
            }
            let mut remaining = chunk_size;
            while remaining > 0 {
                let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                body_bytes.extend_from_slice(&tmp[..n.min(remaining)]);
                remaining = remaining.saturating_sub(n);
            }
            // Read trailing CRLF after chunk data
            let _ = stream.read(&mut tmp[..2]);
        }
        body = Some(String::from_utf8_lossy(&body_bytes).to_string());
    } else if content_length > 0 {
        let mut body_bytes = buf[body_start..].to_vec();
        if body_bytes.len() >= content_length {
            body_bytes.truncate(content_length);
        } else {
            let mut remaining = content_length - body_bytes.len();
            let mut tmp2 = [0u8; 4096];
            while remaining > 0 {
                let n = stream.read(&mut tmp2).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                body_bytes.extend_from_slice(&tmp2[..n.min(remaining)]);
                remaining = remaining.saturating_sub(n);
            }
        }
        body = Some(String::from_utf8_lossy(&body_bytes).to_string());
    }
    // Parse request line "METHOD PATH HTTP/1.1"
    let mut lines = header.lines();
    let request_line = lines.next().ok_or("empty request")?;
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    Ok((method, path, body))
}

fn write_all(stream: &mut std::net::TcpStream, bytes: &[u8]) -> Result<(), String> {
    stream.write_all(bytes).map_err(|e| e.to_string())?;
    Ok(())
}

/// Send the start of an SSE HTTP response (headers only, no body yet).
fn send_sse_headers(stream: &mut std::net::TcpStream) -> Result<(), String> {
    write_all(
        stream,
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n",
    )?;
    stream.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Send one SSE chunk: data: {json}\n\n
fn send_sse_chunk(stream: &mut std::net::TcpStream, data: &str) -> Result<(), String> {
    if data.is_empty() {
        return Ok(());
    }
    for line in data.lines() {
        write_all(stream, format!("data: {}\n\n", line).as_bytes())?;
    }
    stream.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// End an SSE response: data: [DONE]\n\n
fn end_sse(stream: &mut std::net::TcpStream) -> Result<(), String> {
    write_all(stream, b"data: [DONE]\n\n")?;
    stream.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn send_json_response(
    stream: &mut std::net::TcpStream,
    status: u16,
    body: &Value,
) -> Result<(), String> {
    let body_str = body.to_string();
    let body_bytes = body_str.as_bytes();
    write_all(
        stream,
        format!(
            "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_bytes.len(),
            body_str
        )
        .as_bytes(),
    )?;
    Ok(())
}

fn prompt_budget() -> usize {
    std::env::var("QWEN_MAX_PROMPT_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32768)
        .clamp(1024, 32768)
}

fn clip_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let head = max_chars / 4;
    let tail = max_chars.saturating_sub(head);
    let start: String = text.chars().take(head).collect();
    let end: String = text
        .chars()
        .rev()
        .take(tail)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    format!("{start}\n...[context clipped]...\n{end}")
}

fn compact_messages(
    messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&str>,
    runtime: &CpuRuntime,
) -> Result<(String, usize, bool), String> {
    let budget = prompt_budget();
    let mut kept = messages.to_vec();
    let mut prompt = render_chat_with_tools(&kept, tools, tool_choice, true)?;
    let mut tokens = runtime.token_count(&prompt)?;
    if tokens <= budget {
        return Ok((prompt, tokens, false));
    }
    if std::env::var("QWEN_PREFILL_BACKEND").as_deref() == Ok("v3")
        || std::env::var("QWEN_COMPACT_PROMPT").ok().as_deref() != Some("1")
    {
        return Err(format!(
            "prompt has {tokens} tokens, above the {budget}-token limit; no context was truncated"
        ));
    }

    // Keep the system/developer message and the newest conversation turns.
    // Copilot's old workspace/tool transcript is usually the dominant cost.
    while tokens > budget {
        let non_system: Vec<usize> = kept
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                (!matches!(
                    m.get("role").and_then(Value::as_str),
                    Some("system" | "developer")
                ))
                .then_some(i)
            })
            .collect();
        let remove = non_system
            .get(..non_system.len().saturating_sub(1))
            .and_then(|indexes| indexes.first().copied());
        let Some(index) = remove else { break };
        kept.remove(index);
        prompt = render_chat_with_tools(&kept, tools, tool_choice, true)?;
        tokens = runtime.token_count(&prompt)?;
    }

    // A single oversized latest message still needs a hard bound.
    if tokens > budget {
        let max_chars = budget.saturating_mul(3).max(4096);
        for index in (0..kept.len()).rev() {
            let mut changed = false;
            if let Some(content) = kept[index].get_mut("content") {
                match content {
                    Value::String(text) => {
                        *text = clip_text(text, max_chars);
                        changed = true;
                    }
                    Value::Array(parts) => {
                        for part in parts.iter_mut().rev() {
                            if let Some(text) =
                                part.get("text").and_then(Value::as_str).map(str::to_owned)
                            {
                                part["text"] = Value::String(clip_text(&text, max_chars));
                                changed = true;
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if changed {
                prompt = render_chat_with_tools(&kept, tools, tool_choice, true)?;
                tokens = runtime.token_count(&prompt)?;
                if tokens <= budget {
                    break;
                }
            }
        }
    }
    // Some clients put the entire workspace transcript in one multipart
    // message. Enforce the budget on the final rendered prompt too.
    while tokens > budget && prompt.chars().count() > 1024 {
        prompt = clip_text(&prompt, prompt.chars().count() / 2);
        tokens = runtime.token_count(&prompt)?;
    }
    Ok((prompt, tokens, true))
}

fn handle_connection(
    stream: &mut std::net::TcpStream,
    runtime_arc: &Arc<Mutex<CpuRuntime>>,
    model_id: &str,
    progress: &qwen_hybrid::inference::ProgressHandle,
) -> Result<(), String> {
    let (method, path, body) = read_request(stream)?;
    let path_only = path.split('?').next().unwrap_or(&path);

    if method == "GET" && path_only == "/health" {
        return send_json_response(stream, 200, &json!({"status": "ok", "model": model_id}));
    }

    if method == "GET" && path_only == "/v1/models" {
        let model_entry = json!({"id": model_id, "object": "model", "owned_by": "colibri"});
        let body = json!({
            "object": "list",
            "data": [model_entry],
        });
        return send_json_response(stream, 200, &body);
    }

    if method == "GET" && path_only == "/v1/status" {
        let p = *progress.lock().unwrap();
        let page_store = runtime_arc.try_lock().ok().map(|runtime| {
            let m = runtime.page_cache_metrics();
            json!({
                "snapshot_count": m.snapshot_count,
                "unique_page_count": m.unique_page_count,
                "referenced_page_count": m.referenced_page_count,
                "manifest_bytes": m.manifest_bytes,
                "logical_kv_bytes": m.logical_kv_bytes,
                "physical_kv_bytes": m.physical_kv_bytes,
                "total_physical_bytes": m.total_physical_bytes,
                "disk_bytes_saved": m.disk_bytes_saved,
                "deduplication_ratio": m.deduplication_ratio,
                "quota_bytes": m.quota_bytes,
                "orphan_page_count": m.orphan_page_count,
            })
        });
        let phase = if p.total == 0 {
            "ready"
        } else if p.processed < p.total {
            "processing_prompt"
        } else {
            "generating"
        };
        return send_json_response(
            stream,
            200,
            &json!({
                "loaded_model": model_id,
                "state": if phase == "ready" { "ready" } else { "generating" },
                "phase": phase,
                "processed_prompt_tokens": p.processed,
                "prefill_percent": if p.total == 0 { None } else {
                    Some(100.0 * (p.processed as f64 + p.partial_rows) / p.total as f64)
                },
                "current_layer": p.current_layer,
                "total_layers": p.total_layers,
                "prefill_tokens_per_sec": p.prefill_tokens_per_sec,
                "prefill_eta_seconds": p.prefill_eta_seconds,
                "total_prompt_tokens": p.total,
                "cached_tokens": p.cached,
                "generated_tokens": p.generated,
                "tokens_per_sec": p.tokens_per_sec,
                "cache_lookup_ms": p.cache_lookup_ms,
                "cache_restore_ms": p.cache_restore_ms,
                "cache_hit": p.cache_hit,
                "cache_logits_compatible": p.cache_logits_compatible,
                "cache_miss_reason": p.cache_miss_reason,
                "restored_tokens": p.restored_tokens,
                "recomputed_tokens": p.recomputed_tokens,
                "working_set_bytes": qwen_hybrid::profile::process_working_set_bytes(),
                "peak_working_set_bytes": qwen_hybrid::profile::process_peak_working_set_bytes(),
                "private_bytes": qwen_hybrid::profile::process_private_bytes(),
                "gpu_reserved_bytes": qwen_hybrid::memory::GPU.used(),
                "mapped_window_bytes": qwen_hybrid::memory::MAPPED.used(),
                "kv_storage_reserved_bytes": qwen_hybrid::memory::SPILL.used(),
                "page_store": page_store,
            }),
        );
    }

    if method == "POST" && path_only == "/v1/chat/completions" {
        let body = body.ok_or("missing request body")?;
        let value: Value = serde_json::from_str(&body).map_err(|e| format!("invalid JSON: {e}"))?;
        let req_model = value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(model_id);
        if req_model != model_id {
            return send_json_response(
                stream,
                404,
                &json!({"error": {"message": "model not found", "type": "invalid_request_error", "code": "model_not_found"}}),
            );
        }
        let messages: Vec<Value> = value
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let max_tokens: usize = value
            .get("max_tokens")
            .or_else(|| value.get("max_completion_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(16) as usize;
        let stream_flag: bool = value
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let temperature: f64 = value
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let top_p: f64 = value.get("top_p").and_then(Value::as_f64).unwrap_or(1.0);

        let tools_arr = value.get("tools").and_then(Value::as_array).cloned();
        let tool_choice = value
            .get("tool_choice")
            .and_then(Value::as_str)
            .map(|s| s.to_string());
        let sampling = SamplingParams {
            temperature,
            top_p,
            ..Default::default()
        };
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        // Serialize generation on the single runtime; other endpoints stay responsive.
        let mut runtime = runtime_arc.lock().unwrap();
        let (prompt, prompt_tokens, compacted) = match compact_messages(
            &messages,
            tools_arr.as_deref(),
            tool_choice.as_deref(),
            &runtime,
        ) {
            Ok(result) => result,
            Err(error) => {
                return send_json_response(
                    stream,
                    400,
                    &json!({"error":{
                        "type":"invalid_request_error", "message":error
                    }}),
                );
            }
        };
        if compacted {
            eprintln!(
                "[qwen-hybrid serve] compacted prompt to {prompt_tokens} tokens (budget {})",
                prompt_budget()
            );
        }
        if prompt_tokens > prompt_budget()
            || max_tokens > runtime.max_positions().saturating_sub(prompt_tokens)
        {
            return send_json_response(
                stream,
                400,
                &json!({"error":{
                    "type":"invalid_request_error", "code":"context_length_exceeded", "message":"Prompt and requested output exceed context budget"
                }}),
            );
        }
        runtime.disconnected.store(false, Ordering::Relaxed);
        let disconnected_flag = runtime.disconnected.clone();

        if !stream_flag {
            let generation =
                match runtime.generate_with_sampling(&prompt, max_tokens, true, &sampling) {
                    Ok(generation) => generation,
                    Err(error) => {
                        *runtime.progress.lock().unwrap() = Default::default();
                        return Err(error);
                    }
                };
            let completion_tokens = generation.token_ids.len();
            *runtime.progress.lock().unwrap() = Default::default();
            let usage = json!({
                "prompt_tokens": if prompt_tokens > 0 { prompt_tokens } else { runtime.prompt_token_count() },
                "completion_tokens": completion_tokens,
                "prompt_tokens_details":{"cached_tokens":generation.cached_prompt_tokens},
                "total_tokens": if prompt_tokens > 0 { prompt_tokens } else { runtime.prompt_token_count() } + completion_tokens,
            });
            let finish_reason = if completion_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            return send_json_response(
                stream,
                200,
                &json!({
                    "id": format!("chatcmpl-{created}"),
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": generation.text},
                        "finish_reason": finish_reason,
                    }],
                    "usage": usage,
                }),
            );
        }

        let writer = Arc::new(Mutex::new(stream.try_clone().map_err(|e| e.to_string())?));
        {
            let mut w = writer.lock().unwrap();
            send_sse_headers(&mut w)?;
        }
        // Keepalive comments during long prefill so idle timeouts don't fire.
        let (hb_tx, hb_rx) = std::sync::mpsc::channel::<()>();
        let hb_writer = writer.clone();
        let hb_disconnected = disconnected_flag.clone();
        let hb_handle = std::thread::spawn(move || loop {
            match hb_rx.recv_timeout(std::time::Duration::from_secs(10)) {
                Ok(()) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let mut w = hb_writer.lock().unwrap();
                    if w.write_all(b": keepalive\n\n").is_err() {
                        hb_disconnected.store(true, Ordering::Relaxed);
                        break;
                    }
                    let _ = w.flush();
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        });

        let gen_result: Result<(), String> = (|| {
            if stream_flag {
                let cb_writer = writer.clone();
                runtime.generate_streaming(
                    &prompt,
                    max_tokens,
                    true,
                    &sampling,
                    &mut |delta: &str| {
                        let id = format!("chatcmpl-{}", created);
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta},
                                    "finish_reason": null,
                                }
                            ],
                        })
                        .to_string();
                        let mut w = cb_writer.lock().unwrap();
                        send_sse_chunk(&mut w, &chunk).is_ok()
                    },
                )?;
                let final_chunk = json!({
                    "id": format!("chatcmpl-{}", created),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                })
                .to_string();
                let mut w = writer.lock().unwrap();
                send_sse_chunk(&mut w, &final_chunk)?;
            }
            Ok(())
        })();

        let _ = hb_tx.send(());
        let _ = hb_handle.join();
        *runtime.progress.lock().unwrap() = Default::default();
        gen_result?;
        return end_sse(&mut writer.lock().unwrap());
    }

    send_json_response(
        stream,
        404,
        &json!({"error": {"message": "not found", "type": "invalid_request_error", "code": "not_found"}}),
    )
}
