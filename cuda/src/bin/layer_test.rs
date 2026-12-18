#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(clippy::map_entry)]
#![allow(clippy::needless_range_loop)]

use cuda_hybrid::allocator::{Arena, Budget, GPU_CEILING_BYTES};
use cuda_hybrid::driver::*;
use cuda_hybrid::kernels::Kernels;
use cuda_hybrid::pipeline::StagingPipeline;
use qwen_hybrid::attention::route_topk;
use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::kernels::decode_f16;
use qwen_hybrid::layer::{forward_layer_batch, LayerKvCache};
use qwen_hybrid::model::ModelConfig;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v.split(',').filter_map(|s| s.trim().parse().ok()).collect(),
        _ => default.to_vec(),
    }
}
fn sync(drv: &std::sync::Arc<Driver>, ctx: &Context) -> Result<(), String> {
    ctx.ensure_current();
    drv.check(unsafe { (drv.cuStreamSynchronize)(ctx.stream) }, "sync")
}
fn upload(
    drv: &std::sync::Arc<Driver>,
    ctx: &Context,
    arena: &mut Arena,
    data: &[u8],
) -> Result<u64, String> {
    let p = arena.alloc(data.len(), 256)?;
    ctx.ensure_current();
    drv.check(
        unsafe { (drv.cuMemcpyHtoD)(p, data.as_ptr() as *const _, data.len()) },
        "upload",
    )?;
    Ok(p)
}
fn upload_f32s(
    drv: &std::sync::Arc<Driver>,
    ctx: &Context,
    arena: &mut Arena,
    v: &[f32],
) -> Result<u64, String> {
    upload(drv, ctx, arena, unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
    })
}
fn download(
    drv: &std::sync::Arc<Driver>,
    ctx: &Context,
    p: u64,
    out: &mut [f32],
) -> Result<(), String> {
    ctx.ensure_current();
    drv.check(
        unsafe { (drv.cuMemcpyDtoH)(out.as_mut_ptr() as *mut _, p, out.len() * 4) },
        "download",
    )
}
fn tensor_bytes(ckpt: &Checkpoint, name: &str) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    ckpt.with_tensor_bytes(name, |b| v = b.to_vec())?;
    Ok(v)
}
fn f16vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<f32>, String> {
    decode_f16(&tensor_bytes(ckpt, name)?)
}

struct Gpu {
    ctx: Context,
    kernels: Kernels,
    arena: Arena,
    expert_arena: Arena,
    pipe: StagingPipeline,
    expert_cache: HashMap<u32, (u64, u64)>,
}

fn upload_expert(
    ctx: &Context,
    expert_arena: &mut Arena,
    pipe: &mut StagingPipeline,
    cache: &mut HashMap<u32, (u64, u64)>,
    ckpt: &Checkpoint,
    idx: &HashMap<String, qwen_hybrid::checkpoint::TensorAccess>,
    layer: usize,
    expert: u32,
    packed_bytes: usize,
    scale_bytes: usize,
) -> Result<(u64, u64), String> {
    if let Some(v) = cache.get(&expert) {
        return Ok(*v);
    }
    let prefix = format!("model.layers.{layer}.mlp.experts.{expert}");
    let packed_ptr = expert_arena.alloc(packed_bytes, 256)?;
    let scales_ptr = expert_arena.alloc(scale_bytes, 256)?;
    // NVMe -> pinned slot -> async H2D on copy stream -> compute waits on event
    for (tensor, dst) in [("merged_weight", packed_ptr), ("qs", scales_ptr)] {
        let name = format!("{prefix}.{tensor}");
        let entry = idx.get(&name).ok_or_else(|| format!("missing {name}"))?;
        let slot = pipe.next_slot();
        // A slot becomes FREE only after its previous copy event completes.
        pipe.wait_slot(slot)?;
        let len = entry.byte_length as usize;
        ckpt.read_indexed(entry, &mut pipe.slot_mut(slot)[..len])?;
        pipe.note_read(len);
        pipe.submit(ctx, slot, dst, len)?;
        pipe.make_compute_wait(ctx.stream, slot)?;
    }
    cache.insert(expert, (packed_ptr, scales_ptr));
    Ok((packed_ptr, scales_ptr))
}

fn gpu_layer(
    g: &mut Gpu,
    ckpt: &Checkpoint,
    cfg: &ModelConfig,
    idx: &HashMap<String, qwen_hybrid::checkpoint::TensorAccess>,
    layer: usize,
    inputs: &[Vec<f32>],
) -> Result<(Vec<f32>, Vec<Vec<(usize, f32)>>), String> {
    let drv = &g.ctx.drv;
    let ctx = &g.ctx;
    let t = inputs.len();
    let hidden = cfg.hidden as usize;
    let qw = cfg.query_heads as usize * cfg.head_dim as usize;
    let kvw = cfg.kv_heads as usize * cfg.head_dim as usize;
    let ew = cfg.expert_width as usize;
    let prefix = format!("model.layers.{layer}");
    let flat: Vec<f32> = inputs.iter().flatten().copied().collect();
    let x = upload_f32s(drv, ctx, &mut g.arena, &flat)?;
    let w_in = upload_f32s(
        drv,
        ctx,
        &mut g.arena,
        &f16vec(ckpt, &format!("{prefix}.input_layernorm.weight"))?,
    )?;
    let xn = g.arena.alloc(t * hidden * 4, 256)?;
    g.kernels.rmsnorm(
        drv,
        ctx,
        x,
        w_in,
        xn,
        hidden as u32,
        t as u32,
        cfg.rms_epsilon as f32,
    )?;
    let wq = upload(
        drv,
        ctx,
        &mut g.arena,
        &tensor_bytes(ckpt, &format!("{prefix}.self_attn.q_proj.weight"))?,
    )?;
    let wk = upload(
        drv,
        ctx,
        &mut g.arena,
        &tensor_bytes(ckpt, &format!("{prefix}.self_attn.k_proj.weight"))?,
    )?;
    let wv = upload(
        drv,
        ctx,
        &mut g.arena,
        &tensor_bytes(ckpt, &format!("{prefix}.self_attn.v_proj.weight"))?,
    )?;
    let q = g.arena.alloc(t * qw * 4, 256)?;
    let k = g.arena.alloc(t * kvw * 4, 256)?;
    let v = g.arena.alloc(t * kvw * 4, 256)?;
    g.kernels
        .f16_gemm(drv, ctx, xn, wq, q, hidden as u32, qw as u32, t as u32)?;
    g.kernels
        .f16_gemm(drv, ctx, xn, wk, k, hidden as u32, kvw as u32, t as u32)?;
    g.kernels
        .f16_gemm(drv, ctx, xn, wv, v, hidden as u32, kvw as u32, t as u32)?;
    let qw_n = upload_f32s(
        drv,
        ctx,
        &mut g.arena,
        &f16vec(ckpt, &format!("{prefix}.self_attn.q_norm.weight"))?,
    )?;
    let kw_n = upload_f32s(
        drv,
        ctx,
        &mut g.arena,
        &f16vec(ckpt, &format!("{prefix}.self_attn.k_norm.weight"))?,
    )?;
    let theta = cfg.rope_theta as f32;
    g.kernels.qk_norm_rope(
        drv,
        ctx,
        q,
        qw_n,
        cfg.query_heads as u32,
        t as u32,
        0,
        cfg.rms_epsilon as f32,
        theta,
    )?;
    g.kernels.qk_norm_rope(
        drv,
        ctx,
        k,
        kw_n,
        cfg.kv_heads as u32,
        t as u32,
        0,
        cfg.rms_epsilon as f32,
        theta,
    )?;
    if std::env::var_os("DEBUG_QK").is_some() {
        sync(drv, ctx)?;
        let mut qh = vec![0f32; t * qw];
        let mut kh = vec![0f32; t * kvw];
        download(drv, ctx, q, &mut qh)?;
        download(drv, ctx, k, &mut kh)?;
        // CPU expected
        let in_norm = f16vec(ckpt, &format!("{prefix}.input_layernorm.weight"))?;
        let qn = qwen_hybrid::kernels::rms_norm;
        let eps = cfg.rms_epsilon as f32;
        let xn_cpu: Vec<Vec<f32>> = inputs
            .iter()
            .map(|i| qn(i, &in_norm, eps))
            .collect::<Result<_, _>>()?;
        {
            let mut xnh = vec![0f32; t * hidden];
            download(drv, ctx, xn, &mut xnh)?;
            for ti in 0..t {
                let e = xnh[ti * hidden..(ti + 1) * hidden]
                    .iter()
                    .zip(xn_cpu[ti].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                eprintln!("DEBUG_XN token={} max={:.3e}", ti, e);
            }
        }
        let refs: Vec<&[f32]> = xn_cpu.iter().map(|v| v.as_slice()).collect();
        let qproj = qwen_hybrid::kernels::f16_gemm_batch(
            &refs,
            &tensor_bytes(ckpt, &format!("{prefix}.self_attn.q_proj.weight"))?,
            qw,
        )?;
        let kproj = qwen_hybrid::kernels::f16_gemm_batch(
            &refs,
            &tensor_bytes(ckpt, &format!("{prefix}.self_attn.k_proj.weight"))?,
            kvw,
        )?;
        let qnw = f16vec(ckpt, &format!("{prefix}.self_attn.q_norm.weight"))?;
        let knw = f16vec(ckpt, &format!("{prefix}.self_attn.k_norm.weight"))?;
        for ti in 0..t {
            let mut qexp = Vec::new();
            for h in 0..cfg.query_heads as usize {
                let s = h * cfg.head_dim as usize;
                let mut row = qn(&qproj[ti][s..s + cfg.head_dim as usize], &qnw, eps)?;
                qwen_hybrid::attention::apply_rope(
                    &mut row,
                    ti,
                    cfg.rotary_dim as usize,
                    cfg.rope_theta as f32,
                )?;
                qexp.extend(row);
            }
            let mut kexp = Vec::new();
            for h in 0..cfg.kv_heads as usize {
                let s = h * cfg.head_dim as usize;
                let mut row = qn(&kproj[ti][s..s + cfg.head_dim as usize], &knw, eps)?;
                qwen_hybrid::attention::apply_rope(
                    &mut row,
                    ti,
                    cfg.rotary_dim as usize,
                    cfg.rope_theta as f32,
                )?;
                kexp.extend(row);
            }
            let qerr = qh[ti * qw..(ti + 1) * qw]
                .iter()
                .zip(qexp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let kerr = kh[ti * kvw..(ti + 1) * kvw]
                .iter()
                .zip(kexp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "DEBUG_QK token={} q_max={:.3e} k_max={:.3e}",
                ti, qerr, kerr
            );
        }
    }
    let attn = g.arena.alloc(t * qw * 4, 256)?;
    g.kernels
        .gqa_attention(drv, ctx, q, k, v, attn, t as u32, 0)?;
    let wo = upload(
        drv,
        ctx,
        &mut g.arena,
        &tensor_bytes(ckpt, &format!("{prefix}.self_attn.o_proj.weight"))?,
    )?;
    let branch = g.arena.alloc(t * hidden * 4, 256)?;
    g.kernels.f16_gemm(
        drv,
        ctx,
        attn,
        wo,
        branch,
        qw as u32,
        hidden as u32,
        t as u32,
    )?;
    let res1 = g.arena.alloc(t * hidden * 4, 256)?;
    g.kernels
        .add(drv, ctx, x, branch, res1, (t * hidden) as u32)?;
    let w_post = upload_f32s(
        drv,
        ctx,
        &mut g.arena,
        &f16vec(ckpt, &format!("{prefix}.post_attention_layernorm.weight"))?,
    )?;
    let pn = g.arena.alloc(t * hidden * 4, 256)?;
    g.kernels.rmsnorm(
        drv,
        ctx,
        res1,
        w_post,
        pn,
        hidden as u32,
        t as u32,
        cfg.rms_epsilon as f32,
    )?;
    let wgate = upload(
        drv,
        ctx,
        &mut g.arena,
        &tensor_bytes(ckpt, &format!("{prefix}.mlp.gate.weight"))?,
    )?;
    let logits = g.arena.alloc(t * cfg.experts as usize * 4, 256)?;
    g.kernels.f16_gemm(
        drv,
        ctx,
        pn,
        wgate,
        logits,
        hidden as u32,
        cfg.experts as u32,
        t as u32,
    )?;
    sync(drv, ctx)?;
    let mut logits_host = vec![0f32; t * cfg.experts as usize];
    download(drv, ctx, logits, &mut logits_host)?;
    let mut routes = Vec::new();
    for ti in 0..t {
        routes.push(route_topk(
            &logits_host[ti * cfg.experts as usize..(ti + 1) * cfg.experts as usize],
            cfg.top_k as usize,
        )?);
    }
    // MoE accumulation
    let moe = g.arena.alloc(t * hidden * 4, 256)?;
    let zero = vec![0u8; t * hidden * 4];
    ctx.ensure_current();
    drv.check(
        unsafe { (drv.cuMemcpyHtoD)(moe, zero.as_ptr() as *const _, zero.len()) },
        "zero moe",
    )?;
    let gate_sz = ew * (hidden / 2);
    let down_sz = hidden * (ew / 2);
    let gs = ew * (hidden / 64);
    let ds = hidden * (ew / 64);
    let packed_bytes = 2 * gate_sz + down_sz;
    let scale_bytes = 4 * (2 * gs + ds);
    let gate_out = g.arena.alloc(ew * 4, 256)?;
    let up_out = g.arena.alloc(ew * 4, 256)?;
    let act = g.arena.alloc(ew * 4, 256)?;
    let eout = g.arena.alloc(hidden * 4, 256)?;
    // Pre-upload all routed experts (mutable borrow), then launch kernels.
    let mut expert_ptrs: HashMap<usize, (u64, u64)> = HashMap::new();
    for token_routes in &routes {
        for &(expert, _) in token_routes {
            if !expert_ptrs.contains_key(&expert) {
                let v = upload_expert(
                    ctx,
                    &mut g.expert_arena,
                    &mut g.pipe,
                    &mut g.expert_cache,
                    ckpt,
                    idx,
                    layer,
                    expert as u32,
                    packed_bytes,
                    scale_bytes,
                )?;
                expert_ptrs.insert(expert, v);
            }
        }
    }
    for (ti, token_routes) in routes.iter().enumerate() {
        let pn_t = pn + (ti * hidden * 4) as u64;
        let moe_t = moe + (ti * hidden * 4) as u64;
        for &(expert, weight) in token_routes {
            let (pk, sc) = expert_ptrs[&expert];
            // gate / up on this token only (t=1 at pn_t)
            g.kernels.int4_gemm(
                drv,
                ctx,
                pn_t,
                pk,
                sc,
                gate_out,
                hidden as u32,
                ew as u32,
                1,
            )?;
            g.kernels.int4_gemm(
                drv,
                ctx,
                pn_t,
                pk + gate_sz as u64,
                sc + (gs * 4) as u64,
                up_out,
                hidden as u32,
                ew as u32,
                1,
            )?;
            g.kernels
                .silu_mul(drv, ctx, up_out, gate_out, act, ew as u32)?;
            let down_pk = pk + (2 * gate_sz) as u64;
            let down_sc = sc + ((2 * gs) * 4) as u64;
            g.kernels.int4_gemm(
                drv,
                ctx,
                act,
                down_pk,
                down_sc,
                eout,
                ew as u32,
                hidden as u32,
                1,
            )?;
            g.kernels
                .add_scaled(drv, ctx, moe_t, eout, weight, hidden as u32)?;
        }
    }
    let out = g.arena.alloc(t * hidden * 4, 256)?;
    g.kernels
        .add(drv, ctx, res1, moe, out, (t * hidden) as u32)?;
    sync(drv, ctx)?;
    g.pipe.synchronize()?;
    let mut host = vec![0f32; t * hidden];
    download(drv, ctx, out, &mut host)?;
    Ok((host, routes))
}

fn main() -> Result<(), String> {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"D:\Ai-Models\JustvuggQwen3-Coder-30B-A3B-colibri-int4".to_string());
    let root = Path::new(&model_dir);
    let cfg = ModelConfig::load(root)?;
    let ckpt = Checkpoint::open(root)?;
    let idx: HashMap<String, qwen_hybrid::checkpoint::TensorAccess> = ckpt
        .weight_index()
        .into_iter()
        .map(|e| (e.name.clone(), e))
        .collect();
    let ctx = Context::new()?;
    println!("driver_version={}", ctx.drv.driver_version);
    let kernels = Kernels::load(&ctx.drv, &ctx)?;
    let mut budget = Budget::new(GPU_CEILING_BYTES);
    let arena = Arena::new(&ctx.drv, &ctx, &mut budget, 768 << 20)?;
    let expert_arena = Arena::new(&ctx.drv, &ctx, &mut budget, 512 << 20)?;
    let pipe = StagingPipeline::new(ctx.drv.clone(), &ctx, 4 << 20)?;
    let mut g = Gpu {
        ctx,
        kernels,
        arena,
        expert_arena,
        pipe,
        expert_cache: HashMap::new(),
    };
    let hidden = cfg.hidden as usize;
    let layers = env_list("CUDA_LAYERS", &[0, 23, 47]);
    let tokens = env_list("CUDA_TOKENS", &[1, 7, 32, 128]);
    let mut all_ok = true;
    for &layer in &layers {
        for &t in &tokens {
            let inputs: Vec<Vec<f32>> = (0..t)
                .map(|ti| {
                    (0..hidden)
                        .map(|i| {
                            ((i % 29) as f32 - 14.0) * 0.11 + ((ti * 7 + i % 5) as f32) * 0.013
                        })
                        .collect()
                })
                .collect();
            // CPU reference (trusted implementation)
            let t0 = Instant::now();
            let mut cache = LayerKvCache::default();
            let cpu_out = forward_layer_batch(&ckpt, &cfg, layer, 0, &inputs, &mut cache)?;
            let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
            let cpu_hidden: Vec<f32> = cpu_out
                .iter()
                .flat_map(|o| o.hidden.iter().copied())
                .collect();
            let cpu_routes: Vec<Vec<usize>> = cpu_out
                .iter()
                .map(|o| o.routes.iter().map(|r| r.0).collect())
                .collect();
            // GPU
            let t1 = Instant::now();
            g.arena.reset()?;
            let (gpu_hidden, gpu_routes) = gpu_layer(&mut g, &ckpt, &cfg, &idx, layer, &inputs)?;
            let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
            g.arena.mark_used(&g.ctx, g.ctx.stream)?;
            g.expert_arena.reset()?;
            g.expert_cache.clear();
            let mut max_abs = 0f32;
            let mut sum_sq = 0f64;
            for (a, b) in gpu_hidden.iter().zip(cpu_hidden.iter()) {
                let d = (*a - *b).abs() as f64;
                max_abs = max_abs.max(d as f32);
                sum_sq += d * d;
            }
            let rmse = (sum_sq / gpu_hidden.len() as f64).sqrt();
            let routes_ok = gpu_routes
                .iter()
                .zip(cpu_routes.iter())
                .all(|(gr, cr)| gr.iter().map(|r| r.0).collect::<Vec<_>>() == *cr);
            println!("layer={} tokens={} cpu_ms={:.1} gpu_ms={:.1} max_abs={:.3e} rmse={:.3e} routes_exact={} hidden_mean_abs_cpu={:.3}",
                layer, t, cpu_ms, gpu_ms, max_abs, rmse, routes_ok,
                cpu_hidden.iter().map(|v| v.abs()).sum::<f32>() / cpu_hidden.len() as f32);
            if !routes_ok {
                all_ok = false;
            }
            if max_abs > 0.5 {
                all_ok = false;
            }
        }
    }
    if std::env::var_os("CUDA_CHAIN").is_some() {
        let input_id = 25usize;
        let initial_row = ckpt.with_tensor_bytes("model.embed_tokens.weight", |bytes| {
            let start = input_id * hidden * 2;
            decode_f16(&bytes[start..start + hidden * 2])
        })??;
        let initial: Vec<Vec<f32>> = vec![initial_row];
        let mut cpu_activation = initial;
        let mut gpu_activation = cpu_activation.clone();
        let mut cpu_caches: Vec<LayerKvCache> =
            (0..cfg.layers).map(|_| LayerKvCache::default()).collect();
        for layer in 0..cfg.layers as usize {
            let cpu = forward_layer_batch(
                &ckpt,
                &cfg,
                layer,
                0,
                &cpu_activation,
                &mut cpu_caches[layer],
            )?;
            let cpu_next: Vec<Vec<f32>> = cpu.iter().map(|o| o.hidden.clone()).collect();
            g.arena.reset()?;
            g.expert_arena.reset()?;
            g.expert_cache.clear();
            let (gpu_flat, routes) = gpu_layer(&mut g, &ckpt, &cfg, &idx, layer, &gpu_activation)?;
            let cpu_flat: Vec<f32> = cpu_next.iter().flatten().copied().collect();
            let max_abs = gpu_flat
                .iter()
                .zip(cpu_flat.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let route_ids: Vec<usize> = routes[0].iter().map(|r| r.0).collect();
            let cpu_ids: Vec<usize> = cpu[0].routes.iter().map(|r| r.0).collect();
            let exact = route_ids == cpu_ids;
            println!(
                "chain layer={} gpu_max_abs={:.3e} routes_exact={} experts={}",
                layer,
                max_abs,
                exact,
                route_ids.len()
            );
            if max_abs > 0.5 || !exact {
                all_ok = false;
            }
            cpu_activation = cpu_next;
            gpu_activation = vec![gpu_flat];
            g.arena.mark_used(&g.ctx, g.ctx.stream)?;
        }
        println!("chain completed {} actual transformer layers", cfg.layers);
        // Final norm + LM head on CUDA. This closes the 48-layer forward
        // path through logits without copying the 151,936-row head back.
        g.arena.reset()?;
        let final_w = upload_f32s(
            &g.ctx.drv,
            &g.ctx,
            &mut g.arena,
            &f16vec(&ckpt, "model.norm.weight")?,
        )?;
        let final_in = upload_f32s(&g.ctx.drv, &g.ctx, &mut g.arena, &gpu_activation[0])?;
        let final_norm = g.arena.alloc(hidden * 4, 256)?;
        g.kernels.rmsnorm(
            &g.ctx.drv,
            &g.ctx,
            final_in,
            final_w,
            final_norm,
            hidden as u32,
            1,
            cfg.rms_epsilon as f32,
        )?;
        let lm_bytes = tensor_bytes(&ckpt, "lm_head.weight")?;
        let lm = upload(&g.ctx.drv, &g.ctx, &mut g.arena, &lm_bytes)?;
        let logits = g.arena.alloc(cfg.vocab as usize * 4, 256)?;
        g.kernels.f16_gemm(
            &g.ctx.drv,
            &g.ctx,
            final_norm,
            lm,
            logits,
            hidden as u32,
            cfg.vocab as u32,
            1,
        )?;
        sync(&g.ctx.drv, &g.ctx)?;
        let mut logits_host = vec![0f32; cfg.vocab as usize];
        download(&g.ctx.drv, &g.ctx, logits, &mut logits_host)?;
        let (gpu_id, gpu_logit) = logits_host
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let cpu_norm = qwen_hybrid::kernels::rms_norm(
            &cpu_activation[0],
            &f16vec(&ckpt, "model.norm.weight")?,
            cfg.rms_epsilon as f32,
        )?;
        let cpu_logits = qwen_hybrid::kernels::f16_gemm_batch(
            &[cpu_norm.as_slice()],
            &lm_bytes,
            cfg.vocab as usize,
        )?;
        let (cpu_id, _) = cpu_logits[0]
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        println!(
            "chain final_logits input_id={} greedy_id={} cpu_greedy_id={} exact={} logit={:.5} lm_head_bytes={}",
            input_id,
            gpu_id,
            cpu_id,
            gpu_id == cpu_id,
            gpu_logit,
            lm_bytes.len()
        );
        if gpu_id != cpu_id {
            all_ok = false;
        }
    }
    println!(
        "budget reserved={} peak={} limit={} ssd_host_bytes_read_via_pipeline={}",
        g.arena.used(),
        budget.peak,
        budget.limit,
        g.pipe.host_bytes_read
    );
    if all_ok {
        println!("OK: CUDA layer parity (routes exact, hidden within tolerance)");
        Ok(())
    } else {
        Err("parity FAILED (see above)".into())
    }
}
