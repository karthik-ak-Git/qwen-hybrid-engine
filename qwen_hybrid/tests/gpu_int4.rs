#![allow(clippy::chunks_exact_to_as_chunks)]

use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::gpu::{
    would_exceed_vram_budget, CachePolicy, CopyOrder, GpuDenseConfig, GpuDenseExecutor,
    GpuExpertConfig, GpuExpertExecutor, GpuInt4, MAX_VRAM_BYTES,
};
use qwen_hybrid::kernels::{expert_ffn, f16_matvec, int4_matvec};
use qwen_hybrid::layer::{forward_layer, forward_layer_with_gpu, LayerKvCache};
use qwen_hybrid::model::ModelConfig;
use std::path::PathBuf;
use std::time::Instant;

#[test]
fn vram_budget_rejects_allocations_over_two_decimal_gb() {
    assert!(!would_exceed_vram_budget(0, MAX_VRAM_BYTES));
    assert!(would_exceed_vram_budget(0, MAX_VRAM_BYTES + 1));
    assert!(would_exceed_vram_budget(MAX_VRAM_BYTES - 1, 2));
    assert!(!would_exceed_vram_budget(MAX_VRAM_BYTES - 1, 1));
    assert_eq!(MAX_VRAM_BYTES, 2_000_000_000);
}

#[test]
fn gpu_int4_matvec_matches_cpu_on_synthetic_matrix() {
    let mut gpu = match GpuInt4::new() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipped: no usable Vulkan device ({e})");
            return;
        }
    };
    eprintln!("gpu_device={:?}", gpu.device_info());

    let input: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) / 9.0).collect();
    let packed: Vec<u8> = (0..16 * 256 / 2).map(|i| ((i * 37) % 251) as u8).collect();
    let scales: Vec<f32> = (0..16 * 4).map(|i| 0.01 + (i % 7) as f32 * 0.013).collect();

    let expected = int4_matvec(&input, &packed, &scales, 16, 64).unwrap();
    let (actual, info) = gpu
        .run_int4_matvec_timed(&input, &packed, &scales, 16, 64)
        .unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "gpu_run device={} host_ms={:.3} gpu_ms={:?} peak_allocated_bytes={} cpu_memory_private_bytes={:?}",
        info.device_name,
        info.host_ms,
        info.gpu_ms,
        info.peak_allocated_bytes,
        qwen_hybrid::profile::process_private_bytes()
    );
    assert!(info.gpu_ms.is_some_and(|ms| ms >= 0.0));
    assert!(info.peak_allocated_bytes <= MAX_VRAM_BYTES);
    assert_eq!(
        gpu.vram_allocated_bytes(),
        0,
        "buffers must be freed after run"
    );
    eprintln!("expected={expected:?}\nactual={actual:?}");
    assert!(
        max_error < 0.001,
        "GPU INT4 output diverges from CPU: max_abs_error={max_error}"
    );
}

#[test]
#[ignore = "real checkpoint expert GPU-vs-CPU benchmark; run explicitly in release"]
fn gpu_int4_matches_and_benchmarks_real_expert_matrix() {
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let checkpoint = Checkpoint::open(&root).unwrap();
    let weight_name = "model.layers.0.mlp.experts.0.merged_weight";
    let scale_name = "model.layers.0.mlp.experts.0.qs";
    let mut packed = vec![0; checkpoint.tensor(weight_name).unwrap().nbytes as usize];
    let mut raw_scales = vec![0; checkpoint.tensor(scale_name).unwrap().nbytes as usize];
    checkpoint.read_tensor(weight_name, &mut packed).unwrap();
    checkpoint.read_tensor(scale_name, &mut raw_scales).unwrap();
    let (chunks, _) = raw_scales.as_chunks::<4>();
    let scales: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let input: Vec<f32> = (0..2048).map(|i| (i % 23 - 11) as f32 / 17.0).collect();
    let gate_packed = &packed[..768 * 2048 / 2];
    let gate_scales = &scales[..768 * 32];

    let cpu_start = Instant::now();
    let cpu_out = int4_matvec(&input, gate_packed, gate_scales, 768, 64).unwrap();
    let cpu_once_ms = cpu_start.elapsed().as_secs_f64() * 1e3;

    let mut gpu = GpuInt4::new().unwrap();
    eprintln!("gpu_device={:?}", gpu.device_info());
    let (gpu_out, info) = gpu
        .run_int4_matvec_timed(&input, gate_packed, gate_scales, 768, 64)
        .unwrap();
    let max_error = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "real_expert_gate cpu_once_ms={cpu_once_ms:.3} gpu_host_ms={:.3} gpu_kernel_ms={:?} max_abs_error={max_error:.3e} peak_allocated_bytes={} device={}",
        info.host_ms, info.gpu_ms, info.peak_allocated_bytes, info.device_name
    );
    assert!(max_error < 0.001, "max_abs_error={max_error}");
    assert!(info.peak_allocated_bytes <= MAX_VRAM_BYTES);
}

fn synthetic_expert(hidden: usize, width: usize, seed: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let input: Vec<f32> = (0..hidden)
        .map(|i| (((i + seed * 7) % 19) as f32 - 9.0) / 13.0)
        .collect();
    let packed: Vec<u8> = (0..width * hidden * 3 / 2)
        .map(|i| ((i * 31 + seed * 17) % 251) as u8)
        .collect();
    let scales: Vec<f32> = (0..width * (hidden / 64) * 2 + hidden * (width / 64))
        .map(|i| 0.005 + ((i + seed) % 11) as f32 * 0.017)
        .collect();
    (input, packed, scales)
}

#[test]
fn gpu_expert_executor_matches_cpu_expert_ffn_on_synthetic_experts() {
    let mut executor = match GpuExpertExecutor::new(GpuExpertConfig {
        hidden: 128,
        expert_width: 128,
        layers: 1,
        group_size: 64,
        max_experts: 3,
        cache_slots: 4,
        cache_policy: CachePolicy::Lru,
        copy_order: CopyOrder::Upfront,
    }) {
        Ok(executor) => executor,
        Err(e) => {
            eprintln!("skipped: no usable Vulkan device ({e})");
            return;
        }
    };
    eprintln!(
        "gpu_expert_device={:?} resident_bytes={} allocated_bytes={}",
        executor.device_info(),
        executor.resident_expert_bytes(),
        executor.allocated_bytes()
    );

    let experts: Vec<_> = (0..3)
        .map(|seed| synthetic_expert(128, 128, seed))
        .collect();
    let input = experts[0].0.clone();
    let expected: Vec<Vec<f32>> = experts
        .iter()
        .map(|(_, packed, scales)| expert_ffn(&input, packed, scales, 128, 64).unwrap())
        .collect();
    let packed_refs: Vec<&[u8]> = experts.iter().map(|(_, p, _)| p.as_slice()).collect();
    let scale_refs: Vec<&[f32]> = experts.iter().map(|(_, _, s)| s.as_slice()).collect();
    let route_weights = [0.5, 0.3, 0.2];
    let keys = [(0u16, 0u16), (0u16, 1u16), (0u16, 2u16)];
    let (actual, timing) = executor
        .forward_batch_with_keys(&input, &packed_refs, &scale_refs, &route_weights, &keys)
        .unwrap();
    // Second identical batch must hit the VRAM expert cache: only the
    // activation is transferred host-to-device.
    let (actual2, timing2) = executor
        .forward_batch_with_keys(&input, &packed_refs, &scale_refs, &route_weights, &keys)
        .unwrap();
    assert_eq!(actual, actual2);
    assert_eq!(timing2.bytes_h2d, (128 * 4) as u64);
    assert_eq!(executor.stats().cache_hits, 3);
    assert_eq!(executor.stats().cache_misses, 3);
    let (hit, _) = executor
        .forward_batch_with_keys(
            &input,
            &[&[] as &[u8]; 3],
            &[&[] as &[f32]; 3],
            &route_weights,
            &keys,
        )
        .unwrap();
    assert_eq!(hit, actual);
    assert!(executor
        .forward_batch_with_keys(&input, &[&[]], &[&[]], &[1.], &[(0, 9)])
        .is_err());
    let rows: Vec<_> = experts.iter().flat_map(|e| e.0.iter().copied()).collect();
    let (group, timing_group) = executor
        .forward_batch_with_keys(
            &rows,
            &[packed_refs[0]],
            &[scale_refs[0]],
            &[1.],
            &keys[..1],
        )
        .unwrap();
    assert_eq!(timing_group.dispatches, 4);
    for (row, output) in rows.chunks_exact(128).zip(group.chunks_exact(128)) {
        let (single, _) = executor
            .forward_batch_with_keys(row, &[packed_refs[0]], &[scale_refs[0]], &[1.], &keys[..1])
            .unwrap();
        assert_eq!(single, output);
    }
    assert_eq!(group.len(), rows.len());
    eprintln!("gpu_expert_cache_second_timing={timing2:?}");
    let mut expected_moe = vec![0.0f32; 128];
    for (output, weight) in expected.iter().zip(route_weights) {
        for (sum, value) in expected_moe.iter_mut().zip(output) {
            *sum += weight * value;
        }
    }
    let max_error = actual
        .iter()
        .zip(&expected_moe)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "gpu_expert_batch timing={timing:?} stats={:?}",
        executor.stats()
    );
    assert_eq!(timing.dispatches, 12);
    assert_eq!(timing.experts, 3);
    assert!(timing.gpu_ms.is_some_and(|ms| ms >= 0.0));
    assert!(
        max_error < 0.001,
        "GPU expert FFN diverges from CPU: max_abs_error={max_error}"
    );
}

#[test]
#[ignore = "real layer: scalar vs grouped GPU"]
fn grouped_real_layer() {
    use qwen_hybrid::layer::forward_layer_batch_gpu;
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let cfg = ModelConfig::load(&root).unwrap();
    let checkpoint = Checkpoint::open(&root).unwrap();
    let max: usize = std::env::var("TEST_ROWS")
        .unwrap_or("128".into())
        .parse()
        .unwrap();
    let inputs: Vec<Vec<f32>> = (0..max)
        .map(|i| {
            (0..2048)
                .map(|j| (((j * 17 + i * 13 + i * j) % 79) as f32 - 39.) / 41.)
                .collect()
        })
        .collect();
    for n in [8, 16, 32, 64, 128].into_iter().filter(|&n| n <= max) {
        let mut reference = None;
        for scalar in [true, false] {
            let mut gpu = GpuExpertExecutor::new(GpuExpertConfig {
                hidden: 2048,
                expert_width: 768,
                layers: 48,
                group_size: 64,
                max_experts: 8,
                cache_slots: 160,
                cache_policy: CachePolicy::Lru,
                copy_order: CopyOrder::Upfront,
            })
            .unwrap();
            let mut kv = LayerKvCache::default();
            let start = Instant::now();
            let outputs = if scalar {
                (0..n)
                    .map(|i| {
                        forward_layer_with_gpu(
                            &checkpoint,
                            &cfg,
                            0,
                            i,
                            &inputs[i],
                            &mut kv,
                            &mut gpu,
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>()
            } else {
                forward_layer_batch_gpu(
                    &checkpoint,
                    &cfg,
                    0,
                    0,
                    &inputs[..n],
                    &mut kv,
                    &mut gpu,
                    None,
                )
                .unwrap()
            };
            let elapsed = start.elapsed().as_secs_f64();
            let stats = gpu.stats();
            let unique = outputs
                .iter()
                .flat_map(|o| o.routes.iter().map(|r| r.0))
                .collect::<std::collections::HashSet<_>>()
                .len();
            eprintln!("layer rows={n} scalar={scalar} seconds={elapsed:.4} rows_s={:.2} unique={unique} ws={:?} stats={stats:?}",n as f64/elapsed,qwen_hybrid::profile::process_peak_working_set_bytes());
            let data = (
                outputs
                    .into_iter()
                    .map(|o| (o.routes, o.hidden))
                    .collect::<Vec<_>>(),
                kv,
            );
            if let Some(expected) = reference.take() {
                assert!(data == expected, "layer output/route/KV mismatch at {n}");
                assert_eq!(stats.cache_misses, unique as u64);
                assert!(stats.dispatches < (n * 8 * 4) as u64);
            } else {
                reference = Some(data);
            }
        }
    }
}

#[test]
fn gpu_full_layer_matches_cpu_layer() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let config = ModelConfig::load(&root).unwrap();
    let checkpoint = Checkpoint::open(&root).unwrap();
    let mut executor = match GpuExpertExecutor::new(GpuExpertConfig {
        hidden: config.hidden as usize,
        layers: config.layers as usize,
        expert_width: config.expert_width as usize,
        group_size: config.expert_group_size as usize,
        max_experts: config.top_k as usize,
        cache_slots: 16,
        cache_policy: CachePolicy::Lru,
        copy_order: CopyOrder::Upfront,
    }) {
        Ok(executor) => executor,
        Err(e) => {
            eprintln!("skipped: no usable Vulkan device ({e})");
            return;
        }
    };
    let input = (0..config.hidden as usize)
        .map(|index| ((index % 19) as i32 - 9) as f32 / 11.0)
        .collect::<Vec<_>>();
    let mut cpu_cache = LayerKvCache::default();
    let cpu_start = Instant::now();
    let cpu = forward_layer(&checkpoint, &config, 0, 0, &input, &mut cpu_cache).unwrap();
    let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1e3;
    let mut gpu_cache = LayerKvCache::default();
    let gpu_start = Instant::now();
    let gpu = forward_layer_with_gpu(
        &checkpoint,
        &config,
        0,
        0,
        &input,
        &mut gpu_cache,
        &mut executor,
    )
    .unwrap();
    let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1e3;
    assert!(gpu.expert_gpu);
    assert!(!cpu.expert_gpu);
    assert_eq!(
        gpu.routes.iter().map(|r| r.0).collect::<Vec<_>>(),
        cpu.routes.iter().map(|r| r.0).collect::<Vec<_>>(),
        "GPU expert routing must match CPU routing exactly"
    );
    let max_error = gpu
        .hidden
        .iter()
        .zip(&cpu.hidden)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "full_layer_gpu cpu_ms={cpu_ms:.3} gpu_ms={gpu_ms:.3} cpu_expert_ms={:.3} gpu_expert_ms={:.3} max_abs_error={max_error:.3e} stats={:?}",
        cpu.expert_ms,
        gpu.expert_ms,
        executor.stats()
    );
    assert!(
        max_error <= 0.002,
        "full-layer GPU max_abs_error={max_error}"
    );
    assert_eq!(gpu_cache.keys(), cpu_cache.keys());
    assert_eq!(gpu_cache.values(), cpu_cache.values());
}

#[test]
#[ignore = "real checkpoint complete expert FFN GPU-vs-CPU benchmark; run explicitly in release"]
fn gpu_expert_ffn_matches_and_benchmarks_real_expert() {
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let checkpoint = Checkpoint::open(&root).unwrap();
    let weight_name = "model.layers.0.mlp.experts.0.merged_weight";
    let scale_name = "model.layers.0.mlp.experts.0.qs";
    let mut packed = vec![0; checkpoint.tensor(weight_name).unwrap().nbytes as usize];
    let mut raw_scales = vec![0; checkpoint.tensor(scale_name).unwrap().nbytes as usize];
    checkpoint.read_tensor(weight_name, &mut packed).unwrap();
    checkpoint.read_tensor(scale_name, &mut raw_scales).unwrap();
    let (chunks, _) = raw_scales.as_chunks::<4>();
    let scales: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let input: Vec<f32> = (0..2048).map(|i| (i % 23 - 11) as f32 / 17.0).collect();

    let cpu_start = Instant::now();
    let cpu_out = expert_ffn(&input, &packed, &scales, 768, 64).unwrap();
    let cpu_once_ms = cpu_start.elapsed().as_secs_f64() * 1e3;

    let mut executor = GpuExpertExecutor::new(GpuExpertConfig {
        hidden: 2048,
        expert_width: 768,
        layers: 48,
        group_size: 64,
        max_experts: 8,
        cache_slots: 64,
        cache_policy: CachePolicy::Lru,
        copy_order: CopyOrder::Upfront,
    })
    .unwrap();
    let (gpu_out, timing) = executor
        .forward_expert_ffn(&input, &packed, &scales)
        .unwrap();
    // Second run measures the persistent-buffer path without first-touch costs.
    let (gpu_out2, timing2) = executor
        .forward_expert_ffn(&input, &packed, &scales)
        .unwrap();
    let max_error = gpu_out2
        .iter()
        .zip(&cpu_out)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "real_expert_ffn cpu_once_ms={cpu_once_ms:.3} gpu_first={timing:?} gpu_second={timing2:?} max_abs_error={max_error:.3e} stats={:?}",
        executor.stats()
    );
    assert_eq!(gpu_out, gpu_out2);
    assert!(
        max_error < 0.001,
        "GPU expert FFN diverges from CPU: {max_error}"
    );
    assert!(executor.allocated_bytes() <= MAX_VRAM_BYTES);
}

#[test]
fn gpu_dense_f16_matvec_matches_cpu_on_synthetic_matrix() {
    let mut executor = match GpuDenseExecutor::new(GpuDenseConfig {
        max_input: 256,
        max_output: 64,
        max_batch: 1,
        max_weight_bytes: 64 * 256 * 2,
    }) {
        Ok(executor) => executor,
        Err(e) => {
            eprintln!("skipped: no usable Vulkan device ({e})");
            return;
        }
    };
    let input: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
    let mut weights = vec![0u8; 64 * 256 * 2];
    for (i, chunk) in weights.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let bits: u16 = 0x3400 + ((i * 7) % 1024) as u16;
        chunk.copy_from_slice(&bits.to_le_bytes());
    }
    let expected = f16_matvec(&input, &weights, 64).unwrap();
    let (actual, timing) = executor.run_f16_matvec(&input, &weights, 64).unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!("gpu_dense_synthetic timing={timing:?} max_abs_error={max_error:.3e}");
    assert!(timing.gpu_ms.is_some_and(|ms| ms >= 0.0));
    assert!(max_error < 0.001, "GPU dense F16 diverges: {max_error}");
}

#[test]
#[ignore = "real checkpoint dense projection + LM head GPU-vs-CPU benchmark; run explicitly in release"]
fn gpu_dense_matches_and_benchmarks_real_projections() {
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let checkpoint = Checkpoint::open(&root).unwrap();
    let mut executor = GpuDenseExecutor::new(GpuDenseConfig {
        max_input: 4096,
        max_output: 8192,
        max_batch: 256,
        max_weight_bytes: 8192 * 2048 * 2,
    })
    .unwrap();
    eprintln!("gpu_dense_device={:?}", executor.device_info());

    let cases: [(&str, usize, usize); 4] = [
        ("model.layers.0.self_attn.q_proj.weight", 2048, 4096),
        ("model.layers.0.self_attn.k_proj.weight", 2048, 512),
        ("model.layers.0.self_attn.o_proj.weight", 4096, 2048),
        ("model.layers.0.mlp.gate.weight", 2048, 128),
    ];
    for (name, in_w, out_w) in cases {
        let input: Vec<f32> = (0..in_w).map(|i| ((i % 23) as f32 - 11.0) / 17.0).collect();
        let mut cpu_out = Vec::new();
        let mut cpu_ms = f64::INFINITY;
        for _ in 0..3 {
            let cpu_start = Instant::now();
            cpu_out = checkpoint
                .with_tensor_bytes(name, |w| f16_matvec(&input, w, out_w))
                .unwrap()
                .unwrap();
            cpu_ms = cpu_ms.min(cpu_start.elapsed().as_secs_f64() * 1e3);
        }
        let (gpu_out, timing) = checkpoint
            .with_tensor_bytes(name, |w| executor.run_f16_matvec(&input, w, out_w))
            .unwrap()
            .unwrap();
        let (gpu_out2, timing2) = checkpoint
            .with_tensor_bytes(name, |w| executor.run_f16_matvec(&input, w, out_w))
            .unwrap()
            .unwrap();
        assert_eq!(gpu_out, gpu_out2);
        let max_error = gpu_out2
            .iter()
            .zip(&cpu_out)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "dense_case {name} cpu_ms={cpu_ms:.3} gpu_first={timing:?} gpu_second={timing2:?} max_abs_error={max_error:.3e}"
        );
        assert!(max_error < 0.01, "{name}: {max_error}");
    }

    // LM head: full 151936 x 2048 in 8192-row chunks vs CPU.
    let lm_input: Vec<f32> = (0..2048).map(|i| ((i % 23) as f32 - 11.0) / 17.0).collect();
    let vocab = 151_936usize;
    let mut cpu_out = Vec::new();
    let mut cpu_ms = f64::INFINITY;
    for _ in 0..3 {
        let cpu_start = Instant::now();
        cpu_out = checkpoint
            .with_tensor_bytes("lm_head.weight", |w| f16_matvec(&lm_input, w, vocab))
            .unwrap()
            .unwrap();
        cpu_ms = cpu_ms.min(cpu_start.elapsed().as_secs_f64() * 1e3);
    }
    let (gpu_out, timing) = checkpoint
        .with_tensor_bytes("lm_head.weight", |w| {
            executor.run_f16_matvec_chunked(&lm_input, w, vocab, 8192)
        })
        .unwrap()
        .unwrap();
    let max_error = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "lm_head_case cpu_ms={cpu_ms:.3} gpu_chunked={timing:?} max_abs_error={max_error:.3e} stats={:?}",
        executor.stats()
    );
    assert!(max_error < 0.01, "lm_head: {max_error}");
    assert!(executor.allocated_bytes() <= MAX_VRAM_BYTES);
}
