#[cfg(test)]
use crate::attention::gqa_attention;
use crate::attention::{apply_rope, route_topk};
use crate::checkpoint::Checkpoint;
use crate::gpu::{GpuDenseExecutor, GpuExpertExecutor};
use crate::kernels::{decode_f16, expert_ffn, f16_gemm_batch, f16_matvec, int8_matvec, rms_norm};
use crate::model::ModelConfig;
use crate::profile::{span, Category};
use crate::quantize::DenseQuantCache;
use crate::safetensors::{DType, TensorInfo};

#[test]
fn paged_kv_preserves_prefix_and_isolates_branches() {
    let mut cache = LayerKvCache::paged();
    let mut k = vec![];
    let mut v = vec![];
    for i in 0..513 {
        k.extend([i as f32 * 0.01, -1.]);
        v.extend([1., i as f32]);
    }
    cache.keys = k.clone();
    cache.values = v.clone();
    cache.next_position = 513;
    cache
        .pages
        .spill(&mut cache.keys, &mut cache.values, 2)
        .unwrap();
    let q = [0.2, 0.3, -0.7, 0.2];
    assert!(
        cache.keys.len() <= 512 * 2,
        "KV should spill complete pages"
    );
    assert_eq!(cache.next_position(), 513);
    let mut fork = cache.clone();
    fork.truncate(123);
    assert_eq!(fork.next_position(), 123);
    assert_eq!(cache.next_position(), 513);
    assert_eq!(
        cache
            .pages
            .context(&q, &cache.keys, &cache.values, 1, 2)
            .unwrap(),
        gqa_attention(&q, &k, &v, 1, 2).unwrap().context
    );
    assert_eq!(
        fork.pages.context(&q, &[2., 3.], &[4., 5.], 1, 2).unwrap(),
        gqa_attention(
            &q,
            &[&k[..246], &[2., 3.]].concat(),
            &[&v[..246], &[4., 5.]].concat(),
            1,
            2
        )
        .unwrap()
        .context
    );
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerKvCache {
    pages: crate::pages::Pages,
    keys: Vec<f32>,
    values: Vec<f32>,
    next_position: usize,
}

impl LayerKvCache {
    pub(crate) fn paged() -> Self {
        let mut cache = Self::default();
        cache.pages.enabled = true;
        cache
    }

    fn commit(&mut self, width: usize, rows: usize) -> Result<(), String> {
        let _timer = span(Category::Kv);
        if let Err(e) = self.pages.spill(&mut self.keys, &mut self.values, width) {
            self.pages.truncate(self.next_position);
            let keep = (self.next_position - self.pages.rows) * width;
            self.keys.truncate(keep);
            self.values.truncate(keep);
            return Err(format!("KV spill: {e}"));
        }
        self.next_position += rows;
        Ok(())
    }
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn next_position(&self) -> usize {
        self.next_position
    }

    pub(crate) fn snapshot(&self, width: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (mut keys, mut values) = self.pages.materialize(width)?;
        keys.extend_from_slice(&self.keys);
        values.extend_from_slice(&self.values);
        Ok((keys, values))
    }

    pub(crate) fn restore(
        &mut self,
        width: usize,
        position: usize,
        mut keys: Vec<f32>,
        mut values: Vec<f32>,
    ) -> Result<(), String> {
        if keys.len() != values.len() || keys.len() != position * width {
            return Err("persistent KV dimensions do not match the model".into());
        }
        self.pages.reset();
        self.keys.clear();
        self.values.clear();
        self.next_position = 0;
        self.pages
            .spill(&mut keys, &mut values, width)
            .map_err(|e| format!("restore KV page: {e}"))?;
        self.keys = keys;
        self.values = values;
        self.next_position = position;
        Ok(())
    }

    pub(crate) fn begin_restore(&mut self) {
        self.pages.reset();
        self.keys.clear();
        self.values.clear();
        self.next_position = 0;
    }

    pub(crate) fn append_restore_page(
        &mut self,
        width: usize,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
    ) -> Result<(), String> {
        if keys.len() != values.len() || !keys.len().is_multiple_of(width) {
            return Err("invalid KV restore page dimensions".into());
        }
        self.pages
            .spill(keys, values, width)
            .map_err(|e| format!("restore KV page: {e}"))?;
        self.keys.append(keys);
        self.values.append(values);
        Ok(())
    }

    pub(crate) fn finish_restore(&mut self, width: usize, position: usize) -> Result<(), String> {
        if self.pages.rows * width + self.keys.len() != position * width
            || self.keys.len() != self.values.len()
        {
            return Err(format!(
                "incomplete KV restore: paged_rows={} tail_keys={} tail_values={} width={} position={}",
                self.pages.rows, self.keys.len(), self.values.len(), width, position
            ));
        }
        self.next_position = position;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, next_position: usize) {
        if self.next_position == 0 {
            return;
        }
        let row_width = self.keys.len() / (self.next_position - self.pages.rows).max(1);
        self.pages.truncate(next_position);
        let keep = row_width * (next_position.min(self.next_position) - self.pages.rows);
        self.keys.truncate(keep);
        self.values.truncate(keep);
        self.next_position = next_position.min(self.next_position);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerOutput {
    pub hidden: Vec<f32>,
    pub routes: Vec<(usize, f32)>,
    pub expert_ms: f64,
    pub expert_gpu: bool,
}

pub fn forward_layer(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    position: usize,
    input: &[f32],
    cache: &mut LayerKvCache,
) -> Result<LayerOutput, String> {
    forward_layer_impl(
        checkpoint, config, layer, position, input, cache, None, None,
    )
}

pub fn forward_layer_with_quant(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    position: usize,
    input: &[f32],
    cache: &mut LayerKvCache,
    quant: &DenseQuantCache,
) -> Result<LayerOutput, String> {
    forward_layer_impl(
        checkpoint,
        config,
        layer,
        position,
        input,
        cache,
        None,
        Some(quant),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_layer_full(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    position: usize,
    input: &[f32],
    cache: &mut LayerKvCache,
    gpu: Option<&mut GpuExpertExecutor>,
    quant: Option<&DenseQuantCache>,
) -> Result<LayerOutput, String> {
    forward_layer_impl(
        checkpoint, config, layer, position, input, cache, gpu, quant,
    )
}

pub fn forward_layer_with_gpu(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    position: usize,
    input: &[f32],
    cache: &mut LayerKvCache,
    gpu: &mut GpuExpertExecutor,
) -> Result<LayerOutput, String> {
    forward_layer_impl(
        checkpoint,
        config,
        layer,
        position,
        input,
        cache,
        Some(gpu),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_impl(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    position: usize,
    input: &[f32],
    cache: &mut LayerKvCache,
    gpu: Option<&mut GpuExpertExecutor>,
    quant: Option<&DenseQuantCache>,
) -> Result<LayerOutput, String> {
    if layer >= config.layers as usize
        || input.len() != config.hidden as usize
        || position >= config.max_positions as usize
        || cache.next_position != position
    {
        return Err("invalid layer input, position, or cache cursor".into());
    }
    let hidden = config.hidden as usize;
    let head_dim = config.head_dim as usize;
    let query_heads = config.query_heads as usize;
    let kv_heads = config.kv_heads as usize;
    let query_width = query_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "query width overflows".to_string())?;
    let kv_width = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "KV width overflows".to_string())?;
    let expected_cache = cache
        .next_position
        .saturating_sub(cache.pages.rows)
        .checked_mul(kv_width)
        .ok_or_else(|| "KV cache size overflows".to_string())?;
    if cache.keys.len() != expected_cache || cache.values.len() != expected_cache {
        return Err("KV cache length does not match its position cursor".into());
    }

    let prefix = format!("model.layers.{layer}");
    let input_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.input_layernorm.weight"),
        hidden,
    )?;
    let normalized = rms_norm(input, &input_norm, config.rms_epsilon as f32)?;
    let qkv_timer = span(Category::Qkv);
    let (q_projection, k_projection, v_projection) = if let Some(cache) = quant {
        let lq = &cache.layers[layer];
        (
            int8_matvec(&normalized, &lq.q.data, &lq.q.scales, query_width)?,
            int8_matvec(&normalized, &lq.k.data, &lq.k.scales, kv_width)?,
            int8_matvec(&normalized, &lq.v.data, &lq.v.scales, kv_width)?,
        )
    } else {
        let q_projection = with_f16_matrix(
            checkpoint,
            &format!("{prefix}.self_attn.q_proj.weight"),
            query_width,
            hidden,
            |w| f16_matvec(&normalized, w, query_width),
        )?;
        let k_projection = with_f16_matrix(
            checkpoint,
            &format!("{prefix}.self_attn.k_proj.weight"),
            kv_width,
            hidden,
            |w| f16_matvec(&normalized, w, kv_width),
        )?;
        let v_projection = with_f16_matrix(
            checkpoint,
            &format!("{prefix}.self_attn.v_proj.weight"),
            kv_width,
            hidden,
            |w| f16_matvec(&normalized, w, kv_width),
        )?;
        (q_projection, k_projection, v_projection)
    };
    drop(qkv_timer);
    let q_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.self_attn.q_norm.weight"),
        head_dim,
    )?;
    let k_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.self_attn.k_norm.weight"),
        head_dim,
    )?;

    let mut query = Vec::with_capacity(query_width);
    for head in 0..query_heads {
        let start = head * head_dim;
        let mut row = rms_norm(
            &q_projection[start..start + head_dim],
            &q_norm,
            config.rms_epsilon as f32,
        )?;
        apply_rope(
            &mut row,
            position,
            config.rotary_dim as usize,
            config.rope_theta as f32,
        )?;
        query.extend(row);
    }
    let mut key = Vec::with_capacity(kv_width);
    for head in 0..kv_heads {
        let start = head * head_dim;
        let mut row = rms_norm(
            &k_projection[start..start + head_dim],
            &k_norm,
            config.rms_epsilon as f32,
        )?;
        apply_rope(
            &mut row,
            position,
            config.rotary_dim as usize,
            config.rope_theta as f32,
        )?;
        key.extend(row);
    }

    let kv_timer = span(Category::Kv);
    cache.keys.extend_from_slice(&key);
    cache.values.extend_from_slice(&v_projection);
    drop(kv_timer);
    let attention = cache
        .pages
        .context(&query, &cache.keys, &cache.values, kv_heads, head_dim);
    cache.keys.truncate(expected_cache);
    cache.values.truncate(expected_cache);
    let context = attention?;
    let attention_branch = if let Some(cache) = quant {
        let lq = &cache.layers[layer];
        int8_matvec(&context, &lq.o.data, &lq.o.scales, hidden)?
    } else {
        with_f16_matrix(
            checkpoint,
            &format!("{prefix}.self_attn.o_proj.weight"),
            hidden,
            query_width,
            |w| f16_matvec(&context, w, hidden),
        )?
    };
    let attention_residual = input
        .iter()
        .zip(attention_branch)
        .map(|(residual, branch)| residual + branch)
        .collect::<Vec<_>>();

    let post_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.post_attention_layernorm.weight"),
        hidden,
    )?;
    let post_attention = rms_norm(&attention_residual, &post_norm, config.rms_epsilon as f32)?;
    let router_timer = span(Category::Router);
    let router_logits = if let Some(cache) = quant {
        let lq = &cache.layers[layer];
        int8_matvec(
            &post_attention,
            &lq.router.data,
            &lq.router.scales,
            config.experts as usize,
        )?
    } else {
        with_f16_matrix(
            checkpoint,
            &format!("{prefix}.mlp.gate.weight"),
            config.experts as usize,
            hidden,
            |w| f16_matvec(&post_attention, w, config.experts as usize),
        )?
    };
    drop(router_timer);
    let routes = crate::profile::measure(Category::Selection, || {
        route_topk(&router_logits, config.top_k as usize)
    })?;
    let mut moe_branch = vec![0.0; hidden];
    let weight_bytes = config
        .expert_width
        .checked_mul(config.hidden)
        .and_then(|size| size.checked_mul(3))
        .filter(|size| size.is_multiple_of(2))
        .map(|size| size / 2)
        .ok_or_else(|| "expert weight size overflows".to_string())?;
    let scale_count = config
        .expert_width
        .checked_mul(config.hidden / config.expert_group_size)
        .and_then(|size| size.checked_mul(2))
        .and_then(|size| {
            config
                .hidden
                .checked_mul(config.expert_width / config.expert_group_size)
                .and_then(|down| size.checked_add(down))
        })
        .ok_or_else(|| "expert scale count overflows".to_string())?;
    let expert_start = std::time::Instant::now();
    let expert_gpu = gpu.is_some();
    if let Some(gpu) = gpu {
        let read_timer = span(Category::ExpertRead);
        let mut pool = std::mem::take(&mut gpu.read_pool);
        pool.resize_with(routes.len(), Default::default);
        let resident: Vec<_> = routes
            .iter()
            .map(|r| gpu.resident((layer as u16, r.0 as u16)))
            .collect();
        let fill = |(i, buffers): (usize, &mut (Vec<u8>, Vec<f32>))| -> Result<(), String> {
            if resident[i] {
                buffers.0.clear();
                buffers.1.clear();
                return Ok(());
            }
            read_expert(
                checkpoint,
                &format!("{prefix}.mlp.experts.{}", routes[i].0),
                weight_bytes,
                scale_count,
                buffers,
            )
        };
        if checkpoint.overlapped() {
            use rayon::prelude::*;
            pool.par_iter_mut().enumerate().try_for_each(fill)?;
            for hit in &resident {
                if !hit {
                    crate::profile::record_checkpoint_io(
                        0,
                        weight_bytes + 4 * scale_count,
                        0,
                        std::time::Duration::ZERO,
                    );
                }
            }
        } else {
            pool.iter_mut().enumerate().try_for_each(fill)?;
        }
        drop(read_timer);
        let packed_refs: Vec<&[u8]> = pool.iter().map(|p| p.0.as_slice()).collect();
        let scale_refs: Vec<&[f32]> = pool.iter().map(|s| s.1.as_slice()).collect();
        let route_weights: Vec<f32> = routes.iter().map(|route| route.1).collect();
        let expert_keys: Vec<(u16, u16)> = routes
            .iter()
            .map(|route| (layer as u16, route.0 as u16))
            .collect();
        moe_branch = gpu
            .forward_batch_with_keys(
                &post_attention,
                &packed_refs,
                &scale_refs,
                &route_weights,
                &expert_keys,
            )?
            .0;
        gpu.read_pool = pool;
    } else {
        for &(expert, route_weight) in &routes {
            let expert_prefix = format!("{prefix}.mlp.experts.{expert}");
            let packed = copy_tensor(
                checkpoint,
                &format!("{expert_prefix}.merged_weight"),
                DType::U8,
                &[weight_bytes],
            )?;
            let scales = decode_scales(checkpoint, &format!("{expert_prefix}.qs"), scale_count)?;
            let expert_output = expert_ffn(
                &post_attention,
                &packed,
                &scales,
                config.expert_width as usize,
                config.expert_group_size as usize,
            )?;
            for (sum, value) in moe_branch.iter_mut().zip(expert_output) {
                *sum += route_weight * value;
            }
        }
    }
    let expert_ms = expert_start.elapsed().as_secs_f64() * 1e3;
    crate::profile::add_duration(Category::Experts, expert_start.elapsed());
    let hidden_output = attention_residual
        .iter()
        .zip(moe_branch)
        .map(|(residual, branch)| residual + branch)
        .collect();

    cache.keys.extend_from_slice(&key);
    cache.values.extend_from_slice(&v_projection);
    cache.commit(kv_width, 1)?;
    Ok(LayerOutput {
        hidden: hidden_output,
        routes,
        expert_ms,
        expert_gpu,
    })
}

/// Batched verification forward for speculative decoding: processes a block
/// of tokens through one layer, reading each dense weight matrix once for
/// the whole block. Per-token arithmetic matches `forward_layer` (same
/// per-row summation order); attention for position i uses the pre-block KV
/// cache plus earlier block positions. On success the block K/V rows are
/// appended to `cache`; on error the cache is left untouched by this layer.
pub fn forward_layer_batch(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    start_position: usize,
    inputs: &[Vec<f32>],
    cache: &mut LayerKvCache,
) -> Result<Vec<LayerOutput>, String> {
    forward_layer_batch_impl(
        checkpoint,
        config,
        layer,
        start_position,
        inputs,
        cache,
        None,
        None,
    )
}

pub fn forward_layer_batch_gpu(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    start_position: usize,
    inputs: &[Vec<f32>],
    cache: &mut LayerKvCache,
    gpu: &mut GpuExpertExecutor,
    dense_gpu: Option<&mut GpuDenseExecutor>,
) -> Result<Vec<LayerOutput>, String> {
    forward_layer_batch_impl(
        checkpoint,
        config,
        layer,
        start_position,
        inputs,
        cache,
        Some(gpu),
        dense_gpu,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_batch_impl(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
    layer: usize,
    start_position: usize,
    inputs: &[Vec<f32>],
    cache: &mut LayerKvCache,
    gpu: Option<&mut GpuExpertExecutor>,
    mut dense_gpu: Option<&mut GpuDenseExecutor>,
) -> Result<Vec<LayerOutput>, String> {
    let hidden = config.hidden as usize;
    let batch = inputs.len();
    if layer >= config.layers as usize
        || batch == 0
        || inputs.iter().any(|input| input.len() != hidden)
        || start_position >= config.max_positions as usize
        || start_position + batch > config.max_positions as usize
        || cache.next_position != start_position
    {
        return Err("invalid batched layer input, position, or cache cursor".into());
    }
    let head_dim = config.head_dim as usize;
    let query_heads = config.query_heads as usize;
    let kv_heads = config.kv_heads as usize;
    let query_width = query_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let prefix = format!("model.layers.{layer}");
    let epsilon = config.rms_epsilon as f32;
    let project = |inputs: &[&[f32]],
                   weights: &[u8],
                   width: usize,
                   dense_gpu: &mut Option<&mut GpuDenseExecutor>|
     -> Result<Vec<Vec<f32>>, String> {
        if let Some(dense) = dense_gpu.as_deref_mut() {
            let (output, timing) = dense.run_f16_gemm(inputs, weights, width)?;
            crate::profile::add_duration(
                crate::profile::Category::VulkanHost,
                std::time::Duration::from_secs_f64(timing.host_ms / 1000.0),
            );
            Ok(output)
        } else {
            f16_gemm_batch(inputs, weights, width)
        }
    };

    let input_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.input_layernorm.weight"),
        hidden,
    )?;
    let normalized: Vec<Vec<f32>> = inputs
        .iter()
        .map(|input| rms_norm(input, &input_norm, epsilon))
        .collect::<Result<Vec<_>, _>>()?;
    let norm_refs: Vec<&[f32]> = normalized.iter().map(|v| v.as_slice()).collect();
    let qkv_timer = span(Category::Qkv);
    let q_projections = with_f16_matrix(
        checkpoint,
        &format!("{prefix}.self_attn.q_proj.weight"),
        query_width,
        hidden,
        |w| project(&norm_refs, w, query_width, &mut dense_gpu),
    )?;
    let k_projections = with_f16_matrix(
        checkpoint,
        &format!("{prefix}.self_attn.k_proj.weight"),
        kv_width,
        hidden,
        |w| project(&norm_refs, w, kv_width, &mut dense_gpu),
    )?;
    let v_projections = with_f16_matrix(
        checkpoint,
        &format!("{prefix}.self_attn.v_proj.weight"),
        kv_width,
        hidden,
        |w| project(&norm_refs, w, kv_width, &mut dense_gpu),
    )?;

    drop(qkv_timer);
    let q_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.self_attn.q_norm.weight"),
        head_dim,
    )?;
    let k_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.self_attn.k_norm.weight"),
        head_dim,
    )?;
    let mut queries: Vec<Vec<f32>> = Vec::with_capacity(batch);
    let mut keys_block: Vec<Vec<f32>> = Vec::with_capacity(batch);
    for b in 0..batch {
        let position = start_position + b;
        let mut query = Vec::with_capacity(query_width);
        for head in 0..query_heads {
            let start = head * head_dim;
            let mut row = rms_norm(&q_projections[b][start..start + head_dim], &q_norm, epsilon)?;
            apply_rope(
                &mut row,
                position,
                config.rotary_dim as usize,
                config.rope_theta as f32,
            )?;
            query.extend(row);
        }
        queries.push(query);
        let mut key = Vec::with_capacity(kv_width);
        for head in 0..kv_heads {
            let start = head * head_dim;
            let mut row = rms_norm(&k_projections[b][start..start + head_dim], &k_norm, epsilon)?;
            apply_rope(
                &mut row,
                position,
                config.rotary_dim as usize,
                config.rope_theta as f32,
            )?;
            key.extend(row);
        }
        keys_block.push(key);
    }

    let mut combined_keys = cache.keys.clone();
    for key in &keys_block {
        combined_keys.extend_from_slice(key);
    }
    let mut combined_values = cache.values.clone();
    for value in &v_projections {
        combined_values.extend_from_slice(value);
    }
    let mode = std::env::var("QWEN_TILED_ATTENTION").unwrap_or_else(|_| {
        if std::env::var("QWEN_PREFILL_BACKEND").as_deref() == Ok("v3") {
            "ordered".into()
        } else {
            String::new()
        }
    });
    let contexts = if cache.pages.rows > 0 && matches!(mode.as_str(), "ordered" | "online") {
        cache.pages.batch_context(
            &queries,
            &combined_keys,
            &combined_values,
            kv_heads,
            head_dim,
            mode == "online",
        )?
    } else {
        let mut contexts: Vec<Vec<f32>> = Vec::with_capacity(batch);
        for (b, query) in queries.iter().enumerate() {
            let seq_len = (start_position - cache.pages.rows + b + 1) * kv_width;
            let attention = cache.pages.context(
                query,
                &combined_keys[..seq_len],
                &combined_values[..seq_len],
                kv_heads,
                head_dim,
            )?;
            contexts.push(attention);
        }
        contexts
    };
    let ctx_refs: Vec<&[f32]> = contexts.iter().map(|v| v.as_slice()).collect();
    let attention_branches = with_f16_matrix(
        checkpoint,
        &format!("{prefix}.self_attn.o_proj.weight"),
        hidden,
        query_width,
        |w| project(&ctx_refs, w, hidden, &mut dense_gpu),
    )?;
    let attention_residuals: Vec<Vec<f32>> = inputs
        .iter()
        .zip(&attention_branches)
        .map(|(input, branch)| {
            input
                .iter()
                .zip(branch)
                .map(|(residual, value)| residual + value)
                .collect()
        })
        .collect();

    let post_norm = read_f16_vector(
        checkpoint,
        &format!("{prefix}.post_attention_layernorm.weight"),
        hidden,
    )?;
    let post_attention: Vec<Vec<f32>> = attention_residuals
        .iter()
        .map(|residual| rms_norm(residual, &post_norm, epsilon))
        .collect::<Result<Vec<_>, _>>()?;
    let post_refs: Vec<&[f32]> = post_attention.iter().map(|v| v.as_slice()).collect();
    let router_timer = span(Category::Router);
    let router_logits = with_f16_matrix(
        checkpoint,
        &format!("{prefix}.mlp.gate.weight"),
        config.experts as usize,
        hidden,
        |w| project(&post_refs, w, config.experts as usize, &mut dense_gpu),
    )?;
    drop(router_timer);
    let selection = span(Category::Selection);
    let routes: Vec<Vec<(usize, f32)>> = router_logits
        .iter()
        .map(|logits| route_topk(logits, config.top_k as usize))
        .collect::<Result<Vec<_>, _>>()?;
    drop(selection);

    let weight_bytes = config
        .expert_width
        .checked_mul(config.hidden)
        .and_then(|size| size.checked_mul(3))
        .filter(|size| size.is_multiple_of(2))
        .map(|size| size / 2)
        .ok_or_else(|| "expert weight size overflows".to_string())?;
    let scale_count = config
        .expert_width
        .checked_mul(config.hidden / config.expert_group_size)
        .and_then(|size| size.checked_mul(2))
        .and_then(|size| {
            config
                .hidden
                .checked_mul(config.expert_width / config.expert_group_size)
                .and_then(|down| size.checked_add(down))
        })
        .ok_or_else(|| "expert scale count overflows".to_string())?;

    let expert_start = std::time::Instant::now();
    let expert_gpu = gpu.is_some();
    let mut moe_branches = vec![vec![0.0f32; hidden]; batch];
    if let Some(gpu) = gpu {
        let k = config.top_k as usize;
        let mut buckets = vec![Vec::new(); config.experts as usize];
        for (b, row) in routes.iter().enumerate() {
            for (rank, &(expert, _)) in row.iter().enumerate() {
                buckets[expert].push((b, rank));
            }
        }
        let key = |e: usize| (layer as u16, e as u16);
        let (hits, misses): (Vec<_>, Vec<_>) = (0..buckets.len())
            .filter(|&e| !buckets[e].is_empty())
            .partition(|&e| gpu.resident(key(e)));
        let mut scatter = vec![0f32; batch * k * hidden];
        let mut input = Vec::with_capacity(gpu.row_capacity() * hidden);
        std::thread::scope(|scope| -> Result<(), String> {
            // Parallel overlapped readers (queue depth > 1 saturates NVMe;
            // a single reader thread is latency-bound). Bounded channel
            // limits lookahead buffers. Consume all hits before inserting
            // misses, so the residency snapshot stays valid. Results may
            // arrive out of order; scatter handles any order.
            let io_threads = std::env::var("QWEN_IO_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 8)
                .min(misses.len().max(1));
            let (tx, rx) = std::sync::mpsc::sync_channel(io_threads);
            for tid in 0..io_threads {
                let tx = tx.clone();
                let misses_ref = &misses;
                let pfx = &prefix;
                scope.spawn(move || {
                    for (i, &e) in misses_ref.iter().enumerate() {
                        if i % io_threads != tid {
                            continue;
                        }
                        let started = std::time::Instant::now();
                        let name = format!("{pfx}.mlp.experts.{e}");
                        let mut buffers = Default::default();
                        let item =
                            read_expert(checkpoint, &name, weight_bytes, scale_count, &mut buffers)
                                .map(|_| {
                                    let (p, s) = buffers;
                                    (e, p, s, started.elapsed())
                                });
                        if tx.send(item).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for item in hits
                .into_iter()
                .map(|e| Ok((e, Vec::new(), Vec::new(), std::time::Duration::ZERO)))
                .chain(rx)
            {
                let (e, packed, scales, elapsed) = item?;
                if !packed.is_empty() {
                    crate::profile::add_duration(Category::ExpertRead, elapsed);
                    for n in [weight_bytes, 4 * scale_count] {
                        crate::profile::record_checkpoint_io(0, n, 0, std::time::Duration::ZERO);
                    }
                }
                for group in buckets[e].chunks(gpu.row_capacity()) {
                    input.clear();
                    for &(b, _) in group {
                        input.extend_from_slice(&post_attention[b]);
                    }
                    let (out, _) = gpu.forward_batch_with_keys(
                        &input,
                        &[&packed],
                        &[&scales],
                        &[1.],
                        &[key(e)],
                    )?;
                    for (&(b, rank), row) in group.iter().zip(out.chunks_exact(hidden)) {
                        let at = (b * k + rank) * hidden;
                        scatter[at..at + hidden].copy_from_slice(row);
                    }
                }
            }
            Ok(())
        })?;
        for (b, row) in routes.iter().enumerate() {
            for (rank, &(_, weight)) in row.iter().enumerate() {
                let at = (b * k + rank) * hidden;
                for (sum, &value) in moe_branches[b].iter_mut().zip(&scatter[at..at + hidden]) {
                    *sum += weight * value;
                }
            }
        }
    }
    for b in 0..batch {
        if expert_gpu {
            break;
        }
        for &(expert, route_weight) in &routes[b] {
            let expert_prefix = format!("{prefix}.mlp.experts.{expert}");
            let packed = copy_tensor(
                checkpoint,
                &format!("{expert_prefix}.merged_weight"),
                DType::U8,
                &[weight_bytes],
            )?;
            let scales = decode_scales(checkpoint, &format!("{expert_prefix}.qs"), scale_count)?;
            let expert_output = expert_ffn(
                &post_attention[b],
                &packed,
                &scales,
                config.expert_width as usize,
                config.expert_group_size as usize,
            )?;
            for (sum, value) in moe_branches[b].iter_mut().zip(expert_output) {
                *sum += route_weight * value;
            }
        }
    }
    let expert_ms_per_token = expert_start.elapsed().as_secs_f64() * 1e3 / batch as f64;
    crate::profile::add_duration(Category::Experts, expert_start.elapsed());

    let mut outputs: Vec<LayerOutput> = Vec::with_capacity(batch);
    for b in 0..batch {
        let hidden_output = attention_residuals[b]
            .iter()
            .zip(&moe_branches[b])
            .map(|(residual, branch)| residual + branch)
            .collect();
        outputs.push(LayerOutput {
            hidden: hidden_output,
            routes: routes[b].clone(),
            expert_ms: expert_ms_per_token,
            expert_gpu,
        });
    }

    for b in 0..batch {
        cache.keys.extend_from_slice(&keys_block[b]);
        cache.values.extend_from_slice(&v_projections[b]);
    }
    cache.commit(kv_width, batch)?;
    Ok(outputs)
}

fn read_expert(
    checkpoint: &Checkpoint,
    name: &str,
    packed: u64,
    scales: u64,
    buffers: &mut (Vec<u8>, Vec<f32>),
) -> Result<(), String> {
    let weight = format!("{name}.merged_weight");
    let qs = format!("{name}.qs");
    for (id, ty, n) in [(&weight, DType::U8, packed), (&qs, DType::F32, scales)] {
        if !checkpoint
            .tensor(id)
            .is_some_and(|info| info.dtype == ty && info.shape == [n])
        {
            return Err(format!("invalid expert tensor {id}"));
        }
    }
    buffers.0.resize(packed as usize, 0);
    buffers.1.resize(scales as usize, 0.);
    checkpoint.expert_bytes(&weight, &mut buffers.0)?;
    // f32 accepts every bit pattern; exclusive view, native little-endian on Windows.
    let raw = unsafe {
        std::slice::from_raw_parts_mut(buffers.1.as_mut_ptr().cast(), buffers.1.len() * 4)
    };
    checkpoint.expert_bytes(&qs, raw)?;
    #[cfg(target_endian = "big")]
    for x in &mut buffers.1 {
        *x = f32::from_bits(x.to_bits().swap_bytes());
    }
    Ok(())
}

fn read_f16_vector(checkpoint: &Checkpoint, name: &str, width: usize) -> Result<Vec<f32>, String> {
    let width = u64::try_from(width).map_err(|_| "tensor width exceeds u64".to_string())?;
    with_tensor(checkpoint, name, DType::F16, &[width], |bytes| {
        decode_f16(bytes)
    })
}

fn with_tensor<R>(
    checkpoint: &Checkpoint,
    name: &str,
    dtype: DType,
    shape: &[u64],
    f: impl FnOnce(&[u8]) -> Result<R, String>,
) -> Result<R, String> {
    let tensor: &TensorInfo = checkpoint
        .tensor(name)
        .ok_or_else(|| format!("checkpoint is missing tensor {name}"))?;
    if tensor.dtype != dtype || tensor.shape != shape {
        return Err(format!(
            "tensor {name} has {:?} {:?}, expected {dtype:?} {shape:?}",
            tensor.dtype, tensor.shape
        ));
    }
    checkpoint.with_tensor_bytes(name, f)?
}

fn with_f16_matrix<R>(
    checkpoint: &Checkpoint,
    name: &str,
    rows: usize,
    columns: usize,
    f: impl FnOnce(&[u8]) -> Result<R, String>,
) -> Result<R, String> {
    let rows = u64::try_from(rows).map_err(|_| "tensor row count exceeds u64".to_string())?;
    let columns =
        u64::try_from(columns).map_err(|_| "tensor column count exceeds u64".to_string())?;
    with_tensor(checkpoint, name, DType::F16, &[rows, columns], f)
}

/// Copy a tensor's payload into owned memory (used where two tensors are
/// needed together but window scopes cannot nest).
fn copy_tensor(
    checkpoint: &Checkpoint,
    name: &str,
    dtype: DType,
    shape: &[u64],
) -> Result<Vec<u8>, String> {
    with_tensor(checkpoint, name, dtype, shape, |bytes| Ok(bytes.to_vec()))
}

fn decode_scales(
    checkpoint: &Checkpoint,
    name: &str,
    scale_count: u64,
) -> Result<Vec<f32>, String> {
    with_tensor(checkpoint, name, DType::F32, &[scale_count], |bytes| {
        decode_f32(bytes)
    })
}

fn decode_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("F32 byte length must be divisible by four".into());
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}
