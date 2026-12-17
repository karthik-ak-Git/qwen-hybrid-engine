use crate::chat::render_chat;
use crate::checkpoint::Checkpoint;
use crate::gpu::{
    GpuDenseConfig, GpuDenseExecutor, GpuDeviceInfo, GpuExpertConfig, GpuExpertExecutor,
    GpuExpertStats,
};
use crate::kernels::{decode_f16, f16_gemm_batch, f16_matvec, int8_matvec, rms_norm};
use crate::layer::{
    forward_layer, forward_layer_batch, forward_layer_batch_gpu, forward_layer_full,
    forward_layer_with_gpu, forward_layer_with_quant, LayerKvCache,
};
use crate::model::ModelConfig;
use crate::persistent_cache::{CachedPrefix, PrefixCache};
use crate::quantize::{build_dense_quant_cache, DenseQuantCache};
use crate::safetensors::{DType, TensorInfo};
use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertBackend {
    #[default]
    Cpu,
    GpuForce,
    GpuAuto,
}

/// Cost-aware dispatch decision from measured per-layer expert timings.
/// GPU is used only when its measured EWMA latency is at least 10% below
/// the CPU EWMA; in Auto mode with only a CPU measurement available, one
/// GPU batch is probed to obtain the GPU measurement.
pub fn gpu_should_use(
    backend: ExpertBackend,
    cpu_ewma_ms: Option<f64>,
    gpu_ewma_ms: Option<f64>,
) -> bool {
    match backend {
        ExpertBackend::Cpu => false,
        ExpertBackend::GpuForce => true,
        ExpertBackend::GpuAuto => match (cpu_ewma_ms, gpu_ewma_ms) {
            (Some(cpu), Some(gpu)) => gpu < cpu * 0.9,
            (Some(_), None) => true,
            _ => false,
        },
    }
}

#[derive(Default, Clone, Copy)]
pub struct Progress {
    pub total: usize,
    pub processed: usize,
    pub partial_rows: f64,
    pub current_layer: usize,
    pub total_layers: usize,
    pub prefill_tokens_per_sec: Option<f64>,
    pub prefill_eta_seconds: Option<f64>,
    pub cached: usize,
    pub generated: usize,
    pub tokens_per_sec: Option<f64>,
    pub cache_lookup_ms: f64,
    pub cache_restore_ms: f64,
    pub cache_hit: bool,
    pub cache_logits_compatible: bool,
    pub cache_miss_reason: Option<&'static str>,
    pub restored_tokens: usize,
    pub recomputed_tokens: usize,
    first: Option<std::time::Instant>,
    prefill_started: Option<std::time::Instant>,
}

pub type ProgressHandle = std::sync::Arc<std::sync::Mutex<Progress>>;

pub struct CpuRuntime {
    pub progress: ProgressHandle,
    pub disconnected: std::sync::Arc<std::sync::atomic::AtomicBool>,
    config: ModelConfig,
    checkpoint: Checkpoint,
    tokenizer: Tokenizer,
    eos_ids: Vec<u32>,
    caches: Vec<LayerKvCache>,
    final_norm: Option<Vec<f32>>,
    load_duration: std::time::Duration,
    token_durations: Vec<std::time::Duration>,
    prompt_token_count: usize,
    gpu_executor: Option<GpuExpertExecutor>,
    dense_gpu: Option<GpuDenseExecutor>,
    expert_backend: ExpertBackend,
    cpu_expert_ewma_ms: Option<f64>,
    gpu_expert_ewma_ms: Option<f64>,
    gpu_init_ms: f64,
    trim_working_set: bool,
    trim_per_layer: bool,
    gpu_cache_slots: usize,
    gpu_cache_policy: crate::gpu::CachePolicy,
    gpu_copy_order: crate::gpu::CopyOrder,
    expert_cpu_total_ms: f64,
    expert_gpu_total_ms: f64,
    expert_cpu_layers: u64,
    expert_gpu_layers: u64,
    dense_quant: Option<DenseQuantCache>,
    quantize_build_ms: f64,
    last_block_unique_experts: u64,
    last_block_expert_slots: u64,
    history_tokens: Vec<u32>,
    prompt_tail: Option<(usize, Vec<f32>)>,
    persistent_cache: PrefixCache,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    pub passes: u64,
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
    pub rejected_tokens: u64,
    pub bonus_tokens: u64,
    pub draft_accepted_tokens: u64,
    pub draft_ms: f64,
    pub verification_ms: f64,
    /// Distinct (layer, expert) keys routed across all verification blocks.
    pub unique_experts: u64,
    /// Total routed expert slots across all verification blocks
    /// (block_tokens * layers * top_k, summed over passes).
    pub expert_slots: u64,
}

/// N-gram draft proposer: finds the longest suffix of `history` (up to 32
/// tokens) that occurred earlier, and proposes the tokens that followed
/// that occurrence. Exact continuation matching is what makes this useful
/// for repetitive/code text; correctness never depends on the draft.
pub fn draft_ngram(history: &[u32], k: usize) -> Vec<u32> {
    if k == 0 || history.len() < 2 {
        return Vec::new();
    }
    let max_l = (history.len() - 1).min(32);
    for l in (1..=max_l).rev() {
        let suffix = &history[history.len() - l..];
        for start in (0..history.len() - l).rev() {
            if &history[start..start + l] == suffix && start + l < history.len() {
                let end = (start + l + k).min(history.len());
                return history[start + l..end].to_vec();
            }
        }
    }
    Vec::new()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub token_ids: Vec<u32>,
    pub text: String,
    /// Prompt tokens whose KV was reused from a previous request instead
    /// of being re-forwarded (0 for a cold start).
    pub cached_prompt_tokens: usize,
}

impl CpuRuntime {
    pub fn load(root: &Path) -> Result<Self, String> {
        let load_start = std::time::Instant::now();
        let config = ModelConfig::load(root)?;
        let checkpoint = Checkpoint::open(root)?;
        config.validate_checkpoint(&checkpoint)?;
        let tokenizer = Tokenizer::from_file(&root.join("tokenizer.json"))?;
        let eos_ids = read_eos_ids(&root.join("generation_config.json"))?;
        Ok(Self {
            progress: ProgressHandle::default(),
            disconnected: Default::default(),
            caches: (0..config.layers).map(|_| LayerKvCache::paged()).collect(),
            config: config.clone(),
            checkpoint,
            tokenizer,
            eos_ids,
            final_norm: None,
            load_duration: load_start.elapsed(),
            token_durations: Vec::new(),
            prompt_token_count: 0,
            gpu_executor: None,
            dense_gpu: None,
            expert_backend: ExpertBackend::Cpu,
            cpu_expert_ewma_ms: None,
            gpu_expert_ewma_ms: None,
            gpu_init_ms: 0.0,
            trim_working_set: false,
            trim_per_layer: false,
            gpu_cache_slots: 511,
            gpu_cache_policy: crate::gpu::CachePolicy::Lru,
            gpu_copy_order: crate::gpu::CopyOrder::Upfront,
            expert_cpu_total_ms: 0.0,
            expert_gpu_total_ms: 0.0,
            expert_cpu_layers: 0,
            expert_gpu_layers: 0,
            dense_quant: None,
            quantize_build_ms: 0.0,
            last_block_unique_experts: 0,
            last_block_expert_slots: 0,
            history_tokens: Vec::new(),
            prompt_tail: None,
            persistent_cache: PrefixCache::open(root, &config)?,
        })
    }

    pub fn load_duration(&self) -> std::time::Duration {
        self.load_duration
    }

    pub fn token_durations(&self) -> &[std::time::Duration] {
        &self.token_durations
    }

    pub fn prompt_token_count(&self) -> usize {
        self.prompt_token_count
    }

    pub fn expert_backend(&self) -> ExpertBackend {
        self.expert_backend
    }

    pub fn gpu_stats(&self) -> Option<GpuExpertStats> {
        self.gpu_executor.as_ref().map(|gpu| gpu.stats())
    }

    pub fn gpu_device_info(&self) -> Option<GpuDeviceInfo> {
        self.gpu_executor.as_ref().map(|gpu| gpu.device_info())
    }

    pub fn gpu_init_ms(&self) -> f64 {
        self.gpu_init_ms
    }

    pub fn expert_ewmas_ms(&self) -> (Option<f64>, Option<f64>) {
        (self.cpu_expert_ewma_ms, self.gpu_expert_ewma_ms)
    }

    pub fn set_quantize_dense_int8(&mut self, enable: bool) -> Result<(), String> {
        if enable != self.dense_quant.is_some() {
            self.reset();
        }
        if enable && self.dense_quant.is_none() {
            let start = std::time::Instant::now();
            let cache = build_dense_quant_cache(&self.checkpoint, &self.config)?;
            self.quantize_build_ms = start.elapsed().as_secs_f64() * 1e3;
            self.dense_quant = Some(cache);
        } else if !enable {
            self.dense_quant = None;
        }
        Ok(())
    }

    pub fn quantize_build_ms(&self) -> f64 {
        self.quantize_build_ms
    }

    pub fn dense_quant_resident_bytes(&self) -> u64 {
        self.dense_quant
            .as_ref()
            .map(|cache| cache.resident_bytes())
            .unwrap_or(0)
    }

    pub fn set_trim_working_set(&mut self, trim: bool) {
        self.trim_working_set = trim;
    }

    pub fn set_trim_per_layer(&mut self, trim: bool) {
        self.trim_per_layer = trim;
    }

    pub fn set_gpu_cache_slots(&mut self, slots: usize) {
        self.gpu_cache_slots = slots;
    }

    pub fn set_gpu_cache_policy(&mut self, policy: crate::gpu::CachePolicy) {
        self.gpu_cache_policy = policy;
    }

    pub fn set_gpu_copy_order(&mut self, order: crate::gpu::CopyOrder) {
        self.gpu_copy_order = order;
    }

    pub fn set_gpu_dense(&mut self, enable: bool, max_batch: usize) -> Result<(), String> {
        if !enable {
            self.dense_gpu = None;
            return Ok(());
        }
        let hidden = self.config.hidden as usize;
        let query_width = self.config.query_heads as usize * self.config.head_dim as usize;
        let max_dimension = hidden.max(query_width);
        let max_weight = max_dimension * max_dimension * 2;
        self.dense_gpu = Some(GpuDenseExecutor::new(GpuDenseConfig {
            max_input: max_dimension,
            max_output: query_width,
            max_batch,
            max_weight_bytes: max_weight as u64,
        })?);
        Ok(())
    }

    /// (cpu_expert_ms, cpu_layers, gpu_expert_ms, gpu_layers)
    pub fn expert_totals(&self) -> (f64, u64, f64, u64) {
        (
            self.expert_cpu_total_ms,
            self.expert_cpu_layers,
            self.expert_gpu_total_ms,
            self.expert_gpu_layers,
        )
    }

    pub fn set_expert_backend(&mut self, backend: ExpertBackend) -> Result<(), String> {
        if self.expert_backend != backend {
            self.prompt_tail = None;
        }
        if backend == ExpertBackend::Cpu {
            self.gpu_executor = None;
            self.expert_backend = backend;
            return Ok(());
        }
        if self.gpu_executor.is_none() {
            let start = std::time::Instant::now();
            let mut capacity = self.config.top_k as usize;
            if std::env::var("QWEN_PREFILL_BACKEND").as_deref() == Ok("v3") {
                if self.gpu_cache_slots < self.config.experts as usize
                    || self.gpu_cache_policy != crate::gpu::CachePolicy::Lru
                {
                    return Err("V3 needs LRU slots for at least one complete expert bank".into());
                }
                if let Ok(value) = std::env::var("QWEN_V3_EXPERT_ROWS") {
                    let rows = value
                        .parse::<usize>()
                        .map_err(|_| "invalid expert row capacity")?;
                    if !(capacity..=64).contains(&rows) {
                        return Err("invalid expert row capacity".into());
                    }
                    capacity = rows;
                }
            }
            let executor = GpuExpertExecutor::new(GpuExpertConfig {
                hidden: self.config.hidden as usize,
                expert_width: self.config.expert_width as usize,
                group_size: self.config.expert_group_size as usize,
                max_experts: capacity,
                cache_slots: self.gpu_cache_slots,
                cache_policy: self.gpu_cache_policy,
                copy_order: self.gpu_copy_order,
                layers: self.config.layers as usize,
            })?;
            self.gpu_init_ms = start.elapsed().as_secs_f64() * 1e3;
            self.gpu_executor = Some(executor);
        }
        self.expert_backend = backend;
        Ok(())
    }

    pub fn next_position(&self) -> usize {
        self.caches.first().map_or(0, LayerKvCache::next_position)
    }

    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.truncate(0);
        }
        self.history_tokens.clear();
        self.prompt_tail = None;
    }

    fn truncate_caches(&mut self, position: usize) {
        for cache in &mut self.caches {
            cache.truncate(position);
        }
        self.history_tokens.truncate(position);
        if self
            .prompt_tail
            .as_ref()
            .is_some_and(|(n, _)| *n > position)
        {
            self.prompt_tail = None;
        }
    }

    pub fn max_positions(&self) -> usize {
        self.config.max_positions as usize
    }

    pub fn decode_ids(&self, ids: &[u32]) -> Result<String, String> {
        self.tokenizer.decode(ids)
    }

    pub fn token_count(&self, text: &str) -> Result<usize, String> {
        Ok(self.tokenizer.encode(text)?.len())
    }

    pub fn page_cache_metrics(&self) -> crate::page_store::PageStoreMetrics {
        self.persistent_cache.page_metrics()
    }

    pub fn forward_token(&mut self, token_id: u32) -> Result<Vec<f32>, String> {
        let before = crate::profile::timeline();
        let start = std::time::Instant::now();
        let result = self.forward_token_inner(token_id);
        crate::profile::trace(before, self.history_tokens.len(), 1, start.elapsed());
        if result.is_ok() {
            self.history_tokens.push(token_id);
            self.token_durations.push(start.elapsed());
            if self.trim_working_set {
                crate::profile::empty_working_set();
            }
        }
        result
    }

    fn forward_token_inner(&mut self, token_id: u32) -> Result<Vec<f32>, String> {
        let position = self.next_position();
        if self
            .caches
            .iter()
            .any(|cache| cache.next_position() != position)
        {
            return Err("layer KV cache cursors are not aligned".into());
        }
        if u64::from(token_id) >= self.config.vocab
            || position >= self.config.max_positions as usize
        {
            return Err("token id or position is outside model limits".into());
        }
        self.load_output_weights()?;
        let mut hidden_state = self.embedding(token_id)?;
        let result = (|| {
            for layer in 0..self.config.layers as usize {
                if self.disconnected.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err("client disconnected".into());
                }
                let use_gpu = self.gpu_executor.is_some()
                    && gpu_should_use(
                        self.expert_backend,
                        self.cpu_expert_ewma_ms,
                        self.gpu_expert_ewma_ms,
                    );
                let output = match (use_gpu, self.dense_quant.as_ref()) {
                    (true, Some(quant)) => {
                        let gpu = self.gpu_executor.as_mut().ok_or_else(|| {
                            "GPU expert backend was requested but not created".to_string()
                        })?;
                        forward_layer_full(
                            &self.checkpoint,
                            &self.config,
                            layer,
                            position,
                            &hidden_state,
                            &mut self.caches[layer],
                            Some(gpu),
                            Some(quant),
                        )?
                    }
                    (true, None) => {
                        let gpu = self.gpu_executor.as_mut().ok_or_else(|| {
                            "GPU expert backend was requested but not created".to_string()
                        })?;
                        forward_layer_with_gpu(
                            &self.checkpoint,
                            &self.config,
                            layer,
                            position,
                            &hidden_state,
                            &mut self.caches[layer],
                            gpu,
                        )?
                    }
                    (false, Some(quant)) => forward_layer_with_quant(
                        &self.checkpoint,
                        &self.config,
                        layer,
                        position,
                        &hidden_state,
                        &mut self.caches[layer],
                        quant,
                    )?,
                    (false, None) => forward_layer(
                        &self.checkpoint,
                        &self.config,
                        layer,
                        position,
                        &hidden_state,
                        &mut self.caches[layer],
                    )?,
                };
                if output.expert_gpu {
                    update_ewma(&mut self.gpu_expert_ewma_ms, output.expert_ms);
                    self.expert_gpu_total_ms += output.expert_ms;
                    self.expert_gpu_layers += 1;
                } else {
                    update_ewma(&mut self.cpu_expert_ewma_ms, output.expert_ms);
                    self.expert_cpu_total_ms += output.expert_ms;
                    self.expert_cpu_layers += 1;
                }
                hidden_state = output.hidden;
                if self.trim_per_layer {
                    crate::profile::empty_working_set();
                }
            }
            let normalized = rms_norm(
                &hidden_state,
                self.final_norm
                    .as_deref()
                    .ok_or_else(|| "final norm was not loaded".to_string())?,
                self.config.rms_epsilon as f32,
            )?;
            let lm_start = std::time::Instant::now();
            let logits = if let Some(cache) = self.dense_quant.as_ref() {
                int8_matvec(
                    &normalized,
                    &cache.lm_head.data,
                    &cache.lm_head.scales,
                    self.config.vocab as usize,
                )?
            } else {
                self.checkpoint
                    .with_tensor_bytes("lm_head.weight", |w| {
                        f16_matvec(&normalized, w, self.config.vocab as usize)
                    })
                    .and_then(|r| r)?
            };
            crate::profile::add_duration(crate::profile::Category::LmHead, lm_start.elapsed());
            Ok(logits)
        })();
        if result.is_err() {
            self.truncate_caches(position);
        }
        if result.is_ok() {
            for cache in &mut self.caches {
                if cache.next_position() != position + 1 {
                    return Err("layer failed to advance its KV cache".into());
                }
            }
        }
        result
    }

    pub fn generate(&mut self, prompt: &str, max_new_tokens: usize) -> Result<Generation, String> {
        self.generate_internal(prompt, max_new_tokens, false, &SamplingParams::default())
    }

    /// Like `generate`, but reuses KV cache for the longest token prefix
    /// shared with the previously forwarded sequence (typically the prior
    /// request). The recomputed suffix produces identical logits to a cold
    /// forward because attention is causal.
    pub fn generate_with_prefix_reuse(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<Generation, String> {
        self.generate_internal(prompt, max_new_tokens, true, &SamplingParams::default())
    }

    pub fn generate_with_sampling(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        reuse_prefix: bool,
        sampling: &SamplingParams,
    ) -> Result<Generation, String> {
        self.generate_internal(prompt, max_new_tokens, reuse_prefix, sampling)
    }

    fn prompt_logits(
        &mut self,
        prompt_ids: &[u32],
        reuse_prefix: bool,
    ) -> Result<(Vec<f32>, usize), String> {
        let mut start = if reuse_prefix {
            let common = common_prefix_len(prompt_ids, &self.history_tokens);
            // Only a fully covered prompt needs a previously computed last
            // logit row. Partial hits always forward the unmatched suffix.
            if common == prompt_ids.len()
                && !self.prompt_tail.as_ref().is_some_and(|(n, _)| *n == common)
            {
                common.saturating_sub(1)
            } else {
                common
            }
        } else {
            0
        };
        let disk_lookup_start = std::time::Instant::now();
        let mut cache_hit = false;
        let mut cache_logits_compatible = true;
        let mut cache_miss_reason = if !reuse_prefix {
            Some("prefix_reuse_disabled")
        } else if start > 0 {
            Some("in_memory_prefix")
        } else {
            None
        };
        let mut cache_restore_ms = 0.0;
        if reuse_prefix && start == 0 {
            let width = (self.config.kv_heads * self.config.head_dim) as usize;
            if let Some((tokens, logits)) =
                self.persistent_cache
                    .restore_longest(prompt_ids, width, &mut self.caches)?
            {
                if tokens.len() <= prompt_ids.len() {
                    let logits_compatible = logits.len() == self.config.vocab as usize;
                    self.history_tokens = tokens.clone();
                    if logits_compatible {
                        self.prompt_tail = Some((tokens.len(), logits));
                    } else {
                        self.prompt_tail = None;
                        cache_logits_compatible = false;
                    }
                    start = tokens.len();
                    if !logits_compatible && start == prompt_ids.len() {
                        start = start.saturating_sub(1);
                    }
                    cache_hit = true;
                    cache_miss_reason = None;
                    cache_restore_ms = disk_lookup_start.elapsed().as_secs_f64() * 1e3;
                    eprintln!("[qwen-hybrid prefix-cache] restored {} tokens", start);
                }
            } else {
                cache_miss_reason = Some("no_matching_snapshot");
            }
        }
        let cache_lookup_ms = disk_lookup_start.elapsed().as_secs_f64() * 1e3;
        self.truncate_caches(start);
        if let Some(gpu) = self.gpu_executor.as_mut() {
            gpu.begin_request();
        }
        *self.progress.lock().unwrap() = Progress {
            total: prompt_ids.len(),
            processed: start,
            cached: start,
            total_layers: self.config.layers as usize,
            cache_lookup_ms,
            cache_restore_ms,
            cache_hit,
            cache_logits_compatible,
            cache_miss_reason,
            restored_tokens: start,
            recomputed_tokens: prompt_ids.len().saturating_sub(start),
            prefill_started: Some(std::time::Instant::now()),
            ..Progress::default()
        };
        if start == prompt_ids.len() && self.prompt_tail.as_ref().is_some_and(|(n, _)| *n == start)
        {
            return Ok((self.prompt_tail.as_ref().unwrap().1.clone(), start));
        }
        let mut logits = Vec::new();
        // Batched prefill: long prompt suffixes go through forward_block in
        // chunks so dense weights are read once per block instead of once
        // per token (block vs sequential logits are bit-identical).
        // Quantized dense mode keeps the sequential path (block forward
        // currently uses FP16 dense weights).
        let block = std::env::var("QWEN_PREFILL_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(128)
            .clamp(1, 128);
        let v3 = std::env::var("QWEN_PREFILL_BACKEND").as_deref() == Ok("v3");
        if v3 && (self.dense_quant.is_some() || block == 1) {
            return Err("V3 requires batched FP16 dense execution".into());
        }
        let mut idx = start;
        while idx < prompt_ids.len() {
            let remaining = prompt_ids.len() - idx;
            if remaining > 1 && block > 1 && self.dense_quant.is_none() {
                let end = if v3 {
                    prompt_ids.len()
                } else {
                    idx + remaining.min(block)
                };
                let chunk = &prompt_ids[idx..end];
                let start_time = std::time::Instant::now();
                let before = crate::profile::timeline();
                let mut result =
                    self.forward_block_inner(chunk, Some(end == prompt_ids.len()), block)?;
                crate::profile::trace(before, idx, chunk.len(), start_time.elapsed());
                self.token_durations.extend(std::iter::repeat_n(
                    start_time.elapsed() / chunk.len() as u32,
                    chunk.len(),
                ));
                if let Some(last) = result.pop() {
                    logits = last;
                }
                idx = end;
                let interval = std::env::var("QWEN_PREFIX_CHECKPOINT_INTERVAL")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(256)
                    .max(1);
                if idx % interval == 0 && idx < prompt_ids.len() {
                    self.persist_prefix(&prompt_ids[..idx], &logits);
                }
            } else {
                logits = self.forward_token(prompt_ids[idx])?;
                idx += 1;
            }
            let mut progress = self.progress.lock().unwrap();
            progress.processed = idx;
            progress.partial_rows = 0.0;
            if let Some(started) = progress.prefill_started {
                let done = progress.processed as f64;
                let elapsed = started.elapsed().as_secs_f64();
                if elapsed > 0.0 {
                    progress.prefill_tokens_per_sec = Some(done / elapsed);
                    progress.prefill_eta_seconds = Some(
                        (progress.total.saturating_sub(progress.processed) as f64)
                            / progress.prefill_tokens_per_sec.unwrap(),
                    );
                }
            }
        }
        self.prompt_tail = Some((prompt_ids.len(), logits.clone()));
        self.persist_prefix(prompt_ids, &logits);
        Ok((logits, start))
    }

    fn persist_prefix(&self, tokens: &[u32], logits: &[f32]) {
        let _timer = crate::profile::span(crate::profile::Category::SnapshotCopy);
        let width = (self.config.kv_heads * self.config.head_dim) as usize;
        let layers = self
            .caches
            .iter()
            .map(|cache| cache.snapshot(width))
            .collect::<Result<Vec<_>, _>>();
        match layers {
            Ok(layers) => self.persistent_cache.save_async(CachedPrefix {
                tokens: tokens.to_vec(),
                logits: logits.to_vec(),
                layers,
            }),
            Err(error) => eprintln!(
                "[qwen-hybrid prefix-cache] snapshot skipped at {} tokens: {error}",
                tokens.len()
            ),
        }
    }

    fn generated(&self, count: usize) {
        let mut p = self.progress.lock().unwrap();
        p.generated = count;
        let elapsed = p
            .first
            .get_or_insert_with(std::time::Instant::now)
            .elapsed()
            .as_secs_f64();
        if count > 1 && elapsed > 0.0 {
            p.tokens_per_sec = Some((count - 1) as f64 / elapsed);
        }
    }

    fn generate_internal(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        reuse_prefix: bool,
        sampling: &SamplingParams,
    ) -> Result<Generation, String> {
        if !reuse_prefix {
            self.reset();
        }
        self.token_durations.clear();
        self.expert_cpu_total_ms = 0.0;
        self.expert_gpu_total_ms = 0.0;
        self.expert_cpu_layers = 0;
        self.expert_gpu_layers = 0;
        let prompt_ids = self.tokenizer.encode(prompt)?;
        self.prompt_token_count = prompt_ids.len();
        if prompt_ids.is_empty() {
            return Err("prompt tokenized to an empty sequence".into());
        }
        if max_new_tokens == 0 {
            return Ok(Generation {
                token_ids: Vec::new(),
                text: String::new(),
                cached_prompt_tokens: 0,
            });
        }
        let (mut logits, cached) = self.prompt_logits(&prompt_ids, reuse_prefix)?;
        let mut token_ids = Vec::new();
        let mut rng = seed_rng();
        let mut stopped_text: Option<String> = None;
        for index in 0..max_new_tokens {
            let next = sample_token(&logits, sampling, &mut rng)?;
            if self.eos_ids.contains(&next) {
                break;
            }
            token_ids.push(next);
            self.generated(token_ids.len());
            if !sampling.stop.is_empty() {
                let stop_at = self
                    .tokenizer
                    .decode(&token_ids)
                    .ok()
                    .and_then(|text| find_stop(&text, &sampling.stop).map(|pos| (pos, text)));
                if let Some((pos, text)) = stop_at {
                    stopped_text = Some(text[..pos].to_string());
                    break;
                }
            }
            // Forwarding the final generated token would compute logits that
            // are never used; skip it. Generated token ids are unchanged.
            if index + 1 < max_new_tokens {
                logits = self.forward_token(next)?;
            }
        }
        let text = match stopped_text {
            Some(t) => t,
            None => self.tokenizer.decode(&token_ids)?,
        };
        Ok(Generation {
            token_ids,
            text,
            cached_prompt_tokens: cached,
        })
    }

    /// Streaming greedy generation. `callback` receives each newly decoded
    /// text delta; returning `false` cancels generation (the token that
    /// triggered the callback is not forwarded, so KV/history stay
    /// consistent for a subsequent prefix-reuse request).
    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        reuse_prefix: bool,
        sampling: &SamplingParams,
        callback: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, String> {
        if !reuse_prefix {
            self.reset();
        }
        self.token_durations.clear();
        self.expert_cpu_total_ms = 0.0;
        self.expert_gpu_total_ms = 0.0;
        self.expert_cpu_layers = 0;
        self.expert_gpu_layers = 0;
        let prompt_ids = self.tokenizer.encode(prompt)?;
        self.prompt_token_count = prompt_ids.len();
        if prompt_ids.is_empty() {
            return Err("prompt tokenized to an empty sequence".into());
        }
        if max_new_tokens == 0 {
            return Ok(Generation {
                token_ids: Vec::new(),
                text: String::new(),
                cached_prompt_tokens: 0,
            });
        }
        let (mut logits, cached) = self.prompt_logits(&prompt_ids, reuse_prefix)?;
        let mut token_ids: Vec<u32> = Vec::new();
        let mut emitted_text = String::new();
        let mut cancelled = false;
        let mut rng = seed_rng();
        let mut stopped = false;
        for index in 0..max_new_tokens {
            let next = sample_token(&logits, sampling, &mut rng)?;
            if self.eos_ids.contains(&next) {
                break;
            }
            token_ids.push(next);
            self.generated(token_ids.len());
            let stream_span = crate::profile::span(crate::profile::Category::Stream);
            if let Ok(text) = self.tokenizer.decode(&token_ids) {
                if let Some(pos) = find_stop(&text, &sampling.stop) {
                    let truncated = text[..pos].to_string();
                    if let Some(suffix) = truncated.strip_prefix(&emitted_text) {
                        let suffix = suffix.to_string();
                        if !suffix.is_empty() && !callback(&suffix) {
                            cancelled = true;
                        }
                    }
                    emitted_text = truncated;
                    stopped = true;
                    break;
                }
                if let Some(suffix) = text.strip_prefix(&emitted_text) {
                    let delta = suffix.to_string();
                    emitted_text = text;
                    if !delta.is_empty() && !callback(&delta) {
                        cancelled = true;
                        break;
                    }
                }
            }
            drop(stream_span);
            if index + 1 < max_new_tokens {
                logits = self.forward_token(next)?;
            }
        }
        let text = if stopped {
            emitted_text.clone()
        } else {
            self.tokenizer.decode(&token_ids)?
        };
        if !cancelled {
            if let Some(suffix) = text.strip_prefix(&emitted_text) {
                if !suffix.is_empty() {
                    callback(suffix);
                }
            }
        }
        Ok(Generation {
            token_ids,
            text,
            cached_prompt_tokens: cached,
        })
    }

    /// Batched forward of a token block starting at the current cache
    /// position. Returns one logit vector per block token. Weights are read
    /// once per block (GEMM), which is the traffic saving speculative
    /// verification exploits. On error all KV caches truncate to the start.
    pub fn forward_block(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let before = crate::profile::timeline();
        let start = std::time::Instant::now();
        let result = self.forward_block_inner(tokens, None, tokens.len().max(1));
        crate::profile::trace(
            before,
            self.history_tokens.len().saturating_sub(tokens.len()),
            tokens.len(),
            start.elapsed(),
        );
        if result.is_ok() {
            let per_token = start.elapsed() / tokens.len().max(1) as u32;
            for _ in tokens {
                self.token_durations.push(per_token);
            }
        }
        result
    }

    // None: all logits (verification); Some: only final prompt row, if requested.
    fn forward_block_inner(
        &mut self,
        tokens: &[u32],
        prompt: Option<bool>,
        rows: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let position = self.next_position();
        if tokens.is_empty()
            || tokens.iter().any(|t| u64::from(*t) >= self.config.vocab)
            || position + tokens.len() > self.config.max_positions as usize
            || self
                .caches
                .iter()
                .any(|cache| cache.next_position() != position)
        {
            return Err("invalid batched block tokens or cache cursor".into());
        }
        self.load_output_weights()?;
        let mut hidden_states: Vec<Vec<f32>> = tokens
            .iter()
            .map(|token| self.embedding(*token))
            .collect::<Result<Vec<_>, _>>()?;
        let mut block_unique: std::collections::HashSet<(u16, u16)> =
            std::collections::HashSet::new();
        let mut block_slots: u64 = 0;
        let result = (|| {
            let boundary = std::env::var_os("QWEN_V3_BOUNDARY")
                .filter(|_| {
                    position == 0
                        && prompt == Some(true)
                        && std::env::var("QWEN_PREFILL_BACKEND").as_deref() == Ok("v3")
                })
                .map(|path| crate::resume::Boundary {
                    path: path.into(),
                    key: self.persistent_cache.resume_key(
                        tokens,
                        &format!(
                            "{rows}:{:?}:{:?}:{}",
                            self.expert_backend,
                            std::env::var("QWEN_TILED_ATTENTION"),
                            self.dense_gpu.is_some()
                        ),
                    ),
                    width: (self.config.kv_heads * self.config.head_dim) as usize,
                });
            let mut first_layer = 0;
            if let Some(b) = &boundary {
                if b.path.try_exists().map_err(|e| e.to_string())? {
                    first_layer = b
                        .load(tokens, &mut hidden_states, &mut self.caches)
                        .map_err(|e| e.to_string())?;
                }
            }
            for layer in first_layer..self.config.layers as usize {
                if self.disconnected.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err("client disconnected".into());
                }
                let use_gpu_batch = self.gpu_executor.is_some()
                    && gpu_should_use(
                        self.expert_backend,
                        self.cpu_expert_ewma_ms,
                        self.gpu_expert_ewma_ms,
                    );
                for (i, plane) in hidden_states.chunks_mut(rows).enumerate() {
                    if self.disconnected.load(std::sync::atomic::Ordering::Relaxed) {
                        return Err("client disconnected".into());
                    }
                    let position = position + i * rows;
                    let outputs = if use_gpu_batch {
                        let gpu = self.gpu_executor.as_mut().ok_or_else(|| {
                            "GPU expert backend was requested but not created".to_string()
                        })?;
                        forward_layer_batch_gpu(
                            &self.checkpoint,
                            &self.config,
                            layer,
                            position,
                            plane,
                            &mut self.caches[layer],
                            gpu,
                            self.dense_gpu.as_mut(),
                        )?
                    } else {
                        forward_layer_batch(
                            &self.checkpoint,
                            &self.config,
                            layer,
                            position,
                            plane,
                            &mut self.caches[layer],
                        )?
                    };
                    let batch_expert_ms = outputs
                        .first()
                        .map(|o| o.expert_ms * plane.len() as f64)
                        .unwrap_or(0.0);
                    if outputs.first().is_some_and(|o| o.expert_gpu) {
                        update_ewma(
                            &mut self.gpu_expert_ewma_ms,
                            batch_expert_ms / plane.len() as f64,
                        );
                        self.expert_gpu_total_ms += batch_expert_ms;
                        self.expert_gpu_layers += plane.len() as u64;
                    } else {
                        self.expert_cpu_total_ms += batch_expert_ms;
                        self.expert_cpu_layers += plane.len() as u64;
                    }
                    for output in &outputs {
                        block_slots += output.routes.len() as u64;
                        for route in &output.routes {
                            block_unique.insert((layer as u16, route.0 as u16));
                        }
                    }
                    if outputs.len() != plane.len() {
                        return Err("layer output row count mismatch".into());
                    }
                    if std::env::var_os("QWEN_VERIFY_LAYERS").is_some() {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        for output in &outputs {
                            for &(id, p) in &output.routes {
                                (id, p.to_bits()).hash(&mut h);
                            }
                            for x in &output.hidden {
                                x.to_bits().hash(&mut h);
                            }
                        }
                        let width = (self.config.kv_heads * self.config.head_dim) as usize;
                        let (k, v) = self.caches[layer].snapshot(width)?;
                        for x in k[position * width..].iter().chain(&v[position * width..]) {
                            x.to_bits().hash(&mut h);
                        }
                        eprintln!(
                            "verify_layer {layer} {position} {} {:016x}",
                            plane.len(),
                            h.finish()
                        );
                    }
                    for (row, output) in plane.iter_mut().zip(outputs) {
                        *row = output.hidden;
                    }
                }
                if let Some(b) = &boundary {
                    if first_layer == 0
                        && std::env::var("QWEN_V3_PAUSE_AFTER")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            == Some(layer + 1)
                    {
                        b.save(tokens, &hidden_states, &self.caches[..=layer])
                            .map_err(|e| e.to_string())?;
                        return Err(format!("paused after layer {}", layer + 1));
                    }
                }
                if prompt.is_some() {
                    let mut progress = self.progress.lock().unwrap();
                    progress.current_layer = layer + 1;
                    progress.partial_rows =
                        tokens.len() as f64 * (layer + 1) as f64 / self.config.layers as f64;
                    if let Some(started) = progress.prefill_started {
                        let done = progress.processed as f64 + progress.partial_rows;
                        let elapsed = started.elapsed().as_secs_f64();
                        if elapsed > 0.0 {
                            progress.prefill_tokens_per_sec = Some(done / elapsed);
                            progress.prefill_eta_seconds = Some(
                                (progress.total.saturating_sub(done as usize) as f64)
                                    / progress.prefill_tokens_per_sec.unwrap(),
                            );
                        }
                    }
                }
            }
            if prompt == Some(false) {
                return Ok(Vec::new());
            }
            let first = if prompt.is_some() {
                hidden_states.len() - 1
            } else {
                0
            };
            let normalized: Vec<Vec<f32>> = hidden_states[first..]
                .iter()
                .map(|state| {
                    rms_norm(
                        state,
                        self.final_norm
                            .as_deref()
                            .ok_or_else(|| "final norm was not loaded".to_string())?,
                        self.config.rms_epsilon as f32,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&[f32]> = normalized.iter().map(|v| v.as_slice()).collect();
            let lm_start = std::time::Instant::now();
            let logits = self
                .checkpoint
                .with_tensor_bytes("lm_head.weight", |w| {
                    f16_gemm_batch(&refs, w, self.config.vocab as usize)
                })
                .and_then(|r| r)?;
            crate::profile::add_duration(crate::profile::Category::LmHead, lm_start.elapsed());
            if std::env::var_os("QWEN_VERIFY_LAYERS").is_some() {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for x in logits.iter().flatten() {
                    x.to_bits().hash(&mut h);
                }
                eprintln!("verify_logits {:016x}", h.finish());
            }
            Ok(logits)
        })();
        self.last_block_unique_experts = block_unique.len() as u64;
        self.last_block_expert_slots = block_slots;
        if result.is_ok() {
            self.history_tokens.extend(tokens.iter().copied());
        } else {
            self.truncate_caches(position);
        }
        result
    }

    /// Speculative generation with n-gram drafting and batched verification.
    /// Output tokens are exactly the greedy tokens: every accepted token was
    /// verified against model logits, and the bonus token after the accepted
    /// prefix is the model's own argmax prediction. Rejected draft tokens
    /// are rolled back from the KV cache and never emitted.
    pub fn generate_speculative(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        draft_len: usize,
    ) -> Result<(Generation, SpeculativeStats), String> {
        self.reset();
        self.token_durations.clear();
        self.expert_cpu_total_ms = 0.0;
        self.expert_gpu_total_ms = 0.0;
        self.expert_cpu_layers = 0;
        self.expert_gpu_layers = 0;
        let prompt_ids = self.tokenizer.encode(prompt)?;
        self.prompt_token_count = prompt_ids.len();
        if prompt_ids.is_empty() {
            return Err("prompt tokenized to an empty sequence".into());
        }
        if self.dense_quant.is_some() {
            return Err(
                "speculative verification does not support quantized dense weights yet".into(),
            );
        }
        let mut stats = SpeculativeStats::default();
        if max_new_tokens == 0 {
            return Ok((
                Generation {
                    token_ids: Vec::new(),
                    text: String::new(),
                    cached_prompt_tokens: 0,
                },
                stats,
            ));
        }
        let mut current_logits = Vec::new();
        for token_id in &prompt_ids {
            current_logits = self.forward_token(*token_id)?;
        }
        let mut history: Vec<u32> = prompt_ids.clone();
        let mut generated: Vec<u32> = Vec::new();

        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let draft_start = std::time::Instant::now();
            let draft = draft_ngram(&history, draft_len.min(remaining));
            stats.draft_ms += draft_start.elapsed().as_secs_f64() * 1e3;
            stats.passes += 1;
            if draft.is_empty() {
                let next = greedy_token(&current_logits)?;
                if self.eos_ids.contains(&next) {
                    break;
                }
                generated.push(next);
                history.push(next);
                stats.accepted_tokens += 1;
                stats.bonus_tokens += 1;
                if generated.len() < max_new_tokens {
                    current_logits = self.forward_token(next)?;
                }
                continue;
            }
            stats.draft_tokens += draft.len() as u64;
            let verify_start = std::time::Instant::now();
            let block_logits = self.forward_block(&draft)?;
            stats.verification_ms += verify_start.elapsed().as_secs_f64() * 1e3;
            stats.unique_experts += self.last_block_unique_experts;
            stats.expert_slots += self.last_block_expert_slots;
            // Predictions for each draft position, plus the bonus prediction
            // after the last draft token.
            let mut accepted = 0usize;
            while accepted < draft.len() {
                let predicted = if accepted == 0 {
                    greedy_token(&current_logits)?
                } else {
                    greedy_token(&block_logits[accepted - 1])?
                };
                if predicted != draft[accepted] {
                    break;
                }
                accepted += 1;
            }
            let bonus = if accepted < draft.len() {
                if accepted == 0 {
                    greedy_token(&current_logits)?
                } else {
                    greedy_token(&block_logits[accepted - 1])?
                }
            } else {
                greedy_token(block_logits.last().unwrap())?
            };
            stats.rejected_tokens += (draft.len() - accepted) as u64;
            let base = history.len();
            self.truncate_caches(base + accepted);
            let mut finished = false;
            for &token in &draft[..accepted] {
                if self.eos_ids.contains(&token) {
                    finished = true;
                    break;
                }
                generated.push(token);
                history.push(token);
                stats.accepted_tokens += 1;
                stats.draft_accepted_tokens += 1;
            }
            if finished {
                let keep = history.len();
                self.truncate_caches(keep);
                break;
            }
            if generated.len() >= max_new_tokens {
                break;
            }
            if self.eos_ids.contains(&bonus) {
                break;
            }
            generated.push(bonus);
            history.push(bonus);
            stats.bonus_tokens += 1;
            if generated.len() < max_new_tokens {
                current_logits = self.forward_token(bonus)?;
            }
        }
        let text = self.tokenizer.decode(&generated)?;
        Ok((
            Generation {
                token_ids: generated,
                text,
                cached_prompt_tokens: 0,
            },
            stats,
        ))
    }

    pub fn generate_chat(
        &mut self,
        messages: &[Value],
        max_new_tokens: usize,
    ) -> Result<Generation, String> {
        let prompt = render_chat(messages, true)?;
        self.generate(&prompt, max_new_tokens)
    }

    fn embedding(&self, token_id: u32) -> Result<Vec<f32>, String> {
        let _timer = crate::profile::span(crate::profile::Category::Embedding);
        let hidden = self.config.hidden as usize;
        let row_bytes = hidden
            .checked_mul(2)
            .ok_or_else(|| "embedding row size overflows".to_string())?;
        let byte_offset = u64::from(token_id)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| "embedding byte offset overflows".to_string())?;
        let embedding = read_tensor_info(
            &self.checkpoint,
            "model.embed_tokens.weight",
            DType::F16,
            &[self.config.vocab, self.config.hidden],
        )?;
        if byte_offset
            .checked_add(row_bytes as u64)
            .is_none_or(|end| end > embedding.nbytes)
        {
            return Err("embedding row exceeds tensor payload".into());
        }
        let mut bytes = vec![0; row_bytes];
        self.checkpoint
            .read_tensor_range("model.embed_tokens.weight", byte_offset, &mut bytes)?;
        decode_f16(&bytes)
    }

    fn load_output_weights(&mut self) -> Result<(), String> {
        if self.final_norm.is_none() {
            let info = read_tensor_info(
                &self.checkpoint,
                "model.norm.weight",
                DType::F16,
                &[self.config.hidden],
            )?;
            let mut bytes = vec![0; info.nbytes as usize];
            self.checkpoint
                .read_tensor("model.norm.weight", &mut bytes)?;
            self.final_norm = Some(decode_f16(&bytes)?);
        }
        // The LM head itself is accessed per token via a scoped windowed
        // tensor slice (see forward paths); only its shape is validated here.
        read_tensor_info(
            &self.checkpoint,
            "lm_head.weight",
            DType::F16,
            &[self.config.vocab, self.config.hidden],
        )?;
        Ok(())
    }
}

fn update_ewma(slot: &mut Option<f64>, value_ms: f64) {
    if value_ms > 0.0 && value_ms.is_finite() {
        *slot = Some(match *slot {
            Some(current) => current * 0.8 + value_ms * 0.2,
            None => value_ms,
        });
    }
}

pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0.0 = greedy (default when absent). Otherwise logits are scaled by
    /// 1/temperature before softmax.
    pub temperature: f64,
    /// Nucleus threshold in (0, 1]; 1.0 disables truncation.
    pub top_p: f64,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            stop: Vec::new(),
        }
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed_rng() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xA076_1D64_78BD_642F);
    nanos ^ 0xA076_1D64_78BD_642F
}

/// Sample one token from logits under the given parameters. Temperature 0
/// (or non-finite) is exact greedy decoding via `greedy_token`.
pub fn sample_token(logits: &[f32], params: &SamplingParams, rng: &mut u64) -> Result<u32, String> {
    let _timer = crate::profile::span(crate::profile::Category::Sampling);
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("logits must be a non-empty finite vector".into());
    }
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        return greedy_token(logits);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(f64, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let p = ((*l - max) as f64 / params.temperature).exp();
            (p, i as u32)
        })
        .collect();
    let total: f64 = probs.iter().map(|(p, _)| *p).sum();
    if !(total > 0.0) || !total.is_finite() {
        return greedy_token(logits);
    }
    let pick = (splitmix64(rng) % 1_000_000_000) as f64 / 1_000_000_000.0 * total;
    if params.top_p >= 1.0 {
        let mut cumulative = 0.0;
        for (p, idx) in &probs {
            cumulative += *p;
            if pick < cumulative {
                return Ok(*idx);
            }
        }
        return Ok(probs[probs.len() - 1].1);
    }
    probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let cutoff = params.top_p * total;
    let mut kept_total = 0.0;
    for (p, _) in &probs {
        kept_total += *p;
        if kept_total >= cutoff {
            break;
        }
    }
    let scaled_pick = pick / total * kept_total;
    let mut running = 0.0;
    for (p, idx) in &probs {
        running += *p;
        if scaled_pick < running {
            return Ok(*idx);
        }
        if running >= kept_total {
            break;
        }
    }
    Ok(probs[0].1)
}

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

pub fn greedy_token(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err("logits must be a non-empty finite vector".into());
    }
    let mut best_index = 0usize;
    for index in 1..logits.len() {
        if logits[index] > logits[best_index] {
            best_index = index;
        }
    }
    u32::try_from(best_index).map_err(|_| "token index exceeds u32".into())
}

fn read_eos_ids(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let config: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("parsing {}: {e}", path.display()))?;
    let value = config
        .get("eos_token_id")
        .ok_or_else(|| "generation_config.json has no eos_token_id".to_string())?;
    let values = value
        .as_array()
        .map(|items| items.iter().collect::<Vec<_>>())
        .unwrap_or_else(|| vec![value]);
    let ids = values
        .into_iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| "generation_config.json has invalid eos_token_id".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("generation_config.json eos_token_id is empty".into());
    }
    Ok(ids)
}

fn read_tensor_info<'a>(
    checkpoint: &'a Checkpoint,
    name: &str,
    dtype: DType,
    shape: &[u64],
) -> Result<&'a TensorInfo, String> {
    let info = checkpoint
        .tensor(name)
        .ok_or_else(|| format!("checkpoint is missing tensor {name}"))?;
    if info.dtype != dtype || info.shape != shape {
        return Err(format!(
            "tensor {name} has {:?} {:?}, expected {dtype:?} {shape:?}",
            info.dtype, info.shape
        ));
    }
    Ok(info)
}
