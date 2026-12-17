use crate::checkpoint::Checkpoint;
use crate::safetensors::{DType, TensorInfo};
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub hidden: u64,
    pub vocab: u64,
    pub layers: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rotary_dim: u64,
    pub experts: u64,
    pub top_k: u64,
    pub expert_width: u64,
    pub max_positions: u64,
    pub attention_layers: u64,
    pub expert_group_size: u64,
    pub expert_bits: u64,
    pub rms_epsilon: f64,
    pub rope_theta: f64,
}

impl ModelConfig {
    pub fn load(root: &Path) -> Result<Self, String> {
        let config_path = root.join("config.json");
        let meta_path = root.join("qwen36_meta.json");
        let config = read_json(&config_path)?;
        let meta = read_json(&meta_path)?;
        Self::from_values(&config, &meta)
    }

    pub fn validate_checkpoint(&self, checkpoint: &Checkpoint) -> Result<(), String> {
        let hidden = self.hidden;
        let query_width = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "query width overflows".to_string())?;
        let kv_width = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "key/value width overflows".to_string())?;
        let expert_weight_bytes = self
            .expert_width
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(3))
            .filter(|n| n.is_multiple_of(2))
            .map(|n| n / 2)
            .ok_or_else(|| "expert weight size overflows".to_string())?;
        let expert_scale_count = self
            .expert_width
            .checked_mul(hidden / self.expert_group_size)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| {
                self.hidden
                    .checked_mul(self.expert_width / self.expert_group_size)
                    .and_then(|down| n.checked_add(down))
            })
            .ok_or_else(|| "expert scale count overflows".to_string())?;

        check_tensor(
            checkpoint,
            "model.embed_tokens.weight",
            DType::F16,
            &[self.vocab, hidden],
        )?;
        check_tensor(checkpoint, "model.norm.weight", DType::F16, &[hidden])?;
        check_tensor(
            checkpoint,
            "lm_head.weight",
            DType::F16,
            &[self.vocab, hidden],
        )?;

        for layer in 0..self.layers {
            let prefix = format!("model.layers.{layer}");
            for name in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                check_tensor(
                    checkpoint,
                    &format!("{prefix}.{name}"),
                    DType::F16,
                    &[hidden],
                )?;
            }
            for (name, shape) in [
                ("self_attn.q_proj.weight", vec![query_width, hidden]),
                ("self_attn.k_proj.weight", vec![kv_width, hidden]),
                ("self_attn.v_proj.weight", vec![kv_width, hidden]),
                ("self_attn.o_proj.weight", vec![hidden, query_width]),
                ("self_attn.q_norm.weight", vec![self.head_dim]),
                ("self_attn.k_norm.weight", vec![self.head_dim]),
                ("mlp.gate.weight", vec![self.experts, hidden]),
            ] {
                check_tensor(checkpoint, &format!("{prefix}.{name}"), DType::F16, &shape)?;
            }
            for expert in 0..self.experts {
                let expert_prefix = format!("{prefix}.mlp.experts.{expert}");
                check_tensor(
                    checkpoint,
                    &format!("{expert_prefix}.merged_weight"),
                    DType::U8,
                    &[expert_weight_bytes],
                )?;
                check_tensor(
                    checkpoint,
                    &format!("{expert_prefix}.qs"),
                    DType::F32,
                    &[expert_scale_count],
                )?;
            }
        }
        Ok(())
    }

    fn from_values(config: &Value, meta: &Value) -> Result<Self, String> {
        if str_field(config, "model_type")? != "qwen3_moe"
            || str_field(meta, "model_type")? != "qwen3_moe"
            || !config
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items
                        .iter()
                        .any(|item| item.as_str() == Some("Qwen3MoeForCausalLM"))
                })
        {
            return Err("checkpoint is not a supported Qwen3 MoE causal model".into());
        }
        if config
            .get("rope_scaling")
            .is_some_and(|value| !value.is_null())
        {
            return Err("Qwen3 rope scaling is unsupported by this adapter".into());
        }

        let hidden = uint_field(config, "hidden_size")?;
        let vocab = uint_field(config, "vocab_size")?;
        let layers = uint_field(config, "num_hidden_layers")?;
        let query_heads = uint_field(config, "num_attention_heads")?;
        let kv_heads = uint_field(config, "num_key_value_heads")?;
        let head_dim = uint_field(config, "head_dim")?;
        let rotary_dim = uint_field(meta, "rope_dim")?;
        let experts = uint_field(config, "num_experts")?;
        let top_k = uint_field(config, "num_experts_per_tok")?;
        let expert_width = uint_field(config, "moe_intermediate_size")?;
        let max_positions = uint_field(config, "max_position_embeddings")?;
        let rms_epsilon = float_field(config, "rms_norm_eps")?;
        let rope_theta = float_field(config, "rope_theta")?;

        check_equal(meta, "hidden", hidden)?;
        check_equal(meta, "n_layers", layers)?;
        check_equal(meta, "n_active", layers)?;
        check_equal(meta, "num_experts", experts)?;
        check_equal(meta, "topk", top_k)?;
        check_equal(meta, "moe_inter", expert_width)?;
        check_equal(meta, "q_heads", query_heads)?;
        check_equal(meta, "kv_heads", kv_heads)?;
        check_equal(meta, "head_dim", head_dim)?;
        check_equal(meta, "q_head_dim", head_dim)?;
        check_equal(meta, "k_head_dim", head_dim)?;
        check_equal(meta, "v_head_dim", head_dim)?;
        check_equal(
            meta,
            "o_in",
            query_heads
                .checked_mul(head_dim)
                .ok_or("attention width overflows")?,
        )?;
        if !float_matches(float_field(meta, "rms_eps")?, rms_epsilon)
            || !float_matches(float_field(meta, "rope_theta")?, rope_theta)
        {
            return Err("config.json and qwen36_meta.json numeric metadata disagree".into());
        }
        if str_field(meta, "scoring_func")? != "softmax"
            || uint_field(meta, "expert_gs")? != 64
            || uint_field(meta, "ebits")? != 4
            || uint_field(meta, "shared_inter")? != 0
            || uint_field(meta, "n_group")? != 1
            || uint_field(meta, "topk_group")? != 1
            || bool_field(config, "norm_topk_prob")? != bool_field(meta, "norm_topk_prob")?
            || !bool_field(config, "norm_topk_prob")?
        {
            return Err("checkpoint MoE quantization or routing mode is unsupported".into());
        }
        if query_heads == 0
            || kv_heads == 0
            || query_heads % kv_heads != 0
            || rotary_dim < 2
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || top_k == 0
            || top_k > experts
        {
            return Err("invalid Qwen3 attention or expert routing dimensions".into());
        }
        let layer_types = meta
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_meta.json has no layer_types array".to_string())?;
        if layer_types.len() as u64 != layers
            || layer_types
                .iter()
                .any(|layer| layer.as_str() != Some("full_attention"))
        {
            return Err("this Qwen3 adapter requires full-attention layers throughout".into());
        }

        Ok(Self {
            hidden,
            vocab,
            layers,
            query_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            experts,
            top_k,
            expert_width,
            max_positions,
            attention_layers: layers,
            expert_group_size: 64,
            expert_bits: 4,
            rms_epsilon,
            rope_theta,
        })
    }
}

fn check_tensor(
    checkpoint: &Checkpoint,
    name: &str,
    dtype: DType,
    shape: &[u64],
) -> Result<(), String> {
    let tensor: &TensorInfo = checkpoint
        .tensor(name)
        .ok_or_else(|| format!("checkpoint is missing tensor {name}"))?;
    if tensor.dtype != dtype || tensor.shape != shape {
        return Err(format!(
            "tensor {name} has {:?} {:?}, expected {dtype:?} {shape:?}",
            tensor.dtype, tensor.shape
        ));
    }
    Ok(())
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parsing {}: {e}", path.display()))
}

fn uint_field(value: &Value, name: &str) -> Result<u64, String> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing or invalid unsigned field {name}"))
}

fn float_field(value: &Value, name: &str) -> Result<f64, String> {
    value
        .get(name)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing or invalid numeric field {name}"))
}

fn str_field<'a>(value: &'a Value, name: &str) -> Result<&'a str, String> {
    value
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or invalid string field {name}"))
}

fn bool_field(value: &Value, name: &str) -> Result<bool, String> {
    value
        .get(name)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("missing or invalid boolean field {name}"))
}

fn check_equal(value: &Value, name: &str, expected: u64) -> Result<(), String> {
    if uint_field(value, name)? == expected {
        Ok(())
    } else {
        Err(format!(
            "config.json and qwen36_meta.json disagree on {name}"
        ))
    }
}

fn float_matches(a: f64, b: f64) -> bool {
    (a - b).abs() <= b.abs().max(1.0) * 1e-6
}
