use qwen_hybrid::model::ModelConfig;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir() -> PathBuf {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("qwen-config-{id}"));
    fs::create_dir(&path).unwrap();
    path
}

fn write_fixture(root: &Path) {
    let config = json!({
        "architectures":["Qwen3MoeForCausalLM"],
        "model_type":"qwen3_moe",
        "hidden_size":2048,
        "vocab_size":151936,
        "num_hidden_layers":48,
        "num_attention_heads":32,
        "num_key_value_heads":4,
        "head_dim":128,
        "num_experts":128,
        "num_experts_per_tok":8,
        "moe_intermediate_size":768,
        "max_position_embeddings":262144,
        "rms_norm_eps":0.000001,
        "rope_theta":10000000.0,
        "norm_topk_prob":true
    });
    let layer_types = vec!["full_attention"; 48];
    let meta = json!({
        "model_type":"qwen3_moe",
        "hidden":2048,
        "n_layers":48,
        "n_active":48,
        "layer_types":layer_types,
        "num_experts":128,
        "topk":8,
        "moe_inter":768,
        "shared_inter":0,
        "rms_eps":0.000001,
        "ebits":4,
        "scoring_func":"softmax",
        "n_group":1,
        "topk_group":1,
        "norm_topk_prob":true,
        "rope_theta":10000000.0,
        "expert_gs":64,
        "q_heads":32,
        "kv_heads":4,
        "head_dim":128,
        "q_head_dim":128,
        "k_head_dim":128,
        "v_head_dim":128,
        "o_in":4096,
        "rope_dim":128
    });
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("qwen36_meta.json"),
        serde_json::to_vec(&meta).unwrap(),
    )
    .unwrap();
}

#[test]
fn validates_installed_qwen3_coder_metadata() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let config = ModelConfig::load(&root).unwrap();
    let checkpoint = qwen_hybrid::checkpoint::Checkpoint::open(&root).unwrap();
    config.validate_checkpoint(&checkpoint).unwrap();
    assert_eq!(config.hidden, 2048);
    assert_eq!(config.layers, 48);
    assert_eq!(config.experts, 128);
    assert_eq!(config.top_k, 8);
    assert_eq!(config.expert_width, 768);
    assert_eq!(config.rotary_dim, 128);
    assert_eq!(config.attention_layers, 48);
}

#[test]
fn extracts_supported_qwen3_coder_geometry() {
    let root = temp_dir();
    write_fixture(&root);

    let config = ModelConfig::load(&root).unwrap();

    assert_eq!(config.hidden, 2048);
    assert_eq!(config.layers, 48);
    assert_eq!(config.vocab, 151936);
    assert_eq!(config.experts, 128);
    assert_eq!(config.top_k, 8);
    assert_eq!(config.expert_width, 768);
    assert_eq!(config.rotary_dim, 128);
    assert_eq!(config.attention_layers, 48);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn rejects_checkpoint_metadata_that_disagrees_with_config() {
    let root = temp_dir();
    write_fixture(&root);
    let path = root.join("qwen36_meta.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    meta["hidden"] = json!(1024);
    fs::write(path, serde_json::to_vec(&meta).unwrap()).unwrap();

    assert!(ModelConfig::load(&root).is_err());

    fs::remove_dir_all(root).unwrap();
}
