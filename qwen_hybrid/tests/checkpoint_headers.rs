use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::safetensors::{DType, TensorIndex};
use std::fs::{self, File};
use std::path::PathBuf;

#[test]
fn indexes_every_qwen3_checkpoint_shard() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let shards = fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect::<Vec<_>>();
    assert_eq!(shards.len(), 49, "48 layer shards plus model-globals");

    let checkpoint = Checkpoint::open(&root).unwrap();
    assert!(checkpoint
        .tensor("model.layers.0.mlp.experts.0.merged_weight")
        .is_some());

    for path in shards {
        let index = TensorIndex::read(&mut File::open(&path).unwrap()).unwrap();
        assert!(!index.is_empty());
        if path.file_name().unwrap() == "model-00000.safetensors" {
            let packed = index
                .get("model.layers.0.mlp.experts.0.merged_weight")
                .unwrap();
            assert_eq!(packed.dtype, DType::U8);
            assert_eq!(packed.shape, [2_359_296]);
            let scales = index.get("model.layers.0.mlp.experts.0.qs").unwrap();
            assert_eq!(scales.dtype, DType::F32);
            assert_eq!(scales.shape, [73_728]);
        }
        if path.file_name().unwrap() == "model-globals.safetensors" {
            let embedding = index.get("model.embed_tokens.weight").unwrap();
            assert_eq!(embedding.dtype, DType::F16);
            assert_eq!(embedding.shape, [151_936, 2_048]);
        }
    }
}
