use qwen_hybrid::{checkpoint::Checkpoint, model::ModelConfig, safetensors::DType};
use std::path::PathBuf;

#[test]
#[ignore = "requires QWEN_MODEL_DIR"]
fn validate_real_banks() {
    let dir = PathBuf::from(std::env::var_os("QWEN_MODEL_DIR").unwrap());
    let model = ModelConfig::load(&dir).unwrap();
    let checkpoint = Checkpoint::open(&dir).unwrap();
    let mut banks = vec![vec![0u8; model.experts as usize]; model.layers as usize];
    let mut bytes = vec![0u64; banks.len()];
    let elements = 3 * model.hidden * model.expert_width;
    let mut sampled = std::collections::HashSet::new();
    for entry in checkpoint.weight_index() {
        if let (Some(layer), Some(expert)) = (entry.layer, entry.expert) {
            let (bit, dtype, size) = match entry.format {
                "colibri-int4" => (1, DType::U8, elements / 2),
                "colibri-scales" => (2, DType::F32, elements / model.expert_group_size),
                _ => panic!("unexpected expert tensor"),
            };
            assert_eq!(entry.dtype, dtype);
            assert_eq!(entry.shape, [size]);
            assert_eq!(banks[layer][expert] & bit, 0);
            banks[layer][expert] |= bit;
            bytes[layer] += entry.byte_length;
        }
        if entry.byte_length <= 4 << 20
            && sampled.insert((entry.shard_id, entry.format, entry.dtype as u8))
        {
            let mut buf = vec![0; entry.byte_length as usize];
            checkpoint.read_indexed(&entry, &mut buf).unwrap();
            checkpoint
                .with_tensor_bytes(&entry.name, |trusted| assert!(trusted == buf))
                .unwrap();
        }
    }
    assert!(banks.iter().flatten().all(|&flags| flags == 3));
    assert!(bytes.iter().all(|&size| size == bytes[0]));
    println!(
        "layers={} bank_bytes={} samples={}",
        banks.len(),
        bytes[0],
        sampled.len()
    );
}
