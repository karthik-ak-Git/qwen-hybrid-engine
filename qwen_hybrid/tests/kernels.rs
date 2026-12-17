use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::kernels::{expert_ffn, int4_matvec};
use std::path::PathBuf;

#[test]
fn computes_gated_int4_expert_feed_forward() {
    let input = [1.0; 64];
    let packed = [0x11; 64 * 64 * 3 / 2];
    let scales = [1.0; 64 * 3];

    let output = expert_ffn(&input, &packed, &scales, 64, 64).unwrap();

    assert_eq!(output, [262144.0; 64]);
}

#[test]
fn decodes_signed_pairwise_int4_and_group_scales() {
    let mut packed = vec![0xF1; 32]; // even inputs +1, odd inputs -1
    packed[0] = 0xF1;
    let input = (0..64)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect::<Vec<_>>();

    let output = int4_matvec(&input, &packed, &[0.5], 1, 64).unwrap();

    assert_eq!(output, [32.0]);
}

#[test]
fn matches_numpy_reference_for_a_real_packed_expert_matrix() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let checkpoint = Checkpoint::open(&root).unwrap();
    let weight_name = "model.layers.0.mlp.experts.0.merged_weight";
    let scale_name = "model.layers.0.mlp.experts.0.qs";
    let mut packed = vec![0; checkpoint.tensor(weight_name).unwrap().nbytes as usize];
    let mut raw_scales = vec![0; checkpoint.tensor(scale_name).unwrap().nbytes as usize];
    checkpoint.read_tensor(weight_name, &mut packed).unwrap();
    checkpoint.read_tensor(scale_name, &mut raw_scales).unwrap();
    let (scale_chunks, remainder) = raw_scales.as_chunks::<4>();
    assert!(remainder.is_empty());
    let scales = scale_chunks
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    let input = (0..2048)
        .map(|i| (i % 23 - 11) as f32 / 17.0)
        .collect::<Vec<_>>();
    let output = int4_matvec(
        &input,
        &packed[..768 * 2048 / 2],
        &scales[..768 * 32],
        768,
        64,
    )
    .unwrap();
    let expected = [
        0.16400513,
        -0.27402225,
        -0.10952696,
        0.03905828,
        0.425_606_6,
        -0.00592294,
        -0.35649055,
        -0.21593326,
        0.14461735,
        -0.583_217,
        0.431_862_1,
        -0.10349511,
        0.00905156,
        0.07425582,
        0.755_477_7,
        -0.02753243,
    ];
    for (got, want) in output.iter().zip(expected) {
        assert!((got - want).abs() < 0.001, "{got} != {want}");
    }
    let sum: f64 = output[..64].iter().map(|value| f64::from(*value)).sum();
    assert!((sum - 2.17261851).abs() < 0.001, "{sum}");
}

#[test]
fn matches_numpy_reference_for_a_real_expert_ffn() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let checkpoint = Checkpoint::open(&root).unwrap();
    let weight_name = "model.layers.0.mlp.experts.0.merged_weight";
    let scale_name = "model.layers.0.mlp.experts.0.qs";
    let mut packed = vec![0; checkpoint.tensor(weight_name).unwrap().nbytes as usize];
    let mut raw_scales = vec![0; checkpoint.tensor(scale_name).unwrap().nbytes as usize];
    checkpoint.read_tensor(weight_name, &mut packed).unwrap();
    checkpoint.read_tensor(scale_name, &mut raw_scales).unwrap();
    let (scale_chunks, remainder) = raw_scales.as_chunks::<4>();
    assert!(remainder.is_empty());
    let scales = scale_chunks
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    let input = (0..2048)
        .map(|i| (i % 23 - 11) as f32 / 17.0)
        .collect::<Vec<_>>();
    let output = expert_ffn(&input, &packed, &scales, 768, 64).unwrap();
    let expected = [
        -0.07053359,
        0.03609753,
        0.21559098,
        -0.07035199,
        0.021_292_6,
        0.04220832,
        -0.02274664,
        0.07145287,
        0.05214791,
        0.07904281,
        0.08764722,
        0.03392744,
        0.02005478,
        0.00642780,
        -0.07956084,
        0.03849426,
    ];
    for (got, want) in output.iter().zip(expected) {
        assert!((got - want).abs() < 0.001, "{got} != {want}");
    }
    let sum: f64 = output[..64].iter().map(|value| f64::from(*value)).sum();
    assert!((sum + 0.08704547).abs() < 0.001, "{sum}");
}

#[test]
fn rejects_inconsistent_int4_tensor_geometry() {
    assert!(int4_matvec(&[1.0; 63], &[0; 32], &[1.0], 1, 64).is_err());
}
