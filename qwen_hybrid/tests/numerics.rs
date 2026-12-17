use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::kernels::{decode_f16, f16_matvec, rms_norm};
use std::path::PathBuf;

#[test]
fn decodes_f16_normals_subnormals_and_special_values() {
    assert_eq!(decode_f16(&[0x00, 0x3c]).unwrap(), [1.0]);
    assert_eq!(decode_f16(&[0x00, 0x80]).unwrap(), [-0.0]);
    assert_eq!(decode_f16(&[0x01, 0x00]).unwrap(), [2.0f32.powi(-24)]);
    assert!(decode_f16(&[0x00, 0x7c]).unwrap()[0].is_infinite());
    assert!(decode_f16(&[0x01, 0x7e]).unwrap()[0].is_nan());
    assert!(decode_f16(&[0]).is_err());
}

#[test]
fn multiplies_row_major_f16_weights_by_a_vector() {
    // Rows: [1, -2] and [0.5, 3].
    let weights = [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0x00, 0x42];
    let output = f16_matvec(&[1.0, 2.0], &weights, 2).unwrap();
    assert_eq!(output, [-3.0, 6.5]);
}

#[test]
fn matches_numpy_for_a_real_f16_attention_projection() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let checkpoint = Checkpoint::open(&root).unwrap();
    let name = "model.layers.0.self_attn.q_proj.weight";
    let tensor = checkpoint.tensor(name).unwrap();
    let mut weights = vec![0; tensor.nbytes as usize];
    checkpoint.read_tensor(name, &mut weights).unwrap();
    let input = (0..2048)
        .map(|i| (i % 19 - 9) as f32 / 11.0)
        .collect::<Vec<_>>();
    let output = f16_matvec(&input, &weights, 4096).unwrap();
    let expected = [
        0.12677515,
        -0.35477948,
        0.02961957,
        0.355_226_8,
        0.07512115,
        0.16629177,
        0.229_948_1,
        0.12231489,
        0.460_767_1,
        -0.31754485,
        0.10749196,
        0.05759602,
        -0.13196224,
        0.01817925,
        -0.09123293,
        -0.21081328,
    ];
    for (got, want) in output.iter().zip(expected) {
        assert!((got - want).abs() < 0.001, "{got} != {want}");
    }
    let sum: f64 = output[..64].iter().map(|value| f64::from(*value)).sum();
    assert!((sum + 0.831206).abs() < 0.001, "{sum}");
}

#[test]
fn matches_numpy_for_a_real_input_rms_norm() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let checkpoint = Checkpoint::open(&root).unwrap();
    let name = "model.layers.0.input_layernorm.weight";
    let tensor = checkpoint.tensor(name).unwrap();
    let mut raw = vec![0; tensor.nbytes as usize];
    checkpoint.read_tensor(name, &mut raw).unwrap();
    let weights = decode_f16(&raw).unwrap();
    let input = (0..2048)
        .map(|i| (i % 19 - 9) as f32 / 11.0)
        .collect::<Vec<_>>();
    let output = rms_norm(&input, &weights, 1e-6).unwrap();
    let expected = [
        0.00004921007,
        0.0012324518,
        -0.0009564049,
        -0.001_012_172,
        0.00007667969,
        -0.00010456322,
        -0.009301944,
        0.00020633808,
        0.0000025814045,
        0.0,
        -0.00004844763,
        0.00070545316,
        0.009837308,
        -0.00024398084,
        0.00035377222,
        0.0013300441,
    ];
    for (got, want) in output.iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "{got} != {want}");
    }
    let sum: f64 = output[..64].iter().map(|value| f64::from(*value)).sum();
    assert!((sum + 0.0016229182).abs() < 1e-5, "{sum}");
}

#[test]
fn rms_norm_accumulates_mean_square_in_double_precision() {
    let mut input = vec![0.5; 100_000];
    input.insert(0, 4096.0);
    let weights = vec![1.0; input.len()];
    let expected_mean_square =
        (4096.0f64.powi(2) + 100_000.0 * 0.5f64.powi(2)) / input.len() as f64;
    let expected = 0.5 / (expected_mean_square + 1e-6).sqrt();

    let output = rms_norm(&input, &weights, 1e-6).unwrap();

    assert!((f64::from(output[1]) - expected).abs() < 1e-8);
}

#[test]
fn computes_weighted_rms_norm() {
    let output = rms_norm(&[3.0, 4.0], &[1.0, 2.0], 1e-6).unwrap();
    assert!((output[0] - 0.848_528_1).abs() < 1e-6);
    assert!((output[1] - 2.262_741_8).abs() < 1e-6);
}
