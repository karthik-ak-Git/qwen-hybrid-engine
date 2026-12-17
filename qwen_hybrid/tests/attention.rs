use qwen_hybrid::attention::{apply_rope, gqa_attention, route_topk};
use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::kernels::{decode_f16, f16_matvec, rms_norm};
use qwen_hybrid::model::ModelConfig;
use std::path::PathBuf;

#[test]
fn applies_qwen_half_split_rope_at_configured_position() {
    let mut head = [1.0, 2.0, 3.0, 4.0];
    apply_rope(&mut head, 3, 4, 10_000.0).unwrap();
    let expected: [f32; 4] = [-1.413_352_5, 1.879_118_1, -2.828_857_5, 4.058_191_3];
    for (got, want) in head.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "{got} != {want}");
    }
}

#[test]
fn maps_gqa_query_heads_to_repeated_key_value_heads() {
    let query = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0];
    // [sequence=2, kv_heads=2, head_dim=2]
    let keys = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let values = [10.0, 0.0, 0.0, 10.0, 0.0, 20.0, 20.0, 0.0];

    let output = gqa_attention(&query, &keys, &values, 2, 2).unwrap();

    let expected_scores = [
        0.707_106_77,
        0.0,
        0.0,
        0.707_106_77,
        0.707_106_77,
        0.707_106_77,
        0.707_106_77,
        -0.707_106_77,
    ];
    let expected_context = [
        6.697_615_6,
        6.604_769,
        3.302_384_6,
        13.395_231,
        10.0,
        5.0,
        3.911_406_3,
        8.044_297,
    ];
    for (got, want) in output.scores.iter().zip(expected_scores) {
        assert!((got - want).abs() < 1e-6, "score {got} != {want}");
    }
    for (got, want) in output.context.iter().zip(expected_context) {
        assert!((got - want).abs() < 1e-5, "context {got} != {want}");
    }
}

#[test]
fn selects_exact_topk_in_stable_order_and_renormalizes_weights() {
    let routes = route_topk(&[2.0, 2.0, 1.0, -1.0], 3).unwrap();
    assert_eq!(
        routes.iter().map(|route| route.0).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    let expected = [0.422_318_8, 0.422_318_8, 0.155_362_4];
    for ((_, got), want) in routes.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "weight {got} != {want}");
    }
    assert!((routes.iter().map(|route| route.1).sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn matches_numpy_for_real_qwen3_attention_and_router_intermediates() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let config = ModelConfig::load(&root).unwrap();
    let checkpoint = Checkpoint::open(&root).unwrap();
    let read = |name: &str| {
        let mut bytes = vec![0; checkpoint.tensor(name).unwrap().nbytes as usize];
        checkpoint.read_tensor(name, &mut bytes).unwrap();
        bytes
    };
    let q_weights = read("model.layers.0.self_attn.q_proj.weight");
    let k_weights = read("model.layers.0.self_attn.k_proj.weight");
    let v_weights = read("model.layers.0.self_attn.v_proj.weight");
    let q_norm = decode_f16(&read("model.layers.0.self_attn.q_norm.weight")).unwrap();
    let k_norm = decode_f16(&read("model.layers.0.self_attn.k_norm.weight")).unwrap();
    let router = read("model.layers.0.mlp.gate.weight");
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut last_query = Vec::new();
    let mut last_q_projection = Vec::new();
    let mut last_q_normalized = Vec::new();
    let mut last_k_rotated = Vec::new();
    let mut last_router_logits = Vec::new();

    for position in 0..3 {
        let input = (0..config.hidden as usize)
            .map(|index| ((index % 19) as i32 - 9) as f32 / 11.0 + position as f32 * 0.007)
            .collect::<Vec<_>>();
        let q_projection = f16_matvec(
            &input,
            &q_weights,
            (config.query_heads * config.head_dim) as usize,
        )
        .unwrap();
        let k_projection = f16_matvec(
            &input,
            &k_weights,
            (config.kv_heads * config.head_dim) as usize,
        )
        .unwrap();
        let v_projection = f16_matvec(
            &input,
            &v_weights,
            (config.kv_heads * config.head_dim) as usize,
        )
        .unwrap();
        let mut q_heads = Vec::new();
        for head in 0..config.query_heads as usize {
            let start = head * config.head_dim as usize;
            let mut q = rms_norm(
                &q_projection[start..start + config.head_dim as usize],
                &q_norm,
                config.rms_epsilon as f32,
            )
            .unwrap();
            if position == 2 && head == 0 {
                last_q_normalized = q[..8].to_vec();
            }
            apply_rope(
                &mut q,
                position,
                config.rotary_dim as usize,
                config.rope_theta as f32,
            )
            .unwrap();
            q_heads.extend(q);
        }
        for head in 0..config.kv_heads as usize {
            let start = head * config.head_dim as usize;
            let mut k = rms_norm(
                &k_projection[start..start + config.head_dim as usize],
                &k_norm,
                config.rms_epsilon as f32,
            )
            .unwrap();
            apply_rope(
                &mut k,
                position,
                config.rotary_dim as usize,
                config.rope_theta as f32,
            )
            .unwrap();
            if position == 2 && head == 0 {
                last_k_rotated = k[..8].to_vec();
            }
            keys.extend(k);
        }
        values.extend(v_projection);
        if position == 2 {
            last_q_projection = q_projection[..8].to_vec();
            last_query = q_heads;
            last_router_logits = f16_matvec(&input, &router, config.experts as usize).unwrap();
        }
    }

    let output = gqa_attention(
        &last_query,
        &keys,
        &values,
        config.kv_heads as usize,
        config.head_dim as usize,
    )
    .unwrap();
    assert_reference(
        "Q projection",
        &last_q_projection,
        &[
            0.132_428_1,
            -0.362_276,
            0.031_978_59,
            0.353_501_6,
            0.080_888_58,
            0.164_442_72,
            0.227_150_5,
            0.124_787_31,
        ],
        1e-3,
    );
    assert_reference(
        "Q RMSNorm",
        &last_q_normalized,
        &[
            0.237_435_8,
            -2.677_926,
            0.183_072_02,
            1.523_362_2,
            0.402_008_77,
            0.879_335_8,
            0.993_161_1,
            0.533_827,
        ],
        1e-3,
    );
    assert_reference(
        "rotated Q",
        &last_query[..8],
        &[
            -3.837_525_1,
            0.128_735_78,
            -1.096_249_3,
            1.880_496_5,
            -0.977_521_3,
            1.477_080_8,
            1.084_258_7,
            0.430_498_27,
        ],
        1e-3,
    );
    assert_reference(
        "rotated K",
        &last_k_rotated,
        &[
            -2.811_902_5,
            -0.334_696_5,
            3.270_985_4,
            -1.445_735,
            1.560_343_6,
            1.593_964_5,
            -0.313_181_46,
            0.604_773_3,
        ],
        1e-3,
    );
    assert_reference(
        "GQA scores",
        &output.scores[..3],
        &[-1.201_807_5, -0.051_597_82, 1.104_018_3],
        1e-3,
    );
    assert_reference(
        "GQA probabilities",
        &output.probabilities[..3],
        &[0.070_465_64, 0.222_590_74, 0.706_943_63],
        1e-3,
    );
    assert_reference(
        "GQA context",
        &output.context[..16],
        &[
            0.335_069_48,
            -0.129_452_12,
            0.150_944_46,
            0.429_598_5,
            -0.064_737_66,
            0.215_769_83,
            -0.273_394_38,
            0.171_619_19,
            0.078_246_65,
            0.249_159_41,
            0.284_315_17,
            -0.151_795_64,
            -0.075_538_82,
            -0.315_186_14,
            0.416_764_97,
            0.334_900_14,
        ],
        1e-3,
    );
    assert_reference(
        "router logits",
        &last_router_logits[..16],
        &[
            1.194_634_4,
            -1.803_150_3,
            -0.764_567_3,
            0.470_212_04,
            0.416_887_16,
            0.847_826_1,
            -1.623_437_2,
            -1.034_510_4,
            1.849_733_4,
            -0.096_790_28,
            1.842_021_7,
            0.288_647_6,
            0.488_943_76,
            -0.757_333_4,
            -0.184_827_9,
            1.451_166_6,
        ],
        1e-3,
    );
    let routes = route_topk(&last_router_logits, config.top_k as usize).unwrap();
    assert_eq!(
        routes.iter().map(|route| route.0).collect::<Vec<_>>(),
        [109, 95, 112, 45, 42, 19, 127, 60]
    );
    assert_reference(
        "normalized router weights",
        &routes.iter().map(|route| route.1).collect::<Vec<_>>(),
        &[
            0.341_601_64,
            0.125_845_95,
            0.111_512_64,
            0.093_736_54,
            0.087_692_97,
            0.080_645_57,
            0.079_800_73,
            0.079_163_976,
        ],
        1e-3,
    );
}

fn assert_reference(label: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    let max_error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0f32, f32::max);
    eprintln!("{label}: max_abs_error={max_error:.6e}");
    assert!(max_error <= tolerance, "{label}: max_abs_error={max_error}");
}

#[test]
fn rejects_invalid_attention_and_routing_inputs() {
    assert!(apply_rope(&mut [1.0, 2.0, 3.0], 0, 3, 10_000.0).is_err());
    assert!(gqa_attention(&[1.0, 2.0], &[1.0], &[1.0], 1, 2).is_err());
    assert!(route_topk(&[1.0, f32::NAN], 1).is_err());
    assert!(route_topk(&[1.0], 0).is_err());
}
