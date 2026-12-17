use qwen_hybrid::checkpoint::Checkpoint;
use qwen_hybrid::layer::{forward_layer, LayerKvCache};
use qwen_hybrid::model::ModelConfig;
use std::path::PathBuf;

#[test]
fn runs_layer_zero_with_real_weights_and_updates_kv_cache() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let config = ModelConfig::load(&root).unwrap();
    let checkpoint = Checkpoint::open(&root).unwrap();
    config.validate_checkpoint(&checkpoint).unwrap();
    let input = (0..config.hidden as usize)
        .map(|index| ((index % 19) as i32 - 9) as f32 / 11.0)
        .collect::<Vec<_>>();
    let mut cache = LayerKvCache::default();

    let result = forward_layer(&checkpoint, &config, 0, 0, &input, &mut cache).unwrap();

    assert_eq!(
        result
            .routes
            .iter()
            .map(|route| route.0)
            .collect::<Vec<_>>(),
        [109, 45, 60, 112, 95, 8, 127, 42]
    );
    assert_reference(
        "layer router weights",
        &result
            .routes
            .iter()
            .map(|route| route.1)
            .collect::<Vec<_>>(),
        &[
            0.177_408_38,
            0.157_736_75,
            0.121_987_54,
            0.120_291_16,
            0.118_244_54,
            0.102_693_12,
            0.101_822_65,
            0.099_815_82,
        ],
        1e-3,
    );
    assert_reference(
        "cached K",
        &cache.keys()[..8],
        &[
            1.213_343_7,
            -0.191_953_35,
            -1.269_126_7,
            -1.243_959_9,
            1.462_186_9,
            0.304_169_95,
            -0.759_814_1,
            1.586_016_9,
        ],
        1e-3,
    );
    assert_reference(
        "cached V",
        &cache.values()[..8],
        &[
            0.001_605_341,
            -0.002_513_100_4,
            -0.004_850_149,
            0.003_737_255_7,
            -0.002_908_141_8,
            0.006_245_257_3,
            -0.003_586_206_8,
            -0.000_256_714_3,
        ],
        1e-3,
    );
    assert_reference(
        "layer output",
        &result.hidden[..16],
        &[
            -0.812_200_9,
            -0.711_358_1,
            -0.624_516_7,
            -0.540_880_56,
            -0.462_225_88,
            -0.374_382_88,
            -0.277_860_08,
            -0.173_427_2,
            -0.107_220_42,
            -0.001_512_485_1,
            0.065_486_416,
            0.182_031,
            0.265_279_1,
            0.364_461_15,
            0.469_968,
            0.539_832_6,
        ],
        0.002,
    );
    assert!((result.hidden[..64].iter().sum::<f32>() + 3.801_524_6).abs() < 0.002);
    assert_eq!(cache.next_position(), 1);
    assert_eq!(
        cache.keys().len(),
        (config.kv_heads * config.head_dim) as usize
    );
    assert_eq!(
        cache.values().len(),
        (config.kv_heads * config.head_dim) as usize
    );
}

#[test]
fn runs_two_layers_over_two_tokens_with_independent_kv_caches() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let config = ModelConfig::load(&root).unwrap();
    let checkpoint = Checkpoint::open(&root).unwrap();
    let mut caches = [LayerKvCache::default(), LayerKvCache::default()];
    let mut final_output = Vec::new();
    let mut final_routes = Vec::new();

    for position in 0..2 {
        let token = (0..config.hidden as usize)
            .map(|index| ((index % 19) as i32 - 9) as f32 / 11.0 + position as f32 * 0.007)
            .collect::<Vec<_>>();
        let layer_zero =
            forward_layer(&checkpoint, &config, 0, position, &token, &mut caches[0]).unwrap();
        let layer_one = forward_layer(
            &checkpoint,
            &config,
            1,
            position,
            &layer_zero.hidden,
            &mut caches[1],
        )
        .unwrap();
        if position == 1 {
            assert_eq!(
                layer_zero
                    .routes
                    .iter()
                    .map(|route| route.0)
                    .collect::<Vec<_>>(),
                [109, 45, 112, 60, 95, 8, 127, 42]
            );
            assert_eq!(
                layer_one
                    .routes
                    .iter()
                    .map(|route| route.0)
                    .collect::<Vec<_>>(),
                [38, 44, 123, 71, 18, 5, 118, 31]
            );
            final_output = layer_one.hidden;
            final_routes = layer_one.routes;
        }
    }

    assert_reference(
        "two-layer two-token output",
        &final_output[..16],
        &[
            -0.781_953_7,
            -0.715_704_4,
            -0.610_051_4,
            -0.553_154_4,
            -0.493_231_06,
            -0.378_548_1,
            -0.273_352_27,
            -0.139_094_11,
            -0.085_769_2,
            -0.021_064_628,
            0.054_005_854,
            0.214_178_92,
            0.224_743_23,
            0.362_692_9,
            0.504_114_7,
            0.565_875_4,
        ],
        0.002,
    );
    assert!((final_output[..64].iter().sum::<f32>() + 3.275_174_8).abs() < 0.002);
    assert_reference(
        "layer-one position-one router weights",
        &final_routes.iter().map(|route| route.1).collect::<Vec<_>>(),
        &[
            0.162_724_88,
            0.125_333_25,
            0.123_717_58,
            0.122_153,
            0.118_151_07,
            0.116_702_51,
            0.115_908_34,
            0.115_309_37,
        ],
        1e-3,
    );
    for cache in &caches {
        assert_eq!(cache.next_position(), 2);
        assert_eq!(
            cache.keys().len(),
            (2 * config.kv_heads * config.head_dim) as usize
        );
        assert_eq!(cache.values().len(), cache.keys().len());
    }
    assert_reference(
        "layer-zero second cached K",
        &caches[0].keys()[config.kv_heads as usize * config.head_dim as usize..][..8],
        &[
            0.118_428_83,
            -1.461_783_2,
            -1.820_658_9,
            -1.496_239_5,
            1.714_250_8,
            0.899_016_6,
            -0.862_267_3,
            1.768_959_6,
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
