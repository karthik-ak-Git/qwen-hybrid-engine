use qwen_hybrid::inference::{
    draft_ngram, gpu_should_use, greedy_token, sample_token, CpuRuntime, ExpertBackend,
    SamplingParams,
};
use std::path::PathBuf;

#[test]
#[ignore = "checkpoint prompt and verification parity"]
fn grouped_logits_and_exact_replay() {
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let mut r = CpuRuntime::load(&root).unwrap();
    r.set_expert_backend(ExpertBackend::GpuForce).unwrap();
    let a = r.generate("Hello", 1).unwrap();
    let b = r.generate_with_prefix_reuse("Hello", 1).unwrap();
    assert_eq!(a.token_ids, b.token_ids);
    assert_eq!(b.cached_prompt_tokens, 1);
    assert!(r.token_durations().is_empty());
    let ids = [9707, 271, 40];
    r.reset();
    let batch = r.forward_block(&ids).unwrap();
    r.reset();
    for (id, row) in ids.into_iter().zip(batch) {
        let scalar = r.forward_token(id).unwrap();
        let max = scalar
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("id={id} max_logit_error={max}");
        assert!(scalar == row);
    }
}

#[test]
#[ignore = "full 48-layer checkpoint CPU+GPU parity; run explicitly in release (single sequential runtime)"]
fn full_checkpoint_forward_and_generation_cpu_and_gpu() {
    let root = PathBuf::from(std::env::var_os("QWEN3_MODEL_DIR").unwrap());
    let mut runtime = CpuRuntime::load(&root).unwrap();
    let logits = runtime.forward_token(9707).unwrap();
    assert_eq!(logits.len(), 151_936);
    assert!(logits.iter().all(|value| value.is_finite()));
    let expected_ids = [271, 25, 9754, 198, 11318, 11, 33605, 84238];
    let expected_logits = [
        6.268_364,
        5.864_022,
        5.108_386,
        4.894_658,
        4.771_599,
        4.731_894_5,
        4.401_669_5,
        4.384_345,
    ];
    let actual_logits = expected_ids
        .iter()
        .map(|&id| logits[id as usize])
        .collect::<Vec<_>>();
    assert_reference(
        "full-model top logits",
        &actual_logits,
        &expected_logits,
        0.002,
    );
    assert_eq!(greedy_token(&logits).unwrap(), 271);

    // CPU generation.
    let result = runtime.generate("Hello", 2).unwrap();
    assert_eq!(result.token_ids, [271, 40]);
    // No wasted forward after the final generated token: prompt (pos 0) and
    // the first generated token (pos 1) were forwarded, leaving cursor at 2.
    assert_eq!(runtime.next_position(), 2);

    // GPU-assisted generation on the same runtime must produce identical
    // tokens via actually-dispatched GPU expert batches.
    runtime.set_expert_backend(ExpertBackend::GpuForce).unwrap();
    let gpu_result = runtime.generate("Hello", 2).unwrap();
    assert_eq!(gpu_result.token_ids, [271, 40]);
    assert_eq!(runtime.next_position(), 2);
    let stats = runtime.gpu_stats().expect("GPU executor stats");
    assert_eq!(stats.batches, 96);
    assert_eq!(stats.experts, 768);
    assert_eq!(stats.dispatches, 3072);
    assert!(stats.host_ms > 0.0);
    eprintln!("gpu_generation_stats={stats:?}");

    // Batched block forward must match sequential forwards token-for-token.
    runtime.set_expert_backend(ExpertBackend::Cpu).unwrap();
    runtime.reset();
    let block_logits = runtime.forward_block(&[9707, 271, 40]).unwrap();
    runtime.reset();
    let mut max_block_error = 0.0f32;
    for (index, token) in [9707, 271, 40].iter().enumerate() {
        let sequential = runtime.forward_token(*token).unwrap();
        for (actual, expected) in block_logits[index].iter().zip(&sequential) {
            max_block_error = max_block_error.max((actual - expected).abs());
        }
    }
    eprintln!("block_vs_sequential max_abs_error={max_block_error:.3e}");
    assert!(
        max_block_error <= 0.002,
        "block logits diverge: {max_block_error}"
    );

    // Speculative generation must emit exactly the sequential greedy tokens.
    let (spec_gen, spec_stats) = runtime.generate_speculative("Hello", 16, 4).unwrap();
    let seq_gen = runtime.generate("Hello", 16).unwrap();
    assert_eq!(spec_gen.token_ids, seq_gen.token_ids);
    assert!(spec_stats.accepted_tokens > 0);
    assert!(spec_stats.passes > 0);
    eprintln!(
        "speculative_stats={spec_stats:?} tokens={:?}",
        spec_gen.token_ids
    );

    // GPU batched speculative verification must emit identical tokens.
    runtime.set_expert_backend(ExpertBackend::GpuForce).unwrap();
    let (gpu_spec_gen, gpu_spec_stats) = runtime.generate_speculative("Hello", 16, 4).unwrap();
    assert_eq!(gpu_spec_gen.token_ids, seq_gen.token_ids);
    assert!(gpu_spec_stats.passes > 0);
    let gpu_stats = runtime.gpu_stats().expect("GPU executor stats");
    assert!(gpu_stats.batches >= 96);
    eprintln!(
        "gpu_speculative_stats={gpu_spec_stats:?} gpu_batches={}",
        gpu_stats.batches
    );

    // KV prefix reuse: an extended prompt sharing the previous request's
    // prefix must produce identical tokens to a cold forward.
    runtime.set_expert_backend(ExpertBackend::Cpu).unwrap();
    let first = runtime.generate("Hello", 8).unwrap();
    assert_eq!(first.cached_prompt_tokens, 0);
    let extended = "Hello\n\nI have a question about the following code:";
    let reused = runtime.generate_with_prefix_reuse(extended, 8).unwrap();
    runtime.reset();
    let fresh = runtime.generate(extended, 8).unwrap();
    assert_eq!(reused.token_ids, fresh.token_ids);
    assert!(reused.cached_prompt_tokens > 0);

    // Streaming deltas concatenate to the non-streaming text, and a
    // cancelled stream leaves the runtime usable with correct tokens.
    let mut streamed = String::new();
    let streamed_gen = runtime
        .generate_streaming(
            "Hello",
            8,
            false,
            &SamplingParams::default(),
            &mut |delta| {
                streamed.push_str(delta);
                true
            },
        )
        .unwrap();
    assert_eq!(streamed, streamed_gen.text);
    assert_eq!(streamed_gen.token_ids, first.token_ids);
    let mut callbacks = 0usize;
    let cancelled = runtime
        .generate_streaming(
            "Hello",
            8,
            false,
            &SamplingParams::default(),
            &mut |_delta| {
                callbacks += 1;
                callbacks < 2
            },
        )
        .unwrap();
    assert!(cancelled.token_ids.len() <= 3);
    let after = runtime.generate("Hello", 2).unwrap();
    assert_eq!(after.token_ids, [271, 40]);
}

#[test]
fn ngram_draft_uses_longest_earlier_match() {
    assert_eq!(draft_ngram(&[1, 2, 3, 1, 2, 3, 1, 2], 3), [3, 1, 2]);
    assert_eq!(draft_ngram(&[7, 8, 7], 4), [8, 7]);
    assert!(draft_ngram(&[5], 4).is_empty());
    assert!(draft_ngram(&[], 4).is_empty());
    assert!(draft_ngram(&[1, 2, 3], 0).is_empty());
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
fn gpu_dispatch_policy_uses_gpu_only_when_measured_faster() {
    assert!(!gpu_should_use(ExpertBackend::Cpu, Some(10.0), Some(1.0)));
    assert!(gpu_should_use(ExpertBackend::GpuForce, None, None));
    // Auto: no GPU measurement yet -> probe once CPU baseline exists.
    assert!(gpu_should_use(ExpertBackend::GpuAuto, Some(10.0), None));
    assert!(!gpu_should_use(ExpertBackend::GpuAuto, None, None));
    // Auto: GPU must be at least 10% faster than CPU EWMA.
    assert!(gpu_should_use(
        ExpertBackend::GpuAuto,
        Some(10.0),
        Some(8.0)
    ));
    assert!(!gpu_should_use(
        ExpertBackend::GpuAuto,
        Some(10.0),
        Some(9.5)
    ));
    assert!(!gpu_should_use(
        ExpertBackend::GpuAuto,
        Some(10.0),
        Some(12.0)
    ));
}

#[test]
fn sampling_at_zero_temperature_is_greedy_and_positive_temperature_varies() {
    let logits = [0.0, 2.0, 1.0, -1.0];
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let greedy = SamplingParams::default();
    for _ in 0..8 {
        assert_eq!(sample_token(&logits, &greedy, &mut rng).unwrap(), 1);
    }
    let warm = SamplingParams {
        temperature: 0.7,
        top_p: 1.0,
        stop: Vec::new(),
    };
    let mut seen = std::collections::HashSet::new();
    for _ in 0..32 {
        let tok = sample_token(&logits, &warm, &mut rng).unwrap();
        assert!(tok < 4);
        seen.insert(tok);
    }
    assert!(seen.len() > 1, "positive temperature should vary tokens");
    let truncated = SamplingParams {
        temperature: 0.7,
        top_p: 0.5,
        stop: Vec::new(),
    };
    for _ in 0..16 {
        // top_p=0.5 keeps only the dominant token(s) here.
        let tok = sample_token(&logits, &truncated, &mut rng).unwrap();
        assert_eq!(tok, 1);
    }
}

#[test]
fn greedy_decode_chooses_lowest_token_id_on_a_tie() {
    assert_eq!(greedy_token(&[0.2, 1.5, 1.5, -2.0]).unwrap(), 1);
}

#[test]
fn greedy_decode_rejects_empty_or_non_finite_logits() {
    assert!(greedy_token(&[]).is_err());
    assert!(greedy_token(&[0.0, f32::NAN]).is_err());
}
