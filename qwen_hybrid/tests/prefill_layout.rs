use qwen_hybrid::kernels::{f16_gemm_batch, f16_matvec};

#[test]
fn batched_projection_matches_sequential_rows() {
    let weights: Vec<u8> = (0..37 * 5)
        .flat_map(|i| (0x3800u16 + i * 7).to_le_bytes())
        .collect();
    let rows: Vec<Vec<f32>> = (0..128)
        .map(|i| {
            (0..37)
                .map(|j| ((i * 13 + j) % 23) as f32 / 7.0 - 1.0)
                .collect()
        })
        .collect();
    let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
    let expected: Vec<_> = refs
        .iter()
        .map(|x| f16_matvec(x, &weights, 5).unwrap())
        .collect();
    for n in [1, 7, 32, 65, 128] {
        assert_eq!(
            f16_gemm_batch(&refs[..n], &weights, 5).unwrap(),
            expected[..n]
        );
    }
}
