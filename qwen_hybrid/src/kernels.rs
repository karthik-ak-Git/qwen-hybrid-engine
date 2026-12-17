use rayon::prelude::*;

pub fn decode_f16(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err("F16 byte length must be even".into());
    }
    let (pairs, _) = bytes.as_chunks::<2>();
    Ok(pairs
        .iter()
        .map(|pair| f16_value(u16::from_le_bytes(*pair)))
        .collect())
}

pub fn f16_matvec(input: &[f32], weights: &[u8], output_width: usize) -> Result<Vec<f32>, String> {
    crate::profile::measure(crate::profile::Category::F16Matvec, || {
        f16_matvec_inner(input, weights, output_width)
    })
}

fn f16_matvec_inner(
    input: &[f32],
    weights: &[u8],
    output_width: usize,
) -> Result<Vec<f32>, String> {
    let input_width = input.len();
    let expected = input_width
        .checked_mul(output_width)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "F16 matrix size overflows".to_string())?;
    if input_width == 0 || output_width == 0 || weights.len() != expected {
        return Err("F16 matrix length does not match its dimensions".into());
    }
    let mut output = vec![0.0; output_width];
    let row_bytes = input_width * 2;
    let threads = worker_count(output_width, input_width * output_width);
    if threads <= 1 {
        for (row, value) in output.iter_mut().enumerate() {
            *value = f16_row(input, &weights[row * row_bytes..(row + 1) * row_bytes]);
        }
    } else {
        let chunk_rows = output_width.div_ceil(threads).max(1);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_index, out_chunk)| {
                for (local, value) in out_chunk.iter_mut().enumerate() {
                    let row = chunk_index * chunk_rows + local;
                    *value = f16_row(input, &weights[row * row_bytes..(row + 1) * row_bytes]);
                }
            });
    }
    Ok(output)
}

/// Batched F16 matvec for several input vectors sharing one weight matrix.
/// Each weight element is loaded once and applied to every input vector.
/// Per (input, row) summation order matches `f16_matvec` exactly.
pub fn f16_gemm_batch(
    inputs: &[&[f32]],
    weights: &[u8],
    output_width: usize,
) -> Result<Vec<Vec<f32>>, String> {
    crate::profile::measure(crate::profile::Category::F16Matvec, || {
        f16_gemm_batch_inner(inputs, weights, output_width)
    })
}

fn f16_gemm_batch_inner(
    inputs: &[&[f32]],
    weights: &[u8],
    output_width: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if inputs.is_empty() {
        return Err("batched GEMM requires at least one input".into());
    }
    let input_width = inputs[0].len();
    if input_width == 0 || inputs.iter().any(|input| input.len() != input_width) {
        return Err("batched GEMM inputs must share a non-empty width".into());
    }
    let expected = input_width
        .checked_mul(output_width)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "F16 matrix size overflows".to_string())?;
    if weights.len() != expected {
        return Err("F16 matrix length does not match its dimensions".into());
    }
    let batch = inputs.len();
    // Pack once per projection. Adjacent lanes now read adjacent tokens,
    // preserving the original column accumulation order for every output.
    let mut packed = vec![0.0f32; input_width * batch];
    for (column, lanes) in packed.chunks_exact_mut(batch).enumerate() {
        for (lane, input) in lanes.iter_mut().zip(inputs) {
            *lane = input[column];
        }
    }
    let row_bytes = input_width * 2;
    // Flat layout is [row][batch] so row chunks are contiguous per thread.
    let mut flat = vec![0.0f32; output_width * batch];
    let threads = worker_count(output_width, input_width * output_width * batch);
    let compute_rows = |flat_chunk: &mut [f32], first_row: usize| {
        for (local, row_out) in flat_chunk.chunks_mut(batch).enumerate() {
            let row = first_row + local;
            let row_weights = &weights[row * row_bytes..(row + 1) * row_bytes];
            let (pairs, _) = row_weights.as_chunks::<2>();
            for (pair, lanes) in pairs.iter().zip(packed.chunks_exact(batch)) {
                let weight = f16_value(u16::from_le_bytes(*pair));
                for (acc, value) in row_out.iter_mut().zip(lanes) {
                    *acc += *value * weight;
                }
            }
        }
    };
    if threads <= 1 {
        compute_rows(&mut flat, 0);
    } else {
        let chunk_rows = output_width.div_ceil(threads).max(1);
        flat.par_chunks_mut(chunk_rows * batch)
            .enumerate()
            .for_each(|(chunk_index, flat_chunk)| {
                compute_rows(flat_chunk, chunk_index * chunk_rows);
            });
    }
    let mut outputs = vec![vec![0.0f32; output_width]; batch];
    for (row, row_values) in flat.chunks(batch).enumerate() {
        for (b, value) in row_values.iter().enumerate() {
            outputs[b][row] = *value;
        }
    }
    Ok(outputs)
}

/// INT8 matvec with per-row scales: out[row] = sum_col input[col] *
/// (q[row,col] as f32) * scale[row]. Measured under the F16Matvec profile
/// category so dense-projection timing remains comparable.
pub fn int8_matvec(
    input: &[f32],
    quantized: &[i8],
    scales: &[f32],
    output_width: usize,
) -> Result<Vec<f32>, String> {
    crate::profile::measure(crate::profile::Category::F16Matvec, || {
        int8_matvec_inner(input, quantized, scales, output_width)
    })
}

fn int8_matvec_inner(
    input: &[f32],
    quantized: &[i8],
    scales: &[f32],
    output_width: usize,
) -> Result<Vec<f32>, String> {
    let input_width = input.len();
    if input_width == 0
        || output_width == 0
        || scales.len() != output_width
        || quantized.len() != input_width * output_width
    {
        return Err("INT8 matrix length does not match its dimensions".into());
    }
    let mut output = vec![0.0f32; output_width];
    let threads = worker_count(output_width, input_width * output_width);
    let compute_row = |row: usize| -> f32 {
        let scale = scales[row];
        let row_q = &quantized[row * input_width..(row + 1) * input_width];
        let mut sum = 0.0f32;
        for (activation, q) in input.iter().zip(row_q.iter()) {
            sum += activation * f32::from(*q) * scale;
        }
        sum
    };
    if threads <= 1 {
        for (row, value) in output.iter_mut().enumerate() {
            *value = compute_row(row);
        }
    } else {
        let chunk_rows = output_width.div_ceil(threads).max(1);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_index, out_chunk)| {
                for (local, value) in out_chunk.iter_mut().enumerate() {
                    *value = compute_row(chunk_index * chunk_rows + local);
                }
            });
    }
    Ok(output)
}

fn f16_row(input: &[f32], row_weights: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if input.len().is_multiple_of(8)
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("avx")
    {
        return unsafe { f16c_row(input, row_weights) };
    }
    let (pairs, _) = row_weights.as_chunks::<2>();
    let mut sum = 0.0f32;
    for (activation, pair) in input.iter().zip(pairs.iter()) {
        sum += activation * f16_value(u16::from_le_bytes(*pair));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16c_row(input: &[f32], weights: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = 0f32;
    for (x, w) in input.chunks_exact(8).zip(weights.chunks_exact(16)) {
        let values = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().cast()));
        let products = _mm256_mul_ps(values, _mm256_loadu_ps(x.as_ptr()));
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), products);
        // Keep left-to-right addition identical to the scalar path.
        for p in lanes {
            sum += p;
        }
    }
    sum
}

fn worker_count(output_width: usize, total_elements: usize) -> usize {
    if output_width < 256 || total_elements < 65_536 {
        return 1;
    }
    rayon::current_num_threads().min(output_width)
}

pub fn rms_norm(input: &[f32], weights: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    crate::profile::measure(crate::profile::Category::RmsNorm, || {
        rms_norm_inner(input, weights, epsilon)
    })
}

fn rms_norm_inner(input: &[f32], weights: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() || input.len() != weights.len() || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("invalid RMSNorm dimensions or epsilon".into());
    }
    let mean_square = (input
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        / input.len() as f64) as f32;
    let inverse_rms = (mean_square + epsilon).sqrt().recip();
    Ok(input
        .iter()
        .zip(weights)
        .map(|(value, weight)| value * inverse_rms * weight)
        .collect())
}

#[inline(always)]
fn f16_value(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x03ff);
    let result = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let value = (fraction as f32) * 2.0f32.powi(-24);
            return if sign == 0 { value } else { -value };
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(result)
}

pub fn expert_ffn(
    input: &[f32],
    packed: &[u8],
    scales: &[f32],
    expert_width: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    let hidden = input.len();
    if hidden == 0 || expert_width == 0 || group_size == 0 {
        return Err("invalid expert dimensions".into());
    }
    let gate_bytes = expert_width
        .checked_mul(hidden / 2)
        .filter(|_| hidden.is_multiple_of(2))
        .ok_or_else(|| "expert gate/up size overflows or has an odd hidden width".to_string())?;
    let down_bytes = hidden
        .checked_mul(expert_width / 2)
        .filter(|_| expert_width.is_multiple_of(2))
        .ok_or_else(|| "expert down size overflows or has an odd intermediate width".to_string())?;
    let gate_scales = expert_width
        .checked_mul(hidden / group_size)
        .filter(|_| hidden.is_multiple_of(group_size))
        .ok_or_else(|| "expert hidden width is not divisible by scale group size".to_string())?;
    let down_scales = hidden
        .checked_mul(expert_width / group_size)
        .filter(|_| expert_width.is_multiple_of(group_size))
        .ok_or_else(|| {
            "expert intermediate width is not divisible by scale group size".to_string()
        })?;
    if packed.len() != 2 * gate_bytes + down_bytes || scales.len() != 2 * gate_scales + down_scales
    {
        return Err("expert payload or scales do not match its dimensions".into());
    }

    let gate_weights = &packed[..gate_bytes];
    let up_weights = &packed[gate_bytes..2 * gate_bytes];
    let down_weights = &packed[2 * gate_bytes..];
    let gate_scale_values = &scales[..gate_scales];
    let up_scale_values = &scales[gate_scales..2 * gate_scales];
    let down_scale_values = &scales[2 * gate_scales..];
    let mut gate = int4_matvec(
        input,
        gate_weights,
        gate_scale_values,
        expert_width,
        group_size,
    )?;
    let up = int4_matvec(input, up_weights, up_scale_values, expert_width, group_size)?;
    let silu_start = std::time::Instant::now();
    for (gate, up) in gate.iter_mut().zip(up) {
        *gate = (*gate / (1.0 + (-*gate).exp())) * up;
    }
    crate::profile::add_duration(crate::profile::Category::ExpertSilu, silu_start.elapsed());
    int4_matvec(&gate, down_weights, down_scale_values, hidden, group_size)
}

pub fn int4_matvec(
    input: &[f32],
    packed: &[u8],
    scales: &[f32],
    output_width: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    crate::profile::measure(crate::profile::Category::Int4Matvec, || {
        int4_matvec_inner(input, packed, scales, output_width, group_size)
    })
}

fn int4_matvec_inner(
    input: &[f32],
    packed: &[u8],
    scales: &[f32],
    output_width: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    if input.is_empty()
        || output_width == 0
        || group_size == 0
        || !input.len().is_multiple_of(group_size)
    {
        return Err("invalid INT4 matrix dimensions or group size".into());
    }
    let input_width = input.len();
    let groups = input_width / group_size;
    let expected_weights = output_width
        .checked_mul(input_width / 2)
        .filter(|_| input_width.is_multiple_of(2))
        .ok_or_else(|| "INT4 matrix size overflows or has an odd input width".to_string())?;
    let expected_scales = output_width
        .checked_mul(groups)
        .ok_or_else(|| "INT4 scale count overflows".to_string())?;
    if packed.len() != expected_weights || scales.len() != expected_scales {
        return Err("INT4 matrix or scale length does not match its dimensions".into());
    }

    let row_bytes = input_width / 2;
    let mut output = vec![0.0; output_width];
    let threads = worker_count(output_width, input_width * output_width);
    if threads <= 1 {
        for (row, value) in output.iter_mut().enumerate() {
            *value = int4_row(
                input,
                &packed[row * row_bytes..(row + 1) * row_bytes],
                &scales[row * groups..(row + 1) * groups],
                group_size,
            );
        }
    } else {
        let chunk_rows = output_width.div_ceil(threads).max(1);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_index, out_chunk)| {
                for (local, value) in out_chunk.iter_mut().enumerate() {
                    let row = chunk_index * chunk_rows + local;
                    *value = int4_row(
                        input,
                        &packed[row * row_bytes..(row + 1) * row_bytes],
                        &scales[row * groups..(row + 1) * groups],
                        group_size,
                    );
                }
            });
    }
    Ok(output)
}

const QUANT4: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];

fn int4_row(input: &[f32], weight_row: &[u8], scale_row: &[f32], group_size: usize) -> f32 {
    let mut sum = 0.0f32;
    if group_size.is_multiple_of(2) {
        let pairs_per_group = group_size / 2;
        for (group, scale) in scale_row.iter().copied().enumerate() {
            let act_group = &input[group * group_size..(group + 1) * group_size];
            let scaled_weights =
                &weight_row[group * pairs_per_group..(group + 1) * pairs_per_group];
            for (acts, byte) in act_group
                .as_chunks::<2>()
                .0
                .iter()
                .zip(scaled_weights.iter().copied())
            {
                sum += acts[0] * f32::from(QUANT4[(byte & 0x0f) as usize]) * scale;
                sum += acts[1] * f32::from(QUANT4[(byte >> 4) as usize]) * scale;
            }
        }
    } else {
        for (column, activation) in input.iter().enumerate() {
            let byte = weight_row[column / 2];
            let nibble = if column.is_multiple_of(2) {
                byte & 0x0f
            } else {
                byte >> 4
            };
            sum += activation * f32::from(QUANT4[nibble as usize]) * scale_row[column / group_size];
        }
    }
    sum
}
