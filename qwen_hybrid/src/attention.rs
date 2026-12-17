#[derive(Clone, Debug, PartialEq)]
pub struct AttentionOutput {
    /// Pre-softmax QK scores in [query_head, sequence_position] order.
    pub scores: Vec<f32>,
    /// Softmax weights in [query_head, sequence_position] order.
    pub probabilities: Vec<f32>,
    /// Attention context in [query_head, head_dimension] order.
    pub context: Vec<f32>,
}

pub fn apply_rope(
    head: &mut [f32],
    position: usize,
    rotary_dim: usize,
    theta: f32,
) -> Result<(), String> {
    let _timer = crate::profile::span(crate::profile::Category::Rope);
    if rotary_dim < 2
        || !rotary_dim.is_multiple_of(2)
        || rotary_dim > head.len()
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err("invalid RoPE dimensions or theta".into());
    }
    let half = rotary_dim / 2;
    for index in 0..half {
        let exponent = -2.0 * index as f32 / rotary_dim as f32;
        let angle = position as f32 * theta.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let first = head[index];
        let second = head[index + half];
        head[index] = first * cos - second * sin;
        head[index + half] = second * cos + first * sin;
    }
    Ok(())
}

pub fn gqa_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_heads: usize,
    head_dim: usize,
) -> Result<AttentionOutput, String> {
    crate::profile::measure(crate::profile::Category::Attention, || {
        gqa_attention_inner(query, keys, values, kv_heads, head_dim)
    })
}

fn gqa_attention_inner(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_heads: usize,
    head_dim: usize,
) -> Result<AttentionOutput, String> {
    if query.is_empty() || kv_heads == 0 || head_dim == 0 {
        return Err("invalid GQA dimensions".into());
    }
    let query_heads = query
        .len()
        .checked_div(head_dim)
        .filter(|_| query.len().is_multiple_of(head_dim))
        .ok_or_else(|| "query length is not divisible by head dimension".to_string())?;
    if query_heads == 0 || !query_heads.is_multiple_of(kv_heads) {
        return Err("query-head count must be a positive multiple of KV heads".into());
    }
    let kv_row = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "KV row size overflows".to_string())?;
    if keys.is_empty() || keys.len() != values.len() || !keys.len().is_multiple_of(kv_row) {
        return Err("key/value cache lengths do not match GQA dimensions".into());
    }
    if query
        .iter()
        .chain(keys)
        .chain(values)
        .any(|value| !value.is_finite())
    {
        return Err("GQA inputs must be finite".into());
    }
    let sequence = keys.len() / kv_row;
    let score_count = query_heads
        .checked_mul(sequence)
        .ok_or_else(|| "GQA score count overflows".to_string())?;
    let mut scores = vec![0.0; score_count];
    let mut probabilities = vec![0.0; score_count];
    let mut context = vec![0.0; query.len()];
    let heads_per_kv = query_heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    for query_head in 0..query_heads {
        let kv_head = query_head / heads_per_kv;
        let query_row = &query[query_head * head_dim..(query_head + 1) * head_dim];
        let score_row = &mut scores[query_head * sequence..(query_head + 1) * sequence];
        for (position, score) in score_row.iter_mut().enumerate() {
            let start = position * kv_row + kv_head * head_dim;
            *score = query_row
                .iter()
                .zip(&keys[start..start + head_dim])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                * scale;
        }
        if score_row.iter().any(|score| !score.is_finite()) {
            return Err("GQA produced a non-finite attention score".into());
        }
        let probability_row =
            &mut probabilities[query_head * sequence..(query_head + 1) * sequence];
        probability_row.copy_from_slice(score_row);
        softmax_in_place(probability_row);
        let context_row = &mut context[query_head * head_dim..(query_head + 1) * head_dim];
        for (position, probability) in probability_row.iter().copied().enumerate() {
            let start = position * kv_row + kv_head * head_dim;
            for (output, value) in context_row.iter_mut().zip(&values[start..start + head_dim]) {
                *output += probability * value;
            }
        }
    }

    Ok(AttentionOutput {
        scores,
        probabilities,
        context,
    })
}

pub fn route_topk(logits: &[f32], top_k: usize) -> Result<Vec<(usize, f32)>, String> {
    if logits.is_empty() || top_k == 0 || top_k > logits.len() {
        return Err("invalid router logits or top-k".into());
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err("router logits must be finite".into());
    }
    let mut probabilities = logits.to_vec();
    softmax_in_place(&mut probabilities);
    let mut selected = vec![false; logits.len()];
    let mut routes = Vec::with_capacity(top_k);
    let mut total = 0.0f32;
    for _ in 0..top_k {
        let mut best_index = None;
        let mut best_probability = f32::NEG_INFINITY;
        for (index, probability) in probabilities.iter().copied().enumerate() {
            if !selected[index] && probability > best_probability {
                best_index = Some(index);
                best_probability = probability;
            }
        }
        let index =
            best_index.ok_or_else(|| "router could not select top-k experts".to_string())?;
        selected[index] = true;
        routes.push((index, probabilities[index]));
        total += probabilities[index];
    }
    if !total.is_finite() || total <= 0.0 {
        return Err("selected router probabilities have an invalid sum".into());
    }
    for (_, probability) in &mut routes {
        *probability /= total;
    }
    Ok(routes)
}

fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inverse_sum = sum.recip();
    for value in values {
        *value *= inverse_sum;
    }
}
