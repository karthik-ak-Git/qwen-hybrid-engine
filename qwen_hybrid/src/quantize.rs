use crate::checkpoint::Checkpoint;
use crate::kernels::decode_f16;
use crate::model::ModelConfig;
use crate::safetensors::{DType, TensorInfo};

/// Per-row symmetric INT8 quantization of an F16 matrix.
#[derive(Clone, Debug)]
pub struct QuantizedMatrix {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Debug)]
pub struct LayerQuantized {
    pub q: QuantizedMatrix,
    pub k: QuantizedMatrix,
    pub v: QuantizedMatrix,
    pub o: QuantizedMatrix,
    pub router: QuantizedMatrix,
}

#[derive(Clone, Debug)]
pub struct DenseQuantCache {
    pub layers: Vec<LayerQuantized>,
    pub lm_head: QuantizedMatrix,
}

fn tensor_info<'a>(
    checkpoint: &'a Checkpoint,
    name: &str,
    shape: &[u64],
) -> Result<&'a TensorInfo, String> {
    let info = checkpoint
        .tensor(name)
        .ok_or_else(|| format!("checkpoint is missing tensor {name}"))?;
    if info.dtype != DType::F16 || info.shape != shape {
        return Err(format!(
            "tensor {name} has {:?} {:?}, expected F16 {shape:?}",
            info.dtype, info.shape
        ));
    }
    Ok(info)
}

/// Quantize one F16 matrix row-chunk-wise (bounded transient memory).
pub fn quantize_matrix(
    checkpoint: &Checkpoint,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<QuantizedMatrix, String> {
    let shape = [rows as u64, cols as u64];
    tensor_info(checkpoint, name, &shape)?;
    let row_bytes = cols * 2;
    let chunk_rows = 1024usize;
    let mut data: Vec<i8> = Vec::with_capacity(rows * cols);
    let mut scales: Vec<f32> = Vec::with_capacity(rows);
    let mut offset = 0u64;
    let mut done = 0usize;
    while done < rows {
        let this_rows = chunk_rows.min(rows - done);
        let mut bytes = vec![0u8; this_rows * row_bytes];
        checkpoint.read_tensor_range(name, offset, &mut bytes)?;
        let values = decode_f16(&bytes)?;
        for row in values.chunks_exact(cols) {
            let max_abs = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales.push(scale);
            for value in row {
                let q = (value / scale).round().clamp(-127.0, 127.0) as i32;
                data.push(q as i8);
            }
        }
        offset += (this_rows * row_bytes) as u64;
        done += this_rows;
    }
    Ok(QuantizedMatrix {
        data,
        scales,
        rows,
        cols,
    })
}

pub fn build_dense_quant_cache(
    checkpoint: &Checkpoint,
    config: &ModelConfig,
) -> Result<DenseQuantCache, String> {
    let hidden = config.hidden as usize;
    let query_width = (config.query_heads * config.head_dim) as usize;
    let kv_width = (config.kv_heads * config.head_dim) as usize;
    let mut layers = Vec::with_capacity(config.layers as usize);
    for layer in 0..config.layers as usize {
        let prefix = format!("model.layers.{layer}");
        layers.push(LayerQuantized {
            q: quantize_matrix(
                checkpoint,
                &format!("{prefix}.self_attn.q_proj.weight"),
                query_width,
                hidden,
            )?,
            k: quantize_matrix(
                checkpoint,
                &format!("{prefix}.self_attn.k_proj.weight"),
                kv_width,
                hidden,
            )?,
            v: quantize_matrix(
                checkpoint,
                &format!("{prefix}.self_attn.v_proj.weight"),
                kv_width,
                hidden,
            )?,
            o: quantize_matrix(
                checkpoint,
                &format!("{prefix}.self_attn.o_proj.weight"),
                hidden,
                query_width,
            )?,
            router: quantize_matrix(
                checkpoint,
                &format!("{prefix}.mlp.gate.weight"),
                config.experts as usize,
                hidden,
            )?,
        });
    }
    let lm_head = quantize_matrix(checkpoint, "lm_head.weight", config.vocab as usize, hidden)?;
    Ok(DenseQuantCache { layers, lm_head })
}

impl DenseQuantCache {
    pub fn resident_bytes(&self) -> u64 {
        let matrix_bytes = |m: &QuantizedMatrix| m.data.len() as u64 + (m.scales.len() * 4) as u64;
        let mut total = matrix_bytes(&self.lm_head);
        for layer in &self.layers {
            total += matrix_bytes(&layer.q)
                + matrix_bytes(&layer.k)
                + matrix_bytes(&layer.v)
                + matrix_bytes(&layer.o)
                + matrix_bytes(&layer.router);
        }
        total
    }
}
