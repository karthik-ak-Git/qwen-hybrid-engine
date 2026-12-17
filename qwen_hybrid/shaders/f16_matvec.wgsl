// F16 matvec: output[row] = sum_col input[col] * f16(weights[row,col])
// Weights are uploaded as u32 words, two F16 values per word (low half is
// the even column), matching the CPU kernel's little-endian byte layout.
// One workgroup (64 threads) per output row with a shared-memory reduction,
// mirroring the INT4 kernel structure.

struct Params {
    input_width: u32,
    output_width: u32,
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> weights_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

fn half_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let frac = h & 0x3ffu;
    if (exp == 0u) {
        if (frac == 0u) {
            return bitcast<f32>(sign);
        }
        let v = f32(frac) * 5.9604645e-8;
        return select(v, -v, sign != 0u);
    }
    if (exp == 0x1fu) {
        return bitcast<f32>(sign | 0x7f800000u | (frac << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (frac << 13u));
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.output_width) {
        return;
    }
    let t = lid.x;
    var sum: f32 = 0.0;
    var col = t;
    while (col < params.input_width) {
        let word = weights_data[row * (params.input_width >> 1u) + (col >> 1u)];
        let half = select(word & 0xffffu, word >> 16u, (col & 1u) == 1u);
        sum = sum + input_data[col] * half_to_f32(half);
        col = col + 64u;
    }
    partial[t] = sum;
    workgroupBarrier();
    var offset: u32 = 32u;
    while (offset > 0u) {
        if (t < offset) {
            partial[t] = partial[t] + partial[t + offset];
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }
    if (t == 0u) {
        output_data[row] = partial[0];
    }
}
