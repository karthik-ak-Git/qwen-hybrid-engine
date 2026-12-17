// INT4 grouped matvec: output[row] = sum_col input[col] * q4(packed,row,col) * scale[row,col/group]
// Packed layout matches the CPU kernel: two signed 4-bit values per byte,
// low nibble is the even column. The host uploads bytes as little-endian u32
// words (8 columns per word).
//
// Parallelisation: one workgroup (64 threads) per output row. Thread t sums
// columns t, t+64, t+128, ... (group scale hoisted per group), then a shared
// memory tree reduction produces the row output. This exposes ~64x more
// parallelism than one invocation per row.

struct Params {
    input_width: u32,
    output_width: u32,
    groups: u32,
    group_size: u32,
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> packed_data: array<u32>;
@group(0) @binding(2) var<storage, read> scales_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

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
    for (var g: u32 = 0u; g < params.groups; g = g + 1u) {
        let scale = scales_data[row * params.groups + g];
        var col = g * params.group_size + t;
        let group_end = g * params.group_size + params.group_size;
        while (col < group_end) {
            let word_index = row * (params.input_width >> 3u) + (col >> 3u);
            let word = packed_data[word_index];
            let byte_index = (col >> 1u) & 3u;
            let byte = (word >> (byte_index * 8u)) & 0xffu;
            let nibble = select(byte & 0xfu, (byte >> 4u) & 0xfu, (col & 1u) == 1u);
            var q: i32 = i32(nibble);
            if (q >= 8) {
                q = q - 16;
            }
            sum = sum + input_data[wid.y * params.input_width + col] * f32(q) * scale;
            col = col + 64u;
        }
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
        output_data[wid.y * params.output_width + row] = partial[0];
    }
}
