// out[i] = silu(gate[i]) * up[i], matching the CPU expert kernel:
// (gate / (1 + exp(-gate))) * up

struct Params {
    count: u32,
}

@group(0) @binding(0) var<storage, read> gate_data: array<f32>;
@group(0) @binding(1) var<storage, read> up_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_data: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.count) {
        return;
    }
    let i = gid.y * params.count + gid.x;
    let g = gate_data[i];
    out_data[i] = (g / (1.0 + exp(-g))) * up_data[i];
}
