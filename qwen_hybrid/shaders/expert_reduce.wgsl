struct Params {
    hidden: u32,
    experts: u32,
    _padding: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> expert_output: array<f32>;
@group(0) @binding(1) var<storage, read> route_weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> merged_output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let column = wid.x;
    if (column >= params.hidden) { return; }
    let lane = lid.x;
    var sum = 0.0;
    var expert = lane;
    while (expert < params.experts) {
        sum += expert_output[expert * params.hidden + column] * route_weights[expert];
        expert += 64u;
    }
    partial[lane] = sum;
    workgroupBarrier();
    var offset = 32u;
    while (offset > 0u) {
        if (lane < offset) { partial[lane] += partial[lane + offset]; }
        workgroupBarrier();
        offset >>= 1u;
    }
    if (lane == 0u) { merged_output[column] = partial[0]; }
}
