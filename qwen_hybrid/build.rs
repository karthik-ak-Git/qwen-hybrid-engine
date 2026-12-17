use std::path::{Path, PathBuf};

fn compile_wgsl(manifest_dir: &Path, out_dir: &Path, stem: &str) {
    println!("cargo:rerun-if-changed=shaders/{stem}.wgsl");
    let source = std::fs::read_to_string(manifest_dir.join(format!("shaders/{stem}.wgsl")))
        .unwrap_or_else(|e| panic!("reading {stem}.wgsl: {e}"));
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("parsing {stem}.wgsl: {e}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("validating {stem}.wgsl: {e}"));
    let options = naga::back::spv::Options::default();
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".to_string(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .unwrap_or_else(|e| panic!("compiling {stem}.wgsl to SPIR-V: {e}"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    std::fs::write(out_dir.join(format!("{stem}.spv")), bytes)
        .unwrap_or_else(|e| panic!("writing {stem}.spv: {e}"));
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    compile_wgsl(&manifest_dir, &out_dir, "int4_matvec");
    compile_wgsl(&manifest_dir, &out_dir, "silu_mul");
    compile_wgsl(&manifest_dir, &out_dir, "f16_matvec");
    compile_wgsl(&manifest_dir, &out_dir, "f16_gemm");
    compile_wgsl(&manifest_dir, &out_dir, "expert_reduce");
}
