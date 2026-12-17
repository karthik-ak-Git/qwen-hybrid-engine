use qwen_hybrid::{
    inference::{CpuRuntime, ExpertBackend, SamplingParams},
    profile::{self, Category::*},
    tokenizer::Tokenizer,
};
use serde_json::json;
use std::{path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let root = Path::new(&args[1]);
    let prefix: usize = args[2].parse().unwrap();
    let n: usize = args[3].parse().unwrap();
    let tok = Tokenizer::from_file(&root.join("tokenizer.json"))?;
    let ids: Vec<u32> = serde_json::from_reader(std::io::stdin()).unwrap();
    let prompt = tok.decode(&ids)?;
    if ids.len() != prefix + n || tok.encode(&prompt)? != ids {
        return Err("token round trip failed".into());
    }
    let mut rt = CpuRuntime::load(root)?;
    rt.set_gpu_cache_slots(730);
    rt.set_expert_backend(ExpertBackend::GpuForce)?;
    profile::reset();
    let start = Instant::now();
    let mut first = None;
    let result = rt.generate_streaming(
        &prompt,
        1,
        true,
        &SamplingParams {
            temperature: 0.,
            ..Default::default()
        },
        &mut |_| {
            first = Some(start.elapsed().as_secs_f64() * 1000.);
            true
        },
    )?;
    let wall = start.elapsed().as_secs_f64() * 1000.;
    let p = *rt.progress.lock().unwrap();
    if !p.cache_hit
        || p.restored_tokens != prefix
        || p.recomputed_tokens != n
        || result.token_ids.len() != 1
    {
        return Err(format!(
            "invalid run restored={} suffix={}",
            p.restored_tokens, p.recomputed_tokens
        ));
    }
    let timeline = profile::timeline();
    let ms = |c| timeline[c as usize] as f64 / 1e6;
    let g = rt.gpu_stats().unwrap();
    let mut parts = serde_json::Map::new();
    let mut other = wall;
    for c in [
        PageRead,
        PageVerify,
        PageAllocate,
        PageDecode,
        PageInstall,
        Qkv,
        Attention,
        Rope,
        Router,
        Experts,
        LmHead,
        Sampling,
        SnapshotCopy,
    ] {
        other -= ms(c);
        parts.insert(format!("{c:?}"), json!(ms(c)));
    }
    parts.insert("other".into(), json!(other));
    let pct: serde_json::Map<_, _> = parts
        .iter()
        .map(|(k, v)| (k.clone(), json!(100. * v.as_f64().unwrap() / wall)))
        .collect();
    println!(
        "{}",
        json!({"restored":prefix,"new_tokens":n,"output":result.text,"ids":result.token_ids,
        "wall_ms":wall,"ttft_ms":first,"exclusive_ms":parts,"percent":pct,
        "gpu_bytes":qwen_hybrid::memory::GPU.used(),"inclusive_ms":{"lookup_with_restore":p.cache_lookup_ms,
        "restore":p.cache_restore_ms,"expert_read":ms(ExpertRead),"gpu":g.gpu_ms,"fence":g.fence_ms,
        "upload":g.upload_ms,"dense_f16":ms(F16Matvec)}})
    );
    Ok(())
}
