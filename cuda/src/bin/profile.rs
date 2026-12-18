use cuda_hybrid::driver::*;
use cuda_hybrid::kernels::Kernels;
use std::time::Instant;

fn pct(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((v.len() - 1) as f64 * p) as usize;
    v[i]
}
fn bench(name: &str, mut f: impl FnMut()) {
    for _ in 0..5 {
        f();
    } // warmup (incl. PTX JIT on first kernel launch)
    let mut samples = Vec::new();
    for _ in 0..30 {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{:42} median={:10.3} ms  p95={:10.3} ms  n=30",
        name,
        pct(samples.clone(), 0.5),
        pct(samples, 0.95)
    );
}

fn main() -> Result<(), String> {
    let ctx = Context::new()?;
    let drv = &ctx.drv;
    let kernels = Kernels::load(drv, &ctx)?;
    for &mb in &[1usize, 4, 16, 64] {
        let bytes = mb << 20;
        let dev = DevBuf::alloc(drv, &ctx, bytes)?;
        let pin = PinnedBuf::alloc(drv, &ctx, bytes)?;
        let s = ctx.stream;
        bench(&format!("H2D async pinned {} MiB", mb), || {
            unsafe { (drv.cuMemcpyHtoDAsync)(dev.ptr, pin.ptr, bytes, s) };
            unsafe { (drv.cuStreamSynchronize)(s) };
        });
        bench(&format!("D2H async pinned {} MiB", mb), || {
            unsafe { (drv.cuMemcpyDtoHAsync)(pin.ptr, dev.ptr, bytes, s) };
            unsafe { (drv.cuStreamSynchronize)(s) };
        });
    }
    // Overlap: copy on a second stream while compute (silu_mul) runs on main stream.
    let bytes = 16 << 20;
    let n = (bytes / 4) as u32;
    let a = DevBuf::alloc(drv, &ctx, bytes)?;
    let b = DevBuf::alloc(drv, &ctx, bytes)?;
    let o = DevBuf::alloc(drv, &ctx, bytes)?;
    let pin = PinnedBuf::alloc(drv, &ctx, bytes)?;
    let mut copy_stream: *mut std::ffi::c_void = std::ptr::null_mut();
    drv.check(
        unsafe { (drv.cuStreamCreate)(&mut copy_stream, 0) },
        "cuStreamCreate copy",
    )?;

    let compute = |ctx: &Context| {
        for _ in 0..20 {
            kernels.silu_mul(drv, ctx, a.ptr, b.ptr, o.ptr, n).unwrap();
        }
    };
    // sequential baseline
    let t = Instant::now();
    unsafe { (drv.cuMemcpyHtoDAsync)(a.ptr, pin.ptr, bytes, copy_stream) };
    unsafe { (drv.cuStreamSynchronize)(copy_stream) };
    compute(&ctx);
    unsafe { (drv.cuStreamSynchronize)(ctx.stream) };
    let seq = t.elapsed().as_secs_f64() * 1e3;

    // overlapped: both streams submitted back-to-back, joined at the end
    let t = Instant::now();
    unsafe { (drv.cuMemcpyHtoDAsync)(a.ptr, pin.ptr, bytes, copy_stream) };
    compute(&ctx);
    unsafe {
        (drv.cuStreamSynchronize)(copy_stream);
        (drv.cuStreamSynchronize)(ctx.stream)
    };
    let ovl = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "overlap: sequential={:.3} ms overlapped={:.3} ms saved={:.1}%",
        seq,
        ovl,
        100.0 * (seq - ovl) / seq
    );
    unsafe { (drv.cuStreamDestroy)(copy_stream) };
    Ok(())
}
