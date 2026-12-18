use cuda_hybrid::allocator::{Arena, Budget, GPU_CEILING_BYTES};
use cuda_hybrid::driver::*;
use cuda_hybrid::kernels::Kernels;

fn upload(
    drv: &std::sync::Arc<Driver>,
    ctx: &Context,
    arena: &mut Arena,
    data: &[u8],
) -> Result<u64, String> {
    let p = arena.alloc(data.len(), 256)?;
    ctx.ensure_current();
    drv.check(
        unsafe { (drv.cuMemcpyHtoD)(p, data.as_ptr() as *const _, data.len()) },
        "upload",
    )?;
    Ok(p)
}

fn main() -> Result<(), String> {
    let ctx = Context::new()?;
    let drv = &ctx.drv;
    let kernels = Kernels::load(drv, &ctx)?;
    let mut budget = Budget::new(GPU_CEILING_BYTES);
    let mut arena = Arena::new(drv, &ctx, &mut budget, 64 << 20)?;

    // --- RMSNorm: 3 rows x 1024 hidden ---
    let (rows, hidden) = (3usize, 1024usize);
    let mut x = vec![0f32; rows * hidden];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i % 31) as f32 - 15.0) * 0.25;
    }
    let w: Vec<f32> = (0..hidden).map(|i| 1.0 + (i % 7) as f32 * 0.1).collect();
    let xb = bytemuck(&x);
    let wb = bytemuck(&w);
    let xp = upload(drv, &ctx, &mut arena, &xb)?;
    let wp = upload(drv, &ctx, &mut arena, &wb)?;
    let op = arena.alloc(rows * hidden * 4, 256)?;
    kernels.rmsnorm(drv, &ctx, xp, wp, op, hidden as u32, rows as u32, 1e-6)?;
    sync(drv, &ctx)?;
    let mut got = vec![0f32; rows * hidden];
    download(drv, &ctx, op, &mut got)?;
    let mut max_err = 0f32;
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
        let inv = 1.0 / (ms + 1e-6).sqrt();
        for c in 0..hidden {
            let expect = row[c] * inv * w[c];
            max_err = max_err.max((got[r * hidden + c] - expect).abs());
        }
    }
    println!("rmsnorm max_err={:.3e} (tol 1e-3)", max_err);
    assert!(max_err < 1e-3);

    // --- INT4 dequant: 128 elems, group 64, two scales ---
    let vals: Vec<i32> = (0..128).map(|i| ((i % 15) as i32) - 7).collect();
    let mut packed = vec![0u8; 64];
    for i in 0..128 {
        let nib = (vals[i] & 0xF) as u8;
        if i % 2 == 0 {
            packed[i / 2] |= nib;
        } else {
            packed[i / 2] |= nib << 4;
        }
    }
    let scales = vec![0.5f32, 2.0f32];
    let pp = upload(drv, &ctx, &mut arena, &packed)?;
    let sp = upload(drv, &ctx, &mut arena, &bytemuck(&scales))?;
    let op2 = arena.alloc(128 * 4, 256)?;
    kernels.int4_dequant(drv, &ctx, pp, sp, op2, 128)?;
    sync(drv, &ctx)?;
    let mut got2 = vec![0f32; 128];
    download(drv, &ctx, op2, &mut got2)?;
    let mut max_err2 = 0f32;
    for i in 0..128 {
        let expect = vals[i] as f32 * scales[i / 64];
        max_err2 = max_err2.max((got2[i] - expect).abs());
    }
    println!(
        "int4_dequant max_err={:.3e} (tol 1e-6, exact scales)",
        max_err2
    );
    assert!(max_err2 < 1e-6);

    // --- SiLU-mul ---
    let n = 1024usize;
    let xv: Vec<f32> = (0..n).map(|i| (i as f32 % 13.0) - 6.0).collect();
    let gv: Vec<f32> = (0..n).map(|i| ((i % 9) as f32) - 4.0).collect();
    let xp2 = upload(drv, &ctx, &mut arena, &bytemuck(&xv))?;
    let gp = upload(drv, &ctx, &mut arena, &bytemuck(&gv))?;
    let op3 = arena.alloc(n * 4, 256)?;
    kernels.silu_mul(drv, &ctx, xp2, gp, op3, n as u32)?;
    sync(drv, &ctx)?;
    let mut got3 = vec![0f32; n];
    download(drv, &ctx, op3, &mut got3)?;
    let mut max_err3 = 0f32;
    for i in 0..n {
        let g = gv[i];
        let expect = xv[i] * g / (1.0 + (-g).exp());
        max_err3 = max_err3.max((got3[i] - expect).abs() / (1.0 + expect.abs()));
    }
    println!(
        "silu_mul max_rel_err={:.3e} (tol 1e-2; ex2.approx)",
        max_err3
    );
    assert!(max_err3 < 1e-2);

    println!(
        "arena used={} wasted={} budget_reserved={} peak={}",
        arena.used(),
        arena.wasted(),
        budget.reserved,
        budget.peak
    );
    println!("OK: rmsnorm/int4_dequant/silu_mul verified vs CPU");
    Ok(())
}

fn bytemuck<T: Copy>(v: &[T]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * std::mem::size_of::<T>()];
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, out.as_mut_ptr(), out.len()) };
    out
}
fn sync(drv: &std::sync::Arc<Driver>, ctx: &Context) -> Result<(), String> {
    ctx.ensure_current();
    drv.check(unsafe { (drv.cuStreamSynchronize)(ctx.stream) }, "sync")
}
fn download(
    drv: &std::sync::Arc<Driver>,
    ctx: &Context,
    p: u64,
    out: &mut [f32],
) -> Result<(), String> {
    ctx.ensure_current();
    drv.check(
        unsafe { (drv.cuMemcpyDtoH)(out.as_mut_ptr() as *mut _, p, out.len() * 4) },
        "download",
    )
}
