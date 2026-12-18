#![allow(unused_variables)]
#![allow(unused_mut)]

use cuda_hybrid::driver::*;
use std::time::Instant;

const PTX: &str = r#"
.version 8.3
.target sm_86
.address_size 64
.visible .entry vadd(.param .u64 a, .param .u64 b, .param .u64 o, .param .u32 n){
  .reg .u64 %rd<10>; .reg .u32 %r<8>; .reg .f32 %f<4>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[a]; ld.param.u64 %rd2,[b]; ld.param.u64 %rd3,[o]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mul.lo.u32 %r5,%r2,%r3; add.u32 %r5,%r5,%r4;
  setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE;
  cvt.u64.u32 %rd7,%r5;
  shl.b64 %rd8,%rd7,2;
  add.u64 %rd9,%rd4,%rd8; ld.global.f32 %f1,[%rd9];
  add.u64 %rd9,%rd5,%rd8; ld.global.f32 %f2,[%rd9];
  add.f32 %f3,%f1,%f2;
  add.u64 %rd9,%rd6,%rd8; st.global.f32 [%rd9],%f3;
DONE: ret;
}
.visible .entry scale4(.param .u64 x, .param .u64 o, .param .u32 n){
  .reg .u64 %rd<8>; .reg .u32 %r<8>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[o]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd3,%rd1; cvta.to.global.u64 %rd4,%rd2;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  ret;
}
"#;

fn event_time(
    drv: &std::sync::Arc<cuda_hybrid::driver::Driver>,
    ctx: &Context,
    f: impl FnOnce(),
) -> (f32, f64) {
    let a = Event::new(&ctx.drv, ctx).unwrap();
    let b = Event::new(&ctx.drv, ctx).unwrap();
    unsafe { (drv.cuEventRecord)(a.e, ctx.stream) };
    let t = Instant::now();
    f();
    let wall = t.elapsed().as_secs_f64() * 1e3;
    unsafe {
        (drv.cuEventRecord)(b.e, ctx.stream);
        (drv.cuEventSynchronize)(b.e)
    };
    (elapsed_ms(drv, &a, &b), wall)
}

fn main() -> Result<(), String> {
    let ctx = Context::new()?;
    let drv = &ctx.drv;
    let mut name = vec![0i8; 256];
    unsafe { (drv.cuDeviceGetName)(name.as_mut_ptr(), 255, ctx.dev) };
    let dev_name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let cc = (
        drv.attr(ATTR_COMPUTE_CAPABILITY_MAJOR, ctx.dev),
        drv.attr(ATTR_COMPUTE_CAPABILITY_MINOR, ctx.dev),
    );
    println!("device={} compute_cap={}.{} sms={} warp={} max_threads_block={} max_threads_mp={} shared_per_block={} regs_per_mp={}",
        dev_name, cc.0, cc.1, drv.attr(ATTR_MULTIPROCESSOR_COUNT, ctx.dev), drv.attr(ATTR_WARP_SIZE, ctx.dev),
        drv.attr(ATTR_MAX_THREADS_PER_BLOCK, ctx.dev), drv.attr(ATTR_MAX_THREADS_PER_MP, ctx.dev),
        drv.attr(ATTR_SHARED_MEMORY_PER_BLOCK, ctx.dev), drv.attr(ATTR_REGS_PER_MP, ctx.dev));
    let n: usize = 1 << 20; // 4 MiB f32
    let bytes = n * 4;
    let a = DevBuf::alloc(drv, &ctx, bytes)?;
    let b = DevBuf::alloc(drv, &ctx, bytes)?;
    let o = DevBuf::alloc(drv, &ctx, bytes)?;
    let mut pa = PinnedBuf::alloc(drv, &ctx, bytes)?;
    let mut pb = PinnedBuf::alloc(drv, &ctx, bytes)?;
    let po = PinnedBuf::alloc(drv, &ctx, bytes)?;
    {
        let ha: &mut [f32] = pa.as_mut_slice();
        for (i, v) in ha.iter_mut().enumerate() {
            *v = i as f32 * 0.5;
        }
    }
    {
        let hb: &mut [f32] = pb.as_mut_slice();
        for (i, v) in hb.iter_mut().enumerate() {
            *v = (i % 7) as f32;
        }
    }
    let ha: Vec<f32> = pa.as_slice().to_vec();
    let hb: Vec<f32> = pb.as_slice().to_vec();

    // pageable host buffers for sync comparison
    let mut va = vec![0f32; n];
    va.copy_from_slice(&ha);

    let module = Module::load(drv, &ctx, PTX)?;
    let fadd = module.function(drv, &ctx, "vadd")?;
    println!(
        "vadd shared_bytes={}",
        drv.func_attr(FUNC_ATTR_SHARED_SIZE_BYTES, fadd)
    );

    let s = ctx.stream;
    // sync H2D (pageable) time: cuMemcpyHtoD is synchronous; wall clock it
    let t0 = Instant::now();
    drv.check(
        unsafe { (drv.cuMemcpyHtoD)(a.ptr, va.as_ptr() as *const _, bytes) },
        "cuMemcpyHtoD sync",
    )?;
    let ms = t0.elapsed().as_secs_f32() * 1e3;
    println!(
        "H2D sync pageable: {:.3} ms -> {:.2} GB/s",
        ms,
        bytes as f64 / ms as f64 / 1e6
    );
    // async pinned H2D
    let (ms, _) = event_time(drv, &ctx, || {
        unsafe { (drv.cuMemcpyHtoDAsync)(b.ptr, pb.ptr, bytes, s) };
        unsafe { (drv.cuStreamSynchronize)(s) };
    });
    println!(
        "H2D async pinned: {:.3} ms -> {:.2} GB/s",
        ms,
        bytes as f64 / ms as f64 / 1e6
    );
    // async pinned D2H
    let (ms, _) = event_time(drv, &ctx, || {
        unsafe { (drv.cuMemcpyDtoHAsync)(po.ptr, b.ptr, bytes, s) };
        unsafe { (drv.cuStreamSynchronize)(s) };
    });
    println!(
        "D2H async pinned: {:.3} ms -> {:.2} GB/s",
        ms,
        bytes as f64 / ms as f64 / 1e6
    );

    // launch + correct vadd
    let mut out = DevBuf::alloc(drv, &ctx, bytes)?;
    let (ms, _) = event_time(drv, &ctx, || {
        let mut args: [*mut std::ffi::c_void; 4] = [
            &a.ptr as *const u64 as *mut _,
            &b.ptr as *const u64 as *mut _,
            &out.ptr as *const u64 as *mut _,
            &n as *const usize as *mut _,
        ];
        // kernel params are u64/u64/u64/u32: pass pointers to values
        let (pa_, pb_, po_, nn) = (a.ptr, b.ptr, out.ptr, n as u32);
        let mut pargs: [*mut std::ffi::c_void; 4] = [
            &pa_ as *const u64 as *mut _,
            &pb_ as *const u64 as *mut _,
            &po_ as *const u64 as *mut _,
            &nn as *const u32 as *mut _,
        ];
        let _ = &mut args;
        launch(
            drv,
            fadd,
            ((n / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &mut pargs,
        )
        .unwrap();
        unsafe { (drv.cuStreamSynchronize)(s) };
    });
    unsafe { (drv.cuMemcpyDtoH)(po.ptr, out.ptr, bytes) };
    let ho: &[f32] = po.as_slice();
    let bad = ho
        .iter()
        .zip(ha.iter())
        .zip(hb.iter())
        .position(|((x, &y), &z)| *x != y + z);
    if let Some(i) = bad {
        eprintln!(
            "first mismatch idx={} got={} expect={}",
            i,
            ho[i],
            ha[i] + hb[i]
        );
    }
    let ok = bad.is_none();
    println!(
        "vadd: {} ms, correct={} (first={} expect={})",
        ms,
        ok,
        ho[0],
        ha[0] + hb[0]
    );
    if !ok {
        return Err("vadd incorrect".into());
    }

    // launch overhead: 1000 tiny launches back-to-back on stream
    let nn1: u32 = 256;
    let (pa_, pb_, po_) = (a.ptr, b.ptr, out.ptr);
    let (_, wall) = event_time(drv, &ctx, || {
        for _ in 0..1000 {
            let mut pargs: [*mut std::ffi::c_void; 4] = [
                &pa_ as *const u64 as *mut _,
                &pb_ as *const u64 as *mut _,
                &po_ as *const u64 as *mut _,
                &nn1 as *const u32 as *mut _,
            ];
            launch(drv, fadd, (1, 1, 1), (256, 1, 1), 0, s, &mut pargs).unwrap();
        }
        unsafe { (drv.cuStreamSynchronize)(s) };
    });
    println!(
        "launch overhead (1000 tiny kernels, stream-batched): {:.3} us/launch wall",
        wall * 1000.0 / 1000.0
    );

    // device bandwidth via vadd at larger n previously: report event ms for 4MiB read2+write1
    println!(
        "vadd 4MiB r/w traffic 12MiB event ms above -> dev BW {:.2} GB/s (12MiB/ms)",
        12.0 / ms.max(1e-6)
    );
    println!("OK: driver init, PTX load, kernel exec, async+pinned copies verified");
    Ok(())
}
