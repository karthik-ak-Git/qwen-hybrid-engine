//! Reference PTX kernels (correctness first, documented as such).
//! INT4 layout matches the checkpoint: packed nibbles (low nibble = even
//! element), per-group f32 scales, group = 64 elements, value = (int4_signed) * scale.
//! TODO(quant): confirm zero-point handling against the real checkpoint tensors
//! before using in-model; this kernel assumes symmetric quantization and is
//! validated here only against synthetic data with that layout.

use crate::driver::{launch, CUfunction, Context, Driver, Module};
use std::ffi::c_void as Raw;
use std::sync::Arc;

pub const KERNEL_PTX: &str = r#"
.version 8.3
.target sm_86
.address_size 64
// RMSNorm reference: one thread per row (serial over hidden). Correctness reference, not optimized.
.visible .entry rmsnorm_ref(.param .u64 x, .param .u64 w, .param .u64 o, .param .u32 hidden, .param .u32 rows, .param .f32 eps){
  .reg .u64 %rd<12>; .reg .u32 %r<10>; .reg .f32 %f<6>; .reg .pred %p<3>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[w]; ld.param.u64 %rd3,[o];
  ld.param.u32 %r1,[hidden]; ld.param.u32 %r2,[rows]; ld.param.f32 %f5,[eps];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x;
  mul.lo.u32 %r6,%r3,%r4; add.u32 %r6,%r6,%r5;
  setp.ge.u32 %p1,%r6,%r2; @%p1 bra DONE;
  cvt.u64.u32 %rd7,%r6; cvt.u64.u32 %rd11,%r1; mul.lo.u64 %rd7,%rd7,%rd11;
  mov.f32 %f1,0.0; mov.u32 %r7,0;
LOOP1: setp.ge.u32 %p2,%r7,%r1; @%p2 bra NORM;
  cvt.u64.u32 %rd8,%r7; add.u64 %rd9,%rd7,%rd8; shl.b64 %rd9,%rd9,2; add.u64 %rd9,%rd4,%rd9;
  ld.global.f32 %f2,[%rd9]; fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r7,%r7,1; bra LOOP1;
NORM: cvt.rn.f32.u32 %f3,%r1; div.rn.f32 %f1,%f1,%f3;
  add.f32 %f1,%f1,%f5; rsqrt.approx.f32 %f1,%f1;
  mov.u32 %r7,0;
LOOP2: setp.ge.u32 %p2,%r7,%r1; @%p2 bra DONE;
  cvt.u64.u32 %rd8,%r7; add.u64 %rd9,%rd7,%rd8; shl.b64 %rd9,%rd9,2;
  add.u64 %rd10,%rd4,%rd9; ld.global.f32 %f2,[%rd10];
  shl.b64 %rd10,%rd8,2; add.u64 %rd10,%rd5,%rd10; ld.global.f32 %f3,[%rd10];
  mul.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,%f3;
  add.u64 %rd10,%rd6,%rd9; st.global.f32 [%rd10],%f2;
  add.u32 %r7,%r7,1; bra LOOP2;
DONE: ret;
}
// INT4 dequant reference: out[i] = signed_nibble(packed[i/2]) * scales[i/64]
.visible .entry int4_dequant_ref(.param .u64 packed, .param .u64 scales, .param .u64 out, .param .u32 n){
  .reg .u64 %rd<12>; .reg .u32 %r<10>; .reg .f32 %f<4>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[packed]; ld.param.u64 %rd2,[scales]; ld.param.u64 %rd3,[out]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mul.lo.u32 %r5,%r2,%r3; add.u32 %r5,%r5,%r4;
  setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE;
  shr.u32 %r6,%r5,1; and.b32 %r7,%r5,1;
  cvt.u64.u32 %rd7,%r6; add.u64 %rd8,%rd4,%rd7; ld.global.u8 %r8,[%rd8];
  setp.eq.u32 %p1,%r7,0; @%p1 bra LOW;
  shr.u32 %r8,%r8,4; bra SIGN;
LOW: and.b32 %r8,%r8,15;
SIGN: and.b32 %r9,%r8,8; setp.eq.u32 %p1,%r9,0; @%p1 bra POS;
  sub.u32 %r8,%r8,16;
POS: cvt.rn.f32.s32 %f1,%r8;
  shr.u32 %r6,%r5,6; cvt.u64.u32 %rd7,%r6; shl.b64 %rd7,%rd7,2; add.u64 %rd8,%rd5,%rd7;
  ld.global.f32 %f2,[%rd8]; mul.f32 %f1,%f1,%f2;
  cvt.u64.u32 %rd7,%r5; shl.b64 %rd7,%rd7,2; add.u64 %rd8,%rd6,%rd7; st.global.f32 [%rd8],%f1;
DONE: ret;
}
// y = x * silu(gate) elementwise (SwiGLU second half)
.visible .entry silu_mul_ref(.param .u64 x, .param .u64 g, .param .u64 o, .param .u32 n){
  .reg .u64 %rd<10>; .reg .u32 %r<6>; .reg .f32 %f<6>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[g]; ld.param.u64 %rd3,[o]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mul.lo.u32 %r5,%r2,%r3; add.u32 %r5,%r5,%r4;
  setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE;
  cvt.u64.u32 %rd7,%r5; shl.b64 %rd7,%rd7,2;
  add.u64 %rd8,%rd4,%rd7; ld.global.f32 %f1,[%rd8];
  add.u64 %rd8,%rd5,%rd7; ld.global.f32 %f2,[%rd8];
  mul.f32 %f4,%f2,1.442695; neg.f32 %f4,%f4; ex2.approx.f32 %f4,%f4;
  add.f32 %f4,%f4,1.0; div.rn.f32 %f4,%f2,%f4; mul.f32 %f4,%f4,%f1;
  add.u64 %rd8,%rd6,%rd7; st.global.f32 [%rd8],%f4;
DONE: ret;
}
"#;

pub struct Kernels {
    pub module: Module,
    pub rmsnorm: CUfunction,
    pub int4_dequant: CUfunction,
    pub silu_mul: CUfunction,
}
impl Kernels {
    pub fn load(drv: &Arc<Driver>, ctx: &Context) -> Result<Kernels, String> {
        let module = Module::load(drv, ctx, KERNEL_PTX)?;
        Ok(Kernels {
            rmsnorm: module.function(drv, ctx, "rmsnorm_ref")?,
            int4_dequant: module.function(drv, ctx, "int4_dequant_ref")?,
            silu_mul: module.function(drv, ctx, "silu_mul_ref")?,
            module,
        })
    }
    pub fn rmsnorm(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        x: u64,
        w: u64,
        o: u64,
        hidden: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 6] = [
            &x as *const u64 as *mut Raw,
            &w as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &hidden as *const u32 as *mut Raw,
            &rows as *const u32 as *mut Raw,
            &eps as *const f32 as *mut Raw,
        ];
        launch(
            drv,
            self.rmsnorm,
            (rows.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn int4_dequant(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        p: u64,
        s: u64,
        o: u64,
        n: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 4] = [
            &p as *const u64 as *mut Raw,
            &s as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &n as *const u32 as *mut Raw,
        ];
        launch(
            drv,
            self.int4_dequant,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn silu_mul(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        x: u64,
        g: u64,
        o: u64,
        n: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 4] = [
            &x as *const u64 as *mut Raw,
            &g as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &n as *const u32 as *mut Raw,
        ];
        launch(
            drv,
            self.silu_mul,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
}
