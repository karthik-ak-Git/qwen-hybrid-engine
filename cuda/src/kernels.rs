//! Reference PTX kernels (correctness first, documented as such).
#![allow(clippy::too_many_arguments)]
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
// Parallel RMSNorm: one cooperative 256-thread block per row with shared
// partial-sum reduction.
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
// F16 GEMM reference: O[t,oc] = sum_ic X[t,ic] * W16[oc,ic]; one thread per (t,oc).
.visible .entry f16_gemm_ref(.param .u64 x, .param .u64 w, .param .u64 o, .param .u32 ic, .param .u32 oc_dim, .param .u32 t_dim){
  .reg .u64 %rd<12>; .reg .u32 %r<10>; .reg .f32 %f<6>; .reg .b16 %h<2>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[w]; ld.param.u64 %rd3,[o];
  ld.param.u32 %r1,[ic]; ld.param.u32 %r2,[oc_dim]; ld.param.u32 %r3,[t_dim];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x;
  mul.lo.u32 %r7,%r4,%r5; add.u32 %r7,%r7,%r6;
  mul.lo.u32 %r8,%r2,%r3;
  setp.ge.u32 %p1,%r7,%r8; @%p1 bra DONE;
  div.u32 %r9,%r7,%r2; rem.u32 %r6,%r7,%r2;
  cvt.u64.u32 %rd7,%r9; cvt.u64.u32 %rd11,%r1; mul.lo.u64 %rd7,%rd7,%rd11;
  cvt.u64.u32 %rd8,%r6;
  mov.f32 %f1,0.0; mov.u32 %r4,0;
LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra STORE;
  cvt.u64.u32 %rd9,%r4;
  add.u64 %rd10,%rd7,%rd9; shl.b64 %rd10,%rd10,2; add.u64 %rd10,%rd4,%rd10; ld.global.f32 %f2,[%rd10];
  mul.lo.u64 %rd10,%rd8,%rd11; add.u64 %rd10,%rd10,%rd9; shl.b64 %rd10,%rd10,1; add.u64 %rd10,%rd5,%rd10;
  ld.global.b16 %h1,[%rd10]; cvt.f32.f16 %f3,%h1;
  fma.rn.f32 %f1,%f2,%f3,%f1;
  add.u32 %r4,%r4,1; bra LOOP;
STORE: cvt.u64.u32 %rd10,%r7; shl.b64 %rd10,%rd10,2; add.u64 %rd10,%rd6,%rd10; st.global.f32 [%rd10],%f1;
DONE: ret;
}
// INT4 GEMM reference: O[t,oc] = sum_ic X[t,ic] * QUANT4(packed[oc,ic]) * scales[oc, ic/64]
.visible .entry int4_gemm_ref(.param .u64 x, .param .u64 pk, .param .u64 sc, .param .u64 o, .param .u32 ic, .param .u32 oc_dim, .param .u32 t_dim){
  .reg .u64 %rd<14>; .reg .u32 %r<12>; .reg .f32 %f<6>; .reg .pred %p<3>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[pk]; ld.param.u64 %rd3,[sc]; ld.param.u64 %rd4,[o];
  ld.param.u32 %r1,[ic]; ld.param.u32 %r2,[oc_dim]; ld.param.u32 %r3,[t_dim];
  cvta.to.global.u64 %rd5,%rd1; cvta.to.global.u64 %rd6,%rd2; cvta.to.global.u64 %rd7,%rd3; cvta.to.global.u64 %rd8,%rd4;
  mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x;
  mul.lo.u32 %r7,%r4,%r5; add.u32 %r7,%r7,%r6;
  mul.lo.u32 %r8,%r2,%r3;
  setp.ge.u32 %p1,%r7,%r8; @%p1 bra DONE;
  div.u32 %r9,%r7,%r2; rem.u32 %r10,%r7,%r2;
  cvt.u64.u32 %rd9,%r9; cvt.u64.u32 %rd12,%r1; mul.lo.u64 %rd9,%rd9,%rd12;
  cvt.u64.u32 %rd10,%r10;
  mov.f32 %f1,0.0; mov.u32 %r4,0;
LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra STORE;
  cvt.u64.u32 %rd12,%r4;
  add.u64 %rd13,%rd9,%rd12; shl.b64 %rd13,%rd13,2; add.u64 %rd13,%rd5,%rd13; ld.global.f32 %f2,[%rd13];
  shr.u32 %r11,%r4,1; cvt.u64.u32 %rd13,%r11;
  cvt.u64.u32 %rd12,%r1; shr.u64 %rd12,%rd12,1; mul.lo.u64 %rd12,%rd10,%rd12; add.u64 %rd13,%rd13,%rd12;
  add.u64 %rd13,%rd6,%rd13; ld.global.u8 %r11,[%rd13];
  and.b32 %r5,%r4,1; setp.eq.u32 %p2,%r5,0; @%p2 bra LOW;
  shr.u32 %r11,%r11,4; bra SIGN;
LOW: and.b32 %r11,%r11,15;
SIGN: and.b32 %r6,%r11,8; setp.eq.u32 %p2,%r6,0; @%p2 bra POS;
  sub.u32 %r11,%r11,16;
POS: cvt.rn.f32.s32 %f3,%r11;
  shr.u32 %r5,%r4,6; cvt.u64.u32 %rd13,%r5;
  cvt.u64.u32 %rd12,%r1; shr.u64 %rd12,%rd12,6; mul.lo.u64 %rd12,%rd10,%rd12; add.u64 %rd12,%rd12,%rd13;
  shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd7,%rd12; ld.global.f32 %f4,[%rd12];
  mul.f32 %f3,%f3,%f4; fma.rn.f32 %f1,%f2,%f3,%f1;
  add.u32 %r4,%r4,1; bra LOOP;
STORE: cvt.u64.u32 %rd13,%r7; shl.b64 %rd13,%rd13,2; add.u64 %rd13,%rd8,%rd13; st.global.f32 [%rd13],%f1;
DONE: ret;
}
// QK norm + RoPE in place: rows = T*heads, each row 128 dims. pos = start + t.
.visible .entry qk_norm_rope_ref(.param .u64 x, .param .u64 w, .param .u32 heads, .param .u32 t_dim, .param .u32 start, .param .f32 eps, .param .u64 sin_t, .param .u64 cos_t){
  .reg .u64 %rd<12>; .reg .u32 %r<12>; .reg .f32 %f<8>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[x]; ld.param.u64 %rd2,[w]; ld.param.u32 %r1,[heads]; ld.param.u32 %r2,[t_dim]; ld.param.u32 %r3,[start];
  ld.param.f32 %f6,[eps]; ld.param.u64 %rd10,[sin_t]; ld.param.u64 %rd11,[cos_t];
  cvta.to.global.u64 %rd3,%rd1; cvta.to.global.u64 %rd4,%rd2;
  cvta.to.global.u64 %rd10,%rd10; cvta.to.global.u64 %rd11,%rd11;
  mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x;
  mul.lo.u32 %r7,%r4,%r5; add.u32 %r7,%r7,%r6;
  mul.lo.u32 %r8,%r1,%r2;
  setp.ge.u32 %p1,%r7,%r8; @%p1 bra DONE;
  div.u32 %r9,%r7,%r1;
  cvt.u64.u32 %rd5,%r7; shl.b64 %rd5,%rd5,7;
  mov.f32 %f1,0.0; mov.u32 %r4,0;
LOOP1: setp.ge.u32 %p1,%r4,128; @%p1 bra NORM;
  cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd7,%rd3,%rd7;
  ld.global.f32 %f2,[%rd7]; fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r4,%r4,1; bra LOOP1;
NORM: mul.f32 %f1,%f1,0.0078125; add.f32 %f1,%f1,%f6; rsqrt.approx.f32 %f1,%f1;
  mov.u32 %r4,0;
LOOP2: setp.ge.u32 %p1,%r4,128; @%p1 bra ROPE;
  cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd8,%rd3,%rd7; ld.global.f32 %f2,[%rd8];
  shl.b64 %rd7,%rd6,2; add.u64 %rd7,%rd4,%rd7; ld.global.f32 %f3,[%rd7];
  mul.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,%f3; st.global.f32 [%rd8],%f2;
  add.u32 %r4,%r4,1; bra LOOP2;
ROPE: add.u32 %r9,%r9,%r3; cvt.rn.f32.u32 %f5,%r9;
  mov.u32 %r4,0;
LOOP3: setp.ge.u32 %p1,%r4,64; @%p1 bra DONE;
  mul.lo.u32 %r10,%r9,64; add.u32 %r10,%r10,%r4; cvt.u64.u32 %rd6,%r10; shl.b64 %rd6,%rd6,2;
  add.u64 %rd7,%rd10,%rd6; ld.global.f32 %f3,[%rd7];
  add.u64 %rd7,%rd11,%rd6; ld.global.f32 %f4,[%rd7];
  cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd8,%rd3,%rd7; ld.global.f32 %f2,[%rd8];
  add.u32 %r4,%r4,64; cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd9,%rd3,%rd7; ld.global.f32 %f5,[%rd9];
  sub.u32 %r4,%r4,64;
  mul.f32 %f6,%f5,%f3; mul.f32 %f7,%f2,%f3;
  fma.rn.f32 %f5,%f5,%f4,%f7;
  neg.f32 %f6,%f6; fma.rn.f32 %f2,%f2,%f4,%f6;
  cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd8,%rd3,%rd7;
  add.u32 %r4,%r4,64; cvt.u64.u32 %rd6,%r4; add.u64 %rd7,%rd5,%rd6; shl.b64 %rd7,%rd7,2; add.u64 %rd9,%rd3,%rd7;
  st.global.f32 [%rd8],%f2; st.global.f32 [%rd9],%f5;
  sub.u32 %r4,%r4,63; bra LOOP3;
DONE: ret;
}
// Causal GQA attention reference: thread per (t,qhead). K/V layout [pos][kvhead][128].
.visible .entry gqa_attention_ref(.param .u64 q, .param .u64 k, .param .u64 v, .param .u64 o, .param .u32 t_dim, .param .u32 start){
  .reg .u64 %rd<14>; .reg .u32 %r<12>; .reg .f32 %f<8>; .reg .pred %p<3>;
  ld.param.u64 %rd1,[q]; ld.param.u64 %rd2,[k]; ld.param.u64 %rd3,[v]; ld.param.u64 %rd4,[o];
  ld.param.u32 %r1,[t_dim]; ld.param.u32 %r2,[start];
  cvta.to.global.u64 %rd5,%rd1; cvta.to.global.u64 %rd6,%rd2; cvta.to.global.u64 %rd7,%rd3; cvta.to.global.u64 %rd8,%rd4;
  mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x;
  mul.lo.u32 %r6,%r3,%r4; add.u32 %r6,%r6,%r5;
  mul.lo.u32 %r7,%r1,32;
  setp.ge.u32 %p1,%r6,%r7; @%p1 bra DONE;
  div.u32 %r8,%r6,32; rem.u32 %r9,%r6,32;
  shr.u32 %r10,%r9,3;
  add.u32 %r7,%r8,%r2;
  cvt.u64.u32 %rd9,%r6; shl.b64 %rd9,%rd9,7;
  mov.f32 %f1,-3.4028235e38; mov.u32 %r11,0;
MAXL: setp.gt.u32 %p1,%r11,%r7; @%p1 bra SUML;
  cvt.u64.u32 %rd10,%r11; mul.lo.u64 %rd10,%rd10,512; cvt.u64.u32 %rd11,%r10; shl.b64 %rd11,%rd11,7; add.u64 %rd10,%rd10,%rd11;
  mov.f32 %f2,0.0; mov.u32 %r3,0;
DL1: setp.ge.u32 %p1,%r3,128; @%p1 bra D1D;
  cvt.u64.u32 %rd11,%r3; add.u64 %rd12,%rd9,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd5,%rd12; ld.global.f32 %f3,[%rd12];
  add.u64 %rd12,%rd10,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd6,%rd12; ld.global.f32 %f4,[%rd12];
  fma.rn.f32 %f2,%f3,%f4,%f2; add.u32 %r3,%r3,1; bra DL1;
D1D: mul.f32 %f2,%f2,0.08838834764831845; max.f32 %f1,%f1,%f2;
  add.u32 %r11,%r11,1; bra MAXL;
SUML: mov.f32 %f5,0.0; mov.u32 %r11,0;
SUML2: setp.gt.u32 %p1,%r11,%r7; @%p1 bra OUTL;
  cvt.u64.u32 %rd10,%r11; mul.lo.u64 %rd10,%rd10,512; cvt.u64.u32 %rd11,%r10; shl.b64 %rd11,%rd11,7; add.u64 %rd10,%rd10,%rd11;
  mov.f32 %f2,0.0; mov.u32 %r3,0;
DL2: setp.ge.u32 %p1,%r3,128; @%p1 bra D2D;
  cvt.u64.u32 %rd11,%r3; add.u64 %rd12,%rd9,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd5,%rd12; ld.global.f32 %f3,[%rd12];
  add.u64 %rd12,%rd10,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd6,%rd12; ld.global.f32 %f4,[%rd12];
  fma.rn.f32 %f2,%f3,%f4,%f2; add.u32 %r3,%r3,1; bra DL2;
D2D: mul.f32 %f2,%f2,0.08838834764831845; sub.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,1.442695; ex2.approx.f32 %f2,%f2; add.f32 %f5,%f5,%f2;
  add.u32 %r11,%r11,1; bra SUML2;
OUTL: mov.u32 %r3,0;
OUTL2: setp.ge.u32 %p1,%r3,128; @%p1 bra DONE;
  mov.f32 %f6,0.0; mov.u32 %r11,0;
OUTL3: setp.gt.u32 %p1,%r11,%r7; @%p1 bra OSTD;
  cvt.u64.u32 %rd10,%r11; mul.lo.u64 %rd10,%rd10,512; cvt.u64.u32 %rd11,%r10; shl.b64 %rd11,%rd11,7; add.u64 %rd10,%rd10,%rd11;
  mov.f32 %f2,0.0; mov.u32 %r4,0;
DL3: setp.ge.u32 %p1,%r4,128; @%p1 bra D3D;
  cvt.u64.u32 %rd11,%r4; add.u64 %rd12,%rd9,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd5,%rd12; ld.global.f32 %f3,[%rd12];
  add.u64 %rd12,%rd10,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd6,%rd12; ld.global.f32 %f4,[%rd12];
  fma.rn.f32 %f2,%f3,%f4,%f2; add.u32 %r4,%r4,1; bra DL3;
D3D: mul.f32 %f2,%f2,0.08838834764831845; sub.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,1.442695; ex2.approx.f32 %f2,%f2;
  cvt.u64.u32 %rd11,%r3; add.u64 %rd12,%rd10,%rd11; shl.b64 %rd12,%rd12,2; add.u64 %rd12,%rd7,%rd12; ld.global.f32 %f4,[%rd12];
  fma.rn.f32 %f6,%f2,%f4,%f6;
  add.u32 %r11,%r11,1; bra OUTL3;
OSTD: div.rn.f32 %f6,%f6,%f5;
  cvt.u64.u32 %rd10,%r3; add.u64 %rd11,%rd9,%rd10; shl.b64 %rd11,%rd11,2; add.u64 %rd11,%rd8,%rd11; st.global.f32 [%rd11],%f6;
  add.u32 %r3,%r3,1; bra OUTL2;
DONE: ret;
}
.visible .entry add_ref(.param .u64 a, .param .u64 b, .param .u64 o, .param .u32 n){
  .reg .u64 %rd<10>; .reg .u32 %r<8>; .reg .f32 %f<4>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[a]; ld.param.u64 %rd2,[b]; ld.param.u64 %rd3,[o]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2; cvta.to.global.u64 %rd6,%rd3;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mul.lo.u32 %r5,%r2,%r3; add.u32 %r5,%r5,%r4;
  setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE;
  cvt.u64.u32 %rd7,%r5; shl.b64 %rd7,%rd7,2;
  add.u64 %rd8,%rd4,%rd7; ld.global.f32 %f1,[%rd8];
  add.u64 %rd8,%rd5,%rd7; ld.global.f32 %f2,[%rd8];
  add.f32 %f3,%f1,%f2; add.u64 %rd8,%rd6,%rd7; st.global.f32 [%rd8],%f3;
DONE: ret;
}
.visible .entry add_scaled_inplace_ref(.param .u64 acc, .param .u64 src, .param .f32 w, .param .u32 n){
  .reg .u64 %rd<10>; .reg .u32 %r<8>; .reg .f32 %f<5>; .reg .pred %p<2>;
  ld.param.u64 %rd1,[acc]; ld.param.u64 %rd2,[src]; ld.param.f32 %f4,[w]; ld.param.u32 %r1,[n];
  cvta.to.global.u64 %rd4,%rd1; cvta.to.global.u64 %rd5,%rd2;
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mul.lo.u32 %r5,%r2,%r3; add.u32 %r5,%r5,%r4;
  setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE;
  cvt.u64.u32 %rd7,%r5; shl.b64 %rd7,%rd7,2;
  add.u64 %rd8,%rd5,%rd7; ld.global.f32 %f1,[%rd8];
  mul.f32 %f1,%f1,%f4;
  add.u64 %rd8,%rd4,%rd7; ld.global.f32 %f2,[%rd8]; add.f32 %f2,%f2,%f1; st.global.f32 [%rd8],%f2;
DONE: ret;
}
"#;

pub struct Kernels {
    pub module: Module,
    pub rmsnorm: CUfunction,
    pub int4_dequant: CUfunction,
    pub silu_mul: CUfunction,
    pub f16_gemm: CUfunction,
    pub int4_gemm: CUfunction,
    pub qk_norm_rope: CUfunction,
    pub gqa_attention: CUfunction,
    pub add: CUfunction,
    pub add_scaled: CUfunction,
}
impl Kernels {
    pub fn load(drv: &Arc<Driver>, ctx: &Context) -> Result<Kernels, String> {
        let module = Module::load(drv, ctx, KERNEL_PTX)?;
        Ok(Kernels {
            rmsnorm: module.function(drv, ctx, "rmsnorm_ref")?,
            int4_dequant: module.function(drv, ctx, "int4_dequant_ref")?,
            silu_mul: module.function(drv, ctx, "silu_mul_ref")?,
            f16_gemm: module.function(drv, ctx, "f16_gemm_ref")?,
            int4_gemm: module.function(drv, ctx, "int4_gemm_ref")?,
            qk_norm_rope: module.function(drv, ctx, "qk_norm_rope_ref")?,
            gqa_attention: module.function(drv, ctx, "gqa_attention_ref")?,
            add: module.function(drv, ctx, "add_ref")?,
            add_scaled: module.function(drv, ctx, "add_scaled_inplace_ref")?,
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
    pub fn f16_gemm(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        x: u64,
        w: u64,
        o: u64,
        ic: u32,
        oc: u32,
        t: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 6] = [
            &x as *const u64 as *mut Raw,
            &w as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &ic as *const u32 as *mut Raw,
            &oc as *const u32 as *mut Raw,
            &t as *const u32 as *mut Raw,
        ];
        let total = t * oc;
        launch(
            drv,
            self.f16_gemm,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn int4_gemm(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        x: u64,
        pk: u64,
        sc: u64,
        o: u64,
        ic: u32,
        oc: u32,
        t: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 7] = [
            &x as *const u64 as *mut Raw,
            &pk as *const u64 as *mut Raw,
            &sc as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &ic as *const u32 as *mut Raw,
            &oc as *const u32 as *mut Raw,
            &t as *const u32 as *mut Raw,
        ];
        let total = t * oc;
        launch(
            drv,
            self.int4_gemm,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn qk_norm_rope(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        x: u64,
        w: u64,
        heads: u32,
        t: u32,
        start: u32,
        eps: f32,
        theta: f32,
    ) -> Result<(), String> {
        // Host-precomputed sin/cos tables (PTX has no accurate sin/cos;
        // sin.approx error was measured to break multi-token parity).
        let npairs = t as usize * 64;
        let mut sin_t = vec![0f32; npairs];
        let mut cos_t = vec![0f32; npairs];
        for ti in 0..t as usize {
            let pos = (start + ti as u32) as f32;
            for i in 0..64 {
                let angle = pos * theta.powf(-2.0 * i as f32 / 128.0);
                let (s, c) = angle.sin_cos();
                sin_t[ti * 64 + i] = s;
                cos_t[ti * 64 + i] = c;
            }
        }
        if std::env::var_os("DEBUG_ROPE").is_some() {
            eprintln!(
                "rope table sin[0..3]={:?} sin[64..67]={:?}",
                &sin_t[0..3.min(npairs)],
                &sin_t[64..67.min(npairs)]
            );
        }
        let sbuf = crate::driver::DevBuf::alloc(drv, ctx, npairs * 4)?;
        let cbuf = crate::driver::DevBuf::alloc(drv, ctx, npairs * 4)?;
        ctx.ensure_current();
        drv.check(
            unsafe { (drv.cuMemcpyHtoD)(sbuf.ptr, sin_t.as_ptr() as *const _, npairs * 4) },
            "rope sin upload",
        )?;
        drv.check(
            unsafe { (drv.cuMemcpyHtoD)(cbuf.ptr, cos_t.as_ptr() as *const _, npairs * 4) },
            "rope cos upload",
        )?;
        let (sp, cp) = (sbuf.ptr, cbuf.ptr);
        let mut a: [*mut Raw; 8] = [
            &x as *const u64 as *mut Raw,
            &w as *const u64 as *mut Raw,
            &heads as *const u32 as *mut Raw,
            &t as *const u32 as *mut Raw,
            &start as *const u32 as *mut Raw,
            &eps as *const f32 as *mut Raw,
            &sp as *const u64 as *mut Raw,
            &cp as *const u64 as *mut Raw,
        ];
        let total = t * heads;
        let r = launch(
            drv,
            self.qk_norm_rope,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        );
        ctx.ensure_current();
        drv.check(
            unsafe { (drv.cuStreamSynchronize)(ctx.stream) },
            "rope sync before table free",
        )?;
        r
    }
    pub fn gqa_attention(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        q: u64,
        k: u64,
        v: u64,
        o: u64,
        t: u32,
        start: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 6] = [
            &q as *const u64 as *mut Raw,
            &k as *const u64 as *mut Raw,
            &v as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &t as *const u32 as *mut Raw,
            &start as *const u32 as *mut Raw,
        ];
        let total = t * 32;
        launch(
            drv,
            self.gqa_attention,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn add(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        a_: u64,
        b_: u64,
        o: u64,
        n: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 4] = [
            &a_ as *const u64 as *mut Raw,
            &b_ as *const u64 as *mut Raw,
            &o as *const u64 as *mut Raw,
            &n as *const u32 as *mut Raw,
        ];
        launch(
            drv,
            self.add,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
    pub fn add_scaled(
        &self,
        drv: &Arc<Driver>,
        ctx: &Context,
        acc: u64,
        src: u64,
        w: f32,
        n: u32,
    ) -> Result<(), String> {
        let mut a: [*mut Raw; 4] = [
            &acc as *const u64 as *mut Raw,
            &src as *const u64 as *mut Raw,
            &w as *const f32 as *mut Raw,
            &n as *const u32 as *mut Raw,
        ];
        launch(
            drv,
            self.add_scaled,
            (n.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut a,
        )
    }
}
