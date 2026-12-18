# CUDA Milestone 2 report (`develop/cuda`)

Date: 2026-12-18. Hardware: RTX 3050 Laptop 6 GB, CC 8.6, driver version
13050 (queried via `cuDriverGetVersion`), Windows. CPU/Vulkan/V3 untouched.

## 1. Error 201 root cause — resolved properly

Plain exports `cuMemAlloc`, `cuMemcpyHtoD{,Async}`, `cuMemcpyDtoH{,Async}`
returned `CUDA_ERROR_INVALID_CONTEXT` (201) even with a valid current
context. Resolution now uses `cuGetProcAddress(symbol, …, cudaVersion=12000)`
— the driver resolves the correct CUDA 12.0 ABI entry points directly
(verified: all five queries return success, probe passes). The earlier
blind `_v2` suffix is kept only as a fallback if versioned resolution fails.
Signatures were verified against the CUDA Driver API; context is set current
on the submitting thread before every allocation/copy/launch
(`Context::ensure_current`). Structured errors: `Driver::error_name` maps
codes (incl. 201 → `CUDA_ERROR_INVALID_CONTEXT`, 218 → `CUDA_ERROR_INVALID_PTX`)
and `check` includes the driver message.

PTX JIT failures are now captured: `cuModuleLoadDataEx` with options
(3=log size, 4=log buffer, 6=error-log size, 5=error-log buffer), values
determined empirically. This caught real bugs during development:
`cvt` to float requires `.rn` rounding modifier; int→int `cvt` forbids it;
`mul.lo.u64` needs 64-bit operands.

## 2. GPU allocator (`cuda/src/allocator.rs`)

- `Budget`: hard engine ceiling 2,000,000,000 bytes, checked before every
  reservation, tracks reserved + peak. Fails closed (returns `Err`), and
  arena creation releases the reservation if the driver allocation fails.
- `Arena`: one persistent `cuMemAlloc` per arena; aligned bump
  suballocation (256 B used for tensors); exhaustion returns `Err` rather
  than allocating more; `reset()` reuses the whole arena (caller must ensure
  stream completion first — documented contract). No per-expert/per-projection
  driver allocations.
- Accounting separation: engine reservations (Budget) vs driver/context
  overhead (not counted; total physical compliance is NOT claimed from
  allocator numbers alone). Pinned host buffers are separate (`PinnedBuf`).
- Tests: ceiling boundary (reserve 80 ok / +30 fails at limit 100; +11
  fails at 10), alignment, exhaustion, reset. All pass.

## 3. Async pipeline + overlap (measured)

`cuda/src/bin/profile.rs`: two streams (compute + copy), pinned buffers,
30 repetitions after 5 warmups, median/p95 reported.

| Transfer (async pinned) | Median | p95 |
|---|---:|---:|
| 1 MiB H2D / D2H | 0.098 / 0.093 ms | ~0.10 ms |
| 4 MiB | 0.337 / 0.337 ms | 0.34 ms |
| 16 MiB | 1.31 / 1.29 ms | 1.36 ms |
| 64 MiB | 5.22 / 5.14 ms | 5.30 ms |

≈12.5 GB/s pinned at 64 MiB. Overlap test (16 MiB H2D on copy stream +
20× SiLU-mul launches on compute stream): sequential 8.64 ms vs overlapped
6.53 ms → **24.4% saved**. Overlap is real but partial (copy still contends
for PCIe/SM issue); not assumed. NVMe read stage and FREE→READING→…→FREE
buffer state machine are not yet implemented (remaining work).

## 4. Reference kernels (`cuda/src/kernels.rs`, verified in `kernel_test`)

Hand-written PTX, validated against CPU reference on this machine:

- `rmsnorm_ref`: 3 rows × 1024 hidden, weighted, eps inside sqrt.
  Max abs error 0.0 in this synthetic case (serial per-row reference loop,
  same op order as CPU check); tolerance was 1e-3.
- `int4_dequant_ref`: 128 elements, group 64, two scales, low-nibble-first
  packing. Exact (max error 0.0). **Assumes symmetric quantization**
  (signed nibble × scale, no zero point). Confirming zero-point handling
  against the real checkpoint is required before in-model use — not yet done.
- `silu_mul_ref`: max relative error 4.6e-8 vs CPU `exp` (tol 1e-2;
  uses `ex2.approx`).

These are serial/simple reference kernels, not optimized forms. No
Tensor Core path yet.

## 5. Not done in this milestone

- Full transformer layer integration (decode + 7/32/128-token prefill vs
  CPU/Vulkan) — the correctness gate for model migration. Not started;
  do not migrate the model until it passes.
- NVMe indexed/pipelined reader stage, bounded priority queue, cancellation.
- Q/K norm, RoPE, FP16 GEMV, expert GEMM, weighted reduction kernels.
- Real-checkpoint INT4 format confirmation (zero points, group size in situ).
- Compute Sanitizer runs; temperature/clock logging in profile output.
- CPU working-set/private-bytes reporting from the CUDA side.

## 6. Reproduce

```
cargo test --release --manifest-path cuda/Cargo.toml
cargo run --release --manifest-path cuda/Cargo.toml --bin kernel_test
cargo run --release --manifest-path cuda/Cargo.toml --bin profile
cargo run --release --manifest-path cuda/Cargo.toml --bin cuda-probe
```
