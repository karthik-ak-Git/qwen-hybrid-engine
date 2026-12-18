# Native CUDA backend (experimental, `develop/cuda`)

Independent Rust CUDA Driver API backend. CPU and Vulkan paths are untouched
and remain the working engine; nothing here is wired into inference yet.

## Foundation milestone (measured, RTX 3050 Laptop, driver 621.24)

- No CUDA toolkit (`nvcc`) installed; the backend loads `nvcuda.dll`
  dynamically and JIT-compiles hand-written PTX (`sm_86`) in-process.
- Rust FFI proved: `cuInit`, device query, primary-context retain,
  `cuMemAlloc`/`cuMemHostAlloc`, sync + async pinned copies, stream/event
  timing, `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel`.
- Driver quirks found by experiment: plain `cuMemAlloc`,
  `cuMemcpyHtoD{,Async}`, `cuMemcpyDtoH{,Async}` return error 201 on this
  driver; their `_v2` symbols work with identical signatures. Other symbols
  (e.g. `cuLaunchKernel_v2`) have different signatures and must NOT be used.
  PTX must be passed NUL-terminated (`CString`).
- Hand-written PTX vector-add verified bit-exact against CPU on 1M floats.
- Device: compute capability 8.6, 20 SMs, warp 32, 1024 threads/block,
  1536 threads/SM, 48 KiB shared/block, 65536 regs/SM.
- Transfers (4 MiB): sync pageable H2D ~3.0 GB/s wall; async pinned
  H2D ~9.6 GB/s, D2H ~9.6 GB/s (CUDA-event timed). PCIe pinned bandwidth on
  this laptop is far below desktop figures — weight streaming budgets must
  use the measured number.
- Device kernel (vector add, 12 MiB traffic): ~0.94 ms event time
  (~13 GB/s effective; not a pure bandwidth kernel).

Run: `cargo run --release --manifest-path cuda/Cargo.toml`

## Next steps (not yet implemented)

Allocator with 2,000,000,000-byte ceiling accounting, double-buffered
streams, reference kernels (RMSNorm, RoPE, INT4 GEMV), then one full
48-layer-equivalent single transformer layer vs CPU/Vulkan, then MARLIN-style
Tensor Core path. No speedup is claimed until model execution is measured.
