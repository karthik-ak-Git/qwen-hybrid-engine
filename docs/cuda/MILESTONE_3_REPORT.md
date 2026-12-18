# CUDA Milestone 3 report (`develop/cuda`)

Date: 2026-12-18. RTX 3050 Laptop 6 GB, CC 8.6, driver 13050. CPU/Vulkan/V3
preserved untouched; CUDA crate now depends on the existing `qwen-hybrid`
crate for checkpoint parsing and the trusted CPU reference (no weights copied
or modified; checkpoint is read-only).

## Phase 1 — driver foundation corrections

- JIT options corrected to official identifiers: INFO_LOG_BUFFER=3,
  INFO_LOG_BUFFER_SIZE_BYTES=4, ERROR_LOG_BUFFER=5,
  ERROR_LOG_BUFFER_SIZE_BYTES=6, each value slot pointing at the variable its
  option names. PTX errors now surface with ptxas messages (this caught real
  bugs during development). Invalid-context (201) root cause remains the
  `cuGetProcAddress` version-aware resolution from Milestone 2; non-null
  checked.
- Arena ownership is now event-tracked: `Arena::mark_used(stream)` records a
  `cuEvent`; `try_reset()` fails while the event is incomplete
  (`cuEventQuery`); `reset()` synchronizes first. Cancellation exists on the
  pipeline (`AtomicBool`). The 2,000,000,000-byte ceiling is unchanged.

## Phase 2 — real checkpoint format (verified against CPU code)

From `config.json` + `qwen36_meta.json` and `qwen_hybrid` source:
hidden 2048, 48 layers, 32 Q heads / 4 KV heads, head_dim 128, rotary_dim 128,
theta 1e7, 128 experts, top-k 8, expert_width 768, group_size 64.
Expert tensors: `merged_weight` U8 [2,359,296] = gate[786,432] + up[786,432]
+ down[786,432] packed bytes; `qs` F32 [73,728] scales (24,576 per matrix).
Quantization is **symmetric**: nibble → two's-complement value
(0..7, -8..-1), low nibble = even element, weight = value × per-(row,group)
scale. No zero points (matches `QUANT4` in `qwen_hybrid/src/kernels.rs`).
Dense/router/norm weights are F16. GPU dequantization validated against
`expert_ffn`/`int4_matvec` implicitly through full-layer parity below.

## Phase 3 — NVMe → pinned → PCIe → GPU pipeline

`cuda/src/pipeline.rs`: two pinned staging slots, dedicated copy stream,
per-slot events; compute stream waits via `cuStreamWaitEvent`. Expert
weights in `layer_test` are read with `Checkpoint::read_indexed` into pinned
slots, submitted async on the copy stream, and the compute stream waits on
the slot event before the INT4 GEMM reads them. Host bytes read through the
pipeline in the full test matrix: 445,906,944. Overlap measured in
`profile`: sequential 9.35 ms vs overlapped 6.49 ms (30.6% saved) for
16 MiB H2D + 20 compute launches; pinned transfers ~12.5 GB/s at 64 MiB
(median of 30). OS page-cache vs physical SSD reads are not yet separated.

## Phase 4 — complete transformer layer on CUDA

Implemented in PTX (`cuda/src/kernels.rs`) and driven by
`cuda/src/bin/layer_test.rs` with real weights, activations GPU-resident
between kernels (only router logits — 128 floats/token — return to host for
`route_topk`, reusing the exact CPU selection code):

RMSNorm → Q/K/V F16 GEMM → Q/K norm + RoPE (host sin/cos tables; PTX
sin.approx was measured wrong for parity) → causal GQA attention
(32 Q heads / 4 KV heads, scale 1/√128) → O projection → residual →
post RMSNorm → router GEMM → top-8 → per-token INT4 expert GEMMs
(gate/up, SiLU·up, down) with weighted accumulation → residual.

All kernels are serial-per-output reference forms (correctness first);
no Tensor Core path yet (Phase 5 not implemented).

### Correctness vs trusted CPU (`forward_layer_batch`), same inputs

Tolerances set a priori: routes must match exactly; hidden max_abs ≤ 0.5.

| Layer | Tokens | CPU ms | GPU ms | max_abs | routes |
|---|---:|---:|---:|---:|:--:|
| 0 | 1 | 29.9 | 48.4 | 6.9e-7 | exact |
| 0 | 7 | 92.9 | 118.2 | 6.9e-7 | exact |
| 0 | 32 | 359.7 | 389.0 | 6.9e-7 | exact |
| 0 | 128 | 1581.5 | 1652.3 | 1.9e-6 | exact |
| 23 | 32 | 373.8 | 404.0 | 2.4e-6 | exact |
| 23 | 128 | 1861.5 | 1738.8 | 2.9e-6 | exact |
| 47 | 1 | 45.4 | 38.3 | 2.3e-5 | exact |
| 47 | 7 | 94.0 | 92.7 | 2.5e-5 | exact |
| 47 | 32 | 368.7 | 390.6 | 2.8e-5 | exact |
| 47 | 128 | 1486.6 | 1599.6 | 3.4e-5 | exact |

(All 12 layer×token combinations pass; rows for 23×{1,7} omitted here were
also exact in the same run, ≤2.9e-6 class.) A real bug was found and fixed
during this milestone: QK-RoPE pair loop exited after pair 0 for
multi-token inputs (index +=64 without -=64 in the store section).

GPU layer times include expert SSD reads, PCIe transfers, kernel launches
and final sync. They are **not faster than CPU** at these sizes — reference
serial kernels plus per-token expert uploads dominate. No model-level
throughput is claimed. Budget peak reported by the allocator:
1,342,177,280 of 2,000,000,000 bytes (one 768 MiB arena + one 512 MiB
arena; 805,306,368 + 536,870,912). There were not two 768 MiB arenas;
driver/context overhead is additional and not counted.

## Phase 8 note — KV design

Full-context KV (262,144 positions × 48 layers × 4 KV heads × 128 × 2 ×
4 B ≈ 206 GB) cannot reside in VRAM. The existing engine's paged,
SSD-backed KV (`pages.rs`/`page_store.rs`, partial-prefix restore) remains
the design baseline; the CUDA attention kernel currently takes a contiguous
in-device K/V buffer (correctness scope: ≤128 tokens, start position 0).
Paged GPU attention workspace and event-driven page prefetch are remaining
work, not implemented here.

## Remaining work

- Optimized kernels (warp reductions, shared-memory tiling, coalescing,
  MARLIN-style Tensor Core W4A16, grouped expert GEMM) with the reference
  kernels kept as fallback; RV64/Ampere MMA not yet attempted.
- Full 48-layer model integration, KV paging on GPU, longer positions and
  non-zero KV history tests, repeated-request/cancellation layer tests.
- Compute Sanitizer, temperature/clock/power logging, CPU working-set
  reporting from the CUDA binary, SSD physical-read accounting.
- Vulkan comparison under identical tensors (CPU comparison done here).

## Reproduce

```
cargo test --release --manifest-path cuda/Cargo.toml
cargo run --release --manifest-path cuda/Cargo.toml --bin kernel_test
cargo run --release --manifest-path cuda/Cargo.toml --bin layer_test   # full matrix
CUDA_LAYERS=47 CUDA_TOKENS=7 cargo run --release --manifest-path cuda/Cargo.toml --bin layer_test
cargo run --release --manifest-path cuda/Cargo.toml --bin profile
```
