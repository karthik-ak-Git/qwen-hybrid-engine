# CUDA Milestone 4 report

Date: 2026-12-18. Baseline: `89f9277`. CPU, Vulkan and V3 remain untouched.

## Audit and safety

The reference layer path was token-oriented: each token×expert launched
separate gate, up, SiLU and down operations. Selected experts were deduplicated
per layer in the resident map, but not grouped across tokens. Dense weights
were uploaded for each layer invocation. The router logits are the only
intentional CPU readback; CPU `route_topk` preserves exact deterministic
routing.

The audit found a real staging lifecycle bug. A double-buffer slot could be
selected for refill before its prior copy completed. A `CUDA_CHAIN=1` run
exposed this at layer 22. `layer_test` now waits for the slot event before
reading into it, establishing FREE before reuse.

Arena reuse now retains one completion event per stream access and requires
all events to complete. The corrected allocation ledger is 768 MiB + 512 MiB
= 1,342,177,280 bytes (805,306,368 + 536,870,912), not two 768 MiB arenas.
This is engine reservation only; driver/context overhead is separate.

## Real 48-layer chain

`CUDA_CHAIN=1 cargo run --release --manifest-path cuda/Cargo.toml --bin
layer_test` propagated a real embedding row through all 48 layers. Every
layer matched CPU route IDs exactly. Maximum hidden error grew from 9.1e-7
at layer 0 to 2.1e-3 at layer 47, below the 0.5 gate. Final normalization
and the real 622,329,856-byte LM head ran on CUDA; input token 25 produced
greedy token 25 on both CPU and CUDA.

The independent layer matrix remains green for layers 0/23/47 and
1/7/32/128 tokens: exact routes and max hidden error <=3.4e-5.

## Optimization status

A first cooperative RMSNorm/shared-memory reduction experiment was removed
after actual execution produced CUDA error 700; it is not promoted or used.
This is a failed experiment, not a correctness result. No Tensor Core/MARLIN
path is claimed.

The reference INT4 path is confirmed symmetric two's-complement, group 64,
per-row/group scales. Expert uploads are deduplicated per layer, but
expert-major grouped execution is not implemented yet. Warp/Tensor Core
optimization remains gated on a validated reference comparison.

## Reproduction

```
cargo test --release --offline --manifest-path cuda/Cargo.toml
cargo run --release --offline --manifest-path cuda/Cargo.toml --bin kernel_test
cargo run --release --offline --manifest-path cuda/Cargo.toml --bin layer_test
CUDA_CHAIN=1 cargo run --release --offline --manifest-path cuda/Cargo.toml --bin layer_test
cargo run --release --offline --manifest-path cuda/Cargo.toml --bin profile
```

## Remaining limitations

No model-level throughput claim is made. The current chain downloads each
layer activation between layer invocations, and reference kernels are serial
per output. Full API integration, paged CUDA KV attention, nonzero-history
generation, grouped expert GEMM, Tensor Core W4A16, 30-repeat full-model
benchmarks, clock/temperature logging and physical SSD-read accounting
remain outstanding.
