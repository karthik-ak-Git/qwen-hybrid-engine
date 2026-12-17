# qwen-hybrid-engine

An independent Rust inference engine for Qwen3-Coder MoE models on constrained
consumer hardware. It combines CPU tensor execution, bounded GPU expert work,
and SSD-backed persistent KV pages without redistributing model weights.

## Status

The recoverable implementation is the **V2 baseline**. It includes checkpoint
loading, F16 and INT4 kernels, Qwen3 tokenization and ChatML rendering,
transformer/MoE inference, optional GPU expert execution, streaming generation,
an OpenAI-compatible router, profiling, and persistent prefix/KV restoration.

Experimental V3 is opt-in: set `QWEN_PREFILL_BACKEND=v3` for CLI or `serve`.
Use `--gpu-experts --gpu-cache-policy lru --gpu-cache-slots 256`.
See [scheduling and restart](docs/architecture/scheduling.md) before running.
Unset the selector for the original schedule. The V2 release snapshot is `v2.0.0`.

Measured results are kept separate from projections. The supplied 4,096-token
cold run was measured on an RTX 3050 Laptop GPU with a 2,000,000,000-byte
allocation ceiling: 4,210 prompt tokens, 7,294.784 seconds to one token,
1,959,149,632-byte peak GPU allocation, and output `BASE`. This is a baseline,
not a performance claim.

## Architecture

`qwen_hybrid` reads model tensors from Safetensors shards, executes the
transformer with CPU F16/INT4 kernels and optional Vulkan GPU expert kernels,
and stores KV pages as content-addressed files. The router exposes
OpenAI-compatible `/v1/chat/completions` and status endpoints.

Memory is deliberately hierarchical:

1. SSD: model shards and persistent KV pages.
2. CPU: mapped/staged tensors, hidden states, and bounded page buffers.
3. GPU: bounded expert/cache allocations, never above 2,000,000,000 bytes.

The current engine supports partial-page prefix restoration. Cached logits are
discarded when the prompt suffix differs, while matching KV rows remain valid.
Online softmax attention is experimental and disabled by default.

## Build

Install Rust and build offline or online:

```powershell
cargo build --release
cargo test
```

Set model paths rather than editing source:

```powershell
$env:QWEN3_MODEL_DIR = 'C:\models\qwen3-coder'
.\target\release\colibri-router.exe --model-dir $env:QWEN3_MODEL_DIR
```

Model weights, KV caches, logs, binaries, and machine-specific configuration
are intentionally excluded from this repository.

## API

```powershell
.\target\release\colibri-router.exe --model-dir $env:QWEN3_MODEL_DIR --port 8080
```

Send an OpenAI-compatible request to
`http://127.0.0.1:8080/v1/chat/completions`. Use `--api-key` when local
authentication is required.

## Version history

No Git history was present in the supplied workspace. Therefore this project
does not fabricate V1 commits. The first public commit documents the
recoverable V2 source snapshot; V1 milestones are described in
`docs/architecture/history.md` as local evidence, not as reconstructed commits.

## Research references

Applicability notes for FlexGen, MoE-Lightning, FlashAttention, HybriMoE, and
CacheBlend are in `docs/research/techniques.md`. Results from those papers are
not this project's measurements.

## Limitations and roadmap

See `ROADMAP.md`. Long prompts remain dominated by repeated CPU/GPU tensor
movement and layer execution; 25K–30K contexts and 10–15 tokens/s generation
are research objectives, not achieved results.

## License

Source is provided under Apache-2.0. See `LICENSE`.
