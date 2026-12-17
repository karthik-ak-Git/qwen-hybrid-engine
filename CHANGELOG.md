# Changelog

## Unreleased — V3 research

- Reserved `develop/v3` for a separate execution architecture.
- Added a deterministic shard-aware tensor access index for direct V3 lookup.
- Added optional suffix-wide layer-major prefill, ordered tiled attention,
  layer boundary restart, and paired cold runs. V3 remains experimental.

## V2 baseline — recoverable snapshot

- Rust Qwen3-Coder inference and MoE routing.
- Optional bounded GPU expert execution.
- OpenAI-compatible streaming router.
- SSD-backed content-addressed KV pages and partial-prefix reuse.
- Profiling and correctness tests.
