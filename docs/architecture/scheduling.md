# Current scheduling and V3 boundary

Inspection of `CpuRuntime::forward_block_inner` confirms that the current
prefill path is already layer-major for each configured microbatch: it embeds a
token block, then runs that block through every transformer layer before
advancing to the next block. The implementation is not a token-by-token
all-layer loop when `QWEN_PREFILL_ROWS` is greater than one.

Therefore V3 must not claim that simply changing block order is a new
optimization. The remaining research work is to retain layer weights and
expert staging across microbatches, index tensor ranges directly, and measure
SSD faults, CPU staging, GPU transfer, and expert execution separately.

The first V3 increment adds `Checkpoint::weight_index()`, exposing deterministic
tensor name, shard, absolute byte offset, length, shape, dtype, and alignment.
It does not yet schedule transfers or change routing.

## Experimental suffix-wide schedule

`QWEN_PREFILL_BACKEND=v3` embeds the entire uncached suffix once. Within
each layer it overwrites disjoint slices of that plane in causal order
(`QWEN_PREFILL_ROWS`, 2–128). The plane costs 8,192 payload bytes per row
at hidden width 2,048. Prior-layer outputs are consumed before replacement.
Only the last row goes to the LM head. Decode uses the original path.

This follows FlexGen Algorithm 1's loop nesting. Unlike MoE-Lightning
Algorithm 1, CPU attention is not launched two batches ahead: successive
chunks here share causal KV. The existing bounded read queue stages misses.
LRU slots cover at least one layer; no other layer competes during its turn.
The second bank's worth of slots is capacity, not asynchronous prefetch.
HybriMoE IV-B/C motivates measuring misses before speculative placement.
The original router still selects every expert. FlashAttention Algorithm 1
rescales running summaries; use `QWEN_TILED_ATTENTION=online` only for a
separate experiment. Ordered traversal is V3's paged default.

For a cold CLI run, set `QWEN_V3_BOUNDARY` to a new private file outside
the checkout and `QWEN_V3_PAUSE_AFTER` to a one-based layer number. The
intentional pause returns an error after syncing the snapshot. Repeat with
the same file and settings to resume. Keep the file private and remove it
afterward. It contains tokens, hidden rows and completed KV. Validation
uses the prefix cache's metadata identity, execution settings and a rolling
checksum, not a cryptographic digest of weights. Use a new file after any
model change. Disable the boundary for timing and serving.

Run `python scripts/v3/cold.py MODEL_DIR 128 256` from the workspace after
building release. Set `QWEN_BIN` for a different executable. Both schedules
use 64-row chunks and isolated cache directories. Cold means no prefix reuse,
not a flushed OS file cache. `QWEN_VERIFY_LAYERS=1` compares same-build
digests of routed IDs/probabilities, hidden outputs, KV and logits; exclude
those runs from timings because they materialize KV. Raw logs stay private.
