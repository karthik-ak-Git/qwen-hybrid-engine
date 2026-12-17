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
