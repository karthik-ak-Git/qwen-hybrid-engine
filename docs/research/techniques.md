# V3 research foundations

These notes distinguish paper results from this project's measurements.

| Work | Relevant idea | Local adaptation |
|---|---|---|
| FlexGen, arXiv:2303.06865 | CPU/GPU/SSD offloading and scheduling | Relevant to SSD weights and bounded VRAM, but transfer latency must be measured on the local NVMe/RTX 3050 system. |
| MoE-Lightning, arXiv:2411.11217 | Efficient MoE training/runtime techniques | The routing decision must remain reference-exact; only weight movement and batching may be optimized here. |
| FlashAttention, arXiv:2205.14135 | Tiled exact attention with bounded workspace | Applicable conceptually; any implementation must preserve causal masking, RoPE, GQA, and accepted numerical tolerance. |
| HybriMoE, arXiv:2504.05897 | Hybrid CPU/GPU MoE execution | Directly relevant, but its hardware and measurements do not transfer to this laptop. |
| CacheBlend, arXiv:2405.16444 | Combining cached prompt segments | Approximate context fusion is not enabled by default; exact prefix restoration remains the safety baseline. |

Published numbers from these papers are not reported as qwen-hybrid results.
