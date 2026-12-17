# Benchmark evidence

The private local workspace contains the raw JSONL records. Raw records are
not published because they contain machine-specific diagnostics and prompts.
Only sanitized summaries belong here.

The completed 4,096-token cold baseline used 4,210 actual prompt tokens and
generated one token (`BASE`) in 7,294.784 seconds. Peak GPU allocation was
1,959,149,632 bytes, below the 2,000,000,000-byte ceiling. Peak working set
was 2,353,197,056 bytes in the recorded status stream. The raw record remains
private, while this sanitized summary retains the measured value.

## V3 paired cold runs (128 tokens, RTX 3050 Laptop, 256 LRU slots)

Three paired repeats, identical output token IDs `[25, 220]`:

| Backend | Prefill ms (median) | Cache misses | H2D bytes | GPU allocated |
|---|---:|---:|---:|---:|
| V2 | 72,073 | 1,152 | 3,460,694,016 | 701,055,040 |
| V3 (8-row experts) | 75,844 | 768 | 2,441,478,144 | 701,055,040 |
| V3 (64-row experts, 1 run) | 54,981 | 768 | 2,441,478,144 | 852,041,792 |

Layer-major residency cuts expert misses by 33% and host-to-device
transfer by 29%, but with 8-row expert batches it is not faster end to end:
host-side dispatch/staging dominates. Raising V3 expert row capacity to 64
cut dispatches from 26,112 to 4,608 and prefill to ~55 s (~2.3 tok/s) in a
single run. That single run needs paired repeats before any speedup claim.
Longer contexts (256+) and the 25k–30k-token instruction benchmark were not
run in this milestone; multi-hour extrapolation is not claimed.

Restart check: a 16-token prompt paused after layer 24 and resumed in a new
process matched uninterrupted V2 on per-layer route/hidden/KV digests,
logits digest, generated IDs and text. API replay (`scripts/v3/replay.py`)
passed model discovery, overflow rejection, streaming and prefix reuse
(16/22 prompt tokens cached on the repeat).
