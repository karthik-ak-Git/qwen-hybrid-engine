# Benchmark evidence

The private local workspace contains the raw JSONL records. Raw records are
not published because they contain machine-specific diagnostics and prompts.
Only sanitized summaries belong here.

The completed 4,096-token cold baseline used 4,210 actual prompt tokens and
generated one token (`BASE`) in 7,294.784 seconds. Peak GPU allocation was
1,959,149,632 bytes, below the 2,000,000,000-byte ceiling. Peak working set
was 2,353,197,056 bytes in the recorded status stream. The raw record remains
private, while this sanitized summary retains the measured value.
