# Recoverable history

The supplied workspace contained no `.git` directory and neither crate had
commits or tags. Earlier milestones are therefore documented from local
artifacts and benchmark records, not represented as invented commits.

## V1 milestone evidence

The source contains checkpoint indexing, Safetensors range reads, tokenizer
and ChatML handling, F16/INT4 kernels, transformer attention, and MoE routing.
The earliest recoverable source snapshot is not separately identifiable.

## V2 milestone evidence

Later local artifacts include GPU expert execution, bounded GPU allocation,
streaming/router integration, SSD-backed content-addressed KV pages, exact
prefix restoration, partial-page reuse, and profiling. The public baseline is
the complete recoverable source snapshot, tagged only after verification.
