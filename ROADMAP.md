# Roadmap

## Verified baseline

- [x] Preserve the local V2 source and artifacts.
- [x] Record 512, 1,024, 2,048, and 4,096-token benchmark evidence.
- [x] Keep online attention opt-in.

## V3 gates

- [x] Build the first indexed checkpoint tensor-access layer.
- [ ] Measure V2 scheduling and identify the dominant bottleneck.
- [x] Implement layer-major prefill behind a feature/mode switch.
- [ ] Add a bounded unified memory planner and double buffering.
- [x] Add opt-in cold-prefill layer checkpoints.
- [ ] Verify interrupted full-model prefill against uninterrupted logits.
- [ ] Validate KV rows, routing, logits, and greedy output against V2.
- [ ] Compare paired 128–4,096-token benchmarks.
- [ ] Only then evaluate 8,192–30,000-token contexts.

Targets such as 25–100 cold-prefill tokens/s and 10–15 decode tokens/s are
research objectives and must not be reported as achieved without measurements.
