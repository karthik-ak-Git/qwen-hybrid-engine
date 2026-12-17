# Contributing

Use stable Rust, run `cargo fmt --all -- --check`, `cargo clippy --workspace
--all-targets -- -D warnings`, and `cargo test --workspace` before submitting
changes. Hardware-specific GPU and real-checkpoint tests must be labelled and
must not enter portable CI.

Never add model weights, KV snapshots, private prompts, raw logs, credentials,
compiled artifacts, or machine-specific paths. Use environment variables in
examples and synthetic fixtures in tests.
