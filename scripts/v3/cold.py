"""Run from workspace root. Redirect output outside the checkout."""
import os, re, subprocess, sys, tempfile
from pathlib import Path

for n in map(int, sys.argv[2:] or [128, 256]):
    for repeat in range(3):
        reference = None
        for backend in ("v2", "v3"):
            with tempfile.TemporaryDirectory() as kv:
                env = dict(os.environ, QWEN_PREFILL_BACKEND=backend,
                           QWEN_V3_EXPERT_ROWS="64",
                           QWEN_PREFILL_ROWS="64", QWEN_KV_DIR=kv,
                           QWEN_PREFIX_CACHE_DIR=str(Path(kv)/"prefix"),
                           QWEN_TILED_ATTENTION="ordered")
                proc = subprocess.run(
                    [os.environ.get("QWEN_BIN",str(Path("target/release/qwen-hybrid.exe").resolve())),
                     "--model", sys.argv[1], "--gpu-experts", "--gpu-cache-policy",
                     "lru", "--gpu-cache-slots", "256", "--profile",
                     "--prompt", " test" * n, "--max-new-tokens", "2"],
                    env=env, capture_output=True)
            report = proc.stderr.decode(errors="replace")
            print(backend, repeat, report, flush=True)
            proc.check_returncode()
            ids = re.search(r"profile_ids (\[.+\])", report)
            if not ids or f"prefill_tokens={n} " not in report:
                raise ValueError("unexpected generation or prompt length")
            layers = sorted(re.findall(r"^verify_layer .*", report, re.M))
            logits = re.findall(r"^verify_logits .*", report, re.M)
            if "QWEN_VERIFY_LAYERS" in env and (len(layers)!=48*((n+63)//64) or not logits):
                raise ValueError("incomplete parity trace")
            result = ids[1], proc.stdout, layers, logits
            if reference is not None and result != reference:
                raise ValueError("generation mismatch")
            reference = result
