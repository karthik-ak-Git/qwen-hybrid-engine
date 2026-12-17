"""Compare V2, interrupted V3 and resumed V3 in separate processes."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def run(backend, pause=False):
    env = dict(os.environ, QWEN_PREFILL_BACKEND=backend,
               QWEN_PREFILL_ROWS="8", QWEN_TILED_ATTENTION="ordered",
               QWEN_VERIFY_LAYERS="1", QWEN_V3_BOUNDARY=str(root/"checkpoint.v3"),
               QWEN_KV_DIR=str(root/"pages"), QWEN_PREFIX_CACHE_DIR=str(root/"prefix"))
    if pause:
        env["QWEN_V3_PAUSE_AFTER"] = "24"
    else:
        env.pop("QWEN_V3_PAUSE_AFTER", None)
    p = subprocess.run([sys.argv[1], "--model", sys.argv[2], "--gpu-experts",
                        "--gpu-cache-slots", "256", "--profile", "--prompt", " test"*16,
                        "--max-new-tokens", "2"], env=env, capture_output=True)
    report = p.stderr.decode(errors="replace")
    trace = re.findall(r"^verify_layer .*", report, re.M)
    print(backend, "pause", pause, "layer chunks", len(trace), flush=True)
    if pause:
        assert p.returncode and "paused after layer 24" in report, report[-500:]
        return trace
    assert p.returncode == 0, report[-500:]
    logits = re.findall(r"^verify_logits .*", report, re.M)
    ids = re.findall(r"^profile_ids \[.+\]", report, re.M)
    assert logits and ids
    return trace, (logits, ids, p.stdout)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root/"pages").mkdir()
    reference, expected = run("v2")
    before = run("v3", True)
    after, actual = run("v3")
    assert len(before) == len(after) == 48
    assert sorted(reference) == sorted(before + after)
    assert expected == actual
    print("48 layers: route/hidden/KV digests, logits digest, IDs and output match")
