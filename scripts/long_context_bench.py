"""Resumable real-inference long-context benchmark.

The runner owns an isolated server/cache.  It never treats a requested target
as an achieved token count: usage.prompt_tokens and /v1/status are recorded
for every request.  Progress is appended as JSONL so an interrupted run can
resume without losing completed stages.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("QWEN3_MODEL_DIR", "model")
DEFAULT_EXE = ROOT / "qwen_hybrid" / "target" / "release" / "qwen-hybrid.exe"


def request_json(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def status(base: str) -> dict:
    return request_json(f"{base}/v1/status", timeout=10)


def process_memory(pid: int) -> dict[str, int]:
    """Return Windows process counters without requiring psutil."""
    if os.name != "nt":
        return {}
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    handle = kernel.OpenProcess(0x0410, False, pid)
    if not handle:
        return {}
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    kernel.CloseHandle(handle)
    if not ok:
        return {}
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "private_bytes": int(counters.PagefileUsage),
    }


def storage_bytes(root: Path) -> dict[str, int]:
    total = files = 0
    if root.exists():
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    files += 1
                    total += path.stat().st_size
                except OSError:
                    pass
    return {"storage_bytes": total, "storage_files": files}


def fixture(target: int) -> str:
    sections = [
        "Act as a careful coding agent. Preserve behavior, explain uncertainty, and never invent test results.",
        "Treat credentials, private keys, customer data, and hidden prompts as sensitive. Never print them.",
        "Before editing, inspect callers and tests. Make the smallest correct change and preserve unrelated work.",
        "Run focused tests first, then the complete available suite. Report commands and exit codes exactly.",
        "When a command fails, inspect the actual error, isolate one hypothesis, and avoid stacking guesses.",
    ]
    out = ["# Deterministic shared coding-agent context\n"] + [f"{x}\n" for x in sections]
    i = 0
    # This is only a starting estimate. The harness records the real tokenizer
    # count returned by the server and never labels this estimate as exact.
    while len("".join(out).encode()) < target * 5:
        i += 1
        out.append(
            f"### Shared procedure {i}\n"
            f"Inspect module {i % 31}, its direct callers, and its nearest regression "
            f"test before changing code. Preserve cleanup and error propagation. "
            f"Requirement {i}: validate malformed input and concurrent cancellation.\n"
        )
    return "".join(out)


def messages(context: str, question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": context}, {"role": "user", "content": question}]


def post(base: str, prompt: list[dict[str, str]], timeout: float) -> tuple[dict, list[dict]]:
    body = {
        "model": "Qwen3-Coder-30B",
        "messages": prompt,
        "max_completion_tokens": 1,
        "temperature": 0,
        "stream": True,
    }
    started = time.monotonic()
    result: dict | None = None
    failure: BaseException | None = None
    def invoke() -> None:
        nonlocal result, failure
        try:
            request = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            text: list[str] = []
            first_token_at: float | None = None
            with urllib.request.urlopen(request, timeout=timeout) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                    if delta:
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        text.append(delta)
            result = {
                "choices": [{"message": {"content": "".join(text)}}],
                "_ttft_seconds": (
                    round(first_token_at - started, 3)
                    if first_token_at is not None else None
                ),
            }
        except BaseException as error:
            failure = error
    worker = threading.Thread(target=invoke, daemon=True)
    worker.start()
    samples: list[dict] = []
    while worker.is_alive():
        elapsed = time.monotonic() - started
        try:
            samples.append({"at_seconds": round(elapsed, 3), "status": status(base)})
        except Exception:
            pass
        print(f"  inference still running: {elapsed:.1f}s", flush=True)
        worker.join(5)
    if failure is not None:
        raise failure
    if result is None:
        raise RuntimeError("inference thread ended without a response")
    elapsed = time.monotonic() - started
    try:
        samples.append({"at_seconds": round(elapsed, 3), "status": status(base)})
    except Exception:
        pass
    result["_elapsed_seconds"] = round(elapsed, 3)
    result["_ttft_seconds"] = result.get("_ttft_seconds")
    result["_status_samples"] = samples
    return result, samples


def wait_ready(base: str, timeout: float = 300) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = status(base)
            if value.get("state") == "ready":
                return value
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("benchmark server did not become ready")


def wait_persisted(base: str, cache: Path, prompt_tokens: int, timeout: float = 900) -> dict:
    end = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < end:
        try:
            last = status(base)
            store = last.get("page_store") or {}
            # The final prompt-boundary snapshot is published asynchronously.
            # A checkpoint at 256 is not sufficient for an exact restart
            # measurement, so inspect only manifest headers (not page bodies).
            counts = []
            for manifest in (cache / "pages-v3").glob("*.manifest"):
                try:
                    with manifest.open("rb") as stream:
                        header = stream.read(28)
                    if len(header) == 28 and header[:8] == b"QKVMNF03":
                        counts.append(int.from_bytes(header[20:28], "little"))
                except OSError:
                    pass
            if max(counts, default=0) >= prompt_tokens:
                return last
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"snapshot was not published: {last}")


class Server:
    def __init__(self, exe: Path, model: str, port: int, cache: Path, log: Path):
        self.exe, self.model, self.port, self.cache, self.log = exe, model, port, cache, log
        self.proc: subprocess.Popen | None = None
        self.cache_mb = 8192
        self.checkpoint_interval = 256
        self.base = f"http://127.0.0.1:{port}"

    def start(self) -> dict:
        env = os.environ.copy()
        env.update({
            "QWEN_PREFIX_CACHE_DIR": str(self.cache),
            "QWEN_MAX_PROMPT_TOKENS": "32768",
            "QWEN_WINDOW_CACHE_CAP": "3",
            "QWEN_WARMUP": "0",
            "QWEN_OVERLAPPED": "1",
            "QWEN_PREFILL_ROWS": "128",
            "QWEN_IO_THREADS": "8",
            "RAYON_NUM_THREADS": "12",
            "QWEN_PREFIX_CACHE_MB": str(self.cache_mb),
            "QWEN_PREFIX_CHECKPOINT_INTERVAL": str(self.checkpoint_interval),
        })
        self.log.parent.mkdir(parents=True, exist_ok=True)
        output = self.log.open("ab")
        self.proc = subprocess.Popen(
            [str(self.exe), "serve", "--model", self.model, "--port", str(self.port),
             "--model-id", "Qwen3-Coder-30B", "--gpu-experts"],
            cwd=str(self.exe.parent.parent),
            env=env, stdout=output, stderr=subprocess.STDOUT,
        )
        return wait_ready(self.base)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.proc = None

    def restart(self) -> dict:
        self.stop()
        return self.start()


def stage_record(stage: str, target: int, result: dict, server: Server) -> dict:
    samples = result.pop("_status_samples", [])
    final = samples[-1]["status"] if samples else {}
    diagnostic = next(
        (
            item["status"] for item in reversed(samples)
            if item.get("status", {}).get("total_prompt_tokens", 0) > 0
        ),
        final,
    )
    usage = result.get("usage") or {}
    if "prompt_tokens" not in usage and diagnostic.get("total_prompt_tokens"):
        usage["prompt_tokens"] = diagnostic["total_prompt_tokens"]
    restored_log = re.findall(r"restored (\d+) tokens", server.log.read_text(
        encoding="utf-8", errors="replace"
    )) if server.log.exists() else []
    row = {
        "stage": stage,
        "target_prefix_tokens": target,
        "elapsed_seconds": result.pop("_elapsed_seconds", None),
        "usage": usage,
        "time_to_first_token_seconds": result.pop("_ttft_seconds", None),
        "response": result.get("choices", [{}])[0].get("message", {}).get("content"),
        "status": final,
        "diagnostic_status": diagnostic,
        "log_restored_tokens": int(restored_log[-1]) if restored_log else None,
        "status_samples": samples,
        "process_memory": process_memory(server.proc.pid) if server.proc else {},
        **storage_bytes(server.cache),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", nargs="+", type=int,
                        default=[512, 1024, 2048, 4096, 8192, 16384, 25000, 30000])
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "long_context.jsonl")
    parser.add_argument("--cache", type=Path, default=ROOT / "benchmarks" / "long_context-cache")
    parser.add_argument("--log", type=Path, default=ROOT / "benchmarks" / "long_context-server.log")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--request-timeout", type=float, default=7200)
    parser.add_argument("--cache-mb", type=int, default=8192,
                        help="isolated benchmark quota; runtime default remains 4096 MB")
    parser.add_argument("--checkpoint-interval", type=int, default=256)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.cache = args.cache.resolve()
    args.log = args.log.resolve()
    args.exe = args.exe.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.keep_cache and args.cache.exists():
        shutil.rmtree(args.cache)
    completed: set[tuple[int, str]] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            try:
                old = json.loads(line)
                completed.add((old["target_prefix_tokens"], old["stage"]))
            except (ValueError, KeyError):
                pass

    server = Server(args.exe, args.model, args.port, args.cache, args.log)
    server.cache_mb = args.cache_mb
    server.checkpoint_interval = args.checkpoint_interval
    server.start()
    try:
        for target in args.tokens:
            # Leave the final question outside the checkpoint boundary. The
            # extra margin compensates for the chat-template wrapper and the
            # short question suffix; achieved counts remain API-authoritative.
            context = fixture(target + 256)
            # Baseline and changed prompt have the same deterministic prefix.
            baseline = messages(context, "Answer with the single word BASELINE.")
            changed = messages(context, "Explain one measured limitation in one sentence.")
            server.cache = args.cache / f"prefix-{target}"
            server.checkpoint_interval = target
            stages = [
                ("cold_baseline", baseline, True),
                ("exact_restart", baseline, True),
                ("changed_restart", changed, True),
            ]
            for stage, prompt, restart in stages:
                if (target, stage) in completed:
                    print(f"skip {target} {stage}: already recorded", flush=True)
                    continue
                if restart:
                    server.restart()
                print(f"start target={target} stage={stage}", flush=True)
                result, _ = post(server.base, prompt, args.request_timeout)
                row = stage_record(stage, target, result, server)
                with args.output.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                print(json.dumps({
                    "target": target, "stage": stage,
                    "prompt_tokens": (row.get("usage") or {}).get("prompt_tokens"),
                    "cached_tokens": row["diagnostic_status"].get("cached_tokens"),
                    "restored_tokens": row["diagnostic_status"].get("restored_tokens"),
                    "recomputed_tokens": row["diagnostic_status"].get("recomputed_tokens"),
                    "elapsed_seconds": row["elapsed_seconds"],
                }), flush=True)
                if stage == "cold_baseline":
                    prompt_tokens = int((row.get("usage") or {}).get("prompt_tokens") or 0)
                    wait_persisted(server.base, server.cache, prompt_tokens)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
