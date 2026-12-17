"""Run only after the active matrix server exits. Fresh process per suffix."""
import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from long_context_bench import ROOT, DEFAULT_MODEL, fixture, messages

parser = argparse.ArgumentParser()
parser.add_argument("prefix", type=int, choices=[2048,4096])
parser.add_argument("--mode", choices=["reference","ordered","online"],default="ordered")
parser.add_argument("--question",action="store_true",help="replay original changed question from longest matching baseline KV")
parser.add_argument("--lengths", type=int,nargs="+",default=[1,4,8,16,32,64,128,195])
args=parser.parse_args()
p=args.prefix
base=ROOT/"benchmarks"
src=base/f"shared-{p}-cache"/f"prefix-{p}"/"pages-v3"
exe=ROOT/"qwen_hybrid/target/release/examples/suffix.exe"
kind="question" if args.question else "suffix"
out=base/f"{kind}-{p}-{args.mode}.jsonl"
done={json.loads(line)["new_tokens"] for line in out.read_text().splitlines()} if out.exists() else set()
for manifest in src.glob("*.manifest"):
    data=manifest.read_bytes()
    if data[:8]==b"QKVMNF03" and struct.unpack_from("<Q",data,20)[0]==p:
        break
else:
    raise RuntimeError("required checkpoint absent")
ids=list(struct.unpack_from(f"<{p}I",data,40))
if args.question or (p==2048 and 195 in args.lengths):
    pair=[messages(fixture(p+256),q) for q in ("Answer with the single word BASELINE.",
                                             "Explain one measured limitation in one sentence.")]
    original,changed=json.loads(subprocess.check_output([exe.with_name("prefix_audit.exe"),DEFAULT_MODEL,"--ids"],
                                input=json.dumps(pair),text=True))
    if changed[:p]!=ids:
        raise RuntimeError("fixture differs from checkpoint")
if args.question:
    for manifest in src.glob("*.manifest"):
        data=manifest.read_bytes()
        if struct.unpack_from("<Q",data,20)[0]==len(original) and data[40:40+4*len(original)]==struct.pack(f"<{len(original)}I",*original):
            break
    else:
        raise RuntimeError("missing original full snapshot")
    p=next(i for i,(a,b) in enumerate(zip(original,changed)) if a!=b)
    args.lengths=[len(changed)-p]
for n in args.lengths:
    if n in done:
        continue
    # Isolate writes and GC. Link only immutable objects, never the original manifest.
    with tempfile.TemporaryDirectory(dir=base) as scratch:
        dst=Path(scratch)/"pages-v3"
        (dst/"objects").mkdir(parents=True)
        (dst/manifest.name).write_bytes(data)
        for obj in (src/"objects").iterdir():
            if len(obj.name)==64:
                (dst/"objects"/obj.name).hardlink_to(obj)
        env=dict(os.environ,QWEN_PREFIX_CACHE_DIR=scratch,QWEN_GPU_DENSE="0",
                 QWEN_GPU_EXPERT_REDUCE="0",QWEN_WINDOW_CACHE_CAP="3",QWEN_OVERLAPPED="1",
                 QWEN_IO_THREADS="8",RAYON_NUM_THREADS="12",QWEN_PREFILL_ROWS="128",
                 QWEN_PREFIX_CHECKPOINT_INTERVAL=str(p),QWEN_TILED_ATTENTION=args.mode)
        # Repeated space-prefixed text token. Rust verifies decode/encode equality.
        tokens=changed if args.question or (p==2048 and n==195) else ids+[1000]*n
        row=json.loads(subprocess.check_output([exe,DEFAULT_MODEL,str(p),str(n)],
                       input=json.dumps(tokens),text=True,env=env))
        if args.question:
            prior=json.loads((base/f"shared-{args.prefix}.jsonl").read_text().splitlines()[-1])
            if prior["stage"]!="changed_restart" or prior["response"]!=row["output"]:
                raise RuntimeError(f"changed answer mismatch: {row}")
        row["mode"]=args.mode
        with out.open("a") as f:
            print(json.dumps(row),file=f)
        print(row,flush=True)
