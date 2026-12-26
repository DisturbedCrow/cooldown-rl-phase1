"""Step 0 on a rented GPU: which (micro_batch, accum, variant) to lock in for a track.

Runs the real training loop (train.pretrain, random tokens, no data) for a few
steps per configuration, keeping tokens per optimizer step fixed at 131,072
(micro_batch x accum x 1024, brief §4.1), and reports median tokens/s over the
timed steps, peak memory, and the implied cost of the track's pretraining.

Each configuration runs in its own subprocess so an OOM or a torch.compile
failure is recorded, not fatal. Usage on the pod (from the repo root):

    python -m train.benchmark_gpu --gpu_usd_per_hour 0.34 --out /workspace/bench
    python -m train.benchmark_gpu --shapes nano_50m smollm2_135m --micro_batches 8 16 32 64 128

Variants: baseline (plain AdamW), fused (fused AdamW), compile (fused AdamW +
torch.compile). Results go to <out>/benchmark.json and a table is printed.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TOKENS_PER_STEP = 131_072
SEQ = 1024
VARIANTS = {
    "baseline": {},
    "fused": {"fused_adamw": True},
    "compile": {"fused_adamw": True, "compile": True},
}
# Single-T4-equivalent hours from STAGE0_REPORT.md, scaled by the measured rate.
# Reference rates: 16,085 tok/s (nano) and 7,332 tok/s (135M) on one T4.
TRACK_TOKENS = {
    # LR sweep 4 x 100M, stable 3 x 0.8B, arms 8 x 3 x 0.2B
    "nano_50m": {"lr_sweep": 4 * 100e6, "stable": 3 * 0.8e9, "arms": 8 * 3 * 0.2e9},
    # Track S branches B and C, 0.5B each
    "smollm2_135m": {"branches": 2 * 0.5e9},
}


def run_one(shape, micro_batch, variant, steps, timed_from, out):
    accum = TOKENS_PER_STEP // (micro_batch * SEQ)
    if accum * micro_batch * SEQ != TOKENS_PER_STEP:
        return {"skipped": f"micro_batch {micro_batch} does not divide {TOKENS_PER_STEP} tokens/step"}
    folder = out / f"{shape}-mb{micro_batch}-{variant}"
    # A reused folder would make train.pretrain resume or append to the old log.
    __import__("shutil").rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"shape": shape, "seq": SEQ, "micro_batch": micro_batch, "accum": accum,
           "peak_lr": 1e-3, "warmup_tokens": 0, "total_tokens": steps * TOKENS_PER_STEP,
           **VARIANTS[variant]}
    (folder / "cfg.json").write_text(json.dumps(cfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    started = time.monotonic()
    proc = subprocess.run([sys.executable, "-m", "train.pretrain", "--config", str(folder / "cfg.json"),
                           "--out", str(folder), "--ckpt_minutes", "100000",
                           "--max_steps_this_segment", str(steps)],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    wall = time.monotonic() - started
    # Each run's checkpoint (~1 GB nano, ~1.6 GB 135M) is never reused; twenty of them
    # would fill a 20 GB container disk partway through the benchmark.
    for name in ("ckpt.pt", "ckpt.pt.tmp"):
        (folder / name).unlink(missing_ok=True)
    log = folder / "train_log.csv"
    if proc.returncode != 0 or not log.exists():
        tail = (proc.stdout + proc.stderr)[-800:]
        if "out of memory" in tail.lower():
            kind = "OOM"
        elif proc.returncode < 0 or not tail.strip():
            kind = "OOM"  # killed without a traceback: almost always the host OOM killer
        else:
            kind = "error"
        return {"accum": accum, "error": kind, "returncode": proc.returncode, "tail": tail, "wall_s": wall}
    rows = log.read_text().strip().splitlines()[1:]
    speeds = [float(r.split(",")[5]) for r in rows[timed_from:]]
    peak = max(float(r.split(",")[6]) for r in rows)
    return {"accum": accum, "tok_per_s": statistics.median(speeds), "peak_gb": peak,
            "steps": len(rows), "wall_s": wall}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["nano_50m"])
    p.add_argument("--micro_batches", nargs="*", type=int, default=[8, 16, 32, 64])
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--timed_from", type=int, default=10, help="Skip this many warmup/compile steps")
    p.add_argument("--gpu_usd_per_hour", type=float, default=0.0)
    p.add_argument("--out", default="/workspace/bench")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip() \
        if __import__("shutil").which("nvidia-smi") else "no GPU (CPU test)"
    results = {"gpu": gpu, "usd_per_hour": args.gpu_usd_per_hour, "tokens_per_step": TOKENS_PER_STEP, "runs": {}}
    print(f"GPU: {gpu}", flush=True)
    print(f"{'shape':14} {'mb':>4} {'accum':>5} {'variant':9} {'tok/s':>9} {'peak GB':>8} {'wall s':>7}", flush=True)
    for shape in args.shapes:
        out_of_memory = set()  # variants that already ran out of memory at a smaller micro-batch
        for mb in sorted(args.micro_batches):
            for variant in args.variants:
                if variant in out_of_memory:
                    results["runs"][f"{shape}/mb{mb}/{variant}"] = {"skipped": "a smaller micro-batch ran out of memory"}
                    continue
                r = run_one(shape, mb, variant, args.steps, args.timed_from, out)
                results["runs"][f"{shape}/mb{mb}/{variant}"] = r
                if "tok_per_s" in r:
                    print(f"{shape:14} {mb:>4} {r['accum']:>5} {variant:9} {r['tok_per_s']:>9,.0f} "
                          f"{r['peak_gb']:>8.1f} {r['wall_s']:>7.0f}", flush=True)
                else:
                    print(f"{shape:14} {mb:>4} {r.get('accum', '-'):>5} {variant:9} "
                          f"{r.get('error') or r.get('skipped')}", flush=True)
                (out / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n")
                if r.get("error") == "OOM":
                    out_of_memory.add(variant)  # larger micro-batches will not fit either
    # Best configuration per shape and what the track costs at that rate.
    print("\nBest per shape (tokens/s, and the track's pretraining at that rate):", flush=True)
    for shape in args.shapes:
        ok = {k: v for k, v in results["runs"].items() if k.startswith(shape + "/") and "tok_per_s" in v}
        if not ok:
            print(f"{shape}: nothing ran", flush=True)
            continue
        best_key = max(ok, key=lambda k: ok[k]["tok_per_s"])
        rate = ok[best_key]["tok_per_s"]
        if shape not in TRACK_TOKENS:
            print(f"{shape}: {best_key} at {rate:,.0f} tok/s (no track budget defined for this shape)", flush=True)
            continue
        total_tokens = sum(TRACK_TOKENS[shape].values())
        hours = total_tokens / rate / 3600
        cost = hours * args.gpu_usd_per_hour
        results.setdefault("best", {})[shape] = {"config": best_key, "tok_per_s": rate,
                                                 "track_tokens": total_tokens, "gpu_hours": hours, "usd": cost}
        print(f"{shape}: {best_key} at {rate:,.0f} tok/s -> {total_tokens/1e9:.1f}B tokens in "
              f"{hours:.1f} GPU-hours" + (f" = ${cost:.2f}" if cost else ""), flush=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
