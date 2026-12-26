"""Throughput profile of training-loop options on the real loop (Stage 0 follow-up).

Variants run one after another on GPU 0, then the chosen pair runs two
processes at once (GPU 0 and GPU 1) to see whether two arms per session slow
each other down. Random-token data, 40 steps each; tokens/s is the median over
steps 11-40 so warmup and compilation are excluded.
"""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PROFILE_OUT", "/kaggle/working/profile"))
VARIANTS = {
    "baseline": {},
    "fused": {"fused_adamw": True},
    "fused_compile": {"fused_adamw": True, "compile": True},
}
SHAPES = {"nano_50m": dict(micro_batch=8, accum=2), "smollm2_135m": dict(micro_batch=4, accum=4)}
STEPS = 40


def launch(name, shape, extra, gpu):
    out = OUT / f"{shape}-{name}-gpu{gpu}"
    out.mkdir(parents=True, exist_ok=True)
    tokens_per_step = SHAPES[shape]["micro_batch"] * SHAPES[shape]["accum"] * 1024
    cfg = {"shape": shape, "peak_lr": 1e-3, "total_tokens": STEPS * tokens_per_step, **SHAPES[shape], **extra}
    (out / "cfg.json").write_text(json.dumps(cfg))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(ROOT)}
    log = (out / "stdout.log").open("w")
    return out, subprocess.Popen([sys.executable, "-m", "train.pretrain", "--config", str(out / "cfg.json"),
                                  "--out", str(out), "--ckpt_minutes", "1000"], cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)


def rate(out):
    rows = (out / "train_log.csv").read_text().strip().splitlines()[1:]
    speeds = [float(r.split(",")[5]) for r in rows[10:]]
    peak = max(float(r.split(",")[6]) for r in rows)
    return {"tok_per_s": statistics.median(speeds), "peak_gb": peak, "steps": len(rows)}


def main():
    results = {}
    for shape in SHAPES:
        for name, extra in VARIANTS.items():
            out, proc = launch(name, shape, extra, 0)
            code = proc.wait()
            results[f"{shape}/{name}"] = rate(out) if code == 0 else {"error": (out / "stdout.log").read_text()[-1500:]}
            print(json.dumps({f"{shape}/{name}": results[f"{shape}/{name}"]}), flush=True)
        ok = [n for n in VARIANTS if "tok_per_s" in results[f"{shape}/{n}"]]
        best = max(ok, key=lambda n: results[f"{shape}/{n}"]["tok_per_s"])
        pair = [launch(best + "-pair", shape, VARIANTS[best], gpu) for gpu in (0, 1)]
        codes = [proc.wait() for _, proc in pair]
        results[f"{shape}/{best}/pair"] = [rate(out) if c == 0 else {"error": c} for (out, _), c in zip(pair, codes)]
        print(json.dumps({f"{shape}/{best}/pair": results[f"{shape}/{best}/pair"]}), flush=True)
    (OUT.parent / "profile.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
