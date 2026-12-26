"""GPU smoke of the pod's post stage before any pod runs it (Colab T4 or any CUDA box; ~2 min, no secrets).

    python tools/gpu_smoke.py

Trains a tiny model (vocab 49,152, seq 256) for a few steps on CUDA with fp16 autocast, fused AdamW and
torch.compile, branches B and C (C with 2 snapshots), merges D, then runs analysis.measure.run --smoke on A/B/C/D
and rl.calibrate (hf backend, real SmolLM2 tokenizer) on A. Prints one PASS/FAIL line per step. Fixture data only.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import merge, pretrain  # noqa: E402


def step(name, ok, detail=""):
    print(f"[GPU-SMOKE] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        sys.exit(1)


def main():
    step("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    tmp = Path(tempfile.mkdtemp())
    for split in ("train", "val_mix", "val_fwe"):
        (tmp / "N" / split).mkdir(parents=True)
        np.random.default_rng(0).integers(0, 49152, 200_000, dtype=np.uint16).tofile(tmp / "N" / split / "x.bin")
    evals = {"val_mix": str(tmp / "N/val_mix"), "val_fwe": str(tmp / "N/val_fwe")}
    base = dict(shape="tiny", vocab_size=49152, seq=256, micro_batch=4, accum=2, peak_lr=1e-3, warmup_tokens=2048,
                data_dir=str(tmp / "N/train"), eval_dirs=evals, eval_batches=2, final_eval_batches=4,
                fused_adamw=True, compile=True)
    tps = 4 * 2 * 256
    a = pretrain.train(pretrain.default_config(**base, total_tokens=10 * tps), tmp / "A", log_every=5)
    step("train A (cuda, fp16, fused, compile)", a["finished"] and a["device"] == "cuda", json.dumps(
        {k: a[k] for k in ("step", "nonfinite", "last_loss")}))
    b = pretrain.train(pretrain.default_config(**base, total_tokens=14 * tps, decay_start_tokens=10 * tps),
                       tmp / "B", init_from=[tmp / "A"], log_every=0)
    c = pretrain.train(pretrain.default_config(**base, total_tokens=14 * tps, snapshot_tokens=[12 * tps, 14 * tps]),
                       tmp / "C", init_from=[tmp / "A"], log_every=0)
    step("branch B and C", b["finished"] and c["finished"] and b["branched_from"] is not None)
    rec = merge.merge(tmp / "C", tmp / "D", k=2, device="cuda")
    step("merge D + full val on cuda", rec["eval"]["full"], json.dumps({k: rec["eval"][k] for k in ("val_mix",)}))
    out = tmp / "measure.json"
    r = subprocess.run([sys.executable, "-m", "analysis.measure.run", "--models", f"A={tmp/'A'}", f"B={tmp/'B'}",
                        f"C={tmp/'C'}", f"D={tmp/'D'}", "--eval_dir", str(tmp / "N/val_mix"), "--out", str(out),
                        "--smoke", "--loss_sets", "val_mix"], cwd=ROOT, capture_output=True, text=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    step("measure --smoke on A, B, C, D", r.returncode == 0 and sorted(res.get("models", {})) == ["A", "B", "C", "D"],
         (r.stderr or r.stdout)[-300:] if r.returncode else f"seconds {res.get('meta', {}).get('seconds')}")
    r = subprocess.run([sys.executable, "-m", "rl.calibrate", "--model", str(tmp / "A/ckpt.pt"), "--backend", "hf",
                        "--out", str(tmp / "calib"), "--grid", '{"add": [1, 2]}', "--problems", "4", "--n", "8",
                        "--max-new-tokens", "32"], cwd=ROOT, capture_output=True, text=True)
    step("rl.calibrate (hf, cuda, real tokenizer)", r.returncode in (0, 3) and (tmp / "calib/calibration.json").exists(),
         f"exit {r.returncode} (3 = no cell in the difficulty bands, expected for an untrained model)")
    print("[GPU-SMOKE] ALL PASS", flush=True)


if __name__ == "__main__":
    main()
