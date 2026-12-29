"""W7 step 2 (PREREG A5, A22): Track S measurements and pre-RL pass@k of A_S, B_S, C_S, D_S, run ON a GPU VM.

    python tools/p15_w7_measure.py --out ~/p15/p15-w7-measure [--parts passk measure] [--micro_batch 2] [--set ...]

Weights: s15-stable, s15-B, s15-C (ckpt.pt) and s15-D (merge folder) from the public checkpoint repo
(tools/colab_rl.hub_weights). val_mix: Track S's 4 shards, sha256-checked against the committed manifest
(tools/p15_sft_job.track_s_data).

passk   = rl.calibrate report mode on the frozen main Track S config (configs/stage4/task_config_track_s.json, marker
          'Final answer:'): its GRPO eval problems, 64 samples each at T = 1.0, unbiased pass@k, plus greedy; as W6's
          pre-RL pass@k (tools/colab_prerl.py passk) for Track N.
measure = analysis.measure.run on each model (then A, B, C for the interpolations) with W6's settings (val_mix loss set, trace, eig, density with
          64 task problems, entropy, spectra as per-matrix summaries) plus the default interpolations A:B and C:B, as
          Phase 1's Track S measure-s; Track S's marker and task config for the task-accuracy density condition.
Each part is skipped when its output already exists (a restart after an eviction redoes only what is missing).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASK_CONFIG = "configs/stage4/task_config_track_s.json"
RUNS = {"A": "s15-stable", "B": "s15-B", "C": "s15-C", "D": "s15-D"}


def run(cmd, log):
    print(json.dumps({"cmd": cmd[1:]}), flush=True)
    with open(log, "a") as fh:
        return subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                              env={**__import__("os").environ, "PYTHONPATH": str(ROOT)}).returncode


def finished(path):
    try:
        return json.loads(Path(path).read_text())["meta"]["finished"] is True
    except (FileNotFoundError, ValueError, KeyError):
        return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--micro_batch", type=int, default=2, help="measure: rows per forward/HVP piece (memory only)")
    p.add_argument("--set", nargs="*", default=[], help="passk: engineering values for rl.calibrate (vLLM memory)")
    p.add_argument("--arms", nargs="*", default=list(RUNS))
    p.add_argument("--parts", nargs="*", default=["passk", "measure"], choices=["passk", "measure"],
                   help="passk (vLLM, light: a T4) and/or measure (HVPs on the 135M model: the A100)")
    args = p.parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    from tools.colab_rl import hub_weights
    from tools.p15_sft_job import track_s_data
    work = Path.home() / "prerl"
    paths = {arm: hub_weights(RUNS[arm], work) for arm in args.arms}
    val_mix, _ = track_s_data(Path.home() / "p15data/data/S")
    status = {}
    for arm, path in (paths.items() if "passk" in args.parts else ()):
        dest = out / "passk" / arm
        if (dest / "calibration.json").exists():
            status[f"passk_{arm}"] = "kept"
            continue
        cmd = [sys.executable, "-m", "rl.calibrate", "--model", str(path), "--backend", "vllm", "--task-config",
               TASK_CONFIG, "--out", str(dest)] + (["--set", *args.set] if args.set else [])
        status[f"passk_{arm}"] = run(cmd, out / "passk.log")
    # One model per call, then the interpolations (A:B, C:B) in one call: an A100 eviction (four on 2026-12-29) loses
    # at most the call in progress, as for Phase 1's Track S re-run. Each finished file (meta.finished) is kept.
    common_args = ["--eval_dir", str(val_mix), "--loss_sets", "val_mix", "--no_spectra_values",
                   "--density_task_problems", "64", "--density_task_config", TASK_CONFIG, "--task_marker", "Final answer:",
                   "--micro_batch", str(args.micro_batch)]
    calls = [(arm, [f"{arm}={paths[arm]}"], ["trace", "eig", "density", "entropy", "spectra"]) for arm in paths]
    if all(a in paths for a in "ABC"):
        calls.append(("interp", [f"{a}={paths[a]}" for a in "ABC"], ["interp"]))
    for label, models, measures in (calls if "measure" in args.parts else ()):
        dest = out / "measure" / f"{label}.json"
        if finished(dest):
            status[f"measure_{label}"] = "kept"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "analysis.measure.run", "--models", *models, "--out", str(dest),
               "--measures", *measures, *common_args]
        status[f"measure_{label}"] = run(cmd, out / "measure.log")
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    print(json.dumps(status), flush=True)
    return 0 if all(v in (0, "kept") for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
