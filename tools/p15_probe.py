"""PREREG A30 (exploratory): same-direction forgetting probe on the A100, loss-only (no training).

    python tools/p15_probe.py --out ~/p15/<job> [--seeds 0 1 2]

For each seed, B and C share their ancestor A (the stable run). With their RL updates at RL LR 3e-5 (the step-300
finals of rl-n-s<k>-B-lr3e-5 and rl-n-s<k>-C-lr3e-5, fetched as W1 does; dB = final_B - init_B, dC likewise):
  B + t dC and C + t dB for t in {0.5, 1, 2}   (each model moved along the OTHER model's task update)
  B + t dB and C + t dC for t in {1, 2}         (along its own update; t = 1 is the RL final)
  B + r and C + r                               (one Gaussian direction per seed, norm = (|dB| + |dC|) / 2)
val_fwe and val_mix losses on W1's exact tokens (32 x 16 x 1,024, seed 4242) for all of them and for B and C, so every
Delta = L(model) - L(its base) is paired on identical tokens. Writes <out>/probe-s<k>.json (the measure output plus
the norms) and removes the written weights after each seed.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--valmix_n", default=str(Path.home() / "p15data/data/N/val_mix"))
    p.add_argument("--valfwe_n", default=str(Path.home() / "p15data/data/N/val_fwe"))
    a = p.parse_args(argv)
    import torch
    from tools import p15_w1 as W
    from train.load import load_model
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p15work/probe"
    work.mkdir(parents=True, exist_ok=True)
    plan = {}
    for f in ("w1_plan.json", "w1b_plan.json", "w1b_plan_a27.json"):  # seeds 0-2: Phase 1's runs; 3-5: W6's and A27's (A32.4)
        plan.update({i["name"]: i for i in json.loads((ROOT / "configs/phase15" / f).read_text())["items"]})
    rname = lambda seed, arm: f"rl-n-s{seed}-{arm}-lr3e-5" if seed <= 2 else f"rl-p15-w6-n-s{seed}-{arm}-lr3e-5"
    for seed in a.seeds:
        dest = out / f"probe-s{seed}.json"
        if dest.exists():
            continue
        logs = out / f"logs-s{seed}"
        logs.mkdir(exist_ok=True)
        models, norms = {}, {}
        for arm in ("B", "C"):
            item = plan[rname(seed, arm)]
            final, src, _ = W.fetch_final(item, work, logs)
            if final is None:
                raise SystemExit(f"seed {seed} {arm}: final not found ({src})")
            init = W.init_path(item)
            m0, _ = load_model(init)
            m1, _ = load_model(final)
            s0, s1 = m0.state_dict(), m1.state_dict()
            if set(s0) != set(s1):
                raise SystemExit(f"seed {seed} {arm}: init and final have different parameter names")
            base = {k: v.float().clone() for k, v in s0.items()}
            models[arm] = (m0, {k: s1[k].float() - base[k] for k in base}, base)
            norms[arm] = float(torch.sqrt(sum((d ** 2).sum() for d in models[arm][1].values())))
        g = torch.Generator().manual_seed(4242 + seed)
        r = {k: torch.randn(v.shape, generator=g) for k, v in models["B"][1].items()}
        rn = float(torch.sqrt(sum((x ** 2).sum() for x in r.values())))
        scale = (norms["B"] + norms["C"]) / 2 / rn
        r = {k: v * scale for k, v in r.items()}
        wdir = work / f"s{seed}"
        shutil.rmtree(wdir, ignore_errors=True)
        wdir.mkdir(parents=True)
        specs = {"B": ("B", None, 0), "C": ("C", None, 0)}
        for t in (0.5, 1, 2):
            specs[f"B+{t}dC"] = ("B", "C", t)
            specs[f"C+{t}dB"] = ("C", "B", t)
        for t in (1, 2):
            specs[f"B+{t}dB"] = ("B", "B", t)
            specs[f"C+{t}dC"] = ("C", "C", t)
        specs["B+r"] = ("B", "r", 1)
        specs["C+r"] = ("C", "r", 1)
        paths = {}
        for name, (base, direction, t) in specs.items():
            m0, _, base_sd = models[base]
            if direction is None:
                sd = base_sd
            else:
                d = r if direction == "r" else models[direction][1]
                sd = {k: base_sd[k] + t * d[k] for k in base_sd}  # always from the untouched base weights
            m0.load_state_dict(sd)
            path = wdir / name.replace("+", "_plus_").replace(".", "p")
            m0.save_pretrained(path)
            paths[name] = path
        cmd = [sys.executable, "-m", "analysis.measure.run", "--models", *[f"{n}={pth}" for n, pth in paths.items()],
               "--measures", "loss", "--loss_sets", "val_mix", "val_fwe", "--eval_dir", a.valmix_n, "--fwe_dir", a.valfwe_n,
               "--batches", "32", "--batch_size", "16", "--seq", "1024", "--micro_batch", "4",
               "--out", str(out / f"measure-s{seed}.json")]
        code = subprocess.run(cmd, cwd=ROOT, env={"PYTHONPATH": str(ROOT), **__import__("os").environ},
                              stdout=(logs / "measure.log").open("w"), stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"seed {seed}: measure rc {code}")
        meas = json.loads((out / f"measure-s{seed}.json").read_text())
        dest.write_text(json.dumps({"seed": seed, "norm_dB": norms["B"], "norm_dC": norms["C"],
                                    "norm_r": (norms["B"] + norms["C"]) / 2,
                                    "losses": {n: meas["models"][n]["losses"] for n in paths}}, indent=1) + "\n")
        shutil.rmtree(wdir, ignore_errors=True)
        for f in work.rglob("*.safetensors"):
            f.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
