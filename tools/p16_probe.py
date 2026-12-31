"""Phase 1.6 P1.4, ON a GPU VM: the same-direction probe with SFT and RL directions, the D arm, 8 random draws.

    python tools/p16_probe.py --plan configs/phase16/probe_plan.json --seeds 0 1 --out ~/p15/<job>

Per seed s (PREREG P1.4): bases X = theta0 of the seed's arms (B, C, D; A on seeds 0-2); directions d_Y^T = theta_final
- theta0 of arm Y's run of type T (SFT 3e-5, SFT 1e-4, RL 3e-5; the plan lists each run's final sources and its
init_sha256). For every ordered pair (X, Y), T and t in {1, 2}: L(theta0_X + t d_Y^T) on L512 val_fwe (32 x 16 x 1,024,
seed 4242), and L(theta0_X) itself; random control: 8 Gaussian directions per (s, T) (CPU generator 4242 + 100 s + i),
each scaled to n_T = the mean ||d_Y^T|| over the seed's arms, the same draws for every base, at t in {1, 2}. Losses are
computed in-process (analysis.measure.common, fp32, math SDPA, TF32 off) on a scratch copy of the model; the bases are
kept in fp32 on the GPU, the directions in fp32 pinned CPU memory (added tensor by tensor; memory only). -> <out>/probe-s<s>.json (rewritten after every base).
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import p15_w1 as W  # noqa: E402
from tools.p16_curv import fwe_dir, sha256_file, weights, write  # noqa: E402

TYPES = ("sft3e-5", "sft1e-4", "rl3e-5")
N_RANDOM = 8


def random_dirs(shapes, seed, norm):
    """N_RANDOM Gaussian directions (CPU generators 4242 + 100 seed + i), each scaled to ``norm``."""
    import torch
    out = []
    for i in range(N_RANDOM):
        g = torch.Generator().manual_seed(4242 + 100 * seed + i)
        r = [torch.randn(s, generator=g) for s in shapes]
        n = math.sqrt(sum(float(x.double().pow(2).sum()) for x in r))
        out.append([x * (norm / n) for x in r])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import torch
    from analysis.measure import common
    from rl.policy import state_sha256
    from train.load import load_model
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((ROOT / args.plan).read_text())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p16work/probe" / out.name
    dev = "cuda"
    for seed in args.seeds:
        dest = out / f"probe-s{seed}.json"
        rec = json.loads(dest.read_text()) if dest.exists() else {}
        if rec.get("finished"):
            continue
        sp = plan["seeds"][str(seed)]
        arms = sp["arms"]
        theta0, sha0, names = {}, {}, None
        scratch = None
        for arm in arms:
            path = weights(sp["theta0"][arm], seed)
            m, _ = load_model(str(path), device=dev, dtype=torch.float32)
            nm = [n for n, _ in m.named_parameters()]
            names = names or nm
            if nm != names:
                raise SystemExit("parameter names differ between arms")
            theta0[arm] = [q.detach().clone() for _, q in m.named_parameters()]
            sha0[arm] = state_sha256(m)
            if scratch is None:
                scratch = m
            else:
                del m
        params = [q for _, q in scratch.named_parameters()]
        L = common.val_loss_set(common.find_dir(str(fwe_dir("N"))), 32, 16, 1024, scratch.config.vocab_size,
                                common.VAL_SEED, name="val_fwe")
        dirs, norms, sources = {}, {}, {}
        logs = out / f"logs-s{seed}"
        logs.mkdir(exist_ok=True)
        for t_name in TYPES:
            for arm in arms:
                run = sp["runs"].get(t_name, {}).get(arm)
                if run is None:
                    continue
                if run.get("init_sha256") == "hub-config":
                    from huggingface_hub import hf_hub_download
                    run = {**run, "init_sha256": json.loads(Path(hf_hub_download(
                        W.HUB, f"runs/{run['name']}/config.json", force_download=True)).read_text())["run"]["init_sha256"]}
                if run.get("init_sha256") and run["init_sha256"] != sha0[arm]:
                    raise SystemExit(f"{run['name']}: init_sha256 {run['init_sha256']} != theta0 {sha0[arm]}")
                final, src, downloaded = W.fetch_final({"name": run["name"], "final_sources": run["final_sources"]},
                                                       work, logs)
                if final is None:
                    raise SystemExit(f"{run['name']}: final not found ({src})")
                m1, _ = load_model(final, device="cpu", dtype=torch.float32)
                p1 = dict(m1.named_parameters())
                d = [(p1[n].detach().float() - b.cpu()).pin_memory() for n, b in zip(names, theta0[arm])]  # CPU
                del m1, p1
                dirs[(t_name, arm)] = d
                norms[f"{t_name}|{arm}"] = math.sqrt(sum(float(x.double().pow(2).sum()) for x in d))
                sources[f"{t_name}|{arm}"] = {"run": run["name"], "source": src,
                                              "sha256": sha256_file(final / "model.safetensors")}
                if downloaded:
                    shutil.rmtree(work, ignore_errors=True)
        rand = {}
        for t_name in TYPES:
            have = [norms[f"{t_name}|{a}"] for a in arms if f"{t_name}|{a}" in norms]
            if have:
                n_t = sum(have) / len(have)
                rand[t_name] = (n_t, [[x.pin_memory() for x in r] for r in random_dirs([b.shape for b in theta0[arms[0]]],
                                                                                         seed, n_t)])  # CPU
        rec.update({"seed": seed, "arms": arms, "theta0_sha256": sha0, "norms": norms, "sources": sources,
                    "random_norm": {k: v[0] for k, v in rand.items()}, "loss_set": L.describe(),
                    "host": os.uname().nodename, "losses": rec.get("losses", {})})

        def loss_at(base, delta, t):
            # directions live in (pinned) CPU memory and are added tensor by tensor: the GPU holds only the bases
            with torch.no_grad():
                for q, b, d in zip(params, base, delta if delta is not None else [None] * len(base)):
                    q.copy_(b)
                    if d is not None:
                        q.add_(d.to(dev, non_blocking=True), alpha=t)
            return common.mean_loss(scratch, L, dev, args.micro)

        started = time.monotonic()
        for x in arms:
            if x in rec.get("done_bases", []):
                continue
            got = {"base": loss_at(theta0[x], None, 0)}
            for (t_name, y), d in dirs.items():
                for t in (1, 2):
                    got[f"{t_name}|{y}|{t}"] = loss_at(theta0[x], d, t)
            for t_name, (_, rs) in rand.items():
                for i, r in enumerate(rs):
                    for t in (1, 2):
                        got[f"rand-{t_name}|{i}|{t}"] = loss_at(theta0[x], r, t)
            rec["losses"][x] = got
            rec.setdefault("done_bases", []).append(x)
            write(dest, rec)
            print(f"seed {seed} base {x}: {len(got)} losses ({time.monotonic() - started:.0f}s)", flush=True)
        rec["finished"] = True
        write(dest, rec)
        del scratch, params, theta0, dirs, rand
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
