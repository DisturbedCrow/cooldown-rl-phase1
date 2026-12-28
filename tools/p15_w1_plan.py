"""Writes configs/phase15/w1_plan.json: every Phase 1 RL run with logs, where its final weights can be fetched,
its init and frozen task config, and whether W1 also measures its trace/entropy (A, B, C, D at the picks, and the
Track S picks). Sources, in order: the A100's own disk (vm:), the Hub repo (public), the Kaggle kernel that ran it.

    python tools/p15_w1_plan.py --vm_list <file of "host path" lines> --kaggle_map <json name -> [owner/slug]>
"""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TC = {"n": "configs/stage4/task_config_track_n.json", "x1": "configs/stage4/task_config_x1.json",
      "s": "configs/stage4/task_config_track_s.json"}
PICKS_N = {("A", 3e-5), ("B", 1e-5), ("C", 3e-5), ("D", 3e-5)}
PICKS_S = {("A", 3e-5), ("B", 1e-5)}
# Weights that never left Colab (tools/colab_rl.py: "the weights stay on Colab and are lost with the runtime").
LOST = {"rl-n-s0-F-lr3e-5", "rl-n-s1-F-lr1e-5", "rl-n-s1-F-lr3e-5"}


def parse(name):
    m = re.fullmatch(r"rl-(?:(x1|kl)-)?n-s(\d)-(\w+?)-lr([0-9.e-]+)", name)
    if m:
        kind, seed, arm, lr = m.groups()
        return {"track": "N", "set": kind or "n", "seed": int(seed), "arm": arm, "lr": float(lr)}
    m = re.fullmatch(r"rl-s-(\w+?)-lr([0-9.e-]+)", name)
    if m:
        arm, lr = m.groups()
        return {"track": "S", "set": "s", "seed": 0, "arm": arm, "lr": float(lr)}
    raise SystemExit(f"cannot parse {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vm_list", required=True)
    p.add_argument("--kaggle_map", required=True)
    p.add_argument("--out", default=str(ROOT / "configs/phase15/w1_plan.json"))
    args = p.parse_args()
    vm = {}
    for line in Path(args.vm_list).read_text().splitlines():
        host, path = line.split()
        d = str(Path(path).parent)
        name = re.search(r"/(rl-[^/]+)/checkpoints/", path).group(1)
        vm.setdefault(name, []).append(f"vm:{host}:{d}")
    kmap = json.loads(Path(args.kaggle_map).read_text())
    extra = {j["name"]: j for j in json.loads((ROOT / "runs/dispatch/extra_jobs.json").read_text())}
    names = sorted({d.parent.name for d in (ROOT / "results/stage4").glob("*/rl-*/segment.json")
                    if d.parent.parent.name != "pilot-n-s0"})
    items, lost = [], []
    for name in names:
        info = parse(name)
        if name in LOST:
            lost.append(name)
            continue
        if info["track"] == "N":
            init = f"n-s{info['seed']}-stable.pt" if info["arm"] == "A" else f"n-s{info['seed']}-{info['arm']}.pt"
            trace = info["set"] == "n" and (info["arm"], info["lr"]) in PICKS_N
        else:
            init = extra[name]["init"]
            trace = False  # the prompt's W1 trace is for A, B, C, D at the picks (Track N); none for Track S
        sources = [s for s in vm.get(name, []) if s.startswith("vm:crl-a100-01:")] + ["hub"] + \
                  [f"kaggle:{k}" for k in kmap.get(name, [])]
        items.append({"name": name, **info, "init": init, "task_config": TC[info["set"] if info["set"] != "kl" else "n"],
                      "final_sources": sources, "trace": trace})
    # Items whose weights are on the Hub or this A100 first, Kaggle-only ones last.
    items.sort(key=lambda it: (not any(s.startswith("vm:") for s in it["final_sources"]), it["name"] not in vm, it["name"]))
    plan = {"written": "by tools/p15_w1_plan.py", "n_items": len(items), "lost_weights": lost, "items": items}
    Path(args.out).write_text(json.dumps(plan, indent=1) + "\n")
    print(len(items), "items;", sum(it["trace"] for it in items), "with trace; lost:", lost)


if __name__ == "__main__":
    main()
