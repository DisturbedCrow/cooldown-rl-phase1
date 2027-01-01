"""Writes Phase 1.6's queue files (configs/phase16/jobs/*.json) from the designs in configs/phase16/PREREG.md.

    python tools/p16_make_jobs.py [--only p10 p12 ...]

Every job: name, wave (results/phase16/<wave>/<name>/), part (R14), gpu, and either an rl job (train.rl_pod) or a cmd
job (a script run on the VM). The file names fix the R14 order within a part.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/phase16/jobs"
TC = "configs/stage4/task_config_track_n.json"
X1 = "configs/stage4/task_config_x1.json"
A100_VLLM = "vllm_gpu_memory_utilization=0.08"


def init_of(seed, arm):
    return f"n-s{seed}-{'stable' if arm == 'A' else arm}.pt"


def lr_name(lr):
    return {3e-5: "3e-5", 1e-4: "1e-4", 1e-5: "1e-5"}[lr]


def p10_sft():
    """P1.0: SFT finals with checkpoints kept (re-executions of W2/W2y, new D and A on seeds 3-5)."""
    jobs = []
    kept = {"p15-w2-n-s2-A-lr1e-4"}  # on the Hub already (used as is)
    plan = [(s, a) for s in (0, 1, 2) for a in ("A", "B", "C", "D")] + \
           [(s, a) for s in (4, 5) for a in ("B", "C")] + [(s, a) for s in (3, 4, 5) for a in ("D", "A")]
    for seed, arm in plan:
        for lr in (3e-5, 1e-4):
            if f"p15-w2-n-s{seed}-{arm}-lr{lr_name(lr)}" in kept:
                continue
            name = f"p16-sft-n-s{seed}-{arm}-lr{lr_name(lr)}"
            jobs.append({"name": name, "wave": "sft", "part": 1, "kind": "cmd", "gpu": "A100",
                         "script": "tools/p15_sft_job.py",
                         "args": ["--name", name, "--init", init_of(seed, arm), "--seed", str(seed), "--lr", f"{lr:g}",
                                  "--task_config", TC, "--drop_after_push", "--set", A100_VLLM, "keep_every=0",
                                  "keep_checkpoints=1"]})
    return {"10_p10_sft.json": jobs}


SMOKE12 = "rl-p16-smoke-n-s0-A-lr3e-5-k4-negzero"


def p12_offpolicy():
    """P1.2: k = 2, 8 and k = 4 with negative advantages zeroed, A and B at RL LR 3e-5, seeds 0-2."""
    smoke = [{"name": SMOKE12, "wave": "smoke", "part": 1, "init": init_of(0, "A"), "lr": 3e-5, "task_config": TC,
              "gpu": "T4", "args": ["--set", "steps=10", "eval_every=5", "updates_per_batch=4", "advantage_clip_min=0.0",
                                    "sync_check_every=5"]}]
    runs = []
    for variant, sets in (("k2", ["updates_per_batch=2"]), ("k8", ["updates_per_batch=8"]),
                          ("k4-negzero", ["updates_per_batch=4", "advantage_clip_min=0.0"])):
        for seed in (0, 1, 2):
            for arm in ("A", "B"):
                runs.append({"name": f"rl-p16-k-n-s{seed}-{arm}-lr3e-5-{variant}", "wave": "k", "part": 1,
                             "init": init_of(seed, arm), "lr": 3e-5, "task_config": TC, "gpu": None,
                             "args": ["--set", *sets], "post_measure": True, "after": [SMOKE12]})
    return {"20_p12_smoke.json": smoke, "21_p12_k.json": runs}


def theta0_models():
    """(label, spec@seed) of M42 then the extras (PREREG common definitions), in that order."""
    m = []
    for seed in (0, 1, 2):
        for arm in ("A", "B", "Bp", "C", "D", "E05", "E10", "E25", "E50", "F"):
            m.append((f"n-s{seed}-{arm}", f"{init_of(seed, arm)}@{seed}"))
    for seed in (3, 4, 5):
        for arm in ("A", "B", "C", "D"):
            m.append((f"n-s{seed}-{arm}", f"{init_of(seed, arm)}@{seed}"))
    for seed in (3, 4, 5):
        for arm in ("E05", "E10", "E25", "E50"):
            m.append((f"n-s{seed}-{arm}", f"hub:n-s{seed}-{arm}@{seed}"))
    for arm, run in (("A", "s15-stable"), ("B", "s15-B"), ("C", "s15-C"), ("D", "s15-D")):
        m.append((f"s-{arm}", f"hub:{run}@0"))
    return m


SMOKE11 = "p16-curv-smoke"


def p11_curv(n_jobs=10):
    """P1.1 theta0 curvature: a GPU smoke (one Track N, one Track S model, tiny probe counts), then the models."""
    models = theta0_models()
    smoke = [{"name": SMOKE11, "wave": "curv", "part": 1, "kind": "cmd", "gpu": "A100", "script": "tools/p16_curv.py",
              "args": ["theta0", "--models", "n-s0-B=n-s0-B.pt@0", "s-B=hub:s15-B@0", "--min_probes", "4",
                       "--max_probes", "6"]}]
    jobs = []
    for i in range(n_jobs):
        part = models[i::n_jobs]
        jobs.append({"name": f"p16-curv-theta0-{i:02d}", "wave": "curv", "part": 1, "kind": "cmd", "gpu": "A100",
                     "group": "curv", "group_max": 3, "after": [SMOKE11], "script": "tools/p16_curv.py",
                     "args": ["theta0", "--models", *[f"{lab}={spec}" for lab, spec in part]]})
    return {"05_p11_curv.json": smoke + jobs}


def committed_sha(name):
    """run.init_sha256 of a run's committed config.json (results/**/<name>/[run/]config.json), or None."""
    for f in list(ROOT.glob(f"results/**/{name}/config.json")) + list(ROOT.glob(f"results/**/{name}/run/config.json")):
        try:
            return json.loads(f.read_text())["run"]["init_sha256"]
        except (KeyError, json.JSONDecodeError):
            continue
    return None


def w1_items():
    items = {}
    for f in ("w1_plan.json", "w1b_plan.json", "w1b_plan_a27.json", "w1c_plan.json", "w1c_plan_a33.json"):
        for it in json.loads((ROOT / "configs/phase15" / f).read_text())["items"]:
            items[it["name"]] = it
    return items


def hub_runs():
    """Run folders with a step-300 model on the public checkpoint repo (listed once; cached in runs/)."""
    cache = ROOT / "runs/dispatch16/hub_step300.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("vivek008g/cooldown-rl-phase1-ckpts")
    have = sorted({f.split("/")[1] for f in files if f.endswith("checkpoints/step_000300/model.safetensors")})
    cache.write_text(json.dumps(have))
    return set(have)


def spec_of(seed, arm):
    """theta0 spec of a Track N arm (E arms of seeds 3-5 live on the Hub)."""
    if seed >= 3 and arm.startswith("E"):
        return f"hub:n-s{seed}-{arm}"
    return init_of(seed, arm)


def sft_name(seed, arm, lr):
    """The SFT run whose final is used for (seed, arm, lr): the Hub original if kept, else P1.0's run."""
    hub = hub_runs()
    for n in (f"p15-w2-n-s{seed}-{arm}-lr{lr}", f"p15-w2y-n-s{seed}-{arm}-lr{lr}"):
        if n in hub:
            return n, committed_sha(n)
    return f"p16-sft-n-s{seed}-{arm}-lr{lr}", "hub-config"


def cu_items():
    """P1.1 c(u): (existing finals, P1.0 finals, P1.2 finals) as plan items."""
    hub, w1 = hub_runs(), w1_items()
    existing, p10, p12 = [], [], []
    for seed in range(6):
        arms = ("A", "B", "C", "D") if seed >= 3 else ("A", "B", "C", "D")
        for arm in arms:
            for lr in ("3e-5", "1e-4"):
                name, sha = sft_name(seed, arm, lr)
                it = {"run": name, "theta0": spec_of(seed, arm), "seed": seed, "alg": "sft", "final_sources": ["hub"],
                      "init_sha256": sha}
                (p10 if name.startswith("p16-") else existing).append(it)
    for name in sorted(hub):  # other SFT finals on the Hub on the main tasks (W2 3e-4, W2x, W2y 3e-4)
        if name.startswith(("p15-w2-", "p15-w2x-", "p15-w2y-")) and name not in {i["run"] for i in existing}:
            seed, arm = int(name.split("-n-s")[1].split("-")[0]), name.split("-n-s")[1].split("-")[1]
            existing.append({"run": name, "theta0": spec_of(seed, arm), "seed": seed, "alg": "sft",
                             "final_sources": ["hub"], "init_sha256": committed_sha(name)})
    for name, it in sorted(w1.items()):  # Track N main-task RL finals measured by W1/W1b/W1c (no KL-penalty, no X1)
        if it["track"] != "N" or it["set"] not in ("n", "w6", "w3a", "w5"):
            continue
        existing.append({"run": name, "theta0": it["init"] if not it["init"].startswith("hub:") else it["init"],
                         "seed": it["seed"], "alg": "rl", "final_sources": it["final_sources"],
                         "init_sha256": committed_sha(name)})
    for name in sorted(hub):  # W5/A31 k = 4 finals and A32/A33 W6m finals on the Hub, not in a W1 plan
        if (name.startswith("rl-p15-w5-") or name.startswith("rl-p15-w6m-")) and name not in w1:
            seed, arm = int(name.split("-n-s")[1].split("-")[0]), name.split("-n-s")[1].split("-")[1]
            existing.append({"run": name, "theta0": spec_of(seed, arm), "seed": seed, "alg": "rl",
                             "final_sources": ["hub"], "init_sha256": committed_sha(name)})
    for j in p12_offpolicy()["21_p12_k.json"]:
        seed = int(j["name"].split("-n-s")[1].split("-")[0])
        p12.append({"run": j["name"], "theta0": j["init"], "seed": seed, "alg": "rl", "final_sources": ["hub"],
                    "init_sha256": "hub-config"})
    return existing, p10, p12


def p11_cu(n_existing_jobs=3):
    existing, p10, p12 = cu_items()
    plans = ROOT / "configs/phase16"
    jobs = []

    def by_theta0(items):
        return sorted(items, key=lambda i: (i["seed"], i["theta0"], i["run"]))

    ex = by_theta0(existing)
    groups = []
    for it in ex:  # keep one theta0's runs in one job
        if not groups or groups[-1][-1]["theta0"] != it["theta0"] or groups[-1][-1]["seed"] != it["seed"]:
            groups.append([])
        groups[-1].append(it)
    buckets = [[] for _ in range(n_existing_jobs)]
    for g in sorted(groups, key=len, reverse=True):
        min(buckets, key=len).extend(g)
    for i, b in enumerate(buckets):
        (plans / f"cu_plan_existing{i}.json").write_text(json.dumps({"items": b}, indent=1) + "\n")
        jobs.append({"name": f"p16-cu-existing{i}", "wave": "cu", "part": 1, "kind": "cmd", "gpu": "A100",
                     "group": "curv", "group_max": 3, "after": [SMOKE11], "script": "tools/p16_curv.py",
                     "args": ["cu", "--plan", f"configs/phase16/cu_plan_existing{i}.json"]})
    (plans / "cu_plan_p10.json").write_text(json.dumps({"items": by_theta0(p10)}, indent=1) + "\n")
    jobs.append({"name": "p16-cu-p10", "wave": "cu", "part": 1, "kind": "cmd", "gpu": "A100", "group": "curv",
                 "group_max": 3, "after": [SMOKE11] + [j["name"] for j in p10_sft()["10_p10_sft.json"]],
                 "script": "tools/p16_curv.py", "args": ["cu", "--plan", "configs/phase16/cu_plan_p10.json"]})
    (plans / "cu_plan_p12.json").write_text(json.dumps({"items": by_theta0(p12)}, indent=1) + "\n")
    jobs.append({"name": "p16-cu-p12", "wave": "cu", "part": 1, "kind": "cmd", "gpu": "A100", "group": "curv",
                 "group_max": 3, "after": [SMOKE11] + [j["name"] for j in p12_offpolicy()["21_p12_k.json"]],
                 "script": "tools/p16_curv.py", "args": ["cu", "--plan", "configs/phase16/cu_plan_p12.json"]})
    return {"06_p11_cu.json": jobs}


def fm_item(name, init, seed, step=300, sources=("hub",), sha="hub-config", l512=False, tc=TC):
    return {"name": name, "track": "N", "seed": seed, "init": init, "task_config": tc, "final_sources": list(sources),
            "step": step, "init_sha256": sha, "l512": l512}


def p12_measure():
    """P1.2 finals' L32 losses, kl_exact, pass@k, ||dtheta|| (one job per run, after it); P1.3's seven k = 4 finals."""
    runs = p12_offpolicy()["21_p12_k.json"]
    items = [fm_item(j["name"], j["init"], int(j["name"].split("-n-s")[1].split("-")[0]), l512=True) for j in runs]
    (ROOT / "configs/phase16/fm_plan_k.json").write_text(json.dumps({"items": items}, indent=1) + "\n")
    jobs = [{"name": f"p16-fm-{j['name'][4:]}", "wave": "fm", "part": 1, "kind": "cmd", "gpu": "A100",
             "after": [j["name"]], "script": "tools/p16_final_measure.py",
             "args": ["--plan", "configs/phase16/fm_plan_k.json", "--only", j["name"]]} for j in runs]
    hub = hub_runs()
    w5 = [n for n in sorted(hub) if n.startswith("rl-p15-w5-")]
    items13 = []
    for n in w5:
        seed, arm = int(n.split("-n-s")[1].split("-")[0]), n.split("-n-s")[1].split("-")[1]
        items13.append(fm_item(n, init_of(seed, arm), seed, sha=committed_sha(n), l512=True))
    (ROOT / "configs/phase16/fm_plan_w5.json").write_text(json.dumps({"items": items13}, indent=1) + "\n")
    jobs.append({"name": "p16-fm-w5", "wave": "fm", "part": 1, "kind": "cmd", "gpu": "A100",
                 "script": "tools/p16_final_measure.py", "args": ["--plan", "configs/phase16/fm_plan_w5.json"]})
    return {"22_p12_measure.json": jobs}


def p12b_measure():
    """P1.2b: the same measurement as k = 2/8 (p12_measure) for R11's k = 16 runs (configs/phase16/jobs/23_p12b_k16.json;
    R11 wrote the runs but not their measurement jobs, found 2027-01-01)."""
    f = OUT / "23_p12b_k16.json"
    runs = json.loads(f.read_text()) if f.exists() else []
    items = [fm_item(j["name"], j["init"], int(j["name"].split("-n-s")[1].split("-")[0]), l512=True) for j in runs]
    (ROOT / "configs/phase16/fm_plan_k16.json").write_text(json.dumps({"items": items}, indent=1) + "\n")
    # gpu None (A42.1): no A100 Spot capacity in southeastasia at 13:33-13:45; the host is in each fm.json
    jobs = [{"name": f"p16-fm-{j['name'][4:]}", "wave": "fm", "part": 1, "kind": "cmd", "gpu": None,
             "after": [j["name"]], "script": "tools/p16_final_measure.py",
             "args": ["--plan", "configs/phase16/fm_plan_k16.json", "--only", j["name"]]} for j in runs]
    return {"24_p12b_measure.json": jobs}


def p14_probe():
    """P1.4: per seed the arms, theta0 specs and the runs of each direction type (finals + init_sha256)."""
    w1 = w1_items()
    seeds = {}
    for seed in range(6):
        arms = ["B", "C", "D"] + (["A"] if seed <= 2 else [])
        runs = {"sft3e-5": {}, "sft1e-4": {}, "rl3e-5": {}}
        for arm in arms:
            for lr in ("3e-5", "1e-4"):
                name, sha = sft_name(seed, arm, lr)
                runs[f"sft{lr}"][arm] = {"name": name, "final_sources": ["hub"], "init_sha256": sha}
            rl = f"rl-n-s{seed}-{arm}-lr3e-5" if seed <= 2 else f"rl-p15-w6-n-s{seed}-{arm}-lr3e-5"
            if rl in w1:
                runs["rl3e-5"][arm] = {"name": rl, "final_sources": w1[rl]["final_sources"],
                                       "init_sha256": committed_sha(rl)}
            elif seed >= 3 and arm in ("B", "C", "D"):
                runs["rl3e-5"][arm] = {"name": rl, "final_sources": ["hub"], "init_sha256": committed_sha(rl)}
        seeds[str(seed)] = {"arms": arms, "theta0": {a: init_of(seed, a) for a in arms}, "runs": runs}
    (ROOT / "configs/phase16/probe_plan.json").write_text(json.dumps({"seeds": seeds}, indent=1) + "\n")
    p10 = {j["name"] for j in p10_sft()["10_p10_sft.json"]}
    jobs = []
    for pair in ((0, 1), (2, 3), (4, 5)):
        need = sorted({r["name"] for s in pair for t in seeds[str(s)]["runs"].values() for r in t.values()} & p10)
        jobs.append({"name": f"p16-probe-s{pair[0]}{pair[1]}", "wave": "probe", "part": 1, "kind": "cmd",
                     "gpu": "A100", "after": need, "script": "tools/p16_probe.py",
                     "args": ["--plan", "configs/phase16/probe_plan.json", "--seeds", *map(str, pair)]})
    return {"30_p14_probe.json": jobs}


SMOKE15 = "p16-quant-smoke"


def p15_quant(n_jobs=6):
    models = [(lab, spec) for lab, spec in theta0_models()]
    jobs = [{"name": SMOKE15, "wave": "quant", "part": 1, "kind": "cmd", "gpu": "A100", "script": "tools/p16_quant.py",
             "args": ["--models", "smoke-n-s0-B=n-s0-B.pt@0"]}]
    for i in range(n_jobs):
        part = models[i::n_jobs]
        jobs.append({"name": f"p16-quant-{i:02d}", "wave": "quant", "part": 1, "kind": "cmd", "gpu": "A100",
                     "group": "quant", "group_max": 2, "after": [SMOKE15], "script": "tools/p16_quant.py",
                     "args": ["--models", *[f"{lab}={spec}" for lab, spec in part]]})
    return {"40_p15_quant.json": jobs}


def p3_runs():
    """Part 3 (A34: one job per run to 1,500 steps, boundary checkpoints with optimizer state kept and pushed)."""
    ext = ["--set", "steps=1500", "keep_every=300"]
    p31 = [{"name": f"rl-p16-c-n-s{s}-A-lr3e-5", "wave": "c", "part": 3, "init": init_of(s, "A"), "lr": 3e-5,
            "task_config": TC, "gpu": None, "args": ext, "keep_state": True} for s in (3, 4, 5)]
    p32 = [{"name": f"rl-p16-x1-n-s{s}-{a}-lr{lr_name(lr)}", "wave": "x1", "part": 3, "init": init_of(s, a), "lr": lr,
            "task_config": X1, "gpu": None, "args": ext, "keep_state": True}
           for s in (0, 1, 2) for a, lr in (("A", 3e-5), ("B", 1e-5), ("C", 1e-5))]
    p33 = [{"name": f"rl-p16-d-n-s{s}-D-lr3e-5", "wave": "d", "part": 3, "init": init_of(s, "D"), "lr": 3e-5,
            "task_config": TC, "gpu": None, "args": ext, "keep_state": True} for s in range(6)]
    return {"50_p31_a.json": p31, "51_p32_x1.json": p32, "52_p33_d.json": p33}


def p2_jobs():
    """Part 2 (A100, after Part 1 by R14): 360M convert -> smoke, then 1.7B convert -> smoke (one VM: /nvme scratch)."""
    jobs, prev = [], []
    for size in ("360M", "1700M"):
        for what in ("convert", "smoke"):
            name = f"p16-p2-{what}-{size}"
            jobs.append({"name": name, "wave": "p2", "part": 2, "kind": "cmd", "gpu": "A100", "after": prev,
                         "script": "tools/p16_p2.py", "args": [what, "--size", size]})
            prev = [name]
    return {"60_p2.json": jobs}


def p34_jobs():
    """P3.4: step 300 and 1,500 of the A, B, C runs to 1,500 (W3c, W6, P3.1), one job per step; X1 pre-RL pass@64."""
    items = {300: [], 1500: []}
    after = []
    for seed in range(6):
        for arm, lr in (("A", "3e-5"), ("B", "1e-5"), ("C", "3e-5")):
            if seed <= 2:
                name, sha = f"rl-p15-w3c-n-s{seed}-{arm}-lr{lr}", None
            elif arm == "A":
                name, sha = f"rl-p16-c-n-s{seed}-A-lr3e-5", "hub-config"
                after.append(name)
            else:
                name, sha = f"rl-p15-w6-n-s{seed}-{arm}-lr{lr}", None
            sha = sha or committed_sha(name)
            for step in (300, 1500):
                if name == "rl-p15-w3c-n-s2-C-lr3e-5" and step == 1500:
                    continue  # no step-1,500 checkpoint was kept (HUB.md)
                items[step].append(fm_item(name, init_of(seed, arm), seed, step=step, sha=sha, l512=True))
    jobs = []
    for step, its in items.items():
        (ROOT / f"configs/phase16/fm_plan_p34_{step}.json").write_text(json.dumps({"items": its}, indent=1) + "\n")
        jobs.append({"name": f"p16-fm-p34-{step}", "wave": "fm", "part": 3, "kind": "cmd", "gpu": "A100", "after": after,
                     "script": "tools/p16_final_measure.py", "args": ["--plan", f"configs/phase16/fm_plan_p34_{step}.json"]})
    jobs.append({"name": "p16-x1prerl", "wave": "x1prerl", "part": 3, "kind": "cmd", "gpu": "A100",
                 "script": "tools/p16_prerl_x1.py", "args": []})
    return {"53_p34.json": jobs}


MAKERS = {"p34": p34_jobs, "p2": p2_jobs, "p3": p3_runs, "p10": p10_sft, "p11": p11_curv, "p11cu": p11_cu, "p12": p12_offpolicy, "p12m": p12_measure, "p12bm": p12b_measure,
          "p14": p14_probe, "p15": p15_quant}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, fn in MAKERS.items():
        if args.only and key not in args.only:
            continue
        for fname, jobs in fn().items():
            (OUT / fname).write_text(json.dumps(jobs, indent=1) + "\n")
            print(fname, len(jobs))


if __name__ == "__main__":
    main()
