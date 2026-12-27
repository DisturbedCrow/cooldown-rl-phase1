"""Pod M: the Stage 3 measurements the launch pods skipped, plus Q3 interpolation and the D1 wider-sigma density.

    python -m train.measure_pod --hub_repo vivek008g/cooldown-rl-phase1-ckpts --pod_tag measure [--dry_run]

Started by runpod/track_n.sh with POD_PLAN=measure (one RTX 4090). Steps, in this order, each one model (or one
seed's pair) at a time, every result pushed to the Hub as soon as it exists (runs/measure-pod/<name>/):

1. **recheck**: seed-1 C at the pods' settings, the consistency check against the Colab measurement of the same
   model (micro-batch 2); `analysis/measure_consistency.py` compares the two files.
2. **list**: every model of configs/stage3/measure_list.json **in order**, skipping one whose measure.json already
   exists (this pod's own folder, or results/stage3/measure-{pod,colab}/ on GitHub master: Colab walks the same list
   in reverse). Full measurement at the pods' settings: val_mix 8 x 16 x 1024, micro-batch 4, 20 Hutchinson probes,
   20 power iterations, the pre-registered sigma {1e-3, 3e-3, 1e-2} x 20 draws with both density conditions (loss
   and task pass@1 on 64 problems, D1 amendment), entropy/ECE on 2,000 task examples, per-matrix spectra summaries.
3. **interp** (Q3): per seed, A->B and C->B, 11 points, on the same val_mix tokens.
4. **density** (D1): both conditions; A, B, C at the pre-registered sigma x 20 draws (their earlier density was
   loss-only) and A, B, C, D at sigma {0.03, 0.1, 0.3} x 10 draws.

Weights come from the public Kaggle datasets and val_mix from the public val_mix dataset (sha256 checked), as in
tools/colab_prerl.py. ``--max_hours`` stops the plan before a new model starts once the pod has run that long (the
spend guard); whatever is unfinished is reported, not hidden. Exit 0 when every step ran, 1 when a measurement
failed, 2 when the pod checks failed, 6 when the time guard stopped it early.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "configs/stage3/measure_list.json"
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/results/stage3"
FULL = ["--loss_sets", "val_mix", "--measures", "trace", "eig", "density", "entropy", "spectra",
        "--no_spectra_values", "--micro_batch", "4", "--density_task_problems", "64"]
PREREG_SIGMAS = ["1e-3", "3e-3", "1e-2"]
WIDE_SIGMAS = ["0.03", "0.1", "0.3"]
EXIT = {"ok": 0, "failed": 1, "pod_checks": 2, "time_guard": 6}


def log(msg, **fields):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{stamp}] {msg}" + (f" {json.dumps(fields)}" if fields else ""), flush=True)


def load_list(path=LIST):
    return json.loads(Path(path).read_text())["order"]


def name_of(model):
    seed, arm = model.split(":")
    return f"n-s{int(seed.lstrip('s'))}-{arm}"


def remote_done(name, raw=RAW):
    """True when GitHub master already holds a measure.json for this model (from the pod or from Colab)."""
    for kind in ("measure-pod", "measure-colab"):
        try:
            req = urllib.request.Request(f"{raw}/{kind}/{name}/measure.json", method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    return kind
        except Exception:
            continue
    return None


def plan(models, seeds=(0, 1, 2), wide_arms=("A", "B", "C", "D"), prereg_arms=("A", "B", "C")):
    """The ordered steps: [(step, name, models {arm: seed:arm}, extra measure.run args)]."""
    steps = [("recheck", "n-s1-C-recheck", {"C": "s1:C"}, FULL)]
    steps += [("list", name_of(m), {m.split(":")[1]: m}, FULL) for m in models]
    for s in seeds:
        steps.append(("interp", f"interp-n-s{s}", {a: f"s{s}:{a}" for a in ("A", "B", "C")},
                      ["--loss_sets", "val_mix", "--measures", "interp", "--interp", "A:B", "C:B",
                       "--interp_points", "11", "--micro_batch", "4"]))
    density = ["--loss_sets", "val_mix", "--measures", "density", "--micro_batch", "4", "--density_task_problems", "64"]
    for s in seeds:
        for a in prereg_arms:
            steps.append(("density", f"density-n-s{s}-{a}-prereg", {a: f"s{s}:{a}"},
                          density + ["--sigmas", *PREREG_SIGMAS, "--draws", "20"]))
    for s in seeds:
        for a in wide_arms:
            steps.append(("density", f"density-n-s{s}-{a}-wide", {a: f"s{s}:{a}"},
                          density + ["--sigmas", *WIDE_SIGMAS, "--draws", "10"]))
    return steps


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hub_repo", help="org/name or file:///dir; omit to keep results local")
    p.add_argument("--pod_tag", default="measure")
    p.add_argument("--runs", default="/workspace/runs")
    p.add_argument("--work", default="/workspace/prerl", help="weights and val_mix downloads")
    p.add_argument("--list", default=str(LIST))
    p.add_argument("--max_hours", type=float, default=7.5, help="start no new step after this many hours")
    p.add_argument("--weights_dir", help="TEST: local n-s<k>-<arm>.pt files instead of the Kaggle datasets")
    p.add_argument("--eval_dir", help="TEST: local val_mix folder instead of the Kaggle dataset")
    p.add_argument("--no_remote_check", action="store_true", help="TEST: do not ask GitHub what is done")
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2], help="seeds of the interp and density steps")
    p.add_argument("--only", nargs="*", help="run only these step kinds (recheck list interp density)")
    p.add_argument("--pod_checks", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []  # TEST: passed to every analysis.measure.run call
    args = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    steps = [s for s in plan(load_list(args.list), args.seeds) if not args.only or s[0] in args.only]
    if args.dry_run:
        print(json.dumps([{"step": k, "name": n, "models": m, "args": a} for k, n, m, a in steps], indent=1))
        return 0
    os.environ["PRERL_WORK"] = args.work
    sys.path.insert(0, str(ROOT))
    from tools import colab_prerl as fetch
    fetch.WORK = Path(args.work)
    store = None
    runs = Path(args.runs)
    pod_folder = runs / f"pod-{args.pod_tag}"
    pod_folder.mkdir(parents=True, exist_ok=True)
    if args.hub_repo:
        from train.hub_store import open_store
        store = open_store(args.hub_repo, private=True)
    if args.pod_checks:
        from train import pod_checks
        checks = [("gpu", lambda: pod_checks.check_gpu(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                                       "4090")),
                  ("disk", lambda: pod_checks.check_disk(args.runs, 15)),
                  ("hub write", lambda: pod_checks.check_hf_write(store, pod_folder))]
        for i, (label, fn) in enumerate(checks, 1):
            ok, detail = fn()
            log(f"[POD CHECK {i}/{len(checks)}] {label}: {'PASS' if ok else 'FAIL'}", detail=detail)
            if not ok:
                return EXIT["pod_checks"]
    from train.hub_store import push
    started = time.monotonic()
    eval_dir = Path(args.eval_dir) if args.eval_dir else fetch.valmix()

    def weights(model):
        seed, arm, file = fetch.parse(model)
        if args.weights_dir:
            return Path(args.weights_dir) / file
        return fetch.weights(seed, file)

    summary = {"pod_tag": args.pod_tag, "steps": []}
    status = "ok"
    for kind, name, models, step_args in steps:
        folder = runs / "measure-pod" / name
        out = folder / "measure.json"
        record = {"step": kind, "name": name}
        if out.exists() and json.loads(out.read_text())["meta"].get("finished"):
            record.update(skipped="done on this pod")
        elif kind == "list" and not args.no_remote_check and (where := remote_done(name)):
            record.update(skipped=f"done: results/stage3/{where}/{name}")
        elif (time.monotonic() - started) / 3600 >= args.max_hours:
            record.update(skipped="time guard")
            status = "time_guard"
        else:
            folder.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "analysis.measure.run",
                   "--models", *[f"{a}={weights(m)}" for a, m in models.items()],
                   "--eval_dir", str(eval_dir), "--out", str(out), *step_args, *extra]
            log("step start", step=kind, name=name, models=models)
            t = time.monotonic()
            with (folder / "stdout.log").open("w") as fh:
                code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONPATH": str(ROOT),
                                           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}).returncode
            record.update(returncode=code, seconds=round(time.monotonic() - t, 1))
            log("step end", **record)
            if code != 0:
                status = "failed"
        summary["steps"].append(record)
        (pod_folder / "measure_pod.json").write_text(json.dumps(summary, indent=1) + "\n")
        if store is not None:
            for attempt in range(3):
                try:
                    if folder.is_dir():
                        push(folder, store, f"measure-pod/{name}")
                    push(pod_folder, store, pod_folder.name)
                    break
                except Exception as exc:
                    log("PUSH FAILED", attempt=attempt + 1, error=f"{type(exc).__name__}: {exc}"[:300])
                    time.sleep(30)
    summary["status"] = status
    summary["hours"] = round((time.monotonic() - started) / 3600, 3)
    (pod_folder / "measure_pod.json").write_text(json.dumps(summary, indent=1) + "\n")
    if store is not None:
        push(pod_folder, store, pod_folder.name)
    log("measure pod end", status=status, hours=summary["hours"])
    return EXIT[status]


if __name__ == "__main__":
    sys.exit(main())
