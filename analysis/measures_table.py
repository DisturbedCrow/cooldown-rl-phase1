"""One table of the pre-RL measurements of all 30 Track N models, from every source (round-2 prompt §8).

    python analysis/measures_table.py [--out results/stage3/measures_all.json]

Sources, in order of preference for each (seed, arm) and quantity:
1. results/stage3/measure-pod/n-s<k>-<arm>/      pod M (micro-batch 4; density with both conditions)
2. results/stage3/measure-n-s<k>/measure.json    the launch pods (A, B, and C's trace; loss-only density)
3. results/stage3/measure-colab/n-s<k>-<arm>/    Colab (micro-batch 2; consistency-checked against pod M)
Density with both conditions at the pre-registered sigma for A, B and C comes from pod M's density-n-s<k>-<arm>-prereg,
and the wider sigma from density-n-s<k>-<arm>-wide (A, B, C, D). Each value records its source file.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "results/stage3"
ARMS = ("A", "C", "E05", "E10", "E25", "E50", "D", "F", "Bp", "B")
SEEDS = (0, 1, 2)


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def section(m, key, arm):
    if not m:
        return None
    v = m.get(key, {}).get(arm)
    if v is None:
        return None
    return v.get("val_mix", v) if key != "entropy_ece" else v


def table():
    rows = []
    for s in SEEDS:
        launch = load(S3 / f"measure-n-s{s}/measure.json")
        for arm in ARMS:
            name = f"n-s{s}-{arm}"
            cands = [(S3 / f"measure-pod/{name}/measure.json", "pod M")]
            cands += [(S3 / f"measure-n-s{s}/measure.json", "launch pod")]
            cands += [(S3 / f"measure-colab/{name}/measure.json", "Colab")]
            row = {"seed": s, "arm": arm}
            for key, field, out in (("hessian_trace", "estimate", "trace"), ("hessian_trace", "stderr", "trace_se"),
                                    ("top_eigenvalue", "estimate", "lambda_max"),
                                    ("entropy_ece", "mean_entropy", "entropy"), ("entropy_ece", "ece", "ece")):
                for path, label in cands:
                    m = launch if label == "launch pod" else load(path)
                    v = section(m, key, arm)
                    if v and v.get(field) is not None:
                        row[out], row[out + "_src"] = v[field], label
                        break
            pre = load(S3 / f"measure-pod/density-{name}-prereg/measure.json")
            first = load(S3 / f"measure-pod/{name}/measure.json") if pre is None else pre
            d = section(first, "density", arm)
            if d and "by_sigma" in d:
                row["density_prereg"] = {str(x["sigma"]): {"loss": x["density"], "both": x.get("density_both")}
                                         for x in d["by_sigma"]}
                row["base_task_pass1"] = d.get("base_pass1")
            wide = section(load(S3 / f"measure-pod/density-{name}-wide/measure.json"), "density", arm)
            if wide and "by_sigma" in wide:
                row["density_wide"] = {str(x["sigma"]): {"loss": x["density"], "both": x.get("density_both"),
                                                         "task": x.get("density_task"),
                                                         "mean_delta": x["mean_delta"], "mean_pass1": x.get("mean_pass1")}
                                       for x in wide["by_sigma"]}
            rows.append(row)
    interp = {}
    for s in SEEDS:
        m = load(S3 / f"measure-pod/interp-n-s{s}/measure.json")
        if m:
            interp[s] = {pair: {"alphas": v["alphas"], "losses": v["by_loss_set"]["val_mix"]["losses"],
                                "barrier": v["by_loss_set"]["val_mix"]["barrier"], "distance_l2": v["distance_l2"],
                                "distance_rel": v["distance_rel"]} for pair, v in m["interpolation"].items()}
    return {"rows": rows, "interpolation": interp}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(S3 / "measures_all.json"))
    args = p.parse_args(argv)
    t = table()
    Path(args.out).write_text(json.dumps(t, indent=1) + "\n")
    missing = [(r["seed"], r["arm"]) for r in t["rows"] if "trace" not in r]
    print(f"{len(t['rows'])} models, {len(t['rows']) - len(missing)} with a trace; missing {missing}; "
          f"interpolation seeds {sorted(t['interpolation'])}")
    return t


if __name__ == "__main__":
    main()
