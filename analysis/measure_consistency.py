"""Consistency check (round-2 prompt §4.1): the same model measured on Colab (micro-batch 2, T4) and on pod M
(micro-batch 4, 4090) must agree before any Colab measurement is used.

    python analysis/measure_consistency.py results/stage3/measure-colab/n-s1-C/measure.json \\
        results/stage3/measure-pod/n-s1-C-recheck/measure.json [--out results/stage3/measure_consistency.json]

Agreement (written 2026-12-27 16:55 IST after seeing only the loss pair 3.33820152 / 3.33820152 and the trace pair
998.181 ± 5.19 / 998.193 ± 5.19 on the pod's terminal; λ_max, entropy and ECE not yet seen):
- val_mix loss: |Δ| ≤ 1e-4 nats (the same fixed tokens; fp32);
- Hessian trace: |Δ| ≤ 2 √(se₁² + se₂²) (Hutchinson estimates with the same probe seed: the standard errors are
  the stated ones);
- λ_max: |Δ| / mean ≤ 1% (power iteration from the same seed; the reported relative change of its last step is
  ~1e-3 or less);
- task-token entropy and ECE: |Δ| ≤ 1e-4 (teacher-forced, deterministic up to float order).
Density is not compared: Colab's file holds the loss-only form (written before the D1 amendment).
"""
import argparse
import json
import math
from pathlib import Path


def only(d):
    (v,) = d.values()
    return v


def compare(colab, pod):
    a, b = json.loads(Path(colab).read_text()), json.loads(Path(pod).read_text())
    rows = []
    la, lb = only(a["models"])["losses"]["val_mix"], only(b["models"])["losses"]["val_mix"]
    rows.append({"what": "val_mix loss", "colab": la, "pod": lb, "diff": lb - la, "limit": 1e-4,
                 "agree": abs(lb - la) <= 1e-4})
    ta, tb = only(a["hessian_trace"])["val_mix"], only(b["hessian_trace"])["val_mix"]
    lim = 2 * math.sqrt(ta["stderr"] ** 2 + tb["stderr"] ** 2)
    rows.append({"what": "Hessian trace", "colab": ta["estimate"], "colab_se": ta["stderr"], "pod": tb["estimate"],
                 "pod_se": tb["stderr"], "diff": tb["estimate"] - ta["estimate"], "limit": lim,
                 "agree": abs(tb["estimate"] - ta["estimate"]) <= lim})
    ea, eb = only(a["top_eigenvalue"])["val_mix"]["estimate"], only(b["top_eigenvalue"])["val_mix"]["estimate"]
    rel = abs(eb - ea) / ((ea + eb) / 2)
    rows.append({"what": "lambda_max", "colab": ea, "pod": eb, "diff": eb - ea, "rel_diff": rel, "limit": "1% relative",
                 "agree": rel <= 0.01})
    for key, label in (("mean_entropy", "task-token entropy"), ("ece", "ECE")):
        xa, xb = only(a["entropy_ece"])[key], only(b["entropy_ece"])[key]
        rows.append({"what": label, "colab": xa, "pod": xb, "diff": xb - xa, "limit": 1e-4, "agree": abs(xb - xa) <= 1e-4})
    return {"colab": str(colab), "pod": str(pod),
            "colab_micro_batch": a["settings"]["micro_batch"], "pod_micro_batch": b["settings"]["micro_batch"],
            "colab_gpu": a["meta"]["gpu"], "pod_gpu": b["meta"]["gpu"], "rows": rows,
            "all_agree": all(r["agree"] for r in rows)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("colab")
    p.add_argument("pod")
    p.add_argument("--out")
    args = p.parse_args(argv)
    r = compare(args.colab, args.pod)
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=1) + "\n")
    for row in r["rows"]:
        print(f"{row['what']:20s} colab {row['colab']:.6g} pod {row['pod']:.6g} diff {row['diff']:+.3g} "
              f"limit {row['limit']} {'AGREE' if row['agree'] else 'DISAGREE'}")
    print("ALL AGREE" if r["all_agree"] else "DISAGREEMENT: find out why before using any Colab measurement")
    return r


if __name__ == "__main__":
    main()
