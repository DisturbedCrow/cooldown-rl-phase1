"""PREREG A17: W4's SFT-on-OOD task config, written by script (never by hand).

R4 discarded all five OOD kinds for RL (no reward signal at 81M), so ``rl.calibrate --freeze-r4`` refuses to write a
config. W4's SFT arm needs no reward signal: it takes the first two kinds in PREREG order (gcd, base), each at the
smallest size whose test split yields 256 distinct problems (its half of the 512-problem eval set; base at 2 or 3
digits has only 13 / 129), with the same fields and eval-set hash ``--freeze-r4`` writes.

    python tools/p15_w4_sft_config.py --out configs/phase15/task_config_ood_sft.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl import problems as P  # noqa: E402
from rl.generation import seed_of  # noqa: E402
from tasks import gen  # noqa: E402

KINDS = list(gen.OOD_KINDS)[:2]


def smallest_size(kind, share=256):
    for size in gen.OOD_SIZES[kind]:
        try:
            P.eval_problems([{"kind": kind, "size": size}], share, 0)
            return size
        except SystemExit:
            continue
    raise SystemExit(f"{kind}: no size yields {share} distinct test problems")


def build():
    tasks = [{"kind": k, "size": smallest_size(k)} for k in KINDS]
    cfg = {"version": P.TASK_CONFIG_VERSION, "tasks": tasks, "few_shot": 0, "few_shot_seed": 0,
           "calibration": {"rule": "PREREG A17: SFT on OOD; first two kinds in order, each at the smallest size with 256 "
                                   "distinct test problems (R4 kept "
                                   "no kind for RL; results/phase15/decisions.jsonl 'R4 (W4 OOD freeze)')",
                           "kinds_order": list(gen.OOD_KINDS)}}
    cfg["calibration"]["eval_questions_hash"] = seed_of(*[p["question"] for p in P.eval_problems(tasks, 512, 0)])
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cfg = build()
    Path(a.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps({"tasks": cfg["tasks"], "eval_questions_hash": cfg["calibration"]["eval_questions_hash"]}))


if __name__ == "__main__":
    main()
