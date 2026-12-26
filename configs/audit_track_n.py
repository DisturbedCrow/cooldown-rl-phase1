"""Audit every Track N Stage 2/3 job spec before any pod exists (launch-1 prompt §2.1).

    python configs/audit_track_n.py            # prints the table (Markdown) and asserts every invariant

Asserts: 131,072 tokens per optimizer step everywhere; 8,000,000 warmup tokens everywhere; stable total 0.8B;
every arm 1.0B and different from its seed's stable config only in train.pretrain.SCHEDULE_KEYS (plus the
non-identity snapshot list); B linear to 0 from 0.8B; C constant with exactly 20 snapshots at 810M..1,000M;
E05/E10/E25/E50 decay starts 990M/980M/950M/900M; F floor 0.1; B' 1-sqrt; enough periodic evals (sweep >= 8,
stable >= 16). Exit code 1 and the failing assertion if anything is off.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.pretrain import NON_IDENTITY_KEYS, SCHEDULE_KEYS, default_config  # noqa: E402

SPECS = ["configs/stage2/lr_sweep_a.json", "configs/stage2/lr_sweep_b.json"] + \
    [f"configs/stage2/stable_seed{k}.json" for k in range(3)] + [f"configs/stage3/arms_seed{k}.json" for k in range(3)]
COLUMNS = ["name", "seed", "peak_lr", "warmup_tokens", "total_tokens", "decay_start_tokens", "decay_shape",
           "decay_floor", "shape", "mb x accum", "fused", "compile", "eval_every_tokens", "eval_batches",
           "final_eval", "snapshots"]
E_STARTS = {"E05": 990_000_000, "E10": 980_000_000, "E25": 950_000_000, "E50": 900_000_000}


def jobs():
    for spec in SPECS:
        for job in json.loads((ROOT / spec).read_text())["jobs"]:
            yield spec, job, default_config(**{k: v for k, v in job["config"].items()})


def row(job, cfg):
    snaps = cfg.get("snapshot_tokens") or []
    return [job["name"], cfg["seed"], cfg["peak_lr"], f"{cfg['warmup_tokens']:,}", f"{cfg['total_tokens']:,}",
            f"{cfg['decay_start_tokens']:,}" if cfg["decay_start_tokens"] is not None else "-",
            cfg["decay_shape"] if cfg["decay_start_tokens"] is not None else "-",
            cfg["decay_floor"] if cfg["decay_start_tokens"] is not None else "-", cfg["shape"],
            f"{cfg['micro_batch']}x{cfg['accum']}", cfg["fused_adamw"], cfg["compile"],
            f"{cfg['eval_every_tokens']:,}", cfg["eval_batches"],
            "full val (all tokens)" if cfg["final_eval_batches"] is None else f"capped {cfg['final_eval_batches']}",
            len(snaps)]


def audit():
    table, stable = [], {}
    all_jobs = list(jobs())
    for spec, job, cfg in all_jobs:
        table.append(row(job, cfg))
        tps = cfg["micro_batch"] * cfg["accum"] * cfg["seq"]
        assert tps == 131_072, f"{job['name']}: {tps} tokens/step"
        assert cfg["warmup_tokens"] == 8_000_000, f"{job['name']}: warmup {cfg['warmup_tokens']}"
        assert cfg["shape"] == "nano_50m" and cfg["fused_adamw"] and cfg["compile"], job["name"]
        assert cfg["micro_batch"] == 32 and cfg["accum"] == 4, f"{job['name']}: 4090 setting is mb32 x accum4"
        assert cfg["final_eval_batches"] is None, f"{job['name']}: the final eval must read the full val sets"
        evals = cfg["total_tokens"] // cfg["eval_every_tokens"]
        if "sweep" in spec:
            assert cfg["total_tokens"] == 100_000_000 and evals >= 8, job["name"]
        if "stable" in spec:
            assert cfg["total_tokens"] == 800_000_000 and evals >= 16, job["name"]
            assert cfg["decay_start_tokens"] is None, job["name"]
            stable[cfg["seed"]] = job
    sweep_lrs = sorted((c["peak_lr"], c["seed"]) for s, j, c in all_jobs if "sweep" in s)
    assert sweep_lrs == [(1e-3, 0), (1e-3, 1), (2e-3, 0), (4e-3, 0)], sweep_lrs
    assert sorted(stable) == [0, 1, 2]
    assert stable[0].get("resume_from_sweep") and not stable[1].get("resume_from_sweep") \
        and not stable[2].get("resume_from_sweep"), "only seed 0 resumes its sweep run"
    ignore = set(SCHEDULE_KEYS) | set(NON_IDENTITY_KEYS)
    arms_seen = {}
    for spec, job, cfg in all_jobs:
        if "arms" not in spec:
            continue
        seed = cfg["seed"]
        arm = job["name"].split("-")[-1]
        arms_seen.setdefault(seed, set()).add(arm)
        assert job["init_from"] == f"n-s{seed}-stable", job["name"]
        base = default_config(**stable[seed]["config"])
        diff = sorted(k for k in set(cfg) | set(base) if k not in ignore and cfg.get(k) != base.get(k))
        assert diff == [], f"{job['name']}: differs from its stable run outside the schedule keys: {diff}"
        assert cfg["total_tokens"] == 1_000_000_000, job["name"]
        if arm == "B":
            assert (cfg["decay_start_tokens"], cfg["decay_shape"], cfg["decay_floor"]) == (800_000_000, "linear", 0.0)
        elif arm == "Bp":
            assert (cfg["decay_start_tokens"], cfg["decay_shape"], cfg["decay_floor"]) == (800_000_000, "1-sqrt", 0.0)
        elif arm == "C":
            assert cfg["decay_start_tokens"] is None
            assert cfg["snapshot_tokens"] == [810_000_000 + 10_000_000 * i for i in range(20)], job["name"]
        elif arm == "F":
            assert (cfg["decay_start_tokens"], cfg["decay_shape"], cfg["decay_floor"]) == (800_000_000, "linear", 0.1)
        elif arm in E_STARTS:
            assert (cfg["decay_start_tokens"], cfg["decay_shape"], cfg["decay_floor"]) == (E_STARTS[arm], "linear", 0.0)
        else:
            raise AssertionError(f"unknown arm {job['name']}")
        if arm != "C":
            assert not cfg.get("snapshot_tokens"), job["name"]
    for seed in range(3):
        assert arms_seen[seed] == {"B", "Bp", "C", "F", "E05", "E10", "E25", "E50"}, arms_seen[seed]
    return table


def markdown(table):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in table]
    return "\n".join(lines)


if __name__ == "__main__":
    t = audit()
    print(markdown(t))
    print(f"\nAUDIT PASS: {len(t)} jobs, every invariant holds")
