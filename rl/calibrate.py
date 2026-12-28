"""Difficulty calibration and pre-RL pass@k (brief §6.1).

Sweep (no ``--task-config``): for one checkpoint (arm A, per the brief), sample
n completions per problem (default 64) at T = 1.0 for every (kind, size) cell
of a grid, and report pass@k with the unbiased estimator of Chen et al. 2021,
1 - C(n-c, k) / C(n, k), for k in {1, 2, 4, 8, 16, 32, 64}, per kind × size
(plus greedy pass@1, length, max-length and repetition rates). Then select per
kind the size whose pass@1 is in [0.10, 0.40] **and** pass@32 in [0.60, 0.90];
when several qualify, the one with pass@1 nearest 0.25, then the smaller size.
Kinds with no qualifying size are left out, with the reason recorded. Writes
``task_config.json``, the frozen config ``rl.grpo --task-config`` consumes, and
``calibration.json`` / ``calibration.csv`` with the whole table. Sweep problems
come from the ``val`` split, so the difficulty is not picked on the ``test``
problems RL is evaluated on.

If no cell is in both bands, task_config.json is written with an empty task
list (``rl.grpo`` refuses it) and the exit code is 3: a human decides; nothing
is substituted silently.

Report (``--task-config FILE``): the same table on the GRPO eval problems (test
split, ``eval_seed``, ``eval_problems``) of the frozen entries — the "pass@k
for every arm before RL" table, and after RL when given an RL checkpoint.

Few-shot (``--few-shot``) is for the exploratory SmolLM2 run only (see
``rl.problems``); the frozen config records it and ``rl.grpo`` refuses a run
whose few-shot setting differs from its calibration.

    python -m rl.calibrate --model PATH --backend vllm --out runs/calib/A-s0
    python -m rl.calibrate --model PATH --backend vllm --task-config runs/calib/A-s0/task_config.json --out runs/passk/B-s0
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess

from rl import grpo, problems as P
from rl.generation import make_generator, seed_of
from rl.metrics import KS, completion_stats, pass_at_k
from rl.policy import encode, hf_source, load_policy
from tasks import gen, verify

BAND = {"pass1": (0.10, 0.40), "pass32": (0.60, 0.90)}
TARGET_PASS1 = 0.25
GRID = {kind: list(sizes) for kind, sizes in gen.PRETRAIN_SIZES.items()}
CSV_FIELDS = ["kind", "size", "problems", "samples", *[f"pass{k}" for k in KS], "pass1_greedy",
              "response_len", "max_len_frac", "repetition_rate"]


def in_band(cell, band=BAND):
    return all(key in cell and lo <= cell[key] <= hi for key, (lo, hi) in band.items())


def choose(cells, band=BAND):
    """(selected task entries in gen.ALL_KINDS order, the decision for every kind)."""
    selected, decisions = [], {}
    for kind in gen.ALL_KINDS:  # pretraining kinds first, in their Phase 1 order; OOD kinds (Phase 1.5) after
        mine = [c for c in cells if c["kind"] == kind and c.get("problems")]
        if not mine:
            continue
        ok = [c for c in mine if in_band(c, band)]
        if ok:
            best = min(ok, key=lambda c: (abs(c["pass1"] - TARGET_PASS1), c["size"]))
            selected.append({"kind": kind, "size": best["size"]})
            decisions[kind] = {"size": best["size"], "in_band": sorted(c["size"] for c in ok)}
        else:
            decisions[kind] = {"size": None, "reason": f"no size with pass@1 in {band['pass1']} "
                                                       f"and pass@32 in {band['pass32']}"}
    return selected, decisions


def sweep_problems(entries, per_cell, seed):
    """Up to per_cell distinct val-split problems per entry (fewer when a small size has no more)."""
    out = {}
    for e in entries:
        rng, picked, seen = P._rng("rl-calib", seed, e["kind"], e["size"]), [], set()
        while len(picked) < per_cell:
            problem = P.draw(e["kind"], e["size"], "val", rng, exclude=seen)
            if problem is None:
                break
            seen.add(problem["question"])
            picked.append(problem)
        out[(e["kind"], e["size"])] = picked
    return out


def cell_summary(kind, size, counts, n, greedy_ok, completions, max_new_tokens, eos_id):
    cell = {"kind": kind, "size": size, "problems": len(counts), "samples": n, "correct": counts}
    if counts:
        for k in KS:
            if k <= n:
                cell[f"pass{k}"] = statistics.mean(pass_at_k(n, c, k) for c in counts)
        cell["pass1_greedy"] = sum(greedy_ok) / len(greedy_ok)
        cell.update(completion_stats(completions, max_new_tokens, eos_id))
    return cell


def run(model, out, revision=None, backend="hf", task_config=None, grid=None, problems=32, n=64,
        max_new_tokens=256, temperature=1.0, few_shot=0, few_shot_seed=0, seed=0, settings=None,
        device=None, generator=None, tokenizer=None, marker=None):
    """Write calibration.json/.csv (and task_config.json in sweep mode); returns (cells, selected or None)."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = grpo.make_config(init=model, revision=revision, backend=backend, max_new_tokens=max_new_tokens,
                           few_shot=few_shot, few_shot_seed=few_shot_seed, seed=seed, **(settings or {}))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda")
    policy, tokenizer, eos_id, pad_id = load_policy(model, revision, device, tokenizer)
    policy.eval()
    if generator is None:
        source, rev = hf_source(model, revision, policy, tokenizer, out / "init_hf") if backend == "vllm" \
            else (None, None)
        generator = make_generator(backend, policy, cfg, eos_id, pad_id, use_amp, source, rev)
    if task_config is not None:
        frozen = P.load_task_config(task_config)
        entries = frozen["tasks"]
        marker = P.marker_of(frozen)
        evalset = P.eval_problems(entries, cfg["eval_problems"], cfg["eval_seed"])
        cells_problems = {(e["kind"], e["size"]): [p for p in evalset if (p["kind"], p["size"]) == (e["kind"], e["size"])]
                          for e in entries}
        split, mode = "test", "report"
    else:
        entries = [{"kind": k, "size": s} for k, sizes in (grid or GRID).items() for s in sizes]
        marker = marker or gen.DEFAULT_MARKER
        cells_problems = sweep_problems(entries, problems, seed)
        split, mode = "val", "sweep"
    held_out = {p["question"] for ps in cells_problems.values() for p in ps}
    prompter = P.Prompter(entries, few_shot, few_shot_seed, cfg["few_shot_sep"], exclude=held_out)
    cells = []
    for (kind, size), picked in cells_problems.items():
        prompt_ids = [encode(tokenizer, prompter.prompt(p)) for p in picked]
        if not picked:
            cells.append(cell_summary(kind, size, [], n, [], [], max_new_tokens, eos_id))
            continue
        sampled = generator.generate(prompt_ids, n, temperature, max_new_tokens, seed_of(seed, "calib", kind, size))
        greedy = generator.generate(prompt_ids, 1, 0.0, max_new_tokens, 0)
        counts = [sum(verify.correct(tokenizer.decode(c, skip_special_tokens=True), p["answer"], marker) for c in row)
                  for row, p in zip(sampled, picked)]
        greedy_ok = [verify.correct(tokenizer.decode(g[0], skip_special_tokens=True), p["answer"], marker)
                     for g, p in zip(greedy, picked)]
        cell = cell_summary(kind, size, counts, n, greedy_ok, [c for row in sampled for c in row],
                            max_new_tokens, eos_id)
        cells.append(cell)
        print(json.dumps({k: v for k, v in cell.items() if k != "correct"}), flush=True)
    generator.close()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=grpo.ROOT, capture_output=True, text=True, check=False)
    settings_rec = {"mode": mode, "model": str(model), "revision": revision, "backend": getattr(generator, "name", backend),
                    "split": split, "samples_per_problem": n, "problems_per_cell": problems if mode == "sweep" else None,
                    "temperature": temperature, "max_new_tokens": max_new_tokens, "few_shot": few_shot,
                    "few_shot_seed": few_shot_seed, "seed": seed, "band": BAND, "target_pass1": TARGET_PASS1, "marker": marker,
                    "code_sha": sha.stdout.strip() or None}
    (out / "calibration.json").write_text(json.dumps({**settings_rec, "cells": cells}, indent=2) + "\n")
    with (out / "calibration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cells)
    if mode == "report":
        return cells, None
    selected, decisions = choose(cells)
    frozen = {"version": P.TASK_CONFIG_VERSION, "tasks": selected,
              **({} if marker == gen.DEFAULT_MARKER else {"marker": marker}), "few_shot": few_shot,
              "few_shot_seed": few_shot_seed, "calibration": {**settings_rec, "decisions": decisions,
                                                              "rule": "per kind: pass@1 in band and pass@32 in band; "
                                                                      "nearest pass@1 0.25, then smaller size"}}
    (out / "task_config.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return cells, selected


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="checkpoint: Track N ckpt/run folder/snapshot, HF dir or hub id")
    p.add_argument("--revision")
    p.add_argument("--backend", required=True, choices=("hf", "vllm"))
    p.add_argument("--out", required=True)
    p.add_argument("--task-config", help="report mode: pass@k on the GRPO eval problems of this frozen config")
    p.add_argument("--grid", help='JSON {"kind": [sizes]} for the sweep (default: the pretraining sizes)')
    p.add_argument("--problems", type=int, default=32, help="problems per cell in the sweep")
    p.add_argument("--n", type=int, default=64, help="samples per problem (k up to n)")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--few-shot", type=int, default=0, help="exploratory SmolLM2 run only")
    p.add_argument("--few-shot-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="engineering values (rl.grpo DEFAULTS)")
    p.add_argument("--device")
    p.add_argument("--marker", choices=sorted(gen.MARKERS.values()),
                   help="sweep mode: the track's answer marker (default ####; report mode reads the config's)")
    args = p.parse_args(argv)
    cells, selected = run(args.model, args.out, args.revision, args.backend, args.task_config,
                          json.loads(args.grid) if args.grid else None, args.problems, args.n, args.max_new_tokens,
                          1.0, args.few_shot, args.few_shot_seed, args.seed, grpo.parse_set(args.set), args.device,
                          marker=args.marker)
    if args.task_config is None:
        print(json.dumps({"selected": selected}))
        if not selected:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
