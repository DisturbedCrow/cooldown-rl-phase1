"""analysis/fig_stage2.py figures rendered from SYNTHETIC fixture folders in temp dirs (never analysis/fig or results)."""
import contextlib
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import fig_stage2  # noqa: E402
import lr_pick  # noqa: E402
from tests.test_monitor import FIXTURE_NOW, gpu_csv, write_json, write_jsonl, write_log  # noqa: E402

FIXTURE_STEP = 1_000_000  # tokens per step in these fixtures (keeps logs short)
SWEEP = {"n-sweep-lr1e-3-s0": (1e-3, 0, 0.00), "n-sweep-lr2e-3-s0": (2e-3, 0, -0.04),
         "n-sweep-lr4e-3-s0": (4e-3, 0, -0.06), "n-sweep-lr1e-3-s1": (1e-3, 1, 0.01)}


def fixture_loss(tokens, offset=0.0):
    return 3.4 + offset + 7.4 * math.exp(-tokens / 25e6) + 0.2 * math.exp(-tokens / 400e6)


def fixture_job(folder, steps, first_tokens, lr_fn, offset, start_time, parent=None, total=None, seed=0,
                spike_at=None, branch=False):
    """Rows (after the parent's copied rows), periodic evals every 10M tokens and a final full-validation line.
    As in train/pretrain.py and runpod_chain.py: a branch copies only its parent's train_log.csv and starts its
    eval.jsonl with an eval at the branch point; the seed-0 stable run continues a full copy of its sweep folder."""
    rows = list(parent["rows"]) if parent else []
    evals = [] if branch else list(parent["evals"]) if parent else [{"step": 0, "tokens": 0, "val_mix": 10.9, "val_fwe": 10.95}]
    if branch:
        evals.append({"step": rows[-1]["step"], "tokens": first_tokens, "val_mix": fixture_loss(first_tokens, offset) + 0.05,
                      "val_fwe": fixture_loss(first_tokens, offset) + 0.12})
    clock = start_time
    for i in range(steps):
        tokens = first_tokens + (i + 1) * FIXTURE_STEP
        tok_s = 168_000.0 + 4_000.0 * math.sin(i / 7)
        clock += FIXTURE_STEP / tok_s
        loss = fixture_loss(tokens, offset) + 0.03 * math.sin(i)
        if spike_at is not None and i == spike_at:
            loss *= 2.0
        step = (rows[-1]["step"] if rows else 0) + 1
        rows.append({"step": step, "tokens": tokens, "lr": lr_fn(tokens), "loss": loss, "grad_norm": 1.0,
                     "tok_per_s": tok_s, "mem_gb": 18.0, "nonfinite": 0, "time": clock})
        if tokens % 10_000_000 == 0:
            evals.append({"step": step, "tokens": tokens, "lr": lr_fn(tokens), "val_mix": loss + 0.05, "val_fwe": loss + 0.12})
    end = rows[-1]["tokens"]
    evals.append({"step": rows[-1]["step"], "tokens": end, "final": True, "full": True,
                  "val_mix": fixture_loss(end, offset) + 0.04, "val_fwe": fixture_loss(end, offset) + 0.11,
                  "val_mix_tokens": 20_000_000, "val_mix_batches": 611, "val_fwe_tokens": 5_000_000, "val_fwe_batches": 153})
    write_log(folder / "train_log.csv", rows)
    write_jsonl(folder / "eval.jsonl", evals)
    write_json(folder / "segment.json", {"step": rows[-1]["step"], "tokens": end, "nonfinite": 0, "finished": True,
                                         "seconds": clock - start_time})
    write_json(folder / "config.json", {"peak_lr": max(r["lr"] for r in rows), "seed": seed, "total_tokens": total or end,
                                        "decay_start_tokens": None})
    return {"rows": rows, "evals": evals, "end_time": clock}


def constant(peak, warm=8_000_000):
    return lambda tok: peak * min(tok / warm, 1.0)


def fixture_results(root):
    """results/stage2 (sweep + lr_pick.json from analysis/lr_pick.py, seed-0 stable, pod GPU log) and
    results/stage3 (seed-0 B, C with snapshot evals, D merge.json)."""
    stage2, stage3 = root / "stage2", root / "stage3"
    clock, jobs = FIXTURE_NOW - 30_000, {}
    for name, (lr, seed, offset) in SWEEP.items():
        jobs[name] = fixture_job(stage2 / name, 100, 0, constant(lr), offset, clock, seed=seed,
                                 spike_at=60 if lr == 4e-3 else None)
        clock = jobs[name]["end_time"] + 120
    pick = lr_pick.pick(stage2)["pick"]
    stable = fixture_job(stage2 / "n-s0-stable", 700, 100_000_000, constant(pick), -0.04, clock,
                         parent=jobs["n-sweep-lr2e-3-s0"], total=800_000_000)
    peak = pick

    def linear(tok):
        return peak * max(0.0, 1 - (tok - 8e8) / 2e8)
    b = fixture_job(stage3 / "n-s0-B", 200, 800_000_000, linear, -0.12, stable["end_time"] + 300, parent=stable, branch=True,
                    total=1_000_000_000)
    c = fixture_job(stage3 / "n-s0-C", 200, 800_000_000, constant(peak), -0.04, b["end_time"] + 300, parent=stable, branch=True,
                    total=1_000_000_000)
    snaps = []
    for i in range(20):
        tokens = 810_000_000 + i * 10_000_000
        val = fixture_loss(tokens, -0.04) + 0.05 + 0.02 * math.sin(i)
        snaps.append({"tokens": tokens, "val_mix": val, "val_fwe": val + 0.07, "full": False, "eval_batches": 20,
                      "merge_last_k": i + 1, "merge_val_mix": val - 0.01 * min(i, 8), "merge_val_fwe": val + 0.06})
    write_jsonl(stage3 / "n-s0-C/snapshot_evals.jsonl", snaps)
    write_json(stage3 / "n-s0-D/merge.json", {"sources": [f"tokens_{s['tokens']:012d}.pt" for s in snaps], "k": 20,
                                              "eval": {"val_mix": fixture_loss(1e9, -0.09), "val_fwe": fixture_loss(1e9, -0.02),
                                                       "val_mix_tokens": 20_000_000, "val_mix_batches": 611}})
    (stage2 / "pod-seed0-a").mkdir(parents=True)
    (stage2 / "pod-seed0-a/gpu.csv").write_text(
        gpu_csv(FIXTURE_NOW - 31_000, c["end_time"], util=lambda t: 95 if t > FIXTURE_NOW - 30_000 else 0,
                mem=lambda t: 18900 if t > FIXTURE_NOW - 30_000 else 0))
    bench = root / "stage0/runpod-bench-rtx-4090.json"
    write_json(bench, {"official": {"n": {"best": {"nano_50m": {"tok_per_s": 176_000.0}}}}})
    return root


EXPECTED_SEED0 = ["stage2_sweep", "stage2_stable_seed0", "stage2_throughput", "stage3_arms_seed0", "stage3_merge_seed0"]


class FigStage2Test(unittest.TestCase):
    def test_every_figure_renders_from_fixture_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = fixture_results(Path(tmp) / "results")
            fig, printed = Path(tmp) / "fig", []
            written = fig_stage2.main(fig_dir=fig, results=results, out=printed.append)
            stems = sorted({p.stem for p in written})
            self.assertEqual(stems, sorted(EXPECTED_SEED0))
            for stem in EXPECTED_SEED0:
                self.assertTrue((fig / f"{stem}.svg").read_text().startswith("<svg"), stem)
                if fig_stage2.RSVG:
                    self.assertEqual((fig / f"{stem}.png").read_bytes()[:4], b"\x89PNG", stem)
            skipped = [line for line in printed if isinstance(line, str) and line.startswith("skip ")]
            self.assertEqual(sorted(line.split(":")[0] for line in skipped),
                             sorted(f"skip stage{s}_{kind}_seed{k}" for k in (1, 2)
                                    for s, kind in ((2, "stable"), (3, "arms"), (3, "merge"))))
            arms = (fig / "stage3_arms_seed0.svg").read_text()
            self.assertIn("G1 is decided only once seed std exists", arms)
            self.assertIn("B − C =", arms)
            self.assertIn("B − A =", arms)
            sweep = (fig / "stage2_sweep.svg").read_text()
            self.assertIn("Pick: peak LR 2e-3", sweep)
            self.assertIn("rule 3 band", sweep)
            self.assertIn("rule 2 limit", sweep)
            self.assertIn("4e-3 spike, step 61", sweep)
            self.assertIn("full validation", (fig / "stage3_merge_seed0.svg").read_text())

    def test_sweep_clause_table_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = fixture_results(Path(tmp) / "results")
            table = fig_stage2.sweep_clause_table(results / "stage2/lr_pick.json")
            lines = table.splitlines()
            self.assertTrue(lines[0].startswith("| Peak LR | 1. non-finite"))
            for clause in ("2. no loss spike", "3. final full val_mix within tolerance", "4. no upward drift"):
                self.assertIn(clause, lines[0])
            rows = {line.split("|")[1].strip(): line for line in lines[2:] if line.startswith("| ")}
            self.assertEqual(sorted(rows), ["1e-3", "1e-3, seed 1 (noise run)", "2e-3 (pick)", "4e-3"])
            self.assertEqual(rows["4e-3"].split("|")[3].strip(), "**fail**", "4e-3 spikes: clause 2 fails")
            self.assertTrue(rows["2e-3 (pick)"].rstrip(" |").endswith("**yes**"))
            self.assertIn("Pick: **2e-3**", table)

    def test_stable_seed0_ignores_the_copied_sweep_final_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = fixture_results(Path(tmp) / "results")
            doc = fig_stage2.stable_figure(results, 0)
            self.assertIn("Final full validation at 0.8B", doc)

    def test_missing_logs_are_skipped_with_one_line_each(self):
        with tempfile.TemporaryDirectory() as tmp:
            fig, printed = Path(tmp) / "fig", []
            written = fig_stage2.main(fig_dir=fig, results=Path(tmp) / "results", out=printed.append)
            self.assertEqual(written, [])
            self.assertEqual(len(printed), len(fig_stage2.figures_to_make(Path(tmp))))
            self.assertTrue(all(line.startswith("skip ") and "not committed yet" in line for line in printed), printed)
            self.assertFalse(fig.exists())

    def test_figures_py_hook_keeps_existing_figures_byte_identical(self):
        import figures
        with tempfile.TemporaryDirectory() as tmp:
            saved = figures.FIG
            figures.FIG = Path(tmp)
            try:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    figures.main()
            finally:
                figures.FIG = saved
            for name in ("stage0_throughput", "stage0_resume_chain", "stage0_budget", "stage1_mix", "stage1_tokenizer",
                         "stage0b_rtx4090", "stage0b_track_hours"):
                self.assertEqual((Path(tmp) / f"{name}.svg").read_bytes(),
                                 (ROOT / f"analysis/fig/{name}.svg").read_bytes(), name)
            out = printed.getvalue()
            for name, _ in fig_stage2.figures_to_make(figures.RES):
                self.assertTrue(f"skip {name}:" in out or (Path(tmp) / f"{name}.svg").exists(), name)


if __name__ == "__main__":
    unittest.main()
