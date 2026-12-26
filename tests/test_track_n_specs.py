import json
import math
from pathlib import Path
import tempfile
import unittest

from train import hub_store, pretrain, runpod_chain

ROOT = Path(__file__).resolve().parents[1]


def spec(path):
    return json.loads((ROOT / path).read_text())["jobs"]


def filled(cfg, lr=2e-3):
    return {**cfg, "peak_lr": lr} if cfg.get("peak_lr") == "FROM_SWEEP" else cfg


class TrackNSpecTest(unittest.TestCase):
    def test_stable_differs_from_sweep_only_in_budget_and_seed(self):
        sweep = spec("configs/stage2/lr_sweep_a.json")[0]["config"]
        for seed in (0, 1, 2):
            (job,) = spec(f"configs/stage2/stable_seed{seed}.json")
            cfg = job["config"]
            self.assertEqual(cfg["total_tokens"], 800_000_000)
            self.assertEqual(cfg["seed"], seed)
            strip = lambda c: {k: v for k, v in c.items() if k not in ("total_tokens", "peak_lr", "seed")}
            self.assertEqual(strip(cfg), strip(sweep))
            self.assertEqual(job.get("resume_from_sweep", False), seed == 0)

    def test_arms_differ_from_stable_only_in_schedule(self):
        for seed in (0, 1, 2):
            stable = filled(spec(f"configs/stage2/stable_seed{seed}.json")[0]["config"])
            arms = spec(f"configs/stage3/arms_seed{seed}.json")
            self.assertEqual([a["name"].split("-")[-1] for a in arms], ["B", "Bp", "C", "F", "E05", "E10", "E25", "E50"])
            for arm in arms:
                cfg = filled(arm["config"])
                self.assertEqual(arm["init_from"], f"n-s{seed}-stable")
                self.assertEqual(cfg["total_tokens"], 1_000_000_000)
                self.assertEqual(pretrain.identity(cfg, pretrain.SCHEDULE_KEYS),
                                 pretrain.identity(stable, pretrain.SCHEDULE_KEYS), arm["name"])
            c = next(a for a in arms if a["name"].endswith("-C"))["config"]
            self.assertEqual(c["snapshot_tokens"], [800_000_000 + k * 10_000_000 for k in range(1, 21)])

    def test_schedules_match_lr_at(self):
        arms = {a["name"].split("-")[-1]: pretrain.default_config(**filled(a["config"]))
                for a in spec("configs/stage3/arms_seed0.json")}
        peak, s, T = 2e-3, 800_000_000, 200_000_000
        probes = [s - 1, s, s + T // 4, s + T // 2, s + T]
        for t in probes:
            frac = min(max((t - s) / T, 0.0), 1.0)
            self.assertAlmostEqual(pretrain.lr_at(t, arms["B"]), peak * (1 - frac) if t >= s else peak)
            self.assertAlmostEqual(pretrain.lr_at(t, arms["Bp"]), peak * (1 - math.sqrt(frac)) if t >= s else peak)
            self.assertAlmostEqual(pretrain.lr_at(t, arms["F"]), peak * (0.1 + 0.9 * (1 - frac)) if t >= s else peak)
            self.assertEqual(pretrain.lr_at(t, arms["C"]), peak)
        for name, f in (("E05", 0.05), ("E10", 0.10), ("E25", 0.25), ("E50", 0.50)):
            start = s + T - int(f * T)
            for t in (start - 1, start, start + int(f * T) // 2, s + T - 1, s + T):
                expect = peak if t < start else peak * (1 - min((t - start) / (s + T - start), 1.0))
                self.assertAlmostEqual(pretrain.lr_at(t, arms[name]), expect, msg=f"{name} at {t}")


class ChainTest(unittest.TestCase):
    def test_job_resumes_and_pushes(self):
        from tests.test_pretrain import tiny, write_data
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            store = hub_store.open_store(f"file://{root / 'hub'}")
            job = {"name": "n-s0-stable", "track": "N", "config": tiny(total_tokens=6 * 128)}
            from tests.test_chain import ctx_for
            pusher = runpod_chain.Pusher(store, every=3600, retry=0.0)
            ctx = ctx_for(root, store, pusher)
            ctx.data_dir, ctx.max_steps = str(data), 2
            code, seg, failure = runpod_chain.run_job(job, ctx)
            self.assertEqual((code, seg["step"], seg["segments"], failure), (0, 2, 1, None))
            self.assertIn("runs/n-s0-stable/ckpt.pt", store.list("runs/n-s0-stable"))
            # A fresh pod: local folder gone, the run comes back from the store and resumes.
            import shutil
            shutil.rmtree(root / "runs")
            ctx.max_steps = None
            code, seg, failure = runpod_chain.run_job(job, ctx)
            self.assertEqual((code, seg["resumed_from_step"], seg["step"], seg["finished"]), (0, 2, 6, True))

    def test_seed0_stable_continues_the_chosen_sweep_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            name = runpod_chain.sweep_run_name(2e-3, 0)
            self.assertEqual(name, "n-sweep-lr2e-3-s0")
            (runs / name).mkdir(parents=True)
            (runs / name / "ckpt.pt").write_bytes(b"x")
            (job,) = runpod_chain.load_jobs("stable", 0, 2e-3)
            cfg, args = runpod_chain.prepare(job, runs, Path(tmp) / "data", None)
            self.assertEqual(args, ["--resume_from", str(runs / "n-s0-stable")])
            self.assertTrue((runs / "n-s0-stable/ckpt.pt").exists() and (runs / name / "ckpt.pt").exists())
            self.assertEqual(cfg["peak_lr"], 2e-3)
            with self.assertRaises(SystemExit):
                runpod_chain.load_jobs("stable", 1, None)  # the LR must come from the sweep


if __name__ == "__main__":
    unittest.main()
