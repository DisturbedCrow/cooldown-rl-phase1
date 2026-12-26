"""The whole launch-1 chain on CPU through the real entry points (launch-1 prompt §2.2).

`python -m train.runpod_chain --plan launch1 --rehearsal` with a file:// checkpoint store and a tiny synthetic
data dir (a fixed Markov chain over 2,048 token ids, so loss keeps falling and the LR rule has something to judge).
The rehearsal changes only shape, token counts (/10,000) and eval size; every job, rule and file is the real one.

Two invocations: the first is cut short inside the stable run (--max_steps, like a pod that dies), then the local
runs are deleted (a new pod), and the second invocation pulls everything back from the store, skips the finished
sweep runs, resumes the stable run at the step it reached, and finishes: arms B and C, C's 20 snapshots, merge D,
full-val evals. Fixture data only; no number from here is an experimental result.
"""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from train import hub_store, runpod_chain

SWEEP = ["n-sweep-lr1e-3-s0", "n-sweep-lr2e-3-s0", "n-sweep-lr4e-3-s0", "n-sweep-lr1e-3-s1"]


def markov_tokens(n, seed):
    rng = np.random.default_rng(seed)
    successors = np.random.default_rng(1234).integers(0, 2048, size=(2048, 4))
    out = np.empty(n, dtype=np.uint16)
    state = 0
    choices = rng.integers(0, 4, size=n)
    for i in range(n):
        state = successors[state, choices[i]]
        out[i] = state
    return out


def write_rehearsal_data(root):
    for split, n, seed in (("train", 400_000, 1), ("val_mix", 20_000, 2), ("val_fwe", 10_000, 3)):
        (root / "N" / split).mkdir(parents=True)
        markov_tokens(n, seed).tofile(root / "N" / split / f"{split}_000.bin")
    (root / "N/manifest.json").write_text(json.dumps({"track": "N", "files": []}))
    return root / "N"


class RehearsalTest(unittest.TestCase):
    def test_launch1_chain_end_to_end_with_pod_loss_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_rehearsal_data(root / "data")
            hub = f"file://{root / 'hub'}"
            runs = root / "runs"
            base = ["--plan", "launch1", "--rehearsal", "--hub_repo", hub, "--data_dir", str(data),
                    "--runs", str(runs), "--pod_tag", "rehearsal", "--poll_seconds", "0.2", "--push_minutes", "0.05",
                    "--push_retry_seconds", "0.2"]
            # 1) A pod that dies 100 steps into the stable run (sweep runs are 40 steps, so they finish).
            self.assertEqual(runpod_chain.main(base + ["--max_steps", "100"]), runpod_chain.EXIT["job_failed"])
            first = json.loads((runs / "pod-rehearsal/chain.json").read_text())
            self.assertEqual([o["job"] for o in first["order"]], SWEEP + ["n-s0-stable"])
            pick = json.loads((runs / "stage2-lr-pick/lr_pick.json").read_text())
            self.assertIsNotNone(pick["pick"], pick)
            winner = runpod_chain.sweep_run_name(pick["pick"], 0)
            for name in SWEEP:  # §2.6: losers' local checkpoints freed, only after the store holds them
                self.assertEqual((runs / name / "ckpt.pt").exists(), name == winner, name)
            stable_step = json.loads((runs / "n-s0-stable/ckpt.json").read_text())["step"]
            self.assertEqual(stable_step, 40 + 100)
            # 2) A new pod: nothing local.
            shutil.rmtree(runs)
            self.assertEqual(runpod_chain.main(base), runpod_chain.EXIT["ok"])
            second = json.loads((runs / "pod-rehearsal/chain.json").read_text())
            self.assertEqual([o["job"] for o in second["order"]],
                             SWEEP + ["n-s0-stable", "n-s0-B", "n-s0-C", "n-s0-D"])
            self.assertEqual([o["skipped"] for o in second["order"][:4]], [True] * 4, "finished sweep runs skip")
            seg = json.loads((runs / "n-s0-stable/segment.json").read_text())
            self.assertEqual((seg["resumed_from_step"], seg["step"], seg["finished"]), (140, 320, True))
            self.assertEqual(json.loads((runs / "stage2-lr-pick/lr_pick.json").read_text())["pick"], pick["pick"])
            self.assertTrue(json.loads((runs / "n-s0-stable/stability.json").read_text())["passed"])
            # Arms branch from the stable checkpoint and differ only in schedule.
            for arm in ("B", "C"):
                seg = json.loads((runs / f"n-s0-{arm}/segment.json").read_text())
                self.assertEqual((seg["step"], seg["finished"]), (400, True), arm)
                self.assertTrue(seg["branched_from"].endswith("n-s0-stable/ckpt.pt"), seg["branched_from"])
            self.assertEqual(len(list((runs / "n-s0-C/snapshots").glob("tokens_*.pt"))), 20)
            # Every artefact runpod/PLAN.md promises, in the store (not just on local disk).
            store = hub_store.open_store(hub)
            for name in SWEEP + ["n-s0-stable", "n-s0-B", "n-s0-C"]:
                have = set(store.list(f"runs/{name}"))
                for f in ("ckpt.pt", "ckpt.json", "config.json", "eval.jsonl", "train_log.csv", "segment.json",
                          "stdout.log"):
                    self.assertIn(f"runs/{name}/{f}", have, name)
                evals = [json.loads(l) for l in (runs / name / "eval.jsonl").read_text().splitlines()]
                final = [e for e in evals if e.get("final")]
                self.assertTrue(final and final[-1]["full"], f"{name}: full-val final eval")
                self.assertEqual(final[-1]["val_mix_tokens"], (20_000 // 125) * 124, name)
            self.assertEqual(len([p for p in store.list("runs/n-s0-C/snapshots")]), 20)
            have_d = set(store.list("runs/n-s0-D"))
            for f in ("config.json", "model.safetensors", "merge.json"):
                self.assertIn(f"runs/n-s0-D/{f}", have_d)
            merged = json.loads((runs / "n-s0-D/merge.json").read_text())
            self.assertEqual((merged["k"], merged["eval"]["full"]), (20, True))
            self.assertEqual(len((runs / "n-s0-C/snapshot_evals.jsonl").read_text().splitlines()), 20)
            self.assertIn("runs/stage2-lr-pick/lr_pick.json", set(store.list("runs/stage2-lr-pick")))
            for f in ("pod.json", "disk.csv", "chain.json"):
                self.assertIn(f"runs/pod-rehearsal/{f}", set(store.list("runs/pod-rehearsal")))
            # Progress lines reach stdout.log every 20 steps.
            self.assertIn("loss_ema=", (runs / "n-s0-B/stdout.log").read_text())
            # 3) Delete local again: hub_pull restores a run that resumes at the right step (a no-op here: done).
            shutil.rmtree(runs / "n-s0-B")
            hub_store.pull(store, "n-s0-B", runs / "n-s0-B")
            self.assertEqual(json.loads((runs / "n-s0-B/ckpt.json").read_text())["step"], 400)
            # 4) The committed-logs path: collect the small files from the store, then the figure script renders
            #    every Stage 2/3 figure that seed 0 has logs for (into temp dirs; fixture data, never committed).
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
            import collect_results
            import fig_stage2
            copied = collect_results.collect(store, root / "results")
            self.assertFalse([c for c in copied if c.endswith((".pt", ".safetensors"))], "no weights leave the store")
            self.assertTrue((root / "results/stage2/lr_pick.json").exists())
            self.assertTrue((root / "results/stage3/n-s0-D/merge.json").exists())
            skipped = []
            written = fig_stage2.main(root / "fig", root / "results", out=lambda line: skipped.append(line))
            names = {Path(w).stem for w in written}
            for name in ("stage2_sweep", "stage2_stable_seed0", "stage3_arms_seed0", "stage3_merge_seed0"):
                self.assertIn(name, names, skipped)


if __name__ == "__main__":
    unittest.main()
