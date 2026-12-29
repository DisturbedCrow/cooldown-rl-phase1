"""CPU tests of the Phase 1.5 code paths (W0). Every number here tests the code; none is an experimental result."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rl import grpo, problems as P
from tests.test_rl import StubCharTokenizer, StubGenerator, read_jsonl, small_cfg, tiny_init

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden"
# Wall-clock and memory fields differ run to run; every other field must be equal to the Phase 1 code's output.
TIMING = {"gen_s", "train_s", "sync_s", "step_s", "eval_s", "mem_alloc_gb", "mem_used_gb"}


def strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


class Phase1RegressionTest(unittest.TestCase):
    """Phase 1.5 changes no behaviour of rl.grpo for an existing config (prompt: 'Don't touch Phase 1')."""

    def test_the_phase1_cpu_case_reproduces_the_golden_logs(self):
        from tests.golden.make_grpo_golden import run_case
        with tempfile.TemporaryDirectory() as tmp:
            run = run_case(tmp)
            for name in ("steps.jsonl", "eval.jsonl"):
                want = strip(read_jsonl(GOLDEN / f"grpo_stub_{name}"))
                got = strip(read_jsonl(run / name))
                self.assertEqual(len(got), len(want), name)
                for a, b in zip(got, want):
                    self.assertEqual(a, b, f"{name} step {b.get('step')}")


class MeasureLossTest(unittest.TestCase):
    """W0.5: --measures loss (losses only) and the val_fwe loss set."""

    def test_loss_only_run_on_val_mix_val_fwe_and_tasks(self):
        from analysis.measure import run
        from tests.test_pretrain import tiny
        from train import pretrain
        self.assertEqual(run.MEASURES, ("trace", "eig", "density", "entropy", "interp", "spectra"),
                         "the default measure list (Phase 1) is unchanged")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrain.train(tiny(seq=64, total_tokens=2 * 2 * 2 * 64), root / "A", device="cpu")
            for sub, seed in (("val_mix", 1), ("val_fwe", 2)):
                d = root / "data/N" / sub
                d.mkdir(parents=True)
                np.random.default_rng(seed).integers(0, 256, 4000).astype(np.uint16).tofile(d / "x_000.bin")
            out = root / "loss.json"
            r = run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "loss",
                          "--loss_sets", "val_mix", "val_fwe", "tasks", "--eval_dir", str(root / "data/N/val_mix"),
                          "--fwe_dir", str(root / "**/val_fwe"), "--tokenizer", "bytes", "--batches", "2",
                          "--batch_size", "2", "--micro_batch", "2", "--task_examples", "4", "--task_batch", "4",
                          "--task_kinds", "max", "min", "--task_sizes", '{"max": [2, 3], "min": [2, 3]}',
                          "--device", "cpu"])
            losses = r["models"]["A"]["losses"]
            self.assertEqual(sorted(losses), ["tasks", "val_fwe", "val_mix"])
            self.assertTrue(all(0 < v < 10 for v in losses.values()))
            sets = r["loss_sets"]
            self.assertEqual(sets["val_fwe"]["n_targets"], 2 * 2 * 63)
            self.assertNotEqual(sets["val_fwe"]["tokens_sha256"], sets["val_mix"]["tokens_sha256"])
            for section in ("hessian_trace", "top_eigenvalue", "density", "interpolation"):
                self.assertNotIn(section, r)
            self.assertTrue(json.loads(out.read_text())["meta"]["finished"])
            with self.assertRaises(SystemExit):  # val_fwe without its folder
                run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "loss",
                          "--loss_sets", "val_fwe", "--tokenizer", "bytes", "--device", "cpu"])


# sha256 over the first 3,000 texts of tasks.gen.stream(0, split, marker=...), computed with the 73dbbc4 tasks/gen.py.
STREAM_GOLDEN = {
    ("train", "####"): "250b412d976fe90d75d27e66b4f4a8bb89c925ea51763c94afeb611cc171c8c0",
    ("train", "Final answer:"): "0cf89e9eaa034e16cc46e4f8ba2d6d5c148f629496274063a6ad18e5062f1006",
    ("test", "####"): "a852e33c0c8bbb245c2d07fffcfac4453bd5f337a0b2234a69bf9cea10bd322c",
    ("test", "Final answer:"): "8c47a94a99e9cac12559c6ab6d7b8c0ff53a5fe25fb9d352f0ae5a3e2dfc0479",
}


def solve_ood(question):
    import math
    w = question.split()
    if w[0] == "gcd":
        return str(math.gcd(int(w[1]), int(w[2])))
    if len(w) == 4 and w[1:3] == ["in", "base"]:
        n, k, digits = int(w[0]), int(w[3]), ""
        while True:
            digits = str(n % k) + digits
            n //= k
            if n == 0:
                return digits
    if len(w) == 3 and w[1] == "mod":
        return str(int(w[0]) % int(w[2]))
    if w[0] == "reverse":
        return " ".join(reversed(w[1:]))
    if w[0] == "distinct":
        return str(len(set(w[1:])))
    raise ValueError(question)


class OODTasksTest(unittest.TestCase):
    """W0.8: the OOD kinds are correct, verifiable, held out by the same hash split, and change nothing in Phase 1."""

    def test_pretraining_stream_and_kinds_are_unchanged(self):
        import hashlib
        import itertools
        from tasks import gen
        self.assertEqual(gen.KINDS, ("add", "sub", "mul", "sort", "max", "min", "count"))
        self.assertFalse(set(gen.OOD_KINDS) & set(gen.KINDS))
        for (split, marker), want in STREAM_GOLDEN.items():
            h = hashlib.sha256()
            for ex in itertools.islice(gen.stream(0, split, marker=marker), 3000):
                self.assertIn(ex["kind"], gen.KINDS)
                h.update(ex["text"].encode())
            self.assertEqual(h.hexdigest(), want, (split, marker))

    def test_every_ood_kind_is_right_verifiable_and_split_by_hash(self):
        import random
        from collections import Counter
        from tasks import gen, verify
        rng = random.Random(0)
        for kind in gen.OOD_KINDS:
            splits = Counter()
            answers = Counter()
            for size in gen.OOD_SIZES[kind]:
                for _ in range(300):
                    q, steps, a = gen.make(kind, rng, size)
                    self.assertEqual(a, solve_ood(q), q)
                    text = gen.format_example(q, steps, a)
                    self.assertEqual(verify.reward(text, a), 1.0, text)
                    self.assertEqual(verify.reward(gen.format_example(q, steps, a, "Final answer:"), a,
                                                   "Final answer:"), 1.0)
                    self.assertTrue(text.startswith(f"Q: {q}\nA: "))
                    splits[gen.split_of(q)] += 1
                    answers[a] += 1
            total = sum(splits.values())
            self.assertGreater(splits["test"] / total, 0.03, kind)
            self.assertLess(splits["test"] / total, 0.07, kind)
            self.assertLess(max(answers.values()) / total, 0.25, f"{kind}: one answer dominates")

    def test_task_configs_and_calibration_accept_ood_kinds_after_the_phase1_kinds(self):
        from rl import calibrate
        cfg = P.load_task_config({"version": 1, "tasks": [{"kind": "gcd", "size": 2}, {"kind": "base", "size": 3}]})
        evalset = P.eval_problems(cfg["tasks"], 64, 0)
        self.assertEqual(len({p["question"] for p in evalset}), 64)
        self.assertEqual({p["kind"] for p in evalset}, {"gcd", "base"})
        cells = [{"kind": "mul", "size": 3, "problems": 4, "pass1": 0.25, "pass32": 0.7},
                 {"kind": "gcd", "size": 2, "problems": 4, "pass1": 0.2, "pass32": 0.8}]
        selected, _ = calibrate.choose(cells)
        self.assertEqual(selected, [{"kind": "mul", "size": 3}, {"kind": "gcd", "size": 2}])
        with self.assertRaises(SystemExit):
            P.load_task_config({"version": 1, "tasks": [{"kind": "nope", "size": 2}]})


class KLMeasureTest(unittest.TestCase):
    """W0.6/W1: exact KL(pi || pi_0) along greedy completions."""

    def test_kl_is_zero_for_the_same_model_and_matches_brute_force(self):
        from rl.klmeasure import token_kl
        from rl.policy import load_policy
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            a = tiny_init(Path(tmp) / "a", seed=0)
            b = tiny_init(Path(tmp) / "b", seed=1)
            pa, _, _, pad = load_policy(a, tokenizer=tok)
            pb, _, _, _ = load_policy(b, tokenizer=tok)
            pa.eval(), pb.eval()
            prompts = [tok("Q: 1 + 2\nA:")["input_ids"], tok("Q: max 3 4 5\nA:")["input_ids"]]
            comps = [tok(" 3\n#### 3")["input_ids"], tok(" 5")["input_ids"]]
            same, n = token_kl(pa, pa, prompts, comps, pad, False)
            self.assertEqual(n, sum(len(c) for c in comps))
            self.assertAlmostEqual(same, 0.0, places=6)
            kl, _ = token_kl(pb, pa, prompts, comps, pad, False, micro=1)
            brute, count = 0.0, 0
            with torch.no_grad():
                for p, c in zip(prompts, comps):
                    ids = torch.tensor([list(p) + list(c)])
                    lp = torch.log_softmax(pb(ids).logits[0].float(), -1)
                    lq = torch.log_softmax(pa(ids).logits[0].float(), -1)
                    for t in range(len(p) - 1, len(p) + len(c) - 1):
                        brute += float((lp[t].exp() * (lp[t] - lq[t])).sum())
                        count += 1
            self.assertGreater(kl, 0)
            self.assertAlmostEqual(kl, brute / count, places=5)


class PassKAfterTest(unittest.TestCase):
    """W0.6: pass@k after RL = rl.calibrate report mode on the 512 eval problems, aggregated, plus KL."""

    def test_overall_is_the_problem_weighted_mean_and_kl_to_itself_is_zero(self):
        from rl import passk_after
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init = tiny_init(root / "init")
            stub = StubGenerator(tok, correct_count=lambda q: len(q) % 9)  # 0..8 of 64 samples right
            r = passk_after.run(init, TASKS_FILE(root), root / "out", backend="hf", n=64, ref=init, kl_prompts=4,
                                device="cpu", generator=stub, tokenizer=tok, eval_problems=16)
            cells = r["by_task"].values()
            self.assertEqual(r["overall"]["problems"], 16)
            want = sum(c["pass8"] * c["problems"] for c in cells) / 16
            self.assertAlmostEqual(r["overall"]["pass8"], want, places=12)
            self.assertIn("pass64", r["overall"])
            self.assertAlmostEqual(r["kl"]["kl_exact"], 0.0, places=6)
            self.assertEqual(r["kl"]["kl_prompts"], 4)
            saved = json.loads((root / "out/passk_after.json").read_text())
            self.assertEqual(saved["eval_questions_hash"], r["eval_questions_hash"])
            self.assertTrue((root / "out/calib/calibration.json").exists())


def TASKS_FILE(root):
    path = Path(root) / "tasks.json"
    path.write_text(json.dumps({"version": 1, "tasks": [{"kind": "add", "size": 2}, {"kind": "max", "size": 3}]}))
    return path


class RLSeedKnobTest(unittest.TestCase):
    """W0.3: config `seed` is the rollout/prompt seed; it changes the prompt stream and the sampled completions'
    seeds, never the eval problems or the eval sampling (eval_seed)."""

    def test_seed_changes_prompts_and_rollout_seeds_not_the_eval(self):
        from rl.generation import seed_of

        class SeedRecorder(StubGenerator):
            def generate(self, prompt_ids, n, temperature, max_new_tokens, seed):
                out = super().generate(prompt_ids, n, temperature, max_new_tokens, seed)
                self.calls[-1].update(seed=seed, t=temperature)
                return out

        tok = StubCharTokenizer()
        runs = {}
        with tempfile.TemporaryDirectory() as tmp:
            init = tiny_init(Path(tmp) / "init")
            for seed in (0, 1):
                gen = SeedRecorder(tok)
                cfg = small_cfg(init, steps=2, eval_every=2, seed=seed)
                grpo.train(cfg, Path(tmp) / f"s{seed}", device="cpu", generator=gen, tokenizer=tok)
                runs[seed] = (gen.calls, json.loads((Path(tmp) / f"s{seed}/config.json").read_text()))
        (c0, cfg0), (c1, cfg1) = runs[0], runs[1]
        rollouts0 = [c for c in c0 if c["n"] == 4 and c["t"] == 1.0]
        rollouts1 = [c for c in c1 if c["n"] == 4 and c["t"] == 1.0]
        evals0 = [c for c in c0 if c["n"] in (1, 8)]
        evals1 = [c for c in c1 if c["n"] in (1, 8)]
        self.assertEqual([c["seed"] for c in rollouts0], [seed_of(0, "rollout", s) for s in (1, 2)])
        self.assertEqual([c["seed"] for c in rollouts1], [seed_of(1, "rollout", s) for s in (1, 2)])
        self.assertNotEqual(rollouts0[0]["prompts"], rollouts1[0]["prompts"], "seed changes the prompt stream")
        self.assertEqual(rollouts0[0]["prompts"], [list(x) for x in rollouts0[0]["prompts"]])
        self.assertEqual([(c["seed"], c["prompts"]) for c in evals0], [(c["seed"], c["prompts"]) for c in evals1],
                         "eval problems and eval sampling seeds do not depend on the RL seed")
        self.assertEqual(cfg0["run"]["eval_questions_hash"], cfg1["run"]["eval_questions_hash"])
        self.assertEqual(cfg0["run"]["init_sha256"], cfg1["run"]["init_sha256"])
        batch0 = P.rl_batch(TASKS_DICT["tasks"], 4, 0, 1)
        batch1 = P.rl_batch(TASKS_DICT["tasks"], 4, 1, 1)
        self.assertNotEqual([p["question"] for p in batch0], [p["question"] for p in batch1])


TASKS_DICT = {"version": 1, "tasks": [{"kind": "add", "size": 2}, {"kind": "max", "size": 3}]}


class ExtensionTest(unittest.TestCase):
    """W0.2: `steps` is not part of a run's identity, so `--set steps=<new total>` on the same --out continues the
    same prompt stream and optimizer state: a 3 -> 6 extension equals an uninterrupted 6-step run."""

    def test_extension_reproduces_the_first_rows_and_continues_like_one_run(self):
        from train.load import load_model
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init = tiny_init(root / "init")
            whole = small_cfg(init, steps=6, eval_every=3, keep_every=3, keep_checkpoints=1)
            grpo.train(whole, root / "whole", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            first = small_cfg(init, steps=3, eval_every=3, keep_every=3, keep_checkpoints=1)
            grpo.train(first, root / "ext", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            rows3 = (root / "ext/steps.jsonl").read_text()
            evals3 = (root / "ext/eval.jsonl").read_text()
            gen = StubGenerator(tok)
            summary = grpo.train({**first, "steps": 6}, root / "ext", device="cpu", generator=gen, tokenizer=tok)
            self.assertEqual((summary["resumed_from_step"], summary["step"], summary["finished"]), (3, 6, True))
            self.assertTrue((root / "ext/steps.jsonl").read_text().startswith(rows3), "rows 1-3 byte-identical")
            self.assertTrue((root / "ext/eval.jsonl").read_text().startswith(evals3))
            rollout_calls = [c for c in gen.calls if c["n"] == 4]
            want = [encode_batch(tok, step) for step in (4, 5, 6)]
            self.assertEqual([c["prompts"] for c in rollout_calls], want, "the prompt stream continues at step 4")
            a, b = strip(read_jsonl(root / "whole/steps.jsonl")), strip(read_jsonl(root / "ext/steps.jsonl"))
            for ra, rb in zip(a, b):
                for key in ("reward_mean", "loss", "kl", "update_norm"):
                    self.assertAlmostEqual(ra[key], rb[key], places=6, msg=(ra["step"], key))
            sa = torch.load(root / "whole/checkpoints/step_000006/trainer_state.pt", weights_only=False)
            sb = torch.load(root / "ext/checkpoints/step_000006/trainer_state.pt", weights_only=False)
            for ka, kb in zip(sa["opt"]["state"].values(), sb["opt"]["state"].values()):
                self.assertTrue(torch.allclose(ka["exp_avg_sq"], kb["exp_avg_sq"], atol=1e-9))
            ma, _ = load_model(root / "whole/checkpoints/step_000006")
            mb, _ = load_model(root / "ext/checkpoints/step_000006")
            for (n, x), (_, y) in zip(ma.state_dict().items(), mb.state_dict().items()):
                self.assertTrue(torch.allclose(x, y, atol=1e-6), n)
            # keep_every=3 with keep_checkpoints=1: the boundary step_000003 survives with its optimizer state
            kept = sorted(d.name for d in (root / "whole/checkpoints").iterdir())
            self.assertEqual(kept, ["step_000003", "step_000006"])
            self.assertTrue((root / "whole/checkpoints/step_000003/trainer_state.pt").exists())

    def test_keep_every_default_prunes_like_phase1_and_is_not_an_identity_key(self):
        self.assertIn("keep_every", grpo.NON_IDENTITY_KEYS)
        self.assertEqual(grpo.DEFAULTS["keep_every"], 0)
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small_cfg(tiny_init(root / "init"), steps=4, eval_every=0, keep_checkpoints=1)
            grpo.train(cfg, root / "run", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual(sorted(d.name for d in (root / "run/checkpoints").iterdir()), ["step_000004"])

    def test_rl_pod_keeps_state_only_when_the_job_says_so(self):
        from unittest import mock
        from train import rl_pod
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in ("a", "b"):
                run = work / "rl" / name
                ck = run / "checkpoints/step_000002"
                ck.mkdir(parents=True)
                (ck / "trainer_state.pt").write_bytes(b"x")
                (ck / "model.safetensors").write_bytes(b"x")
                (run / "segment.json").write_text(json.dumps({"finished": True}))
            jobs = [{"name": "a", "init": "x", "lr": 1e-5}, {"name": "b", "init": "x", "lr": 1e-5, "keep_state": True}]
            with mock.patch("tools.colab_rl.main", return_value=0):
                rl_pod.main(["--jobs", json.dumps(jobs), "--work", str(work)])
            self.assertFalse((work / "rl/a/checkpoints/step_000002/trainer_state.pt").exists())
            self.assertTrue((work / "rl/b/checkpoints/step_000002/trainer_state.pt").exists())


def encode_batch(tok, step):
    return [tok(f"Q: {p['question']}\nA:")["input_ids"] for p in P.rl_batch(TASKS_DICT["tasks"], 4, 0, step)]


def fake_run(root, name, pass1_of_step, steps_to=300, zero_adv=0.5, entropy=0.05):
    """A run folder with eval.jsonl every 25 steps and steps.jsonl every step (synthetic, for decide.py tests)."""
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "eval.jsonl").write_text("".join(json.dumps({"step": s, "pass1": pass1_of_step(s)}) + "\n"
                                          for s in range(0, steps_to + 1, 25)))
    (d / "steps.jsonl").write_text("".join(json.dumps({"step": s, "zero_adv_group_frac": zero_adv(s) if callable(zero_adv)
                                                       else zero_adv, "entropy": entropy}) + "\n"
                                           for s in range(1, steps_to + 1)))
    return str(d)


class DecideTest(unittest.TestCase):
    """W0.9: the decision rules on synthetic curves."""

    def test_r1_flat_set_stops_closing_set_continues_dead_run_counts_as_flat(self):
        from analysis.phase15 import decide as D
        with tempfile.TemporaryDirectory() as tmp:
            flat = {"name": "flat", "arms": {"A": [fake_run(tmp, f"a{s}", lambda t, s=s: 0.80 + 0.001 * s) for s in range(3)],
                                             "B": [fake_run(tmp, f"b{s}", lambda t, s=s: 0.84 + 0.001 * s) for s in range(3)]},
                    "pairs": [["B", "A"]]}
            r = D.r1(flat, 300)
            self.assertTrue(r["saturated"], r)
            self.assertEqual(len(r["arms"]["A"]["steps"]), 8)
            self.assertEqual(r["arms"]["A"]["steps"][0], 125)
            self.assertAlmostEqual(r["pairs"]["B-A"]["gap"], 0.04)
            # A still rising 0.03 per 100 steps: A not flat, the gap not settled
            closing = {"name": "closing", "arms": {"A": [fake_run(tmp, f"c{s}", lambda t: 0.5 + 0.0003 * t) for s in range(3)],
                                                   "B": [fake_run(tmp, f"d{s}", lambda t: 0.85) for s in range(3)]},
                       "pairs": [["B", "A"]]}
            r = D.r1(closing, 300)
            self.assertFalse(r["saturated"])
            self.assertAlmostEqual(r["arms"]["A"]["rise200"], 0.06, places=6)
            self.assertAlmostEqual(r["pairs"]["B-A"]["gaprise200"], -0.06, places=6)
            self.assertEqual(r["outcome"], "continue: another 300 steps")
            self.assertTrue(D.r1(closing, 300)["arms"]["B"]["flat"])
            # every run of A signal-dead on the last 50 steps: A counts as flat even while its curve moves
            dead = {"name": "dead", "arms": {"A": [fake_run(tmp, f"e{s}", lambda t: 0.5 + 0.0003 * t, zero_adv=0.95)
                                                   for s in range(3)]}, "pairs": []}
            r = D.r1(dead, 300)
            self.assertEqual(r["arms"]["A"]["signal_dead"], [True] * 3)
            self.assertTrue(r["arms"]["A"]["flat"])
            # dead only before the last 50 steps is not dead
            early = fake_run(tmp, "f0", lambda t: 0.8, zero_adv=lambda t: 0.95 if t < 200 else 0.5)
            self.assertFalse(D.signal_dead(early, 300))
            long = {"name": "cap", "arms": {"A": [fake_run(tmp, f"g{s}", lambda t: 0.3 + 0.0003 * t, steps_to=1500)
                                                  for s in range(3)]}, "pairs": []}
            self.assertEqual(D.r1(long, 1500)["outcome"], "cap reached: not saturated at 1,500 steps")
            self.assertEqual(D.r1(long, 1200)["outcome"], "continue: another 300 steps")

    def test_r2_collapse_needs_all_three_clauses(self):
        from analysis.phase15 import decide as D
        with tempfile.TemporaryDirectory() as tmp:
            run = fake_run(tmp, "x", lambda t: 0.80, zero_adv=0.85, entropy=0.003)
            self.assertTrue(D.r2(run, 300, 0.99)["collapsed"])
            self.assertFalse(D.r2(run, 300, 0.85)["collapsed"], "pass1 within 0.10 of pass@64")
            run2 = fake_run(tmp, "y", lambda t: 0.80, zero_adv=0.5, entropy=0.003)
            self.assertFalse(D.r2(run2, 300, 0.99)["collapsed"], "groups still mixed")

    def test_r3_r5_r7_outcomes(self):
        from analysis.phase15 import decide as D
        with tempfile.TemporaryDirectory() as tmp:
            base = [fake_run(tmp, f"b{s}", lambda t, s=s: 0.776 + 0.01 * (s - 1)) for s in range(3)]
            up = [fake_run(tmp, f"u{s}", lambda t, s=s: 0.81 + 0.01 * (s - 1)) for s in range(3)]
            same = [fake_run(tmp, f"s{s}", lambda t, s=s: 0.79 + 0.01 * (s - 1)) for s in range(3)]
            down = [fake_run(tmp, f"d{s}", lambda t, s=s: 0.70) for s in range(3)]
            self.assertTrue(D.r3(up, base)["outcome"].startswith("move"))
            self.assertIn("edge check", D.r3(same, base)["outcome"])
            self.assertIn("interior", D.r3(down, base)["outcome"])
            b6 = [fake_run(tmp, f"B{s}", lambda t, s=s: 0.84 + 0.005 * s) for s in range(6)]
            eq6 = [fake_run(tmp, f"E{s}", lambda t, s=s: 0.84 + 0.005 * s + (0.002 if s % 2 else -0.002)) for s in range(6)]
            neg6 = [fake_run(tmp, f"N{s}", lambda t, s=s: 0.81 + 0.005 * s + (0.003 if s % 2 else -0.003)) for s in range(6)]
            r = D.r5(eq6, b6, 300)
            self.assertEqual(r["outcome"], "equivalent")
            self.assertEqual(r["n"], 6)
            self.assertAlmostEqual(r["ci90"][1] - r["mean"], D.T95[5] * r["sd"] / 6 ** 0.5)
            self.assertTrue(D.r5(neg6, b6, 300)["outcome"].startswith("non-equivalent"))
            self.assertIn("underpowered", D.r5(eq6[:3], b6[:3], 300)["outcome"])
            orig = fake_run(tmp, "o", lambda t: 0.80)
            repl = fake_run(tmp, "r", lambda t: 0.84)
            r = D.r7([(orig, repl)], {"A": [orig, fake_run(tmp, "r1", lambda t: 0.81), fake_run(tmp, "r2", lambda t: 0.79)]})
            self.assertTrue(r["fail"], "hardware differs by 0.04 > 0.03")
            self.assertIn("not a NO-GO", r["outcome"])
            r = D.r7([], {"A": [orig, fake_run(tmp, "r3", lambda t: 0.81), fake_run(tmp, "r4", lambda t: 0.79)]})
            self.assertFalse(r["fail"])
            self.assertAlmostEqual(r["rl_seed"]["A"]["sd"], 0.01)

    def test_log_appends_one_row_per_application(self):
        from analysis.phase15 import decide as D
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "decisions.jsonl"
            with mock.patch.object(D, "LOG", log):
                D.log("R3", {"x": 1}, {"outcome": "keep"}, ["run"])
                D.log("R1", {"x": 2}, {"outcome": "continue"}, ["run"])
            rows = read_jsonl(log)
            self.assertEqual([r["rule"] for r in rows], ["R3", "R1"])
            self.assertEqual(set(rows[0]), {"time", "rule", "inputs", "outcome", "result", "runs_affected"})


class SFTTest(unittest.TestCase):
    """W0.7: sft/sft.py on the tiny shape (stub tokenizer and generator; no number here is a result)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for sub, seed in (("val_mix", 1), ("val_fwe", 2)):
            d = self.root / "data" / sub
            d.mkdir(parents=True)
            np.random.default_rng(seed).integers(0, 256, 6000).astype(np.uint16).tofile(d / "x_000.bin")
        self.init = tiny_init(self.root / "init")
        self.tok = StubCharTokenizer()

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, **kw):
        from sft import sft
        base = dict(init=str(self.init), task_config=TASKS_DICT, lr=1e-3, steps=3, examples_per_step=8,
                    eval_every=1, eval_problems=8, eval_samples=8, max_new_tokens=24, kl_prompts=4, loss_batches=2,
                    loss_batch_size=2, loss_seq=64, task_examples=8, micro_batch=4, ckpt_every=1,
                    val_mix_dir=str(self.root / "data/val_mix"), val_fwe_dir=str(self.root / "data/val_fwe"))
        base.update(kw)
        return sft.make_config(**base)

    def test_end_to_end_logs_kl_update_norm_and_forgetting_losses(self):
        from sft import sft
        s = sft.train(self.cfg(), self.root / "run", device="cpu", generator=StubGenerator(self.tok), tokenizer=self.tok)
        self.assertEqual((s["step"], s["finished"]), (3, True))
        evals = read_jsonl(self.root / "run/eval.jsonl")
        self.assertEqual([e["step"] for e in evals], [0, 1, 2, 3])
        self.assertAlmostEqual(evals[0]["kl_exact"], 0.0, places=6)
        self.assertEqual(evals[0]["update_norm"], 0.0)
        self.assertGreater(evals[-1]["update_norm"], 0)
        self.assertGreater(evals[-1]["kl_exact"], 0)
        for e in evals:
            for k in ("pass1", "pass8", "pass1_greedy", "loss_val_mix", "loss_val_fwe", "loss_tasks"):
                self.assertIn(k, e)
        steps = read_jsonl(self.root / "run/steps.jsonl")
        self.assertEqual([r["step"] for r in steps], [1, 2, 3])
        self.assertTrue(all(r["tokens"] > 0 and math.isfinite(r["loss"]) for r in steps))
        cfg = json.loads((self.root / "run/config.json").read_text())
        self.assertEqual(set(cfg["run"]["loss_sets"]), {"val_mix", "val_fwe", "tasks"})
        self.assertTrue(cfg["run"]["init_sha256"])

    def test_lr_zero_leaves_the_weights_byte_identical(self):
        from sft import sft
        from train.load import load_model
        sft.train(self.cfg(lr=0.0, eval_every=0), self.root / "zero", device="cpu", generator=StubGenerator(self.tok),
                  tokenizer=self.tok)
        a, _ = load_model(self.init)
        b, _ = load_model(self.root / "zero/checkpoints/step_000003")
        for (n, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.equal(x, y), n)

    def test_resume_equals_one_run_and_a_new_recipe_is_refused(self):
        from sft import sft
        from train.load import load_model
        sft.train(self.cfg(eval_every=0), self.root / "one", device="cpu", generator=StubGenerator(self.tok), tokenizer=self.tok)
        sft.train(self.cfg(eval_every=0, steps=2), self.root / "two", device="cpu", generator=StubGenerator(self.tok),
                  tokenizer=self.tok)
        r = sft.train(self.cfg(eval_every=0, steps=3), self.root / "two", device="cpu",
                      generator=StubGenerator(self.tok), tokenizer=self.tok)
        self.assertEqual(r["resumed_from_step"], 2)
        a, _ = load_model(self.root / "one/checkpoints/step_000003")
        b, _ = load_model(self.root / "two/checkpoints/step_000003")
        for (n, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.allclose(x, y, atol=1e-6), n)
        self.assertEqual([r["step"] for r in read_jsonl(self.root / "two/steps.jsonl")], [1, 2, 3])
        with self.assertRaises(SystemExit):
            sft.train(self.cfg(eval_every=0, steps=4, lr=2e-3), self.root / "two", device="cpu",
                      generator=StubGenerator(self.tok), tokenizer=self.tok)

    def test_gold_examples_are_the_rl_prompts_with_solution_targets_and_the_track_marker(self):
        from sft import sft
        ex = sft.gold_examples(TASKS_DICT["tasks"], 8, 0, 5, "####", self.tok, 0)
        batch = P.rl_batch(TASKS_DICT["tasks"], 8, 0, 5)
        for (ids, n_prompt), p in zip(ex, batch):
            self.assertEqual(self.tok.decode(ids[:n_prompt]), f"Q: {p['question']}\nA:")
            self.assertEqual(self.tok.decode(ids[n_prompt:]), p["text"][len(f"Q: {p['question']}\nA:"):])
            self.assertEqual(ids[-1], 0, "EOS is trained")
        s_ex = sft.gold_examples(TASKS_DICT["tasks"], 8, 0, 5, "Final answer:", self.tok, 0)
        text = self.tok.decode(s_ex[0][0])
        self.assertTrue(text.endswith(f"\nFinal answer: {batch[0]['answer']}"))
        self.assertNotIn("####", text)


class LeakScanTest(unittest.TestCase):
    """W0.8: the OOD question patterns hit their own kind only, never a pretraining task document."""

    def test_patterns_are_specific_and_pretraining_tasks_never_match(self):
        import itertools
        import random
        from tasks import gen, ood_leak_scan as L
        rng = random.Random(1)
        for kind in gen.OOD_KINDS:
            q, steps, a = gen.make(kind, rng, list(gen.OOD_SIZES[kind])[1])
            r = L.scan([gen.format_example(q, steps, a)])
            self.assertEqual(r["docs_with_question_pattern"], {k: int(k == kind) for k in gen.OOD_KINDS}, q)
        pre = L.scan(ex["text"] for ex in itertools.islice(gen.stream(0, "train"), 5000))
        self.assertEqual(pre["documents"], 5000)
        self.assertEqual(set(pre["docs_with_question_pattern"].values()), {0})
        web = L.scan(["Euclid: the gcd of 12 and 18 is 6.", "Write 5 in base 2.", "Q: what is 7 mod 3?"])
        self.assertEqual(set(web["docs_with_question_pattern"].values()), {0})
        v = L.verdict({"regen": pre, "fwe": {"documents": 100000, "docs_with_question_pattern": {k: (11 if k == "mod" else 3)
                                                                                                  for k in gen.OOD_KINDS}}})
        self.assertFalse(v["mod"]["pass"], "11 of 100,000 documents > 0.01%")
        self.assertTrue(v["gcd"]["pass"])

    def test_shard_texts_splits_at_eos_and_decodes(self):
        from tasks import ood_leak_scan as L

        class Tok:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(i) for i in ids if i)

            def batch_decode(self, rows, skip_special_tokens=True):
                return [self.decode(r) for r in rows]

        docs = ["Q: gcd 12 18\nA: x", "hello", "Q: 9 in base 2"]
        ids = []
        for d in docs:
            ids += [ord(c) for c in d] + [0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.bin"
            np.array(ids, dtype=np.uint16).tofile(path)
            self.assertEqual(list(L.shard_texts(path, Tok(), 0, chunk=7)), docs)


class OffPolicyUpdatesTest(unittest.TestCase):
    """W0.4: updates_per_batch k > 1 (W5): pi_old is the batch-start policy for all k passes, the ratio leaves 1
    after the first update, the clip binds, and the loss equals a hand-written PPO-clip reference."""

    def test_policy_loss_equals_a_reference_ppo_clip(self):
        gen = torch.Generator().manual_seed(0)
        logp = torch.randn(50, generator=gen) * 0.3
        old = torch.randn(50, generator=gen) * 0.3
        adv = torch.randn(50, generator=gen)
        ref_lp = torch.randn(50, generator=gen) * 0.3
        for kl in (0.0, 0.05):
            got, clipped = grpo.policy_loss(logp, old, adv, 400, 0.2, ref_lp, kl)
            want, n_clip = 0.0, 0
            for lp, ol, a, rl in zip(logp.tolist(), old.tolist(), adv.tolist(), ref_lp.tolist()):
                r = math.exp(lp - ol)
                rc = min(max(r, 0.8), 1.2)
                want += -min(r * a, rc * a)
                n_clip += rc * a < r * a
                if kl:
                    d = rl - lp
                    want += kl * (math.exp(d) - d - 1)
            self.assertAlmostEqual(float(got), want / 400, places=6)
            self.assertEqual(clipped, n_clip)

    def test_k_updates_keep_pi_old_fixed_and_go_off_policy(self):
        from unittest import mock
        from rl.policy import load_policy
        import copy as _copy
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            for k in (2, 4):
                policy, _, _, pad = load_policy(tiny_init(Path(tmp) / f"i{k}"), tokenizer=tok)
                ref = _copy.deepcopy(policy).eval()
                opt = torch.optim.AdamW(policy.parameters(), lr=3e-2)
                prompts = [tok(f"Q: {i} + 1\nA:")["input_ids"] for i in range(4)]
                comps = [[tok(f" {i + 1}\n#### {i + j}")["input_ids"] for j in range(4)] for i in range(4)]
                adv = [[1.0, -1.0, 0.5, -0.5] for _ in range(4)]
                cfg = small_cfg(str(Path(tmp) / f"i{k}"), updates_per_batch=k, micro_batch=8, prompts_per_step=4,
                                group_size=4)
                calls = []
                real = grpo.policy_loss

                def spy(logp, old, *a, **kw):
                    calls.append((logp.detach().clone(), old.detach().clone()))
                    return real(logp, old, *a, **kw)

                with mock.patch.object(grpo, "policy_loss", spy):
                    m = grpo.optimise(policy, ref, opt, None, prompts, comps, adv, cfg, 1, False, pad)
                chunks = len(calls) // k
                self.assertEqual(len(calls), k * chunks)
                for c in range(chunks):
                    first_lp, first_old = calls[c]
                    self.assertTrue(torch.equal(first_lp, first_old), "pass 1 is on-policy: ratio 1")
                    for it in range(1, k):
                        lp, old = calls[it * chunks + c]
                        self.assertTrue(torch.equal(old, first_old), "pi_old stays the batch-start policy")
                        self.assertGreater(float((lp - old).abs().max()), 1e-4, "later passes are off-policy")
                self.assertGreater(m["clip_frac"], 0)
                self.assertEqual(m["skipped"], 0)


class R4FreezeTest(unittest.TestCase):
    """W4: R4 picks per kind from seed-0 A's and B's sweeps; the frozen config comes from the tool."""

    @staticmethod
    def cells(table):
        return [{"kind": k, "size": s, "problems": 32, "pass64": p64, "max_len_frac": mlf}
                for (k, s), (p64, mlf) in table.items()]

    def test_r4_rules(self):
        from rl import calibrate as C
        a = self.cells({("gcd", 2): (0.6, 0), ("gcd", 3): (0.2, 0), ("gcd", 4): (0.05, 0),
                        ("base", 2): (0.04, 0), ("base", 3): (0.01, 0),
                        ("mod", 2): (0.5, 0), ("mod", 3): (0.3, 0),
                        ("reverse", 4): (0.9, 0)})
        b = self.cells({("gcd", 2): (0.9, 0), ("gcd", 3): (0.5, 0.2), ("gcd", 4): (0.35, 0),
                        ("base", 2): (0.4, 0), ("base", 3): (0.3, 0),
                        ("mod", 2): (0.95, 0), ("mod", 3): (0.8, 0),
                        ("reverse", 4): (0.99, 0)})
        sel, dec = C.r4_choose(a, b, ["gcd", "base", "mod", "reverse"])
        self.assertEqual(dec["gcd"]["size"], 3, "gcd 3: B 0.50 in band, A 0.20 >= 0.10 (gcd 4 has A 0.05)")
        self.assertEqual(dec["gcd"]["max_new_tokens"], 384, "B max_len_frac 0.2 > 0.10")
        self.assertTrue(dec["base"]["discarded"], "A < 0.05 at every size")
        self.assertEqual(dec["mod"]["size"], 2, "no size in both bands: smallest with A >= 0.10")
        self.assertIn("smallest size", dec["mod"]["rule"])
        self.assertEqual(sel, [{"kind": "gcd", "size": 3}, {"kind": "mod", "size": 2}], "first two not discarded")

    def test_freeze_writes_a_config_rl_grpo_accepts_and_enforces_max_new_tokens(self):
        from rl import calibrate as C
        a = self.cells({("gcd", 2): (0.3, 0), ("dedupe", 5): (0.4, 0)})
        b = self.cells({("gcd", 2): (0.45, 0.3), ("dedupe", 5): (0.35, 0)})
        with tempfile.TemporaryDirectory() as tmp:
            dirs = {}
            for arm, cells in (("A", a), ("B", b), ("C", a)):
                d = Path(tmp) / arm
                d.mkdir()
                (d / "calibration.json").write_text(json.dumps({"model": arm, "split": "val", "samples_per_problem": 64,
                                                                "problems_per_cell": 32, "cells": cells}))
                dirs[arm] = str(d)
            out, low = Path(tmp) / "ood.json", Path(tmp) / "ood_low.json"
            C.main(["--freeze-r4", "--arms", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(out),
                    "--low-out", str(low), "--kinds", "gcd", "dedupe"])
            frozen = json.loads(out.read_text())
            self.assertEqual(frozen["tasks"], [{"kind": "gcd", "size": 2}, {"kind": "dedupe", "size": 5}])
            self.assertEqual(frozen["max_new_tokens"], 384)
            self.assertTrue(low.exists(), "both chosen cells have B pass@64 in [0.30, 0.50]")
            init = tiny_init(Path(tmp) / "init")
            with self.assertRaises(SystemExit):
                grpo.validate(grpo.make_config(init=str(init), lr=1e-5, task_config=frozen))
            grpo.validate(grpo.make_config(init=str(init), lr=1e-5, task_config=frozen, max_new_tokens=384))


class R1WatchTest(unittest.TestCase):
    """A9.2: the R1 watcher decides each boundary on curves truncated at S, logs it, and marks a saturated set."""

    def test_flat_set_is_stopped_at_its_first_saturated_boundary(self):
        from unittest import mock
        from analysis.phase15 import decide as D
        from tools import p15_r1_watch as W
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = root / "results/phase15/w3c"
            # A rises until step 450 then is flat; B flat from the start: saturated at 900, not at 600 (window 425-600
            # still has A rising), and never at 300.
            def a(t):
                return 0.5 + 0.0006 * min(t, 450)
            names = {"A": [f"a{s}" for s in range(3)], "B": [f"b{s}" for s in range(3)]}
            for arm, ns in names.items():
                for n in ns:
                    fake_run(res, n, a if arm == "A" else (lambda t: 0.85), steps_to=1500)
                    (res / n / "segment.json").write_text(json.dumps({"finished": True}))
            (root / "configs/phase15").mkdir(parents=True)
            (root / "configs/phase15/r1_sets.json").write_text(json.dumps(
                {"set1": {"wave": "w3c", "arms": names, "pairs": [["B", "A"]]}}))
            (root / "runs/dispatch15").mkdir(parents=True)
            (root / "runs/dispatch15/state.json").write_text(json.dumps({"running": {}}))
            (root / "runs/dispatch15/workers.json").write_text("{}")
            with mock.patch.multiple(W, ROOT=root, SETS=root / "configs/phase15/r1_sets.json", LIVE=root / "runs/r1live",
                                     D15=root / "runs/dispatch15"), mock.patch.object(D, "LOG", root / "decisions.jsonl"):
                state = W.main(["--once", "--dry_run"])
            self.assertEqual(state["set1"]["stopped"]["S"], 900)
            self.assertEqual(state["set1"]["decided"], [300, 600, 900])
            rows = read_jsonl(root / "decisions.jsonl")
            self.assertEqual([r["outcome"] for r in rows],
                             ["continue: another 300 steps", "continue: another 300 steps", "stop: saturated"])
            marker = json.loads((res / "a0/r1_stop.json").read_text())
            self.assertEqual(marker["saturation_step"], 900)


class ColabLaneTest(unittest.TestCase):
    """A11/A12: a Colab lane's payload carries loss.json (W5 forgetting) and the collector files Phase 1.5 runs under
    results/phase15/<wave>/<name>/."""

    def test_loss_json_round_trip_and_destination(self):
        import base64
        import gzip
        import re
        from tools import colab_collect, colab_rl
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rl"
            run = out / "rl-p15-w5-n-s0-A-lr3e-5-k4"
            run.mkdir(parents=True)
            (run / "segment.json").write_text('{"finished": true}')
            (run / "loss.json").write_text('{"models": {"pre": {"losses": {"val_fwe": 3.27}}}}')
            payload = colab_rl.pack(out, run.name, 0, 1.0, Path(tmp) / "none.log")
            self.assertIn("loss.json", payload)
            blob = base64.b64encode(gzip.compress(json.dumps(payload).encode())).decode()
            written, _ = colab_collect.collect(f"@@RESULT rl-{run.name} {blob}\n", results=Path(tmp) / "results")
            dest = Path(tmp) / "results/phase15/w5" / run.name
            self.assertEqual(written, [f"rl-{run.name}"])
            self.assertEqual(json.loads((dest / "loss.json").read_text())["models"]["pre"]["losses"]["val_fwe"], 3.27)
            self.assertTrue(re.search(r"post_measure\(", Path(colab_rl.__file__).read_text()))


class RestampAccumTest(unittest.TestCase):
    """W7 (A5): a step-0 converted checkpoint's accum is re-stamped; a trained checkpoint never is."""

    def test_step0_only(self):
        from train import runpod_chain as RC
        with tempfile.TemporaryDirectory() as tmp:
            for step, want in ((0, 64), (5, 16)):
                d = Path(tmp) / f"c{step}"
                d.mkdir()
                torch.save({"step": step, "config": {"accum": 16, "data_id": "x"}}, d / "ckpt.pt")
                (d / "ckpt.json").write_text(json.dumps({"config": {"accum": 16}}))
                RC.restamp_accum_step0(d, 64)
                self.assertEqual(torch.load(d / "ckpt.pt", weights_only=False)["config"]["accum"], want)
                self.assertEqual(json.loads((d / "ckpt.json").read_text())["config"]["accum"], want)
            self.assertIsNone(RC.restamp_accum_step0(Path(tmp) / "c0", 64), "already 64: no-op")


class W2G3Test(unittest.TestCase):
    """G3's matched-accuracy forgetting (A3.9): linear interpolation where pass1 first reaches a*."""

    def test_forget_at(self):
        from analysis.phase15 import w2
        rows = [{"step": 0, "pass1": 0.70, "loss_val_fwe": 3.00}, {"step": 25, "pass1": 0.74, "loss_val_fwe": 3.01},
                {"step": 50, "pass1": 0.80, "loss_val_fwe": 3.04}]
        self.assertAlmostEqual(w2.forget_at(rows, 0.77), 0.025)   # halfway between 25 and 50: 3.01 + 0.5*0.03 - 3.00
        self.assertEqual(w2.forget_at(rows, 0.65), 0.0)           # starts above a*
        self.assertIsNone(w2.forget_at(rows, 0.90))               # never reaches a*


class LaneSeedTest(unittest.TestCase):
    """tools/colab_rl.py takes the weights dataset's seed from the init file, whatever the job name holds."""

    def test_init_seed(self):
        from tools import colab_rl
        for name, init, seed in (("p15-w4-sft-n-s2-B-lr3e-5", "n-s2-B.pt", 2), ("rl-p15-w3c-n-s1-A-lr3e-5", "n-s1-stable.pt", 1),
                                 ("rl-p15-w3b-n-s0-A-lr3e-5-rlseed2", "n-s0-stable.pt", 0), ("p15-w2x-n-s5-C-lr3e-4", "n-s5-C.pt", 5)):
            self.assertEqual(colab_rl.init_seed({"name": name, "init": init}), seed)


class LaneHubInitTest(unittest.TestCase):
    """tools/colab_rl.py: init "hub:<run>" downloads runs/<run>/ckpt.pt once into <work>/weights/<run>/."""

    def test_hub_weights(self):
        from unittest import mock
        from tools import colab_rl
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cached.pt"
            src.write_bytes(b"ckpt")
            calls = []
            fake = lambda repo, f: calls.append((repo, f)) or str(src)
            with mock.patch("huggingface_hub.hf_hub_download", fake):
                p1 = colab_rl.hub_weights("s15-B", tmp)
                p2 = colab_rl.hub_weights("s15-B", tmp)
            self.assertEqual(p1, Path(tmp) / "weights/s15-B/ckpt.pt")
            self.assertEqual(p1.read_bytes(), b"ckpt")
            self.assertEqual(calls, [(colab_rl.HUB, "runs/s15-B/ckpt.pt")])  # second call: already there
            self.assertEqual(p1, p2)
            from huggingface_hub.errors import EntryNotFoundError
            snap = Path(tmp) / "snap"
            (snap / "runs/s15-D").mkdir(parents=True)
            (snap / "runs/s15-D/model.safetensors").write_bytes(b"w")
            (snap / "runs/s15-D/config.json").write_text("{}")
            def missing(repo, f):
                raise EntryNotFoundError("no ckpt.pt")
            with mock.patch("huggingface_hub.hf_hub_download", missing), \
                    mock.patch("huggingface_hub.snapshot_download", lambda repo, **k: str(snap)):
                d = colab_rl.hub_weights("s15-D", tmp)
            self.assertEqual(d, Path(tmp) / "weights/s15-D")
            self.assertEqual(sorted(f.name for f in d.iterdir()), ["config.json", "model.safetensors"])


class R4W7Test(unittest.TestCase):
    """W7 (A3.16): R4 with B's pass@1 capped at 0.70; the calibration's marker is kept in the frozen config."""

    def test_cap_and_marker(self):
        from rl import calibrate as C
        def cell(kind, size, a64, b64, b1):
            return {"kind": kind, "size": size, "problems": 32, "pass64": b64, "pass1": b1, "max_len_frac": 0.0}, \
                   {"kind": kind, "size": size, "problems": 32, "pass64": a64, "pass1": 0.01, "max_len_frac": 0.0}
        b, a = zip(*[cell("add", 5, 0.5, 0.45, 0.80), cell("add", 7, 0.3, 0.40, 0.30), cell("sub", 4, 0.2, 0.50, 0.75)])
        sel, dec = C.r4_choose(list(a), list(b), ["add", "sub"], take=2, b_pass1_max=0.70)
        self.assertEqual(sel, [{"kind": "add", "size": 7}])   # add 5 dropped (B pass@1 0.80); add 7 kept
        self.assertTrue(dec["sub"]["discarded"])              # sub: B's pass@1 > 0.70 at every size
        sel0, _ = C.r4_choose(list(a), list(b), ["add"], take=1)
        self.assertEqual(sel0, [{"kind": "add", "size": 5}])  # without the cap: nearest B pass@64 0.45
        with tempfile.TemporaryDirectory() as tmp:
            for arm, cells in (("A", a), ("B", b)):
                Path(tmp, arm).mkdir()
                Path(tmp, arm, "calibration.json").write_text(json.dumps(
                    {"model": arm, "split": "val", "samples_per_problem": 64, "problems_per_cell": 32,
                     "marker": "Final answer:", "cells": list(cells)}))
            frozen, _ = C.freeze_r4({"A": f"{tmp}/A", "B": f"{tmp}/B"}, f"{tmp}/out.json", ["add", "sub"], take=3,
                                    b_pass1_max=0.70, min_take=1)
            self.assertEqual(frozen["marker"], "Final answer:")
            self.assertEqual(frozen["tasks"], [{"kind": "add", "size": 7}])


class W7SFTDataTest(unittest.TestCase):
    def test_track_s_val_shards_and_jobs(self):
        from tools.p15_sft_job import track_s_val_files
        root = Path(__file__).resolve().parents[1]
        files = track_s_val_files(json.loads((root / "results/stage1/S-manifest-final.json").read_text()))
        self.assertEqual(sorted(files), ["cosmopedia_v2_000.bin", "finemath_4plus_000.bin", "smollm_fwe_dedup_000.bin",
                                         "tasks_000.bin"])
        self.assertTrue(all(len(v) == 64 for v in files.values()))
        jobs = json.loads((root / "configs/phase15/jobs/56_w7_sft.json").read_text())
        sweep = [j for j in jobs if "-s-B-" in j["name"]]  # R8's B_S sweep; A_S is added at the pick (A22)
        self.assertEqual(sorted(float(j["args"][j["args"].index("--lr") + 1]) for j in sweep)[:3], [1e-5, 3e-5, 1e-4])
        for j in jobs:
            a = j["args"]
            self.assertEqual(a[a.index("--track") + 1], "S")
            self.assertEqual(a[a.index("--init") + 1], "hub:s15-B" if "-s-B-" in j["name"] else "hub:s15-stable")
            self.assertTrue(a[a.index("--task_config") + 1].endswith("task_config_track_s.json"))


if __name__ == "__main__":
    unittest.main()
