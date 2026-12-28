"""CPU tests of rl/ on the ``tiny`` shape (vocab 256).

The SmolLM2 tokenizer is not in the local cache, so ``StubCharTokenizer`` (one
token per character) stands in for it. Most loop tests use ``StubGenerator``:
canned completions, no model, a test double for the generation backend only —
the update, the log-probabilities, the reward, the KL and the checkpoints are
the real code. Nothing these stubs produce is an experimental result; runs they
drive record backend "stub" and the monitor titles their figures accordingly.
One test runs the real ``hf`` backend (``model.generate``) on the tiny model.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from rl import calibrate, grpo, monitor_rl, problems as P, smoke
from rl.generation import HFGenerator
from rl.metrics import pass_at_k
from tasks import gen, verify
from train import pretrain

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"version": 1, "tasks": [{"kind": "add", "size": 2}, {"kind": "max", "size": 3}]}
LOG_FIELDS = ["reward_mean", "reward_std", "entropy", "kl", "response_len", "repetition_rate", "max_len_frac",
              "grad_norm", "update_norm", "gen_s", "train_s", "sync_s"]


class StubCharTokenizer:
    """STUB tokenizer for CPU tests: one token per character (ids 1..255), EOS = pad = 0."""

    eos_token_id, pad_token_id, vocab_size = 0, 0, 256

    def __call__(self, text, add_special_tokens=False):
        def enc(t):
            return [min(ord(ch), 255) or 1 for ch in t]
        return {"input_ids": enc(text) if isinstance(text, str) else [enc(t) for t in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == self.eos_token_id))


def solve(question):
    w = question.split()
    if len(w) == 3 and w[1] in "+-*":
        a, b = int(w[0]), int(w[2])
        return str({"+": a + b, "-": a - b, "*": a * b}[w[1]])
    if w[0] == "sort":
        return " ".join(map(str, sorted(map(int, w[1:]))))
    if w[0] in ("max", "min"):
        return str((max if w[0] == "max" else min)(map(int, w[1:])))
    return str(w[3:].count(w[1]))


class StubGenerator:
    """STUB generation backend for CPU tests: canned completions, no model. Never a source of results.

    Default pattern for sample j of a prompt: j%4 == 0 the right answer (reward 1),
    1 a wrong integer (0.1), 2 a repeated "ab " loop to max length without EOS (0),
    3 the right answer after a j-dependent amount of filler (1). With
    ``correct_count`` (question -> c), samples j < c are right and the rest wrong.
    """

    name, shares_weights = "stub", True

    def __init__(self, tokenizer, correct_count=None):
        self.tok, self.correct_count, self.calls, self.syncs = tokenizer, correct_count, [], 0

    def sync(self, model):
        self.syncs += 1

    def close(self):
        pass

    def _text(self, j, question, answer, max_new_tokens):
        if self.correct_count is not None:
            return f" {answer}\n#### {answer}" if j < self.correct_count(question) else " 1\n#### 99999"
        return [f" {answer}\n#### {answer}", " 12\n#### 99999", None, f" {'x' * (j % 7)}\n#### {answer}"][j % 4]

    def generate(self, prompt_ids, n, temperature, max_new_tokens, seed):
        out = []
        for ids in prompt_ids:
            question = self.tok.decode(ids).rsplit("Q: ", 1)[1].rsplit("\nA:", 1)[0]
            answer, row = solve(question), []
            for j in range(n):
                text = self._text(j, question, answer, max_new_tokens)
                if text is None:
                    row.append(self.tok(" ab" * max_new_tokens)["input_ids"][:max_new_tokens])
                else:
                    row.append((self.tok(text)["input_ids"] + [self.tok.eos_token_id])[:max_new_tokens])
            out.append(row)
        self.calls.append({"prompts": prompt_ids, "n": n, "temperature": temperature, "out": out})
        return out


def tiny_init(folder, seed=0):
    torch.manual_seed(seed)
    model = pretrain.build_model(pretrain.default_config(shape="tiny", vocab_size=256, seq=512))
    model.save_pretrained(folder)
    return folder


def small_cfg(init, **overrides):
    base = dict(init=str(init), lr=1e-3, task_config=TASKS, group_size=4, prompts_per_step=4, max_new_tokens=24,
                steps=2, eval_every=1, eval_problems=8, eval_samples=8, micro_batch=4, ckpt_every=1)
    base.update(overrides)
    return grpo.make_config(**base)


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


class StubRunTest(unittest.TestCase):
    """One 2-step GRPO run with the stub generator, shared by the tests below."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.tok = StubCharTokenizer()
        cls.stub = StubGenerator(cls.tok)
        cls.cfg = small_cfg(tiny_init(root / "init"))
        cls.out = root / "run"
        cls.summary = grpo.train(cls.cfg, cls.out, device="cpu", generator=cls.stub, tokenizer=cls.tok)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_two_steps_end_to_end_and_the_log_has_every_field(self):
        self.assertEqual((self.summary["step"], self.summary["finished"]), (2, True))
        rows = read_jsonl(self.out / "steps.jsonl")
        self.assertEqual([r["step"] for r in rows], [1, 2])
        csv_lines = (self.out / "steps.csv").read_text().splitlines()
        self.assertEqual(csv_lines[0].split(","), grpo.STEP_FIELDS)
        self.assertEqual(len(csv_lines), 3)
        for row in rows:
            for key in LOG_FIELDS + ["loss"]:
                self.assertIsNotNone(row.get(key), key)
                self.assertTrue(abs(row[key]) < float("inf"), key)
        self.assertGreater(rows[0]["entropy"], 0)
        self.assertGreater(rows[0]["repetition_rate"], 0)   # the stub's "ab ab ab" loops
        self.assertGreater(rows[0]["max_len_frac"], 0)       # ... which also hit max length
        self.assertLess(rows[0]["kl"], 1e-9, "at step 1 pi_t is pi_0, so KL must be exactly 0")
        self.assertGreater(rows[1]["kl"], 0, "after one update pi_t differs from pi_0")
        self.assertGreater(rows[0]["update_norm"], 0)
        config = json.loads((self.out / "config.json").read_text())
        self.assertEqual(config["backend"], "stub")
        self.assertEqual(config["run"]["reward_fn"], "tasks.verify.reward")
        self.assertEqual(config["run"]["loss_normaliser"], 4 * 4 * 24)
        self.assertIn("frozen fp32 copy", config["run"]["kl_method"])

    def test_rewards_are_the_verifier_on_decoded_completions_and_loss_uses_the_constant(self):
        self.assertIs(grpo.REWARD_FN, verify.reward)
        rollouts = [c for c in self.stub.calls if c["n"] == self.cfg["group_size"]]
        self.assertEqual(len(rollouts), 2)
        rows = read_jsonl(self.out / "steps.jsonl")
        for step, (call, row) in enumerate(zip(rollouts, rows), start=1):
            batch = P.rl_batch(TASKS["tasks"], self.cfg["prompts_per_step"], self.cfg["seed"], step)
            rewards = [[verify.reward(self.tok.decode(c), p["answer"]) for c in comps]
                       for comps, p in zip(call["out"], batch)]
            flat = [r for row_r in rewards for r in row_r]
            self.assertAlmostEqual(row["reward_mean"], sum(flat) / len(flat), places=12)
            if step == 1:  # rho = 1 at the single gradient step: loss = -sum_i A_i L_i / (N * L_max)
                adv = grpo.group_advantages(rewards)
                expect = -sum(a * len(c) for adv_row, comps in zip(adv, call["out"])
                              for a, c in zip(adv_row, comps)) / (4 * 4 * 24)
                self.assertAlmostEqual(row["loss"], expect, places=6)

    def test_evals_and_checkpoints(self):
        evals = read_jsonl(self.out / "eval.jsonl")
        self.assertEqual([e["step"] for e in evals], [0, 1, 2])
        # The stub answers right for samples j%4 in {0, 3}: greedy (j=0) right, c = 4 of 8 samples.
        for e in evals:
            self.assertEqual(e["pass1_greedy"], 1.0)
            self.assertAlmostEqual(e["pass1"], 0.5)
            self.assertEqual(e["pass8"], 1.0)
            self.assertEqual(sorted(e["by_task"]), ["add-2", "max-3"])
        for step in (1, 2):
            ckpt = self.out / f"checkpoints/step_{step:06d}"
            for name in ("config.json", "model.safetensors", "trainer_state.pt", "rl_state.json"):
                self.assertTrue((ckpt / name).exists(), f"{ckpt}/{name}")
        from train.load import load_model
        model, cfg = load_model(self.out / "checkpoints/step_000002")
        self.assertIsNone(cfg)
        self.assertEqual(model.config.vocab_size, 256)

    def test_monitor_prints_the_table_and_labels_stub_figures(self):
        cfg, steps, evals = monitor_rl.load_run(self.out)
        text = monitor_rl.table(cfg, steps, evals, self.out)
        self.assertIn("STUB GENERATOR", text.splitlines()[0])
        for column in ("reward", "entropy", "KL", "len", "rep", "maxlen", "p@1 greedy", "gen s", "train s", "sync s"):
            self.assertIn(column, text.splitlines()[1])
        self.assertEqual([line.split()[0] for line in text.splitlines()[2:]], ["0", "1", "2"])
        with tempfile.TemporaryDirectory() as figs:
            monitor_rl.main([str(self.out), "--fig-dir", figs])
            for name in ("reward", "entropy", "length", "repetition", "eval"):
                svg = (Path(figs) / f"{name}.svg").read_text()
                self.assertTrue(svg.startswith("<svg"))
                self.assertIn("STUB GENERATOR - not an experimental result", svg)

    def test_smoke_summary_reads_a_run_folder(self):
        summary = smoke.backend_summary(self.out, 0, eval_problems=8)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["backend"], "stub")
        for key in ("gen_s_steady", "train_s_steady", "sync_s_steady", "step_s_steady"):
            self.assertGreaterEqual(summary[key], 0.0)
        self.assertIn("projection, not a measurement", summary["projection"]["note"])
        md = smoke.markdown({"label": "test", "backends": {"stub": summary}})
        self.assertIn("STUB GENERATOR", md)


class LossTest(unittest.TestCase):
    def test_advantage_is_reward_minus_group_mean_without_std(self):
        adv = grpo.group_advantages([[1.0, 0.1, 0.0, 0.0], [0.1, 0.1, 0.1, 0.1]])
        for got, want in zip(adv[0], [0.725, -0.175, -0.275, -0.275]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(adv[1], [0.0] * 4)

    def test_dr_grpo_normaliser_is_a_constant(self):
        max_new = 8

        def loss_and_grads(lengths, rewards):
            adv_seq = grpo.group_advantages([rewards])[0]
            logp = torch.zeros(sum(lengths), requires_grad=True)
            adv = torch.repeat_interleave(torch.tensor(adv_seq), torch.tensor(lengths))
            loss, clipped = grpo.policy_loss(logp, logp.detach(), adv, len(lengths) * max_new, 0.2)
            loss.backward()
            self.assertEqual(clipped, 0)
            return float(loss.detach()), logp.grad

        # One group, rewards (1, 0) -> A = (+0.5, -0.5), lengths 2 and 6: L = -(0.5*2 - 0.5*6) / (2*8).
        loss, _ = loss_and_grads([2, 6], [1.0, 0.0])
        self.assertAlmostEqual(loss, 2 / 16)
        # The same group with every completion twice as long: token losses are summed, so the loss doubles
        # (a per-sequence mean would leave it unchanged).
        loss2, _ = loss_and_grads([4, 12], [1.0, 0.0])
        self.assertAlmostEqual(loss2, 2 * loss)
        # Two groups that differ only in completion length get the same gradient on every token: -A / (N * L_max).
        _, short = loss_and_grads([2, 2], [1.0, 0.0])
        _, long = loss_and_grads([6, 6], [1.0, 0.0])
        self.assertTrue(torch.allclose(short[:2], torch.full((2,), -0.5 / 16)))
        self.assertTrue(torch.allclose(long[:6], torch.full((6,), -0.5 / 16)))
        self.assertTrue(torch.allclose(long[6:], torch.full((6,), 0.5 / 16)))

    def test_two_updates_per_batch_with_a_kl_term_run(self):
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small_cfg(tiny_init(root / "init"), steps=1, eval_every=0, updates_per_batch=2, kl_coef=1e-3,
                            lr=3e-2)
            grpo.train(cfg, root / "run", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            row = read_jsonl(root / "run/steps.jsonl")[0]
            self.assertEqual(row["skipped"], 0)
            self.assertTrue(abs(row["loss"]) < float("inf"))
            self.assertGreater(row["clip_frac"], 0, "the second pass over the batch is off-policy, so the clip binds")
            self.assertGreater(row["update_norm"], 0)
            self.assertFalse((root / "run/eval.jsonl").read_text().strip())

    def test_clip_binds_only_off_policy(self):
        logp = torch.tensor([0.5, -0.5, 0.0])  # ratios e^0.5 > 1.2, e^-0.5 < 0.8, 1
        loss, clipped = grpo.policy_loss(logp, torch.zeros(3), torch.tensor([1.0, -1.0, 1.0]), 3, 0.2)
        self.assertEqual(clipped, 2)
        self.assertAlmostEqual(float(loss), -(1.2 * 1.0 + 0.8 * -1.0 + 1.0) / 3, places=6)


class PassAtKTest(unittest.TestCase):
    def test_estimator_matches_hand_and_brute_force(self):
        self.assertAlmostEqual(pass_at_k(4, 1, 2), 0.5)  # 1 - C(3,2)/C(4,2) = 1 - 3/6
        self.assertIs(calibrate.pass_at_k, pass_at_k)
        self.assertEqual(pass_at_k(8, 0, 8), 0.0)
        self.assertEqual(pass_at_k(8, 1, 8), 1.0)
        self.assertAlmostEqual(pass_at_k(10, 3, 1), 0.3)
        for n in range(1, 7):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    subsets = list(itertools.combinations(range(n), k))  # samples 0..c-1 are the correct ones
                    brute = sum(any(i < c for i in s) for s in subsets) / len(subsets)
                    self.assertAlmostEqual(pass_at_k(n, c, k), brute, places=12)
        with self.assertRaises(ValueError):
            pass_at_k(4, 1, 5)


class ProblemsTest(unittest.TestCase):
    def test_few_shot_prefixes_never_contain_an_eval_problem(self):
        tasks = [{"kind": k, "size": s} for k, s in
                 (("add", 3), ("sub", 3), ("mul", 2), ("sort", 4), ("max", 5), ("min", 5), ("count", 6))]
        evalset = P.eval_problems(tasks, 512, seed=0)
        self.assertEqual(len({p["question"] for p in evalset}), 512)
        self.assertTrue(all(gen.split_of(p["question"]) == "test" for p in evalset))
        eval_questions = {p["question"] for p in evalset}
        prompter = P.Prompter(tasks, few_shot=3, few_shot_seed=0, exclude=eval_questions)
        for e in tasks:
            prefix = prompter.prefix(e["kind"], e["size"])
            self.assertEqual(prefix.count("Q: "), 3)
            self.assertEqual(prefix.count("#### "), 3)
            for q in eval_questions:
                self.assertNotIn(f"Q: {q}\n", prefix)
        self.assertTrue(all(gen.split_of(q) == "train" for q in prompter.shot_questions()))
        self.assertFalse(prompter.shot_questions() & eval_questions)
        again = P.Prompter(tasks, few_shot=3, few_shot_seed=0, exclude=eval_questions)
        other = P.Prompter(tasks, few_shot=3, few_shot_seed=1, exclude=eval_questions)
        self.assertEqual(again.prefix("add", 3), prompter.prefix("add", 3))
        self.assertNotEqual(other.prefix("add", 3), prompter.prefix("add", 3))
        # Eval prompts end with their own question; RL prompts are train-split and never a shot of their prefix.
        prompt = prompter.prompt(evalset[0])
        self.assertTrue(prompt.endswith(gen.prompt_of(evalset[0]["question"])))
        self.assertEqual(prompt.count("Q: "), 4)
        for step in range(1, 6):
            for p in P.rl_batch(tasks, 64, seed=0, step=step, exclude=prompter.shot_questions()):
                self.assertEqual(gen.split_of(p["question"]), "train")
                self.assertNotIn(p["question"], prompter.shot_questions())
        self.assertEqual(P.rl_batch(tasks, 8, 0, 3), P.rl_batch(tasks, 8, 0, 3))
        self.assertNotEqual(P.rl_batch(tasks, 8, 0, 3), P.rl_batch(tasks, 8, 0, 4))
        self.assertEqual(P.Prompter(tasks, few_shot=0).prompt(evalset[0]), gen.prompt_of(evalset[0]["question"]))


class ResumeTest(unittest.TestCase):
    def test_checkpoint_save_then_resume_continues_at_the_right_step(self):
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small_cfg(tiny_init(root / "init"), steps=3, eval_every=2)
            whole = grpo.train(cfg, root / "whole", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            first = grpo.train(cfg, root / "seg1", device="cpu", max_steps_this_segment=2,
                               generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual((first["step"], first["finished"]), (2, False))
            # A crash after logging step 3 but before its checkpoint: the resumed run must drop that row.
            with (root / "seg1/steps.jsonl").open("a") as f:
                f.write(json.dumps({"step": 3, "reward_mean": -1.0}) + "\n")
            second = grpo.train(cfg, root / "seg2", resume_from=[root / "seg1"], device="cpu",
                                generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual(second["resumed_from_step"], 2)
            self.assertEqual((second["step"], second["finished"], second["segments"]), (3, True, 2))
            rows = read_jsonl(root / "seg2/steps.jsonl")
            self.assertEqual([r["step"] for r in rows], [1, 2, 3])
            self.assertNotEqual(rows[-1]["reward_mean"], -1.0)
            self.assertEqual(len((root / "seg2/steps.csv").read_text().splitlines()), 4)
            self.assertEqual([e["step"] for e in read_jsonl(root / "seg2/eval.jsonl")], [0, 2, 3])
            a = torch.load(root / "whole/checkpoints/step_000003/trainer_state.pt", weights_only=False)
            b = torch.load(root / "seg2/checkpoints/step_000003/trainer_state.pt", weights_only=False)
            self.assertEqual((a["step"], b["step"]), (3, 3))
            from train.load import load_model
            ma, _ = load_model(root / "whole/checkpoints/step_000003")
            mb, _ = load_model(root / "seg2/checkpoints/step_000003")
            for (name, x), (_, y) in zip(ma.state_dict().items(), mb.state_dict().items()):
                self.assertTrue(torch.allclose(x, y, atol=1e-6), name)
            self.assertEqual(whole["step"], 3)
            with self.assertRaises(SystemExit):  # a different recipe cannot resume this run
                grpo.train({**cfg, "lr": 2e-3}, root / "seg3", resume_from=[root / "seg2"], device="cpu",
                           generator=StubGenerator(tok), tokenizer=tok)


class EvictionResumeTest(unittest.TestCase):
    def test_resume_in_place_after_a_kill_cut_the_last_log_lines(self):
        """A Spot eviction kills the run mid-write; the restarted lane resumes in the same folder (2026-12-28)."""
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small_cfg(tiny_init(root / "init"), steps=3, eval_every=2)
            out = root / "run"
            first = grpo.train(cfg, out, device="cpu", max_steps_this_segment=2, generator=StubGenerator(tok),
                               tokenizer=tok)
            self.assertEqual(first["step"], 2)
            for name in ("steps.jsonl", "eval.jsonl", "rollouts.jsonl"):
                with (out / name).open("a") as f:
                    f.write('{"step": 3, "reward_mean": 0.12, "tru')  # cut mid-line, no newline
            second = grpo.train(cfg, out, device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual((second["resumed_from_step"], second["step"], second["finished"]), (2, 3, True))
            self.assertEqual([r["step"] for r in read_jsonl(out / "steps.jsonl")], [1, 2, 3])
            self.assertEqual([e["step"] for e in read_jsonl(out / "eval.jsonl")], [0, 2, 3])

    def test_an_empty_newest_checkpoint_is_skipped(self):
        """A power cut after the rename left step_N with 0-byte files (2026-12-28): resume from the previous one."""
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small_cfg(tiny_init(root / "init"), steps=3, eval_every=2, ckpt_every=1)
            out = root / "run"
            grpo.train(cfg, out, device="cpu", max_steps_this_segment=2, generator=StubGenerator(tok), tokenizer=tok)
            cut = out / "checkpoints/step_000003"
            cut.mkdir()
            (cut / "rl_state.json").write_text("")
            (cut / "trainer_state.pt").write_bytes(b"")
            self.assertEqual(grpo.find_checkpoint([out]).name, "step_000002")
            second = grpo.train(cfg, out, device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual((second["resumed_from_step"], second["step"], second["finished"]), (2, 3, True))

    def test_a_bad_line_before_the_last_is_still_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "steps.jsonl"
            p.write_text('{"step": 1}\n{"step": 2, "x\n{"step": 3}\n')
            with self.assertRaises(json.JSONDecodeError):
                grpo.read_log_rows(p)
            p.write_text('{"step": 1}\n{"step": 2}\n{"step": 3, "x')
            self.assertEqual([r["step"] for r in grpo.read_log_rows(p)], [1, 2])


class HFBackendTest(unittest.TestCase):
    def test_hf_backend_runs_a_step_on_cpu_through_the_cli(self):
        from unittest import mock
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny_init(root / "init")
            (root / "tasks.json").write_text(json.dumps({**TASKS, "few_shot": 2}))
            argv = ["--init", str(root / "init"), "--task-config", str(root / "tasks.json"), "--lr", "1e-3",
                    "--backend", "hf", "--out", str(root / "run"), "--device", "cpu", "--set", "steps=1",
                    "prompts_per_step=2", "group_size=2", "max_new_tokens=8", "eval_problems=2", "micro_batch=2",
                    "gen_batch=4", "few_shot=2", "label=cpu-test"]
            with mock.patch("train.load.load_tokenizer", StubCharTokenizer):  # SmolLM2's is not in the cache
                grpo.main(argv)
            self.assertTrue(json.loads((root / "run/segment.json").read_text())["finished"])
            config = json.loads((root / "run/config.json").read_text())
            self.assertEqual(config["backend"], "hf")
            self.assertTrue(config["run"]["exploratory"])
            row = read_jsonl(root / "run/steps.jsonl")[0]
            for key in LOG_FIELDS:
                self.assertIsNotNone(row[key], key)
            self.assertLessEqual(row["response_len"], 8)
            # The generator itself: seeded sampling repeats, completions stop at EOS or at max_new_tokens.
            from rl.policy import load_policy
            model, _, eos, pad = load_policy(root / "init", tokenizer=tok)
            generator = HFGenerator(model, eos, pad, batch=3)
            prompts = [tok("Q: 1 + 2\nA:")["input_ids"], tok("Q: max 3 4\nA:")["input_ids"]]
            one = generator.generate(prompts, 4, 1.0, 6, seed=7)
            self.assertEqual(one, generator.generate(prompts, 4, 1.0, 6, seed=7))
            self.assertEqual([len(r) for r in one], [4, 4])
            for c in itertools.chain(*one):
                self.assertTrue(len(c) == 6 or c[-1] == eos)
                self.assertNotIn(eos, c[:-1])
            greedy = generator.generate(prompts, 1, 0.0, 6, seed=0)
            self.assertEqual(greedy, generator.generate(prompts, 1, 0.0, 6, seed=123))


class CalibrateTest(unittest.TestCase):
    def test_sweep_reports_unbiased_pass_at_k_and_writes_the_frozen_config(self):
        tok = StubCharTokenizer()
        grid = {"add": [2], "max": [3, 4]}
        entries = [{"kind": k, "size": s} for k, sizes in grid.items() for s in sizes]
        drawn = calibrate.sweep_problems(entries, 4, seed=0)
        plan = {("add", 2): [0, 16, 16, 16], ("max", 3): [64] * 4, ("max", 4): [0, 0, 0, 2]}
        counts = {p["question"]: c for key, cs in plan.items() for p, c in zip(drawn[key], cs)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init = tiny_init(root / "init")
            stub = StubGenerator(tok, correct_count=lambda q: counts.get(q, 0))
            cells, selected = calibrate.run(init, root / "calib", grid=grid, problems=4, n=64, max_new_tokens=16,
                                            generator=stub, tokenizer=tok)
            by = {(c["kind"], c["size"]): c for c in cells}
            for key, cs in plan.items():
                self.assertEqual(by[key]["correct"], cs)
                for k in calibrate.KS:
                    want = sum(pass_at_k(64, c, k) for c in cs) / len(cs)
                    self.assertAlmostEqual(by[key][f"pass{k}"], want, places=12)
            self.assertTrue(calibrate.in_band(by[("add", 2)]))  # pass@1 0.1875, pass@32 ~0.75
            self.assertEqual(selected, [{"kind": "add", "size": 2}])
            frozen = json.loads((root / "calib/task_config.json").read_text())
            self.assertEqual(frozen["tasks"], selected)
            self.assertIsNone(frozen["calibration"]["decisions"]["max"]["size"])
            self.assertEqual(frozen["calibration"]["split"], "val")
            self.assertEqual(len((root / "calib/calibration.csv").read_text().splitlines()), 1 + 3)
            # rl.grpo consumes it, and refuses a few-shot setting it was not calibrated with.
            grpo.validate(grpo.make_config(init=str(init), lr=1e-5, task_config=frozen))
            with self.assertRaises(SystemExit):
                grpo.validate(grpo.make_config(init=str(init), lr=1e-5, task_config=frozen, few_shot=3))
            with self.assertRaises(SystemExit):
                grpo.validate(grpo.make_config(init=str(init), task_config=frozen))  # no lr
            # Report mode: the GRPO eval problems (test split) of the frozen entries.
            report, none = calibrate.run(init, root / "report", task_config=root / "calib/task_config.json",
                                         n=8, max_new_tokens=16, settings={"eval_problems": 8},
                                         generator=StubGenerator(tok), tokenizer=tok)
            self.assertIsNone(none)
            self.assertFalse((root / "report/task_config.json").exists())
            info = json.loads((root / "report/calibration.json").read_text())
            self.assertEqual((info["mode"], info["split"]), ("report", "test"))
            self.assertEqual([(c["kind"], c["size"], c["problems"]) for c in report], [("add", 2, 8)])


class SmokeTest(unittest.TestCase):
    def test_smoke_never_imports_torch_and_runs_vllm_fresh_after_its_install(self):
        probe = subprocess.run([sys.executable, "-c", "import sys, rl.smoke; print('torch' in sys.modules)"],
                               cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        self.assertEqual(probe.stdout.strip(), "False", probe.stderr)
        args = argparse.Namespace(
            out="/kaggle/working", steps=10, model=smoke.MODEL, revision=smoke.REVISION, backends=["hf", "vllm"],
            lr=1e-5, micro_batch=8, gen_batch=128, eval_problems=64, vllm_pip=smoke.VLLM)
        phases = smoke.plan(args)
        self.assertEqual([name for name, _ in phases], ["hf", "pip-vllm", "vllm"])
        self.assertIn(smoke.VLLM, phases[1][1])
        for name, cmd in (phases[0], phases[2]):
            self.assertEqual(cmd[1:3], ["-m", "rl.grpo"])
            self.assertEqual(cmd[cmd.index("--backend") + 1], name)
            self.assertIn("steps=10", cmd)
        self.assertEqual(smoke.SMOKE_TASKS["few_shot"], 3)
        self.assertIn("few_shot=3", phases[0][1])
        self.assertEqual(smoke.main(["--dry-run", "--out", "/nonexistent/smoke"]), 0)


if __name__ == "__main__":
    unittest.main()


class PostHocMetricsTest(unittest.TestCase):
    def test_mixed_groups_and_repetition_after_marker(self):
        from rl import metrics as M
        rewards = [[1.0] * 8, [0.0] * 8, [0.1, 0.0] + [0.0] * 6, [1.0, 0.0] + [0.1] * 6]
        self.assertEqual(M.mixed_group_frac(rewards), 0.5, "groups 3 and 4 have unequal rewards")
        self.assertEqual(M.correct_mixed_group_frac(rewards), 0.25, "only group 4 mixes correct and incorrect")
        self.assertIsNone(M.mixed_group_frac([]))
        enc = lambda s: s.split()  # noqa: E731
        texts = ["a b c d a b c d a b c d\n#### 5", "#### 1 2 1 2 1 2 1 2 1 2 1 2", "no marker 1 2 1 2 1 2 1 2 1 2 1 2"]
        self.assertEqual(M.repetition_after_marker(texts, enc), 1 / 3, "only the 2nd repeats after the marker")
        self.assertEqual(M.text_after_marker("x Final answer: 3", "Final answer:"), " 3")
