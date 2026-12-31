"""CPU tests of the Phase 1.6 code paths (PREREG P1.x). Every number here tests the code; none is a result."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from rl import grpo
from tests.test_phase15 import strip
from tests.test_rl import StubCharTokenizer, StubGenerator, read_jsonl, small_cfg, tiny_init

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden"


class AdvantageClipTest(unittest.TestCase):
    """P1.2's advantage_clip_min: None = the code before Phase 1.6 (byte-identical logs); 0.0 zeroes exactly the
    negative-advantage token losses; old checkpoints keep their identity."""

    def test_none_reproduces_the_pre_phase16_k4_logs(self):
        # tests/golden/grpo_stub_k4_*: make_grpo_golden.run_case with updates_per_batch=4, run by the code at e520d87
        with tempfile.TemporaryDirectory() as tmp:
            tok = StubCharTokenizer()
            cfg = small_cfg(tiny_init(Path(tmp) / "init"), steps=3, eval_every=2, updates_per_batch=4)
            self.assertIsNone(cfg["advantage_clip_min"])
            grpo.train(cfg, Path(tmp) / "run", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
            for name in ("steps.jsonl", "eval.jsonl"):
                want = strip(read_jsonl(GOLDEN / f"grpo_stub_k4_{name}"))
                got = strip(read_jsonl(Path(tmp) / "run" / name))
                self.assertEqual(len(got), len(want))
                for a, b in zip(got, want):
                    self.assertEqual(a, b, f"{name} step {b.get('step')}")

    def test_zero_floor_zeroes_exactly_the_negative_advantage_token_losses(self):
        adv = [[1.0, -0.5, 0.25, -0.75], [0.0, 0.0, 0.0, 0.0], [-0.1, 0.1, -0.2, 0.2]]
        self.assertIs(grpo.clip_advantages(adv, None), adv)
        clipped = grpo.clip_advantages(adv, 0.0)
        self.assertEqual(clipped, [[1.0, 0.0, 0.25, 0.0], [0.0] * 4, [0.0, 0.1, 0.0, 0.2]])
        gen = torch.Generator().manual_seed(1)
        lengths = [3, 5, 2, 4]
        a = torch.tensor([x for row in adv for x in row][:4])
        c = torch.tensor([x for row in clipped for x in row][:4])
        logp = torch.randn(sum(lengths), generator=gen) * 0.2
        old = logp + torch.randn(sum(lengths), generator=gen) * 0.1
        rep = lambda v: torch.repeat_interleave(v, torch.tensor(lengths))
        per_plain = -torch.minimum(torch.exp(logp - old) * rep(a), torch.clamp(torch.exp(logp - old), 0.8, 1.2) * rep(a))
        per_clip = -torch.minimum(torch.exp(logp - old) * rep(c), torch.clamp(torch.exp(logp - old), 0.8, 1.2) * rep(c))
        neg = rep(a) < 0
        self.assertTrue(torch.equal(per_clip[neg], torch.zeros(int(neg.sum()))))
        self.assertTrue(torch.equal(per_clip[~neg], per_plain[~neg]))
        got, _ = grpo.policy_loss(logp, old, rep(c), 100, 0.2)
        self.assertAlmostEqual(float(got), float(per_clip.sum()) / 100, places=6)

    def test_train_passes_the_clipped_advantages_to_the_update(self):
        seen = []
        real = grpo.optimise

        def spy(policy, ref, opt, scaler, prompts, completions, advantages, cfg, *a, **kw):
            seen.append(advantages)
            return real(policy, ref, opt, scaler, prompts, completions, advantages, cfg, *a, **kw)

        with tempfile.TemporaryDirectory() as tmp:
            tok = StubCharTokenizer()
            init = tiny_init(Path(tmp) / "init")
            with mock.patch.object(grpo, "optimise", spy):
                grpo.train(small_cfg(init, steps=1, eval_every=0, advantage_clip_min=0.0), Path(tmp) / "z",
                           device="cpu", generator=StubGenerator(tok), tokenizer=tok)
                grpo.train(small_cfg(init, steps=1, eval_every=0), Path(tmp) / "p", device="cpu",
                           generator=StubGenerator(tok), tokenizer=tok)
        zeroed, plain = seen
        self.assertTrue(any(x < 0 for row in plain for x in row), "the stub batch has negative advantages")
        self.assertEqual(zeroed, grpo.clip_advantages(plain, 0.0))

    def test_identity_ignores_a_none_key_and_old_checkpoints_resume(self):
        old = {k: v for k, v in grpo.make_config(init="x", lr=1e-5).items() if k != "advantage_clip_min"}
        new = grpo.make_config(init="x", lr=1e-5)
        self.assertEqual(grpo.identity(old), grpo.identity(new))
        self.assertNotEqual(grpo.identity(new), grpo.identity(grpo.make_config(init="x", lr=1e-5,
                                                                               advantage_clip_min=0.0)))
        with tempfile.TemporaryDirectory() as tmp:  # a checkpoint whose saved config lacks the key resumes
            tok = StubCharTokenizer()
            init = tiny_init(Path(tmp) / "init")
            out = Path(tmp) / "run"
            grpo.train(small_cfg(init, steps=2, eval_every=0), out, device="cpu", generator=StubGenerator(tok),
                       tokenizer=tok, max_steps_this_segment=1)
            for st in out.glob("checkpoints/*/rl_state.json"):
                d = json.loads(st.read_text())
                d["config"].pop("advantage_clip_min")
                st.write_text(json.dumps(d))
            summary = grpo.train(small_cfg(init, steps=2, eval_every=0), out, device="cpu",
                                 generator=StubGenerator(tok), tokenizer=tok)
            self.assertEqual((summary["step"], summary["resumed_from_step"]), (2, 1))


class QuadraticModel(torch.nn.Module):
    """L(theta) = 1/2 theta^T A theta + b^T theta with a known Hessian A (two parameter tensors)."""

    def __init__(self, a, b, n1):
        super().__init__()
        self.a, self.b, self.n1 = a, b, n1
        self.p1 = torch.nn.Parameter(torch.randn(n1, generator=torch.Generator().manual_seed(3)))
        self.p2 = torch.nn.Parameter(torch.randn(a.shape[0] - n1, generator=torch.Generator().manual_seed(4)))

    def terms(self):
        theta = torch.cat([self.p1, self.p2])
        yield 0.5 * theta @ self.a @ theta + self.b @ theta


class CurvatureR10Test(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        m = torch.randn(12, 12, generator=g)
        self.A = m @ m.T / 12 + torch.diag(torch.arange(1.0, 13.0))
        self.model = QuadraticModel(self.A, torch.randn(12, generator=g), 5)
        self.params = [self.model.p1, self.model.p2]

    def test_adaptive_trace_follows_the_fixed_probes_and_stops_by_the_rule(self):
        from analysis.measure import curvature as C
        fixed = C.hutchinson_trace(self.params, self.model.terms, 64, 0)
        r = C.hutchinson_trace_adaptive(self.params, self.model.terms, 64, 512, 0.03, 0)
        self.assertEqual(r["probes"][:64], fixed["probes"])  # same generator, same order
        n = r["n_probes"]
        self.assertGreaterEqual(n, 64)
        se = r["std"] / math.sqrt(n) / abs(r["estimate"])
        self.assertAlmostEqual(r["rel_stderr"], se, places=12)
        if r["stop"] == "converged":
            self.assertLess(se, 0.03)
            if n > 64:  # it did not stop one probe earlier
                vals = r["probes"][:n - 1]
                m = sum(vals) / len(vals)
                sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
                self.assertGreaterEqual(sd / math.sqrt(len(vals)) / abs(m), 0.03)
        tight = C.hutchinson_trace_adaptive(self.params, self.model.terms, 8, 20, 1e-9, 0)
        self.assertEqual((tight["n_probes"], tight["stop"]), (20, "max_probes"))
        self.assertLess(abs(r["estimate"] - float(torch.trace(self.A))) / float(torch.trace(self.A)), 0.15)

    def test_directional_curvature_is_the_rayleigh_quotient(self):
        from analysis.measure import curvature as C
        d = [torch.randn(5, generator=torch.Generator().manual_seed(7)),
             torch.randn(7, generator=torch.Generator().manual_seed(8))]
        r = C.directional_curvature(self.params, self.model.terms, d)
        v = torch.cat(d)
        self.assertAlmostEqual(r["c"], float(v @ self.A @ v / (v @ v)), places=5)
        self.assertAlmostEqual(r["norm"], float(v.norm()), places=5)
        self.assertAlmostEqual(C.cosine(d, [2 * x for x in d]), 1.0, places=6)

    def test_hvp_selfcheck_passes_exact_hvps_and_catches_a_broken_double_backward(self):
        from analysis.measure import curvature as C
        before = [p.detach().clone() for p in self.params]
        r = C.checked(self.model, self.params, self.model.terms)
        self.assertTrue(r["ok"])
        self.assertLess(r["rel_err"], 1e-3)
        self.assertTrue(all(torch.equal(a, p.detach()) for a, p in zip(before, self.params)))  # restored exactly
        real = C.hvp
        with mock.patch.object(C, "hvp", lambda params, terms, vec: [0.1 * h for h in real(params, terms, vec)]):
            self.assertFalse(C.hvp_selfcheck(self.params, self.model.terms)["ok"])
            with self.assertRaises(SystemExit):
                C.checked(self.model, self.params, self.model.terms)
        self.model.use_kernels = True
        with self.assertRaises(SystemExit):
            C.checked(self.model, self.params, self.model.terms)
        del self.model.use_kernels
        import os
        self.assertEqual(os.environ.get("USE_HUB_KERNELS"), "0")


if __name__ == "__main__":
    unittest.main()


class CurvToolTest(unittest.TestCase):
    """tools/p16_curv.py: the RL gradient is the Dr.-GRPO policy gradient at ratio 1; R10's pair/doubling rule."""

    def test_rl_gradient_matches_a_brute_force_sum(self):
        import numpy as np
        from analysis.measure import common
        from rl.policy import completion_logprobs, load_policy
        from tests.test_rl import TASKS
        from tools import p16_curv as PC
        tok = StubCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            policy, _, _, pad = load_policy(tiny_init(Path(tmp) / "i"), tokenizer=tok)
            d = Path(tmp) / "fwe"
            d.mkdir()
            np.random.default_rng(0).integers(1, 256, 4000).astype(np.uint16).tofile(d / "x_000.bin")
            ls = common.val_loss_set(d, 1, 2, 64, 256, 4242, name="val_fwe")
            t0 = PC.Theta0.for_test(policy, tok, ls, TASKS)
            t0.generator = StubGenerator(tok)
            g, info = t0.grad_rl(0, n=4, group=4)
            # brute force: the same batch, loss = -sum_i A_i sum_t logp_t / (n * group * max_new)
            from rl import grpo, problems as P
            from rl.generation import seed_of
            batch = P.rl_batch(TASKS["tasks"], 4, 0, 1, t0.prompter.shot_questions())
            prompts = [tok(t0.prompter.prompt(p))["input_ids"] for p in batch]
            comps = StubGenerator(tok).generate(prompts, 4, 1.0, 24, seed_of(0, "rollout", 1))
            rewards = [[grpo.REWARD_FN(tok.decode(c), p["answer"], "####") for c in row] for row, p in zip(comps, batch)]
            adv = grpo.group_advantages(rewards)
            policy.zero_grad(set_to_none=True)
            total = 0
            for i in range(4):
                for j in range(4):
                    lp, _ = completion_logprobs(policy, [prompts[i]], [comps[i][j]], pad, False)
                    total = total - adv[i][j] * lp.sum()
            (total / (4 * 4 * 24)).backward()
            want = [p.grad for p in t0.params]
            for a, b in zip(g, want):
                self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-4))
            self.assertGreater(info["nonzero_adv_group_frac"], 0)
            r = __import__("analysis.measure.curvature", fromlist=["x"]).directional_curvature(t0.params, t0.terms, g)
            self.assertTrue(math.isfinite(r["c"]))

    def test_pair_doubles_once_when_seeds_differ_by_more_than_ten_percent(self):
        from tools import p16_curv as PC
        values = {(0, 64): 1.0, (1, 64): 1.2, (0, 128): 1.0, (1, 128): 1.05}
        with mock.patch.object(PC, "c_of", lambda t0, kind, s, n: {"c": values[(s, n)]}):
            rec = {}
            final = PC.pair(type("T", (), {"spec": "x"})(), "sft", rec, lambda: None)
        self.assertEqual(final["batch"], 128)
        self.assertAlmostEqual(final["mean"], 1.025)
        self.assertFalse(final["flag"])
        self.assertIn("n64", rec["c_sft"])
        values[(1, 64)] = 1.05
        with mock.patch.object(PC, "c_of", lambda t0, kind, s, n: {"c": values[(s, n)]}):
            rec = {}
            final = PC.pair(type("T", (), {"spec": "x"})(), "rl", rec, lambda: None)
        self.assertEqual(final["batch"], 64)
        self.assertNotIn("n128", rec["c_rl"])


class QuantTest(unittest.TestCase):
    """R13's quantiser: the identity matrix round-trips exactly; the grid, the per-row scale and the tied head."""

    def test_identity_is_exact_and_values_lie_on_the_int4_grid(self):
        from analysis.phase16 import quant
        eye = torch.eye(16)
        w_hat, q, scale = quant.quantize_weight(eye)
        self.assertEqual(w_hat.dtype, torch.float16)
        self.assertTrue(torch.equal(w_hat.float(), eye))
        self.assertTrue(torch.equal(q, (7 * eye).to(torch.int8)))
        w = torch.randn(8, 32, generator=torch.Generator().manual_seed(0))
        w[3] = 0.0
        w_hat, q, scale = quant.quantize_weight(w)
        self.assertLessEqual(int(q.abs().max()), 7)
        self.assertEqual(float(scale[3]), 1.0)
        for r in (0, 5):
            self.assertAlmostEqual(float(scale[r]), float(w[r].abs().max()) / 7, places=6)
            self.assertEqual(int(q[r].abs().max()), 7)
        self.assertTrue(torch.allclose(w_hat.float(), (q.float() * scale[:, None]).half().float()))
        self.assertLessEqual(float((w_hat.float() - w).abs().max()), float(scale.max()) / 2 + 1e-3)

    def test_model_copy_quantises_linears_keeps_tied_head_and_norms(self):
        from analysis.phase16 import quant
        from rl.policy import load_policy
        with tempfile.TemporaryDirectory() as tmp:
            model, _, _, _ = load_policy(tiny_init(Path(tmp) / "i"), tokenizer=StubCharTokenizer())
            mq, rep = quant.quantized_copy(model)
            mb = quant.fp16_copy(model)
            self.assertTrue(quant.tied_head(model))
            self.assertEqual(rep["skipped_tied_head"], ["lm_head"])
            self.assertTrue(rep["quantized"] and all("proj" in n for n in rep["quantized"]))
            qs, bs = dict(mq.named_parameters()), dict(mb.named_parameters())
            for n, p in model.named_parameters():
                self.assertEqual(qs[n].dtype, torch.float16)
                if n.endswith("proj.weight"):
                    rows = qs[n].float() / (p.detach().float().abs().amax(1, keepdim=True) / 7)
                    self.assertLess(float((rows - rows.round()).abs().max()), 2e-2)
                else:  # embeddings and norms: plain fp16
                    self.assertTrue(torch.equal(qs[n], bs[n]))


class ProbeControlTest(unittest.TestCase):
    """P1.4's random control: 8 seeded Gaussian draws, each exactly at the requested norm, the same for every base;
    the analysis averages the 8 deltas."""

    def test_eight_draws_at_the_norm_and_reproducible(self):
        from tools.p16_probe import N_RANDOM, random_dirs
        shapes = [(3, 4), (5,)]
        a, b = random_dirs(shapes, 2, 2.5), random_dirs(shapes, 2, 2.5)
        self.assertEqual(len(a), N_RANDOM)
        self.assertEqual(N_RANDOM, 8)
        for r, r2 in zip(a, b):
            self.assertAlmostEqual(math.sqrt(sum(float(x.double().pow(2).sum()) for x in r)), 2.5, places=5)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(r, r2)))
        other = random_dirs(shapes, 3, 2.5)
        self.assertFalse(torch.equal(a[0][0], other[0][0]), "another seed draws other directions")

    def test_analysis_averages_the_draws(self):
        from analysis.phase16 import probe16
        d = {"losses": {"B": {"base": 1.0, **{f"rand-rl3e-5|{i}|1": 1.0 + 0.001 * (i + 1) for i in range(8)},
                              "rl3e-5|C|1": 1.02},
                        "C": {"base": 2.0, **{f"rand-rl3e-5|{i}|1": 2.0 + 0.002 for i in range(8)}, "rl3e-5|C|1": 2.01}}}
        shared, rstat = probe16.deltas(d)
        self.assertAlmostEqual(rstat[("rl3e-5", 1)]["B"][0], 0.0045, places=9)
        self.assertAlmostEqual(rstat[("rl3e-5", 1)]["C"][0], 0.002, places=9)
        self.assertAlmostEqual(shared[("rl3e-5", "C", 1)]["B"], 0.02, places=9)


class PredictorSyntheticTest(unittest.TestCase):
    """analysis/phase16/predictor.py on synthetic points: Δ = ½ c ‖Δθ‖² exactly gives ρ = 1, slope 1, R² = 1 for P."""

    def test_exact_law_is_recovered_and_nonpositive_points_are_excluded_from_logs(self):
        from analysis.phase16 import predictor as P
        theta0 = {f"n-s{s}-{a}": {"c_sft": {"final": {"mean": c}}, "c_rl": {"final": {"mean": 2 * c}},
                                  "trace": {"estimate": 1000.0 * c}, "n_params": 1e6}
                  for s in range(3) for a, c in (("B", 3.0), ("C", 1.0))}
        pts = []
        for s in range(3):
            for a, c in (("B", 3.0), ("C", 1.0)):
                for norm in (1.0, 2.0, 4.0):
                    pts.append({"run": f"sft-{s}-{a}-{norm}", "alg": "SFT", "seed": s, "arm": a, "norm": norm,
                                "dfwe": 0.5 * c * norm ** 2, "kl": 0.01 * norm})
        pts.append({"run": "neg", "alg": "SFT", "seed": 0, "arm": "C", "norm": 0.5, "dfwe": -1e-4, "kl": 0.001})
        P.attach(pts, theta0)
        fit = P.fits(pts)["SFT"]
        self.assertAlmostEqual(fit["P"]["loglog"]["slope"], 1.0, places=9)
        self.assertAlmostEqual(fit["P"]["loglog"]["r2"], 1.0, places=9)
        self.assertEqual(fit["P"]["loglog"]["excluded"], 1)
        self.assertEqual(fit["P"]["excluded_runs"], ["neg"])
        self.assertGreater(fit["P"]["spearman"], 0.99)
        self.assertLess(fit["norm2"]["loglog"]["r2"], 1.0)
        self.assertAlmostEqual(P.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(P.spearman([1, 2, 2, 3], [1, 3, 2, 4]), P.pearson([1, 2.5, 2.5, 4], [1, 3, 2, 4]))
