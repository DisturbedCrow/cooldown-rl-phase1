"""CPU tests of analysis/measure on known toy problems and the ``tiny`` shape.

Every number here tests the code; none is an experimental result.
"""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from analysis.measure import calibration, common, curvature, density, interpolation, run, spectra
from tests.test_pretrain import tiny
from train import pretrain
from train.load import load_model

SIZES = '{"max": [2, 3], "min": [2, 3], "count": [3]}'


def tiny_model(seed=0, dtype=torch.float32, **overrides):
    torch.manual_seed(seed)
    return pretrain.build_model(tiny(**overrides)).to(dtype).eval()


def random_set(rows=3, seq=16, n_batches=2, vocab=256, seed=0):
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(n_batches):
        ids = torch.randint(0, vocab, (rows, seq), generator=gen)
        targets = torch.cat([ids[:, 1:], torch.full((rows, 1), -100)], dim=1)
        batches.append((ids, targets))
    return common.LossSet("toy", batches, {})


def short_examples(n, max_len=64):
    sizes = json.loads(SIZES)
    return common.task_examples(common.ByteTokenizer(), n, kinds=list(sizes), sizes=sizes, max_len=max_len)


class CurvatureTest(unittest.TestCase):
    def test_hutchinson_is_exact_for_a_diagonal_quadratic(self):
        torch.manual_seed(0)
        x = torch.randn(50, requires_grad=True)
        a = torch.rand(50) + 0.1
        terms = lambda: [0.5 * (a[:25] * x[:25] ** 2).sum(), 0.5 * (a[25:] * x[25:] ** 2).sum()]  # noqa: E731
        r = curvature.hutchinson_trace([x], terms, n_probes=20, seed=3)
        self.assertEqual(set(curvature.TRACE_KEYS), set(r))
        self.assertAlmostEqual(r["estimate"], float(a.sum()), places=4)
        self.assertLess(r["std"], 1e-4, "v^T diag(a) v = sum(a) for every Rademacher v")

    def test_hutchinson_matches_the_exact_hessian_of_a_small_network(self):
        torch.manual_seed(1)
        shapes = [(5, 4), (5,), (3, 5)]
        params = [torch.randn(s, dtype=torch.float64, requires_grad=True) for s in shapes]
        X, y = torch.randn(16, 4, dtype=torch.float64), torch.randint(0, 3, (16,))

        def loss(w1, b1, w2):
            return torch.nn.functional.cross_entropy(torch.tanh(X @ w1.T + b1) @ w2.T, y)

        def flat_loss(flat):
            parts, i = [], 0
            for s in shapes:
                n = math.prod(s)
                parts.append(flat[i:i + n].reshape(s))
                i += n
            return loss(*parts)

        H = torch.autograd.functional.hessian(flat_loss, torch.cat([p.detach().reshape(-1) for p in params]))
        exact_trace = float(torch.trace(H))
        terms = lambda: [loss(*params)]  # noqa: E731
        r = curvature.hutchinson_trace(params, terms, n_probes=20, seed=5)
        gen = torch.Generator().manual_seed(5)
        for value in r["probes"]:
            v = torch.cat([x.reshape(-1) for x in curvature.rademacher(params, gen)])
            self.assertAlmostEqual(value, float(v @ H @ v), places=10, msg="each probe is v^T H v with the exact H")
        self.assertAlmostEqual(sum(r["block_traces"].values()), r["estimate"], places=10)
        many = curvature.hutchinson_trace(params, terms, n_probes=2000, seed=6)
        self.assertLess(abs(many["estimate"] - exact_trace), 4 * many["stderr"],
                        f"2000-probe estimate {many['estimate']} vs exact trace {exact_trace}")
        self.assertLess(abs(many["estimate"] - exact_trace) / abs(exact_trace), 0.05)

    def test_power_iteration_finds_the_top_eigenvalue_of_a_quadratic(self):
        torch.manual_seed(2)
        q, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
        for top in (10.0, -10.0):
            eigs = torch.tensor([top, 5, 3, 2, 1, 0.5, 0.4, 0.3, 0.2, 0.1, -1, -2], dtype=torch.float64)
            A = q @ torch.diag(eigs) @ q.T
            x = torch.randn(12, dtype=torch.float64, requires_grad=True)
            r = curvature.top_eigenvalue([x], lambda: [0.5 * x @ A @ x], n_iters=20, seed=0)
            self.assertEqual(set(curvature.EIG_KEYS), set(r))
            self.assertAlmostEqual(r["estimate"], top, places=6, msg="largest-magnitude eigenvalue, sign kept")
            self.assertLess(r["rel_change_last"], 1e-6)
            self.assertLess(r["residual_last"], 1e-3)

    def test_lm_hvp_is_exact_and_micro_batching_changes_nothing(self):
        model = tiny_model(dtype=torch.float64)
        names, params = common.params_of(model)
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn("lm_head.weight", names, "the tied LM head is counted once, as the embedding")
        ls = random_set()
        gen = torch.Generator().manual_seed(0)
        v = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for p in params]
        norm = math.sqrt(sum(float(x.pow(2).sum()) for x in v))
        v = [x / norm for x in v]
        one = curvature.hvp(params, common.loss_terms(model, ls, "cpu", micro=1), v)
        whole = curvature.hvp(params, common.loss_terms(model, ls, "cpu", micro=3), v)
        for a, b in zip(one, whole):
            self.assertTrue(torch.allclose(a, b, rtol=1e-9, atol=1e-12))

        def grad_at(shift):
            with torch.no_grad():
                for p, d in zip(params, v):
                    p.add_(d, alpha=shift)
            loss = sum(common.loss_terms(model, ls, "cpu", micro=3)())
            g = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, d in zip(params, v):
                    p.sub_(d, alpha=shift)
            return g

        # Llama's RMSNorm computes in fp32 even in a float64 model, which limits central
        # differences to ~2e-5 relative accuracy at the best step (1e-2 along a unit v).
        eps = 1e-2
        plus, minus = grad_at(eps), grad_at(-eps)
        fd = torch.cat([((a - b) / (2 * eps)).reshape(-1) for a, b in zip(plus, minus)])
        exact = torch.cat([h.reshape(-1) for h in whole])
        self.assertLess(float((fd - exact).norm() / exact.norm()), 2e-4, "double backprop HVP vs central differences")


class DensityTest(unittest.TestCase):
    def test_sigma_to_zero_gives_zero_loss_change_and_weights_are_restored(self):
        model = tiny_model()
        _, params = common.params_of(model)
        before = [p.detach().clone() for p in params]
        ls = random_set()
        r = density.solution_density(params, lambda: common.mean_loss(model, ls, "cpu", 3),
                                     sigmas=[1e-7, 10.0], n_draws=3, seed=0)
        self.assertEqual(set(density.KEYS), set(r))
        tiny_sigma, huge_sigma = r["by_sigma"]
        self.assertEqual(set(density.SIGMA_KEYS), set(tiny_sigma))
        self.assertLess(max(abs(d) for d in tiny_sigma["deltas"]), 1e-5)
        self.assertEqual(tiny_sigma["density"], 1.0)
        self.assertGreater(huge_sigma["mean_delta"], 0.1, "a perturbation 10x the weights must hurt")
        self.assertLess(huge_sigma["density"], 1.0)
        for a, b in zip(before, params):
            self.assertTrue(torch.equal(a, b.detach()))
        self.assertAlmostEqual(common.mean_loss(model, ls, "cpu", 3), r["base_loss"], places=6)

    def test_task_condition_counts_draws_meeting_both_and_changes_no_loss_delta(self):
        model = tiny_model()
        _, params = common.params_of(model)
        ls = random_set()
        loss_fn = lambda: common.mean_loss(model, ls, "cpu", 3)  # noqa: E731
        plain = density.solution_density(params, loss_fn, sigmas=[1e-7, 10.0], n_draws=4, seed=0)
        scores = iter([0.5, 0.5, 0.2, 0.5, 0.2, 0.44, 0.2, 0.46, 0.2])  # clean, then (tiny, huge) per draw
        r = density.solution_density(params, loss_fn, sigmas=[1e-7, 10.0], n_draws=4, seed=0,
                                     task_fn=lambda: next(scores), task_info={"n_problems": 2})
        self.assertEqual(set(density.KEYS) | set(density.TASK_KEYS), set(r))
        self.assertEqual(r["base_pass1"], 0.5)
        tiny_sigma, huge_sigma = r["by_sigma"]
        for a, b in zip(plain["by_sigma"], r["by_sigma"]):
            self.assertEqual(a["deltas"], b["deltas"], "the task evaluation must not change any direction")
        self.assertEqual(tiny_sigma["pass1s"], [0.5, 0.5, 0.44, 0.46])
        self.assertEqual(tiny_sigma["density_task"], 0.75, "0.44 < 0.9 x 0.5 = 0.45 <= 0.46: 3 of 4 kept")
        self.assertEqual(tiny_sigma["density_both"], 0.75, "tiny sigma keeps the loss on every draw")
        self.assertEqual(huge_sigma["density_task"], 0.0)
        self.assertEqual(huge_sigma["density_both"], 0.0)
        self.assertTrue(all(set(density.SIGMA_KEYS) | set(density.SIGMA_TASK_KEYS) == set(s) for s in r["by_sigma"]))

    def test_task_pass1_is_deterministic_and_scored_by_the_verifier(self):
        from analysis.measure import taskacc
        model = tiny_model()
        fn, info = taskacc.make_task_pass1(model, common.ByteTokenizer(), n=4, max_new_tokens=6)
        self.assertEqual(info["n_problems"], 4)
        self.assertEqual([t["kind"] for t in info["tasks"]], ["mul", "sort"])
        first = fn()
        self.assertEqual(first, fn(), "greedy decoding gives the same score twice")
        self.assertTrue(0.0 <= first <= 1.0)

    def test_directions_are_filter_normalised_and_seeded(self):
        model = tiny_model()
        names, params = common.params_of(model)
        d1 = density.filter_normalized_direction(params, torch.Generator().manual_seed(4))
        d2 = density.filter_normalized_direction(params, torch.Generator().manual_seed(4))
        for name, p, a, b in zip(names, params, d1, d2):
            self.assertTrue(torch.equal(a, b), name)
            if p.dim() == 2:
                self.assertTrue(torch.allclose(a.norm(dim=1), p.detach().norm(dim=1), rtol=1e-5), name)
            else:
                self.assertAlmostEqual(float(a.norm()), float(p.detach().norm()), places=4)


class InterpolationTest(unittest.TestCase):
    def test_endpoints_reproduce_the_endpoint_losses(self):
        a, b, work = tiny_model(0), tiny_model(1), tiny_model(2)
        state = lambda m: {n: p.detach().clone() for n, p in m.named_parameters()}  # noqa: E731
        ls = random_set()
        r = interpolation.interpolate(work, state(a), state(b), {"toy": lambda: common.mean_loss(work, ls, "cpu", 2)},
                                      points=11, names=("A", "B"))
        self.assertEqual(set(interpolation.KEYS), set(r))
        got = r["by_loss_set"]["toy"]
        self.assertEqual(set(interpolation.SET_KEYS), set(got))
        self.assertEqual(r["alphas"], [i / 10 for i in range(11)])
        self.assertAlmostEqual(got["losses"][0], common.mean_loss(a, ls, "cpu", 2), places=6)
        self.assertAlmostEqual(got["losses"][-1], common.mean_loss(b, ls, "cpu", 2), places=6)
        self.assertEqual(got["barrier"], max(l - ((1 - al) * got["losses"][0] + al * got["losses"][-1])
                                             for al, l in zip(r["alphas"], got["losses"])))
        dist = math.sqrt(sum(float((p.detach() - q.detach()).double().pow(2).sum())
                             for p, q in zip(a.parameters(), b.parameters())))
        self.assertAlmostEqual(r["distance_l2"], dist, places=6)


class SpectraTest(unittest.TestCase):
    def test_known_matrices(self):
        torch.manual_seed(3)
        u, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
        v, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
        s = torch.tensor([5.0, 4, 3, 2, 1], dtype=torch.float64)
        r = spectra.matrix_stats(u[:, :5] @ torch.diag(s) @ v.T)
        self.assertTrue(np.allclose(r["singular_values"], s.tolist(), atol=1e-12))
        self.assertAlmostEqual(r["top_sv"], 5.0, places=12)
        self.assertAlmostEqual(r["fro"], math.sqrt(55), places=12)
        self.assertAlmostEqual(r["stable_rank"], 55 / 25, places=12)
        p = s / s.sum()
        self.assertAlmostEqual(r["effective_rank"], math.exp(float(-(p * p.log()).sum())), places=12)
        self.assertAlmostEqual(r["top1pct_energy"], 25 / 55, places=12)
        eye = spectra.matrix_stats(torch.eye(6))
        self.assertAlmostEqual(eye["stable_rank"], 6.0, places=9)
        self.assertAlmostEqual(eye["effective_rank"], 6.0, places=9)
        rank1 = spectra.matrix_stats(torch.outer(torch.arange(1.0, 5.0), torch.ones(3)))
        self.assertAlmostEqual(rank1["stable_rank"], 1.0, places=6)
        self.assertAlmostEqual(rank1["effective_rank"], 1.0, places=5)

    def test_model_spectra_covers_every_matrix_once(self):
        r = spectra.model_spectra(tiny_model())
        self.assertEqual(set(spectra.KEYS), set(r))
        self.assertEqual(r["n_matrices"], 1 + 2 * 7, "embedding (tied head once) + 7 linears per layer")
        for m in r["matrices"]:
            self.assertTrue(set(spectra.MATRIX_KEYS) | {"singular_values"} == set(m))
            self.assertEqual(len(m["singular_values"]), min(m["shape"]))


class CalibrationTest(unittest.TestCase):
    def test_ece_is_zero_for_a_perfectly_calibrated_toy_case(self):
        conf, hit = [], []
        for c in (0.1, 0.35, 0.5, 0.8, 0.95):
            conf += [c] * 20
            hit += [True] * round(20 * c) + [False] * (20 - round(20 * c))
        e, bins = calibration.ece(conf, hit, 15)
        self.assertAlmostEqual(e, 0.0, places=12)
        self.assertEqual(sum(b["count"] for b in bins), 100)
        self.assertEqual(set(calibration.BIN_KEYS), set(bins[0]))
        self.assertAlmostEqual(calibration.ece([0.9] * 10, [True] * 6 + [False] * 4)[0], 0.3, places=12)

    def test_tokens_sampled_from_the_models_own_distribution_are_calibrated(self):
        gen = torch.Generator().manual_seed(0)
        logits = torch.randn(20000, 10, generator=gen) * torch.rand(20000, 1, generator=gen) * 4
        targets = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]
        stats = calibration.token_stats(logits, targets, chunk=4096)
        self.assertLess(calibration.ece(stats["confidence"], stats["correct"])[0], 0.02)
        uniform = calibration.token_stats(torch.zeros(3, 7), torch.tensor([0, 1, 2]))
        self.assertTrue(np.allclose(uniform["entropy"], math.log(7)))
        sharp = calibration.token_stats(torch.tensor([[100.0, 0, 0]]), torch.tensor([0]))
        self.assertLess(float(sharp["entropy"][0]), 1e-6)
        self.assertTrue(bool(sharp["correct"][0]))

    def test_task_tokens_are_the_solution_and_eos(self):
        examples, info = short_examples(10)
        self.assertEqual(info["n_examples"], 10)
        total = 0
        for ids, targets, members in common.batch_examples(examples, 4, pad_id=0):
            for row, e in enumerate(members):
                scored = targets[row][targets[row] != -100].tolist()
                text = bytes(scored[:-1]).decode()
                self.assertEqual(scored[-1], 0, "the final scored token is EOS")
                self.assertTrue(text.startswith(" ") and "\n#### " in text, text)
                self.assertEqual(len(scored), len(e["ids"]) - e["n_prompt"])
                total += len(scored)
        r = calibration.entropy_ece(tiny_model(seq=64), examples, "cpu", batch_size=4, eos_id=0)
        self.assertEqual(set(calibration.KEYS), set(r))
        self.assertEqual((r["n_tokens"], r["eos"]["n"]), (total, 10))
        self.assertEqual(sum(b["count"] for b in r["bins"]), total)


class CommonTest(unittest.TestCase):
    def test_val_set_is_fixed_and_its_loss_is_the_pretraining_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.random.default_rng(0).integers(0, 256, 5000).astype(np.uint16).tofile(Path(tmp) / "x_000.bin")
            one = common.val_loss_set(tmp, 2, 3, 32, 256)
            two = common.val_loss_set(tmp, 2, 3, 32, 256)
            other = common.val_loss_set(tmp, 2, 3, 32, 256, seed=1)
            self.assertEqual(one.describe()["tokens_sha256"], two.describe()["tokens_sha256"])
            self.assertNotEqual(one.describe()["tokens_sha256"], other.describe()["tokens_sha256"])
            self.assertEqual(one.n_targets, 2 * 3 * 31)
            model = tiny_model()
            with torch.no_grad():
                reference = sum(float(model(input_ids=ids, labels=ids).loss) for ids, _ in one.batches) / 2
            self.assertAlmostEqual(common.mean_loss(model, one, "cpu", 1), reference, places=5)
            self.assertAlmostEqual(common.mean_loss(model, one, "cpu", 3), reference, places=5)

    def test_hf_paths(self):
        self.assertEqual(common.parse_hf("hf://org/repo/runs/n-s0-B/ckpt.pt"), ("org/repo", None, "runs/n-s0-B/ckpt.pt", False))
        self.assertEqual(common.parse_hf("hf://org/repo@abc/runs/n-s0-D/"), ("org/repo", "abc", "runs/n-s0-D", True))
        with mock.patch("huggingface_hub.hf_hub_download", return_value="/c/runs/x/ckpt.pt") as file_dl, \
                mock.patch("huggingface_hub.snapshot_download", return_value="/c") as dir_dl:
            self.assertEqual(common.resolve_path("hf://org/repo/runs/x/ckpt.pt"), "/c/runs/x/ckpt.pt")
            self.assertEqual(file_dl.call_args.args, ("org/repo", "runs/x/ckpt.pt"))
            self.assertEqual(common.resolve_path("hf://org/repo/runs/n-s0-D/"), "/c/runs/n-s0-D")
            self.assertEqual(dir_dl.call_args.kwargs["allow_patterns"], ["runs/n-s0-D/*"])
            common.resolve_path("hf://org/repo/runs/C/snapshots/tokens_1.pt")
            self.assertEqual(file_dl.call_args.args, ("org/repo", "runs/C/config.json"))
        self.assertEqual(common.resolve_path("/local/ckpt.pt"), "/local/ckpt.pt")


def make_arms(root):
    """Tiny A (stable), B (linear cooldown), C (constant + 4 snapshots), D (merge of C's snapshots, HF dir)."""
    step = 2 * 2 * 64
    base = dict(seq=64, total_tokens=4 * step)
    pretrain.train(tiny(**base), root / "A", device="cpu")
    pretrain.train(tiny(**{**base, "total_tokens": 8 * step, "decay_start_tokens": 4 * step}), root / "B",
                   init_from=[root / "A"], device="cpu")
    pretrain.train(tiny(**{**base, "total_tokens": 8 * step, "snapshot_tokens": [5 * step, 6 * step, 7 * step, 8 * step]}),
                   root / "C", init_from=[root / "A"], device="cpu")
    snaps = sorted((root / "C/snapshots").glob("*.pt"))
    merged, _ = load_model(snaps[0])
    with torch.no_grad():
        states = [load_model(s)[0].state_dict() for s in snaps]
        merged.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
    merged.save_pretrained(root / "D")
    eval_dir = root / "data/N/val_mix"
    eval_dir.mkdir(parents=True)
    np.random.default_rng(1).integers(0, 256, 4000).astype(np.uint16).tofile(eval_dir / "x_000.bin")


class RunnerTest(unittest.TestCase):
    def test_runner_end_to_end_on_tiny_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_arms(root)
            out = root / "out/measure.json"
            run.main(["--models", f"A={root / 'A'}", f"B={root / 'B/ckpt.pt'}", f"C={root / 'C'}", f"D={root / 'D'}",
                      "--eval_dir", str(root / "**/N/val_mix"), "--out", str(out), "--tokenizer", "bytes",
                      "--batches", "2", "--batch_size", "2", "--micro_batch", "2", "--probes", "2", "--eig_iters", "2",
                      "--draws", "2", "--entropy_examples", "8", "--entropy_batch", "8", "--task_examples", "4",
                      "--task_batch", "4", "--task_kinds", "max", "min", "count", "--task_sizes", SIZES,
                      "--interp_points", "3", "--device", "cpu", "--density_task_problems", "2",
                      "--density_task_max_new", "4"])
            r = json.loads(out.read_text())
            arms = ["A", "B", "C", "D"]
            sets = ["val_mix", "tasks"]
            self.assertTrue(set(run.RESULT_KEYS) <= set(r))
            self.assertTrue(r["meta"]["finished"])
            self.assertEqual(sorted(r["models"]), arms)
            self.assertIsNone(r["models"]["D"]["config"], "D is a Hugging Face folder")
            self.assertEqual(len({m["n_params"] for m in r["models"].values()}), 1)
            self.assertEqual(len({m["weights_sha256"] for m in r["models"].values()}), 4)
            self.assertEqual(r["loss_sets"]["val_mix"]["n_targets"], 2 * 2 * 63)
            self.assertEqual(r["entropy_set"]["n_examples"], 8)
            for section, keys in (("hessian_trace", curvature.TRACE_KEYS), ("top_eigenvalue", curvature.EIG_KEYS),
                                  ("density", density.KEYS)):
                self.assertEqual(sorted(r[section]), arms, section)
                for arm in arms:
                    self.assertEqual(sorted(r[section][arm]), sorted(sets))
                    for s in sets:
                        want = set(keys) | (set(density.TASK_KEYS) if section == "density" else set())
                        self.assertEqual(want, set(r[section][arm][s]), (section, arm, s))
            self.assertEqual(r["hessian_trace"]["A"]["val_mix"]["n_probes"], 2)
            self.assertEqual(len(r["top_eigenvalue"]["B"]["tasks"]["rayleigh"]), 2)
            item = r["density"]["C"]["val_mix"]["by_sigma"]
            self.assertEqual(([x["sigma"] for x in item], len(item[0]["deltas"])), ([1e-3, 3e-3, 1e-2], 2))
            self.assertTrue(all(set(density.SIGMA_KEYS) | set(density.SIGMA_TASK_KEYS) == set(x) for x in item))
            self.assertEqual(r["density"]["C"]["val_mix"]["task"]["n_problems"], 2)
            for arm in arms:
                self.assertEqual(set(calibration.KEYS), set(r["entropy_ece"][arm]))
                self.assertEqual(set(spectra.KEYS), set(r["spectra"][arm]))
                self.assertAlmostEqual(r["density"][arm]["val_mix"]["base_loss"], r["models"][arm]["losses"]["val_mix"],
                                       places=6)
            self.assertEqual(sorted(r["interpolation"]), ["A->B", "C->B"])
            for pair, (x, y) in (("A->B", ("A", "B")), ("C->B", ("C", "B"))):
                got = r["interpolation"][pair]
                self.assertEqual(set(interpolation.KEYS), set(got))
                self.assertEqual(got["alphas"], [0.0, 0.5, 1.0])
                for s in sets:
                    self.assertEqual(set(interpolation.SET_KEYS), set(got["by_loss_set"][s]))
                    ends = got["by_loss_set"][s]["endpoint_losses"]
                    self.assertAlmostEqual(ends[0], r["models"][x]["losses"][s], places=6)
                    self.assertAlmostEqual(ends[1], r["models"][y]["losses"][s], places=6)

    def test_documented_kaggle_commands_parse(self):
        import shlex
        commands = [c for c in run.__doc__.split("\n\n") if "push_job.py" in c]
        self.assertEqual(len(commands), 2)
        for text in commands:
            argv = shlex.split(text.replace("\\\n", " "))
            self.assertEqual(argv[argv.index("--job") + 1], "analysis.measure.run")
            self.assertEqual(argv[argv.index("--sources") + 1], "vivekgupta008/cooldown-phase1-s1-data-n")
            args = run.parser().parse_args(json.loads(argv[argv.index("--job-args") + 1]))
            self.assertEqual([m.split("=")[0] for m in args.models], ["A", "B", "C", "D"])
            self.assertTrue(all(m.split("=", 1)[1].startswith("hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-")
                                for m in args.models))
            self.assertEqual(common.parse_hf(args.models[3].split("=", 1)[1])[2:], ("runs/n-s0-D", True))
            self.assertTrue(args.out.startswith("/kaggle/working/"))

    def test_smoke_flag_subset_and_input_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrain.train(tiny(seq=64, total_tokens=2 * 2 * 2 * 64), root / "A", device="cpu")
            out = root / "spectra.json"
            r = run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "spectra", "--smoke",
                          "--no_spectra_values", "--device", "cpu"])
            self.assertEqual((r["settings"]["probes"], r["settings"]["batch_size"]), (2, 4))
            self.assertEqual(json.loads(out.read_text())["spectra"]["A"]["n_matrices"], 15)
            self.assertNotIn("singular_values", r["spectra"]["A"]["matrices"][0])
            self.assertNotIn("hessian_trace", r)
            with self.assertRaises(SystemExit):
                run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "trace", "--device", "cpu"])
            with self.assertRaises(SystemExit):
                run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "interp", "--interp", "A:B",
                          "--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
