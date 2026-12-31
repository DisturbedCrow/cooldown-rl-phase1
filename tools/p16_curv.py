"""Phase 1.6 P1.1 (PREREG R10), run ON a GPU VM: curvature of the val_fwe loss at pre-fine-tuning weights θ₀.

    python tools/p16_curv.py theta0 --models A=n-s0-stable.pt@0 B=n-s0-B.pt@0 ... --out ~/p15/<job>
    python tools/p16_curv.py cu --plan configs/phase16/cu_plan_<k>.json --out ~/p15/<job>

``theta0``: per model (``label=file@seed``; file = a Track N weights file of the public Kaggle datasets, or
``hub:<run>`` = that run's weights in the public checkpoint repo; ``@seed`` = the pretraining seed):
  * the loss L32 = val_fwe, 32 x 1,024 tokens (TokenStream seed 4242, batches 0-1 x 16 rows; Track S: its FineWeb-Edu
    shard), fp32, math SDPA, TF32 off; H = its Hessian w.r.t. every trainable parameter;
  * Hutchinson trace with R10's stopping rule (64-512 Rademacher probes, stderr/|mean| < 3 %);
  * lambda_max, 20 power iterations (seed 0);
  * c(g_SFT) and c(g_RL) on batches s = 0, 1 (R10's operational definition in configs/phase16/PREREG.md), doubled to
    128 once when the pair differs by > 10 %.
-> ``<out>/curv-<label>.json`` (rewritten after every piece; a finished model is skipped on a rerun).

``cu``: per plan item ``{run, theta0: file, seed, alg: "sft"|"rl", final_sources: [W1's "vm:"/"hub"/"kaggle:" list],
init_sha256: the run's committed config value}``, grouped by θ₀ (finals fetched with tools/p15_w1.fetch_final): u = (θ_final − θ₀)/‖·‖, c(u) = uᵀHu at θ₀
(one HVP on L32), ‖θ_final − θ₀‖ recomputed, cos(u, g_alg) with g_alg the seed-0 gradient of the run's type at θ₀;
the run's config ``run.init_sha256`` must equal θ₀'s state_sha256 (else the item is an error).
-> ``<out>/cu-<run>.json``.
"""
import argparse
import gc
import os
os.environ["USE_HUB_KERNELS"] = "0"  # PREREG A38: hub kernels break double backprop
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
TC_N = ROOT / "configs/stage4/task_config_track_n.json"
TC_S = ROOT / "configs/stage4/task_config_track_s.json"
VAL_FWE_SHA = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"


def log(msg):
    print(f"[p16_curv {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fwe_dir(track):
    """Track N: data/N/val_fwe (the Stage 1 shard, sha256-checked); Track S: its FineWeb-Edu shard (A22)."""
    if track == "S":
        from tools.p15_sft_job import track_s_data
        return track_s_data(Path.home() / "p15data/data/S")[1]
    data = Path.home() / "p15data/data/N/val_fwe"
    if not sorted(data.glob("*.bin")):
        import shutil
        from huggingface_hub import hf_hub_download
        data.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"), data / "fineweb_edu_000.bin")
    if [sha256_file(f) for f in sorted(data.glob("*.bin"))] != [VAL_FWE_SHA]:
        raise SystemExit(f"{data}: not the Stage 1 val_fwe shard")
    return data


def weights(spec, seed):
    from tools import colab_prerl as fetch
    fetch.WORK = Path.home() / "prerl"
    return fetch.weights(seed, spec)


def track_of(spec):
    return "S" if spec.startswith("hub:s15-") or spec.startswith("hub:s-") else "N"


class Theta0:
    """θ₀ on the GPU with its loss set, parameters and tokenizer; gradients of the SFT and RL batches."""

    def __init__(self, spec, seed, micro=4, device="cuda"):
        import torch
        from analysis.measure import common
        from rl import problems as P
        from rl.policy import load_policy, state_sha256
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.spec, self.seed, self.device, self.micro = spec, seed, device, micro
        self.track = track_of(spec)
        self.path = weights(spec, seed)
        self.model, self.tok, self.eos, self.pad = load_policy(str(self.path), device=device)
        self.model.eval()
        self.sha = state_sha256(self.model)
        self.names, self.params = common.params_of(self.model)
        self.n_params = sum(p.numel() for p in self.params)
        from analysis.measure import curvature
        curvature.assert_no_hub_kernels(self.model)
        vocab = self.model.config.vocab_size
        self.L32 = common.val_loss_set(common.find_dir(str(fwe_dir(self.track))), 2, 16, 1024, vocab, common.VAL_SEED,
                                       name="val_fwe")
        self.terms = common.loss_terms(self.model, self.L32, device, micro)
        self.hvp_check = curvature.checked(self.model, self.params, self.terms)
        self.loss = common.mean_loss(self.model, self.L32, device, micro)
        self.task_cfg = P.load_task_config(str(TC_S if self.track == "S" else TC_N))
        self.tasks, self.marker = self.task_cfg["tasks"], P.marker_of(self.task_cfg)
        self.evalset = P.eval_problems(self.tasks, 512, 0)
        self.prompter = P.Prompter(self.tasks, self.task_cfg.get("few_shot", 0), self.task_cfg.get("few_shot_seed", 0),
                                   "\n\n", exclude={p["question"] for p in self.evalset})

    @classmethod
    def for_test(cls, model, tok, loss_set, task_cfg, device="cpu", micro=2):
        """CPU tests: a tiny model, a stub tokenizer and a small loss set instead of the fetched θ₀ and L32."""
        from analysis.measure import common
        from rl import problems as P
        self = cls.__new__(cls)
        self.spec, self.seed, self.device, self.micro, self.track = "test", 0, device, micro, "N"
        self.model, self.tok = model, tok
        self.eos = self.pad = tok.eos_token_id
        self.model.eval()
        self.names, self.params = common.params_of(model)
        self.n_params = sum(p.numel() for p in self.params)
        self.L32 = loss_set
        self.terms = common.loss_terms(model, loss_set, device, micro)
        from analysis.measure import curvature
        self.hvp_check = curvature.checked(model, self.params, self.terms)
        self.task_cfg = task_cfg
        self.tasks, self.marker = task_cfg["tasks"], P.marker_of(task_cfg)
        self.evalset = P.eval_problems(self.tasks, 8, 0)
        self.prompter = P.Prompter(self.tasks, 0, 0, "\n\n", exclude={p["question"] for p in self.evalset})
        self.max_new = 24
        return self

    def _grads(self):
        g = [p.grad.detach().clone() if p.grad is not None else None for p in self.params]
        g = [x if x is not None else __import__("torch").zeros_like(p) for x, p in zip(g, self.params)]
        for p in self.model.parameters():
            p.grad = None
        return g

    def grad_sft(self, s, n=64):
        from sft.sft import gold_examples, sft_loss
        for p in self.model.parameters():
            p.grad = None
        ex = gold_examples(self.tasks, n, s, 1, self.marker, self.tok, self.eos, self.prompter.shot_questions())
        loss, tokens = sft_loss(self.model, ex, self.pad, False, 16, None)
        return self._grads(), {"batch": n, "loss": loss, "tokens": tokens}

    def grad_rl(self, s, n=64, group=8, max_new=None):
        import torch
        from rl import grpo, problems as P
        from rl.generation import HFGenerator, seed_of
        from rl.policy import completion_logprobs, encode
        max_new = max_new or getattr(self, "max_new", 256)
        batch = P.rl_batch(self.tasks, n, s, 1, self.prompter.shot_questions())
        prompts = [encode(self.tok, self.prompter.prompt(p)) for p in batch]
        gen = getattr(self, "generator", None) or HFGenerator(self.model, self.eos, self.pad, 128, self.device.startswith("cuda"))
        with torch.no_grad():
            comps = gen.generate(prompts, group, 1.0, max_new, seed_of(s, "rollout", 1))
        texts = [[self.tok.decode(c, skip_special_tokens=True) for c in row] for row in comps]
        rewards = [[grpo.REWARD_FN(t, p["answer"], self.marker) for t in row] for row, p in zip(texts, batch)]
        adv = grpo.group_advantages(rewards)
        seqs = [(prompts[i], comps[i][j], adv[i][j]) for i in range(len(prompts)) for j in range(group)]
        normaliser = n * group * max_new
        for p in self.model.parameters():
            p.grad = None
        self.model.train()
        for k in range(0, len(seqs), 16):
            chunk = [x for x in seqs[k:k + 16] if x[2] != 0.0 and len(x[1])]
            if not chunk:
                continue
            ps, cs = [x[0] for x in chunk], [x[1] for x in chunk]
            lengths = torch.tensor([len(c) for c in cs], device=self.device)
            a = torch.repeat_interleave(torch.tensor([x[2] for x in chunk], device=self.device), lengths)
            logp, _ = completion_logprobs(self.model, ps, cs, self.pad, False)
            loss, _ = grpo.policy_loss(logp, logp.detach(), a, normaliser, 0.2)
            loss.backward()
        self.model.eval()
        nonzero = sum(len(set(r)) > 1 for r in rewards) / len(rewards)
        flat = [r for row in rewards for r in row]
        return self._grads(), {"batch": n, "group": group, "nonzero_adv_group_frac": nonzero,
                               "reward_mean": sum(flat) / len(flat),
                               "correct_frac": sum(r == 1.0 for r in flat) / len(flat)}

    def free(self):
        import torch
        del self.model, self.params, self.terms
        gc.collect()
        torch.cuda.empty_cache()


def c_of(t0, kind, s, n):
    from analysis.measure import curvature
    g, info = (t0.grad_sft if kind == "sft" else t0.grad_rl)(s, n)
    r = curvature.directional_curvature(t0.params, t0.terms, g)
    del g
    return {**r, **info, "seed": s}


def pair(t0, kind, rec, save):
    """R10: seeds 0 and 1 at 64; > 10 % apart -> both again at 128 (replaces the first pair); no further doubling."""
    key = f"c_{kind}"
    rec.setdefault(key, {})
    for n in (64, 128):
        tag = f"n{n}"
        got = rec[key].setdefault(tag, {})
        for s in (0, 1):
            if str(s) not in got:
                got[str(s)] = c_of(t0, kind, s, n)
                log(f"{t0.spec} c({kind}) seed {s} batch {n}: {got[str(s)]['c']:.6g}")
                save()
        c0, c1 = got["0"]["c"], got["1"]["c"]
        mean = (c0 + c1) / 2
        spread = abs(c0 - c1) / abs(mean) if mean else float("inf")
        got["mean"], got["spread"] = mean, spread
        rec[key]["final"] = {"batch": n, "mean": mean, "spread": spread, "flag": n == 128 and spread > 0.10}
        save()
        if spread <= 0.10:
            break
    return rec[key]["final"]


def theta0_main(args):
    from analysis.measure import curvature
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    for item in args.models:
        label, _, rest = item.partition("=")
        spec, _, seed = rest.rpartition("@")
        dest = out / f"curv-{label}.json"
        rec = json.loads(dest.read_text()) if dest.exists() else {}
        if rec.get("finished"):
            log(f"skip {label} (finished)")
            continue
        t = time.monotonic()
        t0 = Theta0(spec, int(seed), args.micro)
        rec.update({"label": label, "spec": spec, "seed": int(seed), "track": t0.track, "state_sha256": t0.sha,
                    "weights_sha256": sha256_file(t0.path) if t0.path.is_file() else None, "n_params": t0.n_params,
                    "loss_L32": t0.loss, "loss_set": t0.L32.describe(), "host": os.uname().nodename,
                    "hvp_check": t0.hvp_check,
                    "started": rec.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S%z")})

        def save():
            write(dest, rec)
        save()
        if "trace" not in rec:
            rec["trace"] = curvature.hutchinson_trace_adaptive(t0.params, t0.terms, args.min_probes, args.max_probes,
                                                               0.03, 0, t0.names)
            r = rec["trace"]
            log(f"{label}: trace {r['estimate']:.6g} rel se {r['rel_stderr']:.4f} n {r['n_probes']} ({r['seconds']:.0f}s)")
            save()
        if "lambda_max" not in rec:
            rec["lambda_max"] = curvature.top_eigenvalue(t0.params, t0.terms, 20, 0)
            log(f"{label}: lambda_max {rec['lambda_max']['estimate']:.6g}")
            save()
        pair(t0, "sft", rec, save)
        pair(t0, "rl", rec, save)
        rec["finished"] = True
        rec["seconds"] = rec.get("seconds", 0) + time.monotonic() - t
        save()
        t0.free()
        del t0
    return status


def cu_main(args):
    import torch
    from analysis.measure import curvature
    from tools import p15_w1 as W
    from train.load import load_model
    plan = json.loads(Path(args.plan).read_text())["items"]
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p16work/cu" / out.name  # per job: a sibling job's cleanup never deletes these files
    groups = {}
    for it in plan:
        groups.setdefault((it["theta0"], it["seed"]), []).append(it)
    status = 0
    for (spec, seed), items in groups.items():
        todo = [it for it in items if not (out / f"cu-{it['run']}.json").exists()
                or json.loads((out / f"cu-{it['run']}.json").read_text()).get("error")]
        if not todo:
            continue
        t0 = Theta0(spec, seed, args.micro)
        g0 = {}
        for it in todo:
            dest = out / f"cu-{it['run']}.json"
            rec = {"run": it["run"], "theta0": spec, "seed": seed, "alg": it["alg"], "theta0_sha": t0.sha,
                   "host": os.uname().nodename, "hvp_check": t0.hvp_check}
            try:
                if it.get("init_sha256") == "hub-config":
                    from huggingface_hub import hf_hub_download
                    it = {**it, "init_sha256": json.loads(Path(hf_hub_download(
                        HUB, f"runs/{it['run']}/config.json", force_download=True)).read_text())["run"]["init_sha256"]}
                if it.get("init_sha256") and it["init_sha256"] != t0.sha:
                    raise RuntimeError(f"run init_sha256 {it['init_sha256']} != theta0 {t0.sha}")
                rec["config_init_sha256"] = it.get("init_sha256")
                logs = out / "logs" / it["run"]
                logs.mkdir(parents=True, exist_ok=True)
                folder, src, downloaded = W.fetch_final({"name": it["run"], "final_sources": it["final_sources"]},
                                                        work, logs)
                if folder is None:  # recorded and reported (the run's weights were not kept), not a job failure
                    rec.update({"ok": False, "missing": src})
                    write(dest, rec)
                    log(f"{it['run']}: final not found")
                    continue
                rec["final_source"] = src
                rec["final_safetensors_sha256"] = sha256_file(folder / "model.safetensors")
                m1, _ = load_model(folder, device="cpu", dtype=torch.float32)
                sd1 = dict(m1.named_parameters())
                u = [(sd1[n].detach().to(t0.device, torch.float32) - p.detach()) for n, p in zip(t0.names, t0.params)]
                del m1, sd1
                norm = math.sqrt(sum(float(x.double().pow(2).sum()) for x in u))
                r = curvature.directional_curvature(t0.params, t0.terms, u)
                if it["alg"] not in g0:
                    g0[it["alg"]] = (t0.grad_sft if it["alg"] == "sft" else t0.grad_rl)(0)[0]
                rec.update({"norm": norm, "c_u": r["c"], "uHu_raw": r["dHd"], "Hu_norm": r["Hd_norm"],
                            "cos_u_g": curvature.cosine(u, g0[it["alg"]]), "seconds": r["seconds"], "ok": True})
                del u
                if downloaded:  # the snapshot links and their blobs (the VM disk is finite)
                    for f in folder.rglob("*"):
                        if f.is_file() or f.is_symlink():
                            target = f.resolve()
                            f.unlink()
                            if target != f:
                                target.unlink(missing_ok=True)
            except Exception as exc:  # recorded per item (an init_sha256 mismatch included); the job goes on
                rec.update({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
            write(dest, rec)
            log(f"{it['run']}: c(u) {rec.get('c_u')} norm {rec.get('norm')} ok {rec['ok']}")
            torch.cuda.empty_cache()
        del g0
        t0.free()
    return status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("theta0")
    a.add_argument("--models", nargs="+", required=True, metavar="LABEL=FILE@SEED")
    a.add_argument("--min_probes", type=int, default=64)
    a.add_argument("--max_probes", type=int, default=512)
    a.add_argument("--micro", type=int, default=1)
    a.add_argument("--out", required=True)
    b = sub.add_parser("cu")
    b.add_argument("--plan", required=True)
    b.add_argument("--micro", type=int, default=1)
    b.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return theta0_main(args) if args.cmd == "theta0" else cu_main(args)


if __name__ == "__main__":
    sys.exit(main())
