"""Run the pre-RL measurements on a set of arms and write one JSON (Lane D.1; brief §7 H3, §8).

    python -m analysis.measure.run --models A=<path> B=<path> C=<path> D=<path> \\
        --eval_dir <val_mix dir> --out <json> [--measures trace eig density entropy interp spectra]

A model path is anything ``train.load.load_model`` reads (a Track N ``ckpt.pt`` or run
folder, an fp16 snapshot, a Hugging Face model folder) or ``hf://<org>/<repo>[@rev]/<path>``:
a file path is fetched with ``hf_hub_download``, a path ending in ``/`` (a folder, e.g. the
merge output) with ``snapshot_download``. A private repo needs ``HF_TOKEN`` in the
environment (or, in a Kaggle kernel, an attached secret named ``HF_TOKEN``).
``--eval_dir`` may be a glob (``**`` allowed) that matches exactly one folder.

What runs (definitions in each module's docstring; sizes are flags)
-------------------------------------------------------------------
per arm, per loss set in ``--loss_sets`` (default ``val_mix tasks``):
  trace    Hutchinson Hessian trace, ``--probes`` 20 Rademacher probes  (curvature.py)
  eig      top Hessian eigenvalue, ``--eig_iters`` 20 power iterations    (curvature.py)
  density  solution density, ``--sigmas`` 1e-3 3e-3 1e-2, ``--draws`` 20  (density.py)
per arm:
  entropy  next-token entropy + top-1 ECE (15 bins) on ``--entropy_examples`` 2000
           held-out test-split task solutions                              (calibration.py)
  spectra  singular values of every 2-D weight                             (spectra.py)
per pair in ``--interp`` (default ``A:B C:B``):
  interp   loss at ``--interp_points`` 11 points of (1 - a) theta_X + a theta_B (interpolation.py)

Loss sets (common.py): ``val_mix`` = ``--batches`` 8 x ``--batch_size`` 16 rows x ``--seq``
(model's, 1024) tokens from ``--eval_dir`` with seed ``--val_seed`` 4242; ``tasks`` = the
first ``--task_examples`` 512 test-split task examples, solution tokens only. Every loss
is fp32 with the math SDPA backend; HVPs use ``--micro_batch`` 4 rows at a time (memory
only). ``--smoke`` shrinks every size (1 x 4 rows, 2 probes, 2 iterations, 2 draws, 32
entropy and 16 task examples, 3 interpolation points) to check a kernel end to end; its
pieces are as large as the real run's, so its ``meta.peak_mem_gb`` is the real peak.

Output JSON (``RESULT_KEYS``): schema, meta (argv, code_sha, device, gpu, versions,
seconds, peak_mem_gb, finished), settings (every flag), models (arm -> path, local_path, config, n_params,
weights_sha256, weights_norm, losses {set: L}, load_seconds), loss_sets (set ->
LossSet.describe()), entropy_set, and one section per measure run: hessian_trace
[arm][set], top_eigenvalue[arm][set], density[arm][set], entropy_ece[arm],
interpolation["X->B"], spectra[arm]. The file is rewritten after every measure, so a
killed run keeps what finished.

Kaggle (seed 0; T4; inputs: the Hub checkpoint repo and the Stage 1 data kernel)
-------------------------------------------------------------------------------
Smoke first, then the real job (``--push`` only after reading the rendered kernel)::

    python kaggle_harness/push_job.py --account first --slug cooldown-phase1-s3-measure-n-s0-smoke \\
      --job analysis.measure.run --pip transformers==4.57.6 \\
      --sources vivekgupta008/cooldown-phase1-s1-data-n \\
      --job-args '["--models", "A=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-stable/ckpt.pt", "B=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-B/ckpt.pt", "C=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-C/ckpt.pt", "D=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-D/", "--eval_dir", "/kaggle/input/**/data/N/val_mix", "--out", "/kaggle/working/measure-n-s0-smoke.json", "--smoke"]'

    python kaggle_harness/push_job.py --account first --slug cooldown-phase1-s3-measure-n-s0 \\
      --job analysis.measure.run --pip transformers==4.57.6 \\
      --sources vivekgupta008/cooldown-phase1-s1-data-n \\
      --job-args '["--models", "A=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-stable/ckpt.pt", "B=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-B/ckpt.pt", "C=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-C/ckpt.pt", "D=hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-D/", "--eval_dir", "/kaggle/input/**/data/N/val_mix", "--out", "/kaggle/working/measure-n-s0.json"]'

Add ``--push`` to either to submit it. The repo is private, so the kernel needs an
``HF_TOKEN`` secret attached (a human step in the Kaggle editor); without it every
``hf://`` download fails with an authorisation error before any measurement starts.
"""
import argparse
import gc
import os
os.environ["USE_HUB_KERNELS"] = "0"  # Phase 1.6 PREREG A38: hub kernels break double backprop
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.measure import calibration, common, curvature, density, interpolation, spectra, taskacc  # noqa: E402

SCHEMA = "analysis.measure/v1"
MEASURES = ("trace", "eig", "density", "entropy", "interp", "spectra")
SECTIONS = {"trace": "hessian_trace", "eig": "top_eigenvalue", "density": "density", "entropy": "entropy_ece",
            "interp": "interpolation", "spectra": "spectra"}
# Phase 1.5 (W0.5): "loss" = the losses only (no curvature), for the forgetting measurement. Not in the default
# --measures list, so a default run's JSON is unchanged.
EXTRA_MEASURES = ("loss",)
RESULT_KEYS = ("schema", "meta", "settings", "models", "loss_sets", "entropy_set")
# batch_size 4 = the default micro_batch, so a smoke run reaches the real run's peak memory per HVP piece.
SMOKE = dict(batches=1, batch_size=4, probes=2, eig_iters=2, draws=2, entropy_examples=32, task_examples=16,
             interp_points=3)


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--eval_dir", help="val_mix folder of uint16 *.bin shards (or a glob matching one folder)")
    p.add_argument("--out", required=True)
    p.add_argument("--measures", nargs="+", default=list(MEASURES), choices=MEASURES + EXTRA_MEASURES)
    p.add_argument("--loss_sets", nargs="+", default=["val_mix", "tasks"], choices=["val_mix", "tasks", "val_fwe"],
                   help="val_fwe (Phase 1.5) = held-out pure FineWeb-Edu shards from --fwe_dir, same batching as val_mix")
    p.add_argument("--fwe_dir", help="val_fwe folder of uint16 *.bin shards (data/N/val_fwe; a glob matching one folder)")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq", type=int, help="default: the model's training seq (1024 for Track N)")
    p.add_argument("--val_seed", type=int, default=common.VAL_SEED)
    p.add_argument("--micro_batch", type=int, default=4, help="rows per forward/HVP piece (memory only)")
    p.add_argument("--probes", type=int, default=20)
    p.add_argument("--probe_seed", type=int, default=0)
    p.add_argument("--eig_iters", type=int, default=20)
    p.add_argument("--eig_seed", type=int, default=0)
    p.add_argument("--sigmas", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2])
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--density_seed", type=int, default=0)
    p.add_argument("--density_threshold", type=float, default=common.DENSITY_THRESHOLD)
    p.add_argument("--density_task_problems", type=int, default=0,
                   help="> 0: the second density condition (task pass@1 retained, D1 amendment) on this many problems")
    p.add_argument("--density_task_config", default=str(taskacc.DEFAULT_TASK_CONFIG))
    p.add_argument("--density_task_retain", type=float, default=0.9)
    p.add_argument("--density_task_max_new", type=int, default=256)
    p.add_argument("--interp", nargs="*", default=["A:B", "C:B"], metavar="X:Y")
    p.add_argument("--interp_points", type=int, default=11)
    p.add_argument("--entropy_examples", type=int, default=2000)
    p.add_argument("--entropy_batch", type=int, default=16)
    p.add_argument("--ece_bins", type=int, default=15)
    p.add_argument("--task_examples", type=int, default=512, help="size of the 'tasks' loss set")
    p.add_argument("--task_batch", type=int, default=32)
    p.add_argument("--task_seed", type=int, default=0)
    p.add_argument("--task_marker", default="####", help="answer marker of the task examples (Track S: 'Final answer:')")
    p.add_argument("--task_kinds", nargs="+", help="default: every kind in tasks.gen.KINDS")
    p.add_argument("--task_sizes", help='JSON {kind: [sizes]}; default tasks.gen.PRETRAIN_SIZES')
    p.add_argument("--tokenizer", default="smollm2", choices=["smollm2", "bytes"],
                   help="bytes is for the CPU tests on the tiny shape only")
    p.add_argument("--no_spectra_values", action="store_true", help="keep only per-matrix summaries")
    p.add_argument("--device", help="default cuda when available, else cpu")
    p.add_argument("--hf_cache", help="cache_dir for hf:// downloads (default: the Hugging Face cache)")
    p.add_argument("--smoke", action="store_true", help="tiny sizes, to check a kernel end to end")
    return p


def code_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def log(msg):
    print(f"[measure {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    import torch
    import transformers
    from train.load import load_model
    args = parser().parse_args(argv)
    if args.smoke:
        for key, value in SMOKE.items():
            setattr(args, key, min(getattr(args, key), value))
    models = {}
    for item in args.models:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in models:
            raise SystemExit(f"--models wants unique NAME=PATH items, got {item}")
        models[name] = path
    pairs = [tuple(p.split(":")) for p in (args.interp or [])] if "interp" in args.measures else []
    for pair in pairs:
        if len(pair) != 2 or not set(pair) <= set(models):
            raise SystemExit(f"--interp {':'.join(pair)} names models not in --models")
    per_set = [m for m in ("trace", "eig", "density", "interp", "loss") if m in args.measures]
    sets_wanted = list(dict.fromkeys(args.loss_sets)) if per_set else []
    if "val_mix" in sets_wanted and not args.eval_dir:
        raise SystemExit("--eval_dir is required for the val_mix loss set")
    if "val_fwe" in sets_wanted and not args.fwe_dir:
        raise SystemExit("--fwe_dir is required for the val_fwe loss set")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    result = {"schema": SCHEMA,
              "meta": {"argv": list(argv) if argv is not None else sys.argv[1:], "code_sha": code_sha(),
                       "device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                       "torch": torch.__version__, "transformers": transformers.__version__,
                       "python": platform.python_version(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "seconds": None, "peak_mem_gb": None, "finished": False},
              "settings": vars(args), "models": {}, "loss_sets": {}, "entropy_set": None}
    for m in args.measures:
        if m in SECTIONS:
            result[SECTIONS[m]] = {}
    out = Path(args.out)

    def save():
        result["meta"]["seconds"] = time.monotonic() - started
        if device.startswith("cuda"):
            result["meta"]["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        common.write_json(out, result)

    save()
    needs_tok = "entropy" in args.measures or "tasks" in sets_wanted or (
        "density" in args.measures and args.density_task_problems > 0)
    tokenizer = common.get_tokenizer(args.tokenizer) if needs_tok else None
    sizes = json.loads(args.task_sizes) if args.task_sizes else None
    loss_sets, entropy_examples, shape = None, None, None
    states, model = {}, None
    for arm, spec in models.items():
        t0 = time.monotonic()
        local = common.resolve_path(spec, args.hf_cache)
        model, cfg = load_model(local, device=device, dtype=torch.float32)
        vocab = model.config.vocab_size
        seq = args.seq or (cfg or {}).get("seq") or model.config.max_position_embeddings
        if shape is None:
            shape = (vocab, seq)
            loss_sets = []
            for name in sets_wanted:
                if name == "val_mix":
                    loss_sets.append(common.val_loss_set(common.find_dir(args.eval_dir), args.batches,
                                                         args.batch_size, seq, vocab, args.val_seed))
                elif name == "val_fwe":
                    loss_sets.append(common.val_loss_set(common.find_dir(args.fwe_dir), args.batches,
                                                         args.batch_size, seq, vocab, args.val_seed, name="val_fwe"))
                else:
                    ex, info = common.task_examples(tokenizer, args.task_examples, args.task_seed,
                                                    args.task_kinds, sizes, max_len=seq, marker=args.task_marker)
                    loss_sets.append(common.task_loss_set(ex, info, args.task_batch, tokenizer.eos_token_id))
            for ls in loss_sets:
                result["loss_sets"][ls.name] = ls.describe()
            if "entropy" in args.measures:
                entropy_examples, info = common.task_examples(tokenizer, args.entropy_examples, args.task_seed,
                                                              args.task_kinds, sizes, max_len=seq, marker=args.task_marker)
                result["entropy_set"] = common.task_loss_set(entropy_examples, info, args.entropy_batch,
                                                             tokenizer.eos_token_id, name="entropy").describe()
        elif (vocab, seq) != shape:
            raise SystemExit(f"{arm}: vocab/seq {(vocab, seq)} differ from the first model's {shape}")
        names, params = common.params_of(model)
        sha, norm = common.weights_fingerprint(model)
        losses = {ls.name: common.mean_loss(model, ls, device, args.micro_batch) for ls in loss_sets}
        result["models"][arm] = {"path": spec, "local_path": local, "config": cfg, "n_params": sum(p.numel() for p in params),
                                 "weights_sha256": sha, "weights_norm": norm, "losses": losses,
                                 "load_seconds": time.monotonic() - t0}
        log(f"{arm}: loaded {spec} ({result['models'][arm]['n_params']} params) losses {losses}")
        save()
        for ls in loss_sets:
            terms = common.loss_terms(model, ls, device, args.micro_batch)
            if "trace" in args.measures:
                r = curvature.hutchinson_trace(params, terms, args.probes, args.probe_seed, names)
                result["hessian_trace"].setdefault(arm, {})[ls.name] = r
                log(f"{arm} {ls.name}: trace {r['estimate']:.6g} +- {r['stderr']:.3g} ({r['seconds']:.0f}s)")
                save()
            if "eig" in args.measures:
                r = curvature.top_eigenvalue(params, terms, args.eig_iters, args.eig_seed)
                result["top_eigenvalue"].setdefault(arm, {})[ls.name] = r
                log(f"{arm} {ls.name}: lambda_max {r['estimate']:.6g} rel change {r['rel_change_last']:.3g} "
                    f"({r['seconds']:.0f}s)")
                save()
            if "density" in args.measures:
                task_fn, task_info = None, None
                if args.density_task_problems > 0:
                    task_fn, task_info = taskacc.make_task_pass1(
                        model, tokenizer, args.density_task_problems, args.density_task_config,
                        max_new_tokens=args.density_task_max_new, use_amp=device.startswith("cuda"))
                r = density.solution_density(params, lambda ls=ls: common.mean_loss(model, ls, device, args.micro_batch),
                                             args.sigmas, args.draws, args.density_seed, args.density_threshold,
                                             task_fn=task_fn, task_retain=args.density_task_retain,
                                             task_info=task_info)
                result["density"].setdefault(arm, {})[ls.name] = r
                both = [s.get("density_both") for s in r["by_sigma"]] if task_fn else "n/a"
                log(f"{arm} {ls.name}: density {[s['density'] for s in r['by_sigma']]} both {both} "
                    f"base pass@1 {r.get('base_pass1')} ({r['seconds']:.0f}s)")
                save()
        if "entropy" in args.measures:
            r = calibration.entropy_ece(model, entropy_examples, device, args.entropy_batch, args.ece_bins,
                                        tokenizer.eos_token_id)
            result["entropy_ece"][arm] = r
            log(f"{arm}: entropy {r['mean_entropy']:.4f} ECE {r['ece']:.4f} ({r['seconds']:.0f}s)")
            save()
        if "spectra" in args.measures:
            result["spectra"][arm] = spectra.model_spectra(model, keep_values=not args.no_spectra_values)
            log(f"{arm}: spectra of {result['spectra'][arm]['n_matrices']} matrices")
            save()
        if any(arm in pair for pair in pairs):
            states[arm] = {n: p.detach().to("cpu", torch.float32).clone() for n, p in model.named_parameters()}
        if arm != list(models)[-1]:
            del model, params
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    for x, y in pairs:
        fns = {ls.name: (lambda ls=ls: common.mean_loss(model, ls, device, args.micro_batch)) for ls in loss_sets}
        r = interpolation.interpolate(model, states[x], states[y], fns, args.interp_points, names=(x, y))
        result["interpolation"][f"{x}->{y}"] = r
        log(f"{x}->{y}: distance {r['distance_l2']:.6g}, barriers "
            f"{ {k: round(v['barrier'], 6) for k, v in r['by_loss_set'].items()} }")
        save()
    result["meta"]["finished"] = True
    save()
    log(f"wrote {out} in {time.monotonic() - started:.0f}s")
    return result


if __name__ == "__main__":
    main()
