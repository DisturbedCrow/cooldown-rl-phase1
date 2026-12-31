"""Phase 1.6 Part 2 (PREREG P2.1-P2.2), ON the A100: convert SmolLM2 360M / 1.7B pre-decay checkpoints and smoke-test them.

    python tools/p16_p2.py convert --size 360M --out ~/p15/<job>      # P2.1
    python tools/p16_p2.py smoke --size 360M --out ~/p15/<job>        # P2.2 (needs the convert job's output on this VM)

Large files live on the VM's local NVMe (formatted and mounted at /nvme when missing; ephemeral).

convert (the Track S path, tracks_s.convert_nanotron.convert, optimizer "auto" = carried AdamW moments when they map):
  * snapshot of HuggingFaceTB/SmolLM2-nanotron-ckpt <size>/pre-decay at the pinned revision;
  * the model flags of config.yaml (rope_theta, rope_interleaved) override model_config.json, which omits them for
    1700M; when rope_interleaved is true, every q_proj/k_proj row block (weights and both moments) is permuted from
    interleaved-pair to half-split order (tracks_s.convert_nanotron.interleave_permute, the Meta -> HF permute);
  * checks: layout cosines against HuggingFaceTB/SmolLM2-<size>-intermediate-checkpoints at the nearest stable-phase
    step (360M: step-2080000 = the same step; 1.7B: step-4625000, 89k steps before), the val_fwe loss (Track S's
    FineWeb-Edu shard, 8 x 16 x 1,024 tokens, seed 4242) of the converted model vs that checkpoint (|difference| <=
    0.02 nats), and 20 greedy generations of fixed prompts -> convert.json.
smoke (R12): 10-step GRPO (vLLM, Track S's frozen config, sync_check_every 5) + its 10-step HF-generation reference,
  10-step SFT, a 16-probe Hutchinson trace and one directional HVP on L32, one val_fwe measurement, lm-eval MMLU
  (2 per subject = 114) + HellaSwag (200) + ARC-easy (200); peak memory sampled with nvidia-smi every 2 s; on OOM the
  R12 ladder, one step at a time -> smoke.json.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
REPO, REV = "HuggingFaceTB/SmolLM2-nanotron-ckpt", "1d4b5389c70476e372ebe3666a3040cdc20bbeb0"
INTERMEDIATE = {"360M": ("HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints", "step-2080000"),
                "1700M": ("HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints", "step-4625000")}
PROMPTS = ["The capital of France is", "Water boils at a temperature of", "The largest planet in the solar system is",
           "In 1492, Christopher Columbus", "The chemical symbol for gold is", "A triangle has three",
           "The theory of evolution was proposed by", "To make a cup of tea, you first", "The square root of 81 is",
           "Photosynthesis is the process by which", "The Great Wall of China was built to", "Shakespeare wrote",
           "The speed of light is approximately", "Python is a programming language that", "The human heart has",
           "Mount Everest is located in", "The French Revolution began in", "A prime number is a number that",
           "The Pacific Ocean is", "Q: What is 12 + 35?\nA:"]


def log(msg):
    print(f"[p16_p2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nvme():
    """/nvme on the local NVMe (formatted ext4 and mounted when missing; it is ephemeral, nothing kept there matters)."""
    root = Path("/nvme")
    if not os.path.ismount(root):
        subprocess.run("sudo mkdir -p /nvme && (sudo blkid /dev/nvme0n1 || sudo mkfs.ext4 -q -F /dev/nvme0n1) && "
                       "sudo mount /dev/nvme0n1 /nvme && sudo chown $(id -u):$(id -g) /nvme", shell=True, check=True)
    return root


class PeakMem:
    """nvidia-smi memory.used sampled every 2 s (MiB), max over the block."""

    def __init__(self):
        self.peak, self._stop = 0, False

    def __enter__(self):
        def run():
            while not self._stop:
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=10).stdout
                    self.peak = max(self.peak, max(int(x) for x in out.split()))
                except Exception:
                    pass
                time.sleep(2)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join(timeout=5)


def merged_model_config(folder):
    import yaml
    mc = json.loads((folder / "model_config.json").read_text())
    ym = yaml.safe_load((folder / "config.yaml").read_text())["model"]["model_config"]
    for k in ("rope_theta", "rope_interleaved", "rope_scaling"):
        if k in ym:
            mc[k] = ym[k]
    return mc


def convert(args):
    import torch
    from huggingface_hub import snapshot_download
    from tracks_s import convert_nanotron as cn
    from tracks_s.convert_job import layout_check, hf_state
    from train import pretrain
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scratch = nvme() / f"p2-{args.size}"
    scratch.mkdir(parents=True, exist_ok=True)
    rec = {"size": args.size, "repo": REPO, "revision": REV, "host": os.uname().nodename, "steps": {}}
    t = time.time()
    root = Path(snapshot_download(REPO, revision=REV, allow_patterns=[f"{args.size}/pre-decay/*"],
                                  ignore_patterns=[f"{args.size}/pre-decay/random/*"], cache_dir=str(scratch / "hf")))
    folder = root / args.size / "pre-decay"
    rec["steps"]["download_s"] = time.time() - t
    mc = merged_model_config(folder)
    interleaved = bool(mc.get("rope_interleaved"))
    rec["model_config_merged"] = mc
    rec["rope_interleaved"] = interleaved
    for name, dims in (("smollm2_360m", dict(hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
                                              num_attention_heads=15, num_key_value_heads=5, rms_norm_eps=1e-5)),
                       ("smollm2_1700m", dict(hidden_size=2048, intermediate_size=8192, num_hidden_layers=24,
                                               num_attention_heads=32, num_key_value_heads=32, rms_norm_eps=1e-5))):
        pretrain.SHAPES.setdefault(name, dims)
    real_read, real_to_hf = cn.read_checkpoint, cn.to_hf

    def read(f, with_optimizer=True):
        info = real_read(f, with_optimizer)
        info["model_config"] = {**merged_model_config(Path(f)), "rope_interleaved": False}  # permuted below instead
        return info

    def to_hf(tensors, m, dtype=None):
        out_ = real_to_hf(tensors, m, dtype)
        if interleaved:
            for k in list(out_):
                if k.endswith("q_proj.weight"):
                    out_[k] = cn.interleave_permute(out_[k], m["num_attention_heads"]).contiguous()
                elif k.endswith("k_proj.weight"):
                    out_[k] = cn.interleave_permute(out_[k], m["num_key_value_heads"]).contiguous()
        return out_

    cn.read_checkpoint, cn.to_hf = read, to_hf
    t = time.time()
    report = cn.convert(folder, scratch / "converted", optimizer="auto", target_device="cuda")
    rec["steps"]["convert_s"] = time.time() - t
    rec["conversion"] = {k: report[k] for k in ("step", "tokens", "lr", "optimizer", "weights_source", "shape",
                                                 "rms_norm_eps", "rope_theta", "outputs")}
    (out / "convert.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    from train.load import load_model
    conv, _ = load_model(scratch / "converted/hf", device="cuda", dtype=torch.float32)
    repo, rev = INTERMEDIATE[args.size]
    ref, _ = load_model(repo, revision=rev, device="cuda", dtype=torch.float32)
    rec["layout_vs_intermediate"] = {"repo": repo, "revision": rev,
                                     **layout_check(hf_state(conv), hf_state(ref), {**mc, "rope_interleaved": False})}
    from analysis.measure import common
    from tools.p16_curv import fwe_dir
    vocab = conv.config.vocab_size
    L = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 8, 16, 1024, vocab, common.VAL_SEED, name="val_fwe")
    rec["val_fwe"] = {"converted": common.mean_loss(conv, L, "cuda", 4), "intermediate": common.mean_loss(ref, L, "cuda", 4),
                      "loss_set": L.describe()}
    rec["val_fwe"]["difference"] = rec["val_fwe"]["converted"] - rec["val_fwe"]["intermediate"]
    rec["val_fwe"]["within_0.02"] = abs(rec["val_fwe"]["difference"]) <= 0.02
    from train.load import load_tokenizer
    tok = load_tokenizer()
    gens = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], device="cuda")
            o = conv.generate(ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id or 0)
            gens.append({"prompt": p, "completion": tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)})
    rec["generations"] = gens
    rec["ok"] = rec["layout_vs_intermediate"]["ok"] and rec["val_fwe"]["within_0.02"]
    (out / "convert.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"{args.size}: layout ok {rec['layout_vs_intermediate']['ok']}, val_fwe diff {rec['val_fwe']['difference']:+.4f}")
    return 0 if rec["ok"] else 1


def gpu_procs():
    """[(pid, MiB, command)] of the processes holding GPU memory."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    procs = []
    for line in out.splitlines():
        if "," in line:
            pid, mib = (x.strip() for x in line.split(",", 1))
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
            except OSError:
                cmd = ""
            procs.append((int(pid), int(mib), cmd))
    return procs


def _orphan(pid):
    """True if ``pid``'s parent is init or a systemd (user) manager, i.e. the job that started it has exited."""
    try:
        ppid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        if ppid == 1:
            return True
        parent = Path(f"/proc/{ppid}/comm").read_text().strip()
    except (OSError, ValueError, IndexError):
        return False
    return parent == "systemd"


def clear_gpu():
    """A process still holding GPU memory before a Part 2 step is either a leftover whose job has exited (on
    2026-12-31 a 15.12 GiB leftover sat through the whole 1.7B GSM8K smoke) or a live job of another slot. Leftovers
    (parent init/systemd) are killed and returned for the record; a live process stops the step (SystemExit) and the
    queue retries later, so a live job is never killed."""
    import signal
    found = gpu_procs()
    live = [(p, m, c) for p, m, c in found if not _orphan(p)]
    if live:
        raise SystemExit(f"GPU in use by a live process {live}; this Part 2 step needs the GPU to itself")
    for pid, _, _ in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    deadline = time.time() + 60
    while found and gpu_procs() and time.time() < deadline:
        time.sleep(2)
    left = gpu_procs()
    if left:
        raise SystemExit(f"GPU memory still held by {left} after killing leftovers")
    return [{"pid": p, "mib": m, "cmd": c} for p, m, c in found]


def run(cmd, logf, env=None, exclusive=True):
    """``cmd`` in its own session (its leftovers are killed when it ends); with ``exclusive``, on a GPU cleared of
    leftovers first (lm-eval shares the A100, A41: its memory is not a readiness measurement)."""
    import signal
    killed = clear_gpu() if exclusive else []
    t = time.time()
    with PeakMem() as pm, open(logf, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "PYTHONPATH": str(ROOT), **(env or {})})
        code = proc.wait()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    text = Path(logf).read_text(errors="replace")[-20000:]
    return {"rc": code, "seconds": time.time() - t, "peak_mib": pm.peak, "killed_before": killed,
            "oom": "CUDA out of memory" in text or "OutOfMemoryError" in text}


def summary_rows(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    return rows


def ensure_converted(size, out):
    """The converted HF directory on /nvme; re-converted (same pinned revision, same layout check) when an eviction
    wiped the ephemeral disk, with that conversion's record in <out>/reconvert/."""
    hf = nvme() / f"p2-{size}" / "converted/hf"
    if not (hf / "config.json").exists():
        # a subprocess: in-process, the conversion's layout check left ~15 GB of CUDA memory held by this job's own
        # process through every later step (the "leftover" of the first 1.7B GSM8K smoke, 2026-12-31)
        rc = subprocess.run([sys.executable, str(ROOT / "tools/p16_p2.py"), "convert", "--size", size, "--out",
                             str(Path(out) / "reconvert")], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
        if rc or not (hf / "config.json").exists():
            raise SystemExit(f"{hf}: re-conversion failed (rc {rc})")
    return hf


def smoke(args):
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scratch = nvme() / f"p2-{args.size}"
    hf = ensure_converted(args.size, out)
    from tools.p15_sft_job import track_s_data
    val_mix, val_fwe = track_s_data(Path.home() / "p15data/data/S")
    gsm = getattr(args, "gsm", False)  # PREREG A37: GSM8K-style placeholder prompts (4-shot), eval on 64 problems
    tc = "configs/phase16/task_config_p2_gsm8k.json" if gsm else "configs/stage4/task_config_track_s.json"
    rec = {"size": args.size, "host": os.uname().nodename, "task_config": tc, "items": {}}
    name = "smoke_gsm.json" if gsm else "smoke.json"
    import shutil  # a retried smoke measures again: an old finished run folder would make rl.grpo/sft.sft exit at once
    for d in [*scratch.glob("gsm-grpo-*" if gsm else "grpo-*"), scratch / ("gsm-sft" if gsm else "sft")]:
        shutil.rmtree(d, ignore_errors=True)

    def save():
        (out / name).write_text(json.dumps(rec, indent=1, default=str) + "\n")

    ladder = [{}, {"vllm_gpu_memory_utilization": 0.20}, {"micro_batch": 4}, {"gen_batch": 64}]
    base = {"steps": 10, "eval_every": 10, "sync_check_every": 5, "vllm_gpu_memory_utilization": 0.30, "micro_batch": 8,
            "gen_batch": 128}
    if gsm:
        base.update(eval_problems=64, few_shot=4)
    grpo = None
    for i, step in enumerate(ladder):
        cfg = {**base, **{k: v for s in ladder[:i + 1] for k, v in s.items()}}
        d = scratch / (f"gsm-grpo-{i}" if gsm else f"grpo-{i}")
        cmd = [sys.executable, "-m", "rl.grpo", "--init", str(hf), "--task-config", tc, "--lr", "1e-6", "--backend",
               "vllm", "--out", str(d), "--set", *[f"{k}={v}" for k, v in cfg.items()]]
        r = run(cmd, out / (f"gsm-grpo-{i}.log" if gsm else f"grpo-{i}.log"))
        rows = summary_rows(d / "steps.jsonl")
        r.update(ladder_step=i, config=cfg, rows=[{k: x.get(k) for k in ("step", "reward_mean", "gen_s", "train_s",
                                                                        "sync_s", "step_s", "mem_alloc_gb", "mem_used_gb",
                                                                        "sync_err", "loss", "grad_norm", "skipped")}
                                                  for x in rows])
        rec["items"][f"grpo_vllm_ladder{i}"] = r
        save()
        if not r["oom"]:
            grpo = (d, cfg, rows)
            break
    if grpo:
        d, cfg, rows = grpo
        cmd = [sys.executable, "-m", "rl.grpo", "--init", str(hf), "--task-config", tc, "--lr", "1e-6", "--backend", "hf",
               "--out", str(scratch / ("gsm-grpo-hf" if gsm else "grpo-hf")), "--set", *[f"{k}={v}" for k, v in cfg.items()
                                                             if k not in ("vllm_gpu_memory_utilization",)]]
        r = run(cmd, out / ("gsm-grpo-hf.log" if gsm else "grpo-hf.log"))
        hrows = summary_rows(scratch / ("gsm-grpo-hf" if gsm else "grpo-hf") / "steps.jsonl")
        r["rows"] = [{k: x.get(k) for k in ("step", "reward_mean", "gen_s", "train_s", "step_s")} for x in hrows]
        rec["items"]["grpo_hf_reference"] = r
        import statistics
        if len(rows) == 10 and len(hrows) == 10:
            mv, mh = statistics.fmean(x["reward_mean"] for x in rows), statistics.fmean(x["reward_mean"] for x in hrows)
            sv, sh = statistics.stdev(x["reward_mean"] for x in rows), statistics.stdev(x["reward_mean"] for x in hrows)
            bound = 2 * (sv ** 2 / 10 + sh ** 2 / 10) ** 0.5
            vrows = rec["items"][[k for k in rec["items"] if k.startswith("grpo_vllm")][-1]]
            nonfinite = any(x.get("loss") is None or x.get("grad_norm") is None or (x.get("skipped") or 0) > 0 for x in rows)
            sync = [x["sync_err"] for x in rows if x.get("sync_err") is not None]
            rec["r12"] = {"no_oom": True, "peak_mib": vrows["peak_mib"], "peak_le_76GB": vrows["peak_mib"] <= 76 * 1024,
                          "sync_err_max": max(sync) if sync else None,
                          "sync_err_le_0.002": bool(sync) and max(sync) <= 0.002, "no_nonfinite": not nonfinite,
                          "reward_mean_vllm": mv, "reward_mean_hf": mh, "noise_bound": bound,
                          "rewards_match": abs(mv - mh) < bound}
            rec["r12"]["pass"] = all(rec["r12"][k] for k in ("no_oom", "peak_le_76GB", "sync_err_le_0.002",
                                                             "no_nonfinite", "rewards_match"))
        save()
    else:
        rec["r12"] = {"pass": False, "reason": "OOM after ladder steps 1-3 (step 4, a CPU reference copy, is not "
                                                 "implemented in rl.grpo): stopped, as R12 says"}
        save()
    sd = scratch / ("gsm-sft" if gsm else "sft")
    cmd = [sys.executable, "-m", "sft.sft", "--init", str(hf), "--task-config", tc, "--lr", "1e-5", "--backend", "vllm",
           "--out", str(sd), "--set", "steps=10", "eval_every=10", f"val_mix_dir={val_mix}",
           f"val_fwe_dir={val_fwe}", "vllm_gpu_memory_utilization=0.30", *(["eval_problems=64", "few_shot=4"] if gsm else [])]
    r = run(cmd, out / ("gsm-sft.log" if gsm else "sft.log"))
    r["rows"] = [{k: x.get(k) for k in ("step", "loss", "step_s")} for x in summary_rows(sd / "steps.jsonl")]
    r["eval"] = [{k: x.get(k) for k in ("step", "eval_s", "pass1", "loss_val_fwe")} for x in
                 summary_rows(sd / "eval.jsonl")]
    rec["items"]["sft"] = r
    save()
    if gsm:
        return 0
    cmd = [sys.executable, str(ROOT / "tools/p16_p2.py"), "curv", "--hf", str(hf), "--out", str(out / "curv.json")]
    rec["items"]["curvature"] = run(cmd, out / "curv.log")
    if (out / "curv.json").exists():
        rec["items"]["curvature"]["result"] = json.loads((out / "curv.json").read_text())
    save()
    rec["items"]["lm_eval"] = lm_eval(hf, scratch, out)
    save()
    return 0


def lm_eval(hf, scratch, out):
    """mmlu (limit 2), hellaswag and arc_easy (limit 200) with lm-eval 0.4.9 in its own venv on /nvme (rebuilt after an
    eviction wipes it; protobuf + sentencepiece are needed by the SmolLM2 tokenizer conversion)."""
    lm = nvme() / "venv-lmeval"
    if not (lm / "bin/lm_eval").exists():
        subprocess.run(f"python3 -m venv {lm} && {lm}/bin/pip install -q 'lm-eval==0.4.9' 'transformers==4.57.6' "
                       f"accelerate protobuf sentencepiece", shell=True, check=False)
    res_dir = scratch / "lmeval"
    evals = {}
    for task, limit in (("mmlu", 2), ("hellaswag", 200), ("arc_easy", 200)):
        cmd = [str(lm / "bin/lm_eval"), "--model", "hf", "--model_args",  # the converted folder has no tokenizer files
               f"pretrained={hf},tokenizer=HuggingFaceTB/SmolLM2-135M,dtype=bfloat16",
               "--tasks", task, "--limit", str(limit), "--batch_size", "16", "--output_path", str(res_dir / task)]
        r = run(cmd, out / f"lmeval-{task}.log", env={"HF_HOME": str(scratch / "hf-lmeval")}, exclusive=False)
        files = sorted((res_dir / task).rglob("results*.json"))
        if files:
            r["results"] = json.loads(files[-1].read_text()).get("results")
        evals[task] = r
    return evals


def lmeval_only(args):
    """lm-eval of the converted model alone (the first smokes' lm-eval failed: protobuf missing); <out>/lmeval.json."""
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    rec = {"size": args.size, "host": os.uname().nodename, "lm_eval": lm_eval(hf, nvme() / f"p2-{args.size}", out)}
    (out / "lmeval.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return 0 if all(v.get("rc") == 0 for v in rec["lm_eval"].values()) else 1


def curv(args):
    """One 16-probe Hutchinson trace and one directional HVP (SFT gradient, batch 64, seed 0) on L32 of Track S."""
    os.environ["USE_HUB_KERNELS"] = "0"  # PREREG A38: hub kernels break double backprop
    import torch
    from analysis.measure import curvature
    from tools.p16_curv import Theta0
    t0 = Theta0.__new__(Theta0)
    from analysis.measure import common
    from rl import problems as P
    from rl.policy import load_policy
    t0.spec, t0.seed, t0.device, t0.micro, t0.track = str(args.hf), 0, "cuda", 2, "S"
    torch.backends.cuda.matmul.allow_tf32 = False
    t0.model, t0.tok, t0.eos, t0.pad = load_policy(str(args.hf), device="cuda")
    t0.model.eval()
    t0.names, t0.params = common.params_of(t0.model)
    # micro-batch 1 above 1B parameters: with hub kernels off, micro 2 needs > 79 GB at 1.7B (OOM 2027-01-01 00:2x)
    t0.micro = 1 if sum(x.numel() for x in t0.params) > 1e9 else 2
    from tools.p16_curv import fwe_dir
    t0.L32 = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 2, 16, 1024, t0.model.config.vocab_size,
                                 common.VAL_SEED, name="val_fwe")
    t0.terms = common.loss_terms(t0.model, t0.L32, "cuda", t0.micro)
    check = curvature.checked(t0.model, t0.params, t0.terms)
    t0.task_cfg = P.load_task_config(str(ROOT / "configs/stage4/task_config_track_s.json"))
    t0.tasks, t0.marker = t0.task_cfg["tasks"], P.marker_of(t0.task_cfg)
    t0.evalset = P.eval_problems(t0.tasks, 512, 0)
    t0.prompter = P.Prompter(t0.tasks, 0, 0, "\n\n", exclude={p["question"] for p in t0.evalset})
    t = time.time()
    loss = common.mean_loss(t0.model, t0.L32, "cuda", t0.micro)
    loss_s = time.time() - t
    tr = curvature.hutchinson_trace(t0.params, t0.terms, 16, 0)
    g, _ = t0.grad_sft(0)
    c = curvature.directional_curvature(t0.params, t0.terms, g)
    res = {"loss_L32": loss, "loss_seconds": loss_s, "trace16": {k: tr[k] for k in ("estimate", "stderr", "seconds")},
           "seconds_per_hvp": tr["seconds"] / 16, "c_sft": c["c"], "hvp_seconds": c["seconds"],
           "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "hvp_check": check, "micro_batch": t0.micro}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


def recurv(args):
    """PREREG A38: the smoke's curvature item again (hub kernels off, HVP self-check), into <out>/curv.json."""
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    cmd = [sys.executable, str(ROOT / "tools/p16_p2.py"), "curv", "--hf", str(hf), "--out", str(out / "curv.json")]
    rec = {"size": args.size, "host": os.uname().nodename, "item": run(cmd, out / "curv.log")}
    if (out / "curv.json").exists():
        rec["item"]["result"] = json.loads((out / "curv.json").read_text())
    (out / "recurv.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return 0 if rec["item"].get("rc") == 0 else 1


def dtype_probe(args):
    """PREREG A37 readiness finding, diagnostic only (the fp16 recipe is not changed). Forward passes of the converted
    model in fp32, under fp16 autocast (the recipe's forward) and under bf16 autocast, on (a) 8 x 1024 val_fwe tokens
    (loss) and (b) the 8 first 4-shot GSM8K placeholder prompts (their token lengths): the largest finite |hidden
    state| per decoder layer and MLP, and the count of non-finite hidden states and logits. Writes <out>/dtype.json."""
    os.environ["USE_HUB_KERNELS"] = "0"
    import torch
    from analysis.measure import common
    from rl import problems as P
    from rl.policy import encode, load_policy
    from tools.p16_curv import fwe_dir
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    model, tok, _, _ = load_policy(str(hf), device="cuda")
    model.eval()
    ls = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 1, 8, 1024, model.config.vocab_size,
                             common.VAL_SEED, name="val_fwe")
    cfg = P.load_task_config(str(ROOT / "configs/phase16/task_config_p2_gsm8k.json"))
    ev = P.eval_problems(cfg["tasks"], 8, 0)
    pr = P.Prompter(cfg["tasks"], cfg["few_shot"], cfg["few_shot_seed"], "\n\n", exclude={p["question"] for p in ev})
    gsm = [encode(tok, pr.prompt(p)) for p in ev]
    rec = {"size": args.size, "host": os.uname().nodename, "fp16_max": float(torch.finfo(torch.float16).max),
           "loss_set": ls.describe(), "gsm_prompt_tokens": [len(r) for r in gsm], "modes": {}}

    def forward_stats(dt, inputs):
        stats = {}

        def hook(name):
            def h(_mod, _inp, outp):
                t = (outp[0] if isinstance(outp, tuple) else outp).detach()
                fin = torch.isfinite(t)
                st = stats.setdefault(name, {"max_abs": 0.0, "nonfinite": 0})
                if fin.any():
                    st["max_abs"] = max(st["max_abs"], float(t[fin].abs().max()))
                st["nonfinite"] += int((~fin).sum())
            return h
        hooks = [m.register_forward_hook(hook(f"layer{i}")) for i, m in enumerate(model.model.layers)]
        hooks += [m.mlp.register_forward_hook(hook(f"layer{i}.mlp")) for i, m in enumerate(model.model.layers)]
        total, bad_logits = 0.0, 0
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=dt or torch.float16, enabled=dt is not None):
                for ids, targets in inputs:
                    logits = common.forward_logits(model, ids.cuda())
                    bad_logits += int((~torch.isfinite(logits)).sum())
                    if targets is not None:
                        total += float(torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]), targets.cuda().reshape(-1), ignore_index=-100,
                            reduction="sum").double())
        finally:
            for h in hooks:
                h.remove()
        worst = max(stats.items(), key=lambda kv: kv[1]["max_abs"])
        return {"loss_sum": total, "nonfinite_logits": bad_logits,
                "nonfinite_hidden": sum(v["nonfinite"] for v in stats.values()), "max_abs": worst[1]["max_abs"],
                "max_abs_at": worst[0], "per_module": stats}

    for mode, dt in (("fp32", None), ("fp16_autocast", torch.float16), ("bf16_autocast", torch.bfloat16)):
        a = forward_stats(dt, list(common.micro_batches(ls, 1)))
        a["loss"] = a.pop("loss_sum") / ls.n_targets
        g = forward_stats(dt, [(torch.tensor([r]), None) for r in gsm])
        g.pop("loss_sum")
        rec["modes"][mode] = {"val_fwe": a, "gsm_prompts": g}
        log(f"{args.size} {mode}: val_fwe loss {a['loss']:.4f}, non-finite logits {a['nonfinite_logits']}, max |h| "
            f"{a['max_abs']:.4g} at {a['max_abs_at']}; gsm prompts non-finite logits {g['nonfinite_logits']}, "
            f"max |h| {g['max_abs']:.4g} at {g['max_abs_at']}")
    (out / "dtype.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0


def train_rate(args):
    """P2.3 input, diagnostic only (no run is trained): tokens/s of a training step at SmolLM2's sequence length (2048,
    the branches' batch) with the recipe's numerics (fp32 master weights, fp16 autocast + GradScaler, AdamW, grad clip
    1.0) at the largest micro-batch of 8, 4, 2, 1 that fits on the GPU; 12 steps on val_fwe tokens, the rate over steps
    3-12 (synchronised wall time). Writes <out>/trainrate.json."""
    import gc
    import torch
    import torch.nn.functional as F
    from analysis.measure import common
    from tools.p16_curv import fwe_dir
    from train.load import load_model
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    seq = 2048
    rec = {"size": args.size, "host": os.uname().nodename, "seq": seq, "tries": []}
    def one(micro):
        """One micro-batch size; every tensor is local here, so an OOM frees with the exception (a first version kept
        the failed step's graph referenced and made every smaller size OOM too)."""
        model, _ = load_model(str(hf), device="cuda", dtype=torch.float32)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")
        ls = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 12, micro, seq, model.config.vocab_size,
                                 common.VAL_SEED, name="val_fwe")
        times = []
        for ids, targets in ls.batches:
            torch.cuda.synchronize()
            t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.cuda(), use_cache=False).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.cuda().reshape(-1),
                                   ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            del logits
            torch.cuda.synchronize()
            times.append(time.time() - t)
        steady = times[2:]
        return {"micro": micro, "ok": True, "step_s": sum(steady) / len(steady),
                "tok_s": micro * seq * len(steady) / sum(steady),
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "loss_last": float(loss)}

    for micro in (8, 4, 2, 1):
        torch.cuda.reset_peak_memory_stats()
        try:
            r = one(micro)
        except torch.OutOfMemoryError:
            r = {"micro": micro, "ok": False, "oom": True}
        gc.collect()
        torch.cuda.empty_cache()
        rec["tries"].append(r)
        log(f"{args.size} micro {micro}: " + (f"{r['tok_s']:.0f} tok/s, peak {r['peak_alloc_gb']:.1f} GB" if r["ok"]
                                              else "OOM"))
        if r["ok"]:
            break
    (out / "trainrate.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if any(t["ok"] for t in rec["tries"]) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "smoke", "gsm", "recurv", "dtype", "lmeval", "trainrate"):
        s = sub.add_parser(name)
        s.add_argument("--size", required=True, choices=["360M", "1700M"])
        s.add_argument("--out", required=True)
    c = sub.add_parser("curv")
    c.add_argument("--hf", required=True)
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "gsm":
        args.gsm = True
        return smoke(args)
    return {"convert": convert, "smoke": smoke, "curv": curv, "recurv": recurv, "dtype": dtype_probe, "lmeval": lmeval_only, "trainrate": train_rate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
