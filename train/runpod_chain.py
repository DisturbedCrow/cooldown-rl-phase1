"""Run Track N on one rented GPU, sequentially and resumably (Stage 0b §4.5; launch-1 prompt §2-§3, §8).

Whole-pod plans (what runpod/track_n.sh runs):

    python -m train.runpod_chain --plan launch1 --hub_repo <org/name> --pod_tag seed0-a --pod_checks
        LR sweep (4 runs) -> analysis/lr_pick.py (pre-registered rule) -> seed-0 stable (resumes the winner's sweep
        run by raising total_tokens) -> stability clauses on the stable run -> seed-0 arms B, C -> train/merge.py D
    python -m train.runpod_chain --plan seed --seed 1 --peak_lr <pick> --hub_repo <org/name> --pod_tag seed1
        seed-k stable from scratch -> stability clauses -> arms B, C -> D

Single phases (as before): --phase sweep | stable | arms [--only <job names>].

Each job trains with `train.pretrain` into <runs>/<job> and resumes from that folder, so a restarted pod continues
from its last checkpoint. A missing folder (a new pod) is pulled from the checkpoint repo first. A job whose
checkpoint already holds its full token budget is skipped. While a job trains, a background thread pushes the job
folder and the pod folder (runs/pod-<tag>/: pod.json, gpu.csv, disk.csv, chain.log) every --push_minutes as one Hub
commit; a failed push is logged and retried after a minute, and three consecutive failures stop the chain (a dead
token must not burn a pod for hours with nothing saved). Stable runs are stopped early, by SIGTERM, only once a
pre-registered stability clause has certainly failed (a clause-2 spike, or non-finite steps above 1% of the run's
planned steps); the record stays, and the arms of a failed stable run are not started (LR_SWEEP_PREREG.md
amendment 6: the fallback needs the human's yes).

--rehearsal changes only shape, token counts and eval size (tiny model, 250 tokens/step, every token quantity /10,000,
2 eval batches), so the whole launch-1 chain runs on a CPU in the test suite. --dry_run prints the plan and exits.

Exit codes: 0 done; 1 a job failed; 2 pod start checks failed; 3 no stable LR; 4 the stable run failed a stability
clause; 5 pushes failed three times in a row.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
PHASES = {
    "sweep": ["configs/stage2/lr_sweep_a.json", "configs/stage2/lr_sweep_b.json"],
    "stable": ["configs/stage2/stable_seed{seed}.json"],
    "arms": ["configs/stage3/arms_seed{seed}.json"],
    "tracks": ["configs/stage3/track_s.json"],
    "tracks15": ["configs/phase15/track_s15.json"],  # Phase 1.5 W7: Track S at SmolLM2's real batch (PREREG A5)
}
CONVERT_KERNEL = "vivekgupta008/cooldown-phase1-s2-convert-s/1"  # Track S starting checkpoint (tracks_s/convert_job.py)
TRACK_S_CHECKS = dict(kernel="gvivek008/cooldown-phase1-s1-data-s-final/1",  # D4 rebuild with the "Final answer:" marker
                      manifest_path=ROOT / "results/stage1/S-manifest-final.json",
                      expected_tokens={"train": 600_000_000, "val_mix": 20_000_000},
                      min_tok_s=70_000)  # 0.82 x the 85k benchmark, the same ratio as Track N's 150k / 176k guard
LAUNCH_ARMS = ("B", "C")  # this round (launch-1 prompt §3); B', F, E come with launch 3
BENCH_TOK_S = 176_015      # results/stage0/runpod-bench-rtx-4090.json, nano mb32 x accum4, compile
RATE_PER_H = 0.89          # RTX 4090 on-demand, Runpod console 2026-12-26
REHEARSAL_DIV = 10_000
TOKEN_KEYS = ("warmup_tokens", "total_tokens", "decay_start_tokens", "eval_every_tokens")
EXIT = {"ok": 0, "job_failed": 1, "pod_checks": 2, "no_stable_lr": 3, "stable_failed": 4, "push_failed": 5}


def log(msg, **fields):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{stamp}] {msg}" + (f" {json.dumps(fields)}" if fields else ""), flush=True)


def rehearsal_config(cfg):
    """Shape and token counts only: tiny model, 125 x 1 x 2 = 250 tokens/step, token quantities / 10,000."""
    cfg = dict(cfg)
    cfg.update(shape="tiny", seq=125, micro_batch=1, accum=2, eval_batches=2)
    for key in TOKEN_KEYS:
        if cfg.get(key) is not None:
            cfg[key] = cfg[key] // REHEARSAL_DIV
    if cfg.get("snapshot_tokens"):
        cfg["snapshot_tokens"] = [t // REHEARSAL_DIV for t in cfg["snapshot_tokens"]]
    return cfg


def sweep_run_name(peak_lr, seed=0):
    """The sweep job trained at this LR and seed (names are taken from the sweep specs, not rebuilt)."""
    for spec in PHASES["sweep"]:
        for job in json.loads((ROOT / spec).read_text())["jobs"]:
            if abs(job["config"]["peak_lr"] - peak_lr) < 1e-12 and job["config"]["seed"] == seed:
                return job["name"]
    raise SystemExit(f"No sweep job with peak_lr={peak_lr} seed={seed}")


def load_jobs(phase, seed, peak_lr, rehearsal=False, only=None):
    jobs = []
    for spec in PHASES[phase]:
        for job in json.loads((ROOT / spec.format(seed=seed)).read_text())["jobs"]:
            job = json.loads(json.dumps(job))
            if only and job["name"] not in only:
                continue
            if job["config"].get("peak_lr") == "FROM_SWEEP":
                if peak_lr is None:
                    raise SystemExit(f"{job['name']}: pass --peak_lr (the LR picked by LR_SWEEP_PREREG.md)")
                job["config"]["peak_lr"] = peak_lr
            if rehearsal:
                job["config"] = rehearsal_config(job["config"])
            job["phase"] = phase
            jobs.append(job)
    return jobs


def pre(seed):
    """Run-name prefix: Track N seed k -> "n-s<k>"; Track S -> "s"."""
    return "s" if str(seed) == "s" else f"n-s{int(seed)}"


def arm_names(seed, arms=LAUNCH_ARMS):
    return [f"{pre(seed)}-{a}" for a in arms]


class Pusher(threading.Thread):
    """Pushes the active folders every `every` seconds without blocking training; tracks consecutive failures."""

    def __init__(self, store, every, retry=60.0, max_failures=3):
        super().__init__(daemon=True)
        self.store, self.every, self.retry, self.max_failures = store, every, retry, max_failures
        self.folders = []          # [(path, run_name)], replaced by the chain as jobs change
        self.failures, self.fatal, self.pushes = 0, False, 0
        self.lock, self.stopping = threading.Lock(), threading.Event()
        self.next_due = time.monotonic() + every

    def push_all(self):
        from train.hub_store import push
        with self.lock:
            try:
                for folder, name in list(self.folders):
                    if Path(folder).is_dir():
                        push(folder, self.store, name)
            except Exception as exc:  # network, auth, quota, read-only store: never fatal on its own
                self.failures += 1
                log("PUSH FAILED", failures=self.failures, error=f"{type(exc).__name__}: {exc}"[:300])
                if self.failures >= self.max_failures:
                    self.fatal = True
                    log("PUSH FAILED 3 TIMES IN A ROW: STOPPING THE CHAIN")
                self.next_due = time.monotonic() + self.retry
                return False
            self.failures = 0
            self.pushes += 1
            self.next_due = time.monotonic() + self.every
            return True

    def run(self):
        while not self.stopping.wait(1.0):
            if not self.fatal and time.monotonic() >= self.next_due:
                self.push_all()

    def push_now(self, attempts=3):
        """Synchronous push (job end, plan end), retried; counts toward the same failure limit."""
        for _ in range(attempts):
            if self.fatal:
                return False
            if self.push_all():
                return True
            time.sleep(self.retry)
        return False

    def stop(self):
        self.stopping.set()


class PodLog:
    """runs/pod-<tag>/: pod.json, gpu.csv (nvidia-smi every 30 s), disk.csv (every 5 min)."""

    def __init__(self, runs, tag, plan, seed, disk_root, gpu_cmd=None):
        self.folder = Path(runs) / f"pod-{tag}"
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = self.folder / "pod.json"
        if not meta.exists():  # a restarted pod keeps the first start time, so spend stays cumulative
            meta.write_text(json.dumps({"tag": tag, "phase": plan, "seed": seed, "gpu": gpu_name(),
                                        "rate_per_h": RATE_PER_H, "started_unix": time.time(),
                                        "pod_id": os.environ.get("RUNPOD_POD_ID")}, indent=2) + "\n")
        self.disk_root, self.stopping = disk_root, threading.Event()
        self.gpu = None
        cmd = gpu_cmd or (["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,"
                           "power.draw", "--format=csv", "-l", "30"] if shutil.which("nvidia-smi") else None)
        if cmd:
            self.gpu_file = (self.folder / "gpu.csv").open("a")
            self.gpu = subprocess.Popen(cmd, stdout=self.gpu_file, stderr=subprocess.DEVNULL)
        self.disk_thread = threading.Thread(target=self._disk, daemon=True)
        self.disk_thread.start()

    def _disk(self):
        path = self.folder / "disk.csv"
        if not path.exists():
            path.write_text("time,used_gb,total_gb\n")
        while True:
            usage = shutil.disk_usage(self.disk_root)
            with path.open("a") as f:
                f.write(f"{time.time():.0f},{usage.used / 1e9:.2f},{usage.total / 1e9:.2f}\n")
            if self.stopping.wait(300):
                return

    def close(self):
        self.stopping.set()
        if self.gpu:
            self.gpu.terminate()
            self.gpu_file.close()


def gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return out.stdout.strip() or None


def ensure_local(name, runs, store):
    """Return <runs>/<name> if it holds a checkpoint, pulling it from the repo when needed; else None."""
    from train.hub_store import pull
    folder = Path(runs) / name
    if not (folder / "ckpt.pt").exists() and store is not None:
        pull(store, name, folder)
    return folder if (folder / "ckpt.pt").exists() else None


def restamp_step0(folder, train_dir):
    """Track S only: a converted checkpoint at step 0 has trained on none of our data, so its config's data_id (from
    the manifest used at conversion) is re-stamped with the data this pod trains on. Needed after the D4 rebuild
    (2026-12-27): only the task shards changed, but data_id hashes every train shard. Never touches a checkpoint
    past step 0 (train.pretrain then refuses a data change, as it should). Returns (old, new) when it re-stamped."""
    import torch
    from train.pretrain import data_id
    ckpt_path = Path(folder) / "ckpt.pt"
    if not ckpt_path.exists():
        return None
    new = data_id(train_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    old = ckpt["config"].get("data_id")
    if ckpt.get("step") != 0 or old == new or new is None:
        return None
    ckpt["config"]["data_id"] = new
    torch.save(ckpt, ckpt_path)
    meta = Path(folder) / "ckpt.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        if isinstance(info.get("config"), dict):
            info["config"]["data_id"] = new
            meta.write_text(json.dumps(info, indent=2) + "\n")
    (Path(folder) / "restamp.json").write_text(json.dumps({"step": 0, "old_data_id": old, "new_data_id": new,
                                                           "why": "D4 rebuild of Track S data"}, indent=2) + "\n")
    log("re-stamped the step-0 converted checkpoint's data_id", old=old, new=new)
    return old, new


def restamp_accum_step0(folder, accum):
    """Phase 1.5 W7 (PREREG A5): the converted SmolLM2 checkpoint at step 0 carries Phase 1's accum (16); a step-0
    checkpoint has trained on none of our batches, so its accum is re-stamped with the job's (64 = SmolLM2's real
    1,048,576-token batch). Never touches a checkpoint past step 0. A no-op for Phase 1's own Track S jobs (accum 16)."""
    import torch
    ckpt_path = Path(folder) / "ckpt.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    old = ckpt["config"].get("accum")
    if ckpt.get("step") != 0 or old == accum:
        return None
    ckpt["config"]["accum"] = accum
    torch.save(ckpt, ckpt_path)
    meta = Path(folder) / "ckpt.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        if isinstance(info.get("config"), dict):
            info["config"]["accum"] = accum
            meta.write_text(json.dumps(info, indent=2) + "\n")
    rec = Path(folder) / "restamp.json"
    prev = json.loads(rec.read_text()) if rec.exists() else {}
    rec.write_text(json.dumps({**prev, "step": 0, "old_accum": old, "new_accum": accum,
                               "why_accum": "PREREG A5: SmolLM2's real batch"}, indent=2) + "\n")
    log("re-stamped the step-0 converted checkpoint's accum", old=old, new=accum)
    return old, accum


def prepare(job, runs, data_dir, store):
    """Config with local data paths, plus --resume_from / --init_from arguments for train.pretrain."""
    cfg = dict(job["config"])
    cfg["data_dir"] = str(Path(data_dir) / "train")
    cfg["eval_dirs"] = {n: str(Path(data_dir) / n) for n in ("val_mix", "val_fwe") if (Path(data_dir) / n).is_dir()}
    own = Path(runs) / job["name"]
    args = []
    if ensure_local(job["name"], runs, store):
        args += ["--resume_from", str(own)]
        if job.get("resume_from_converted"):
            restamp_step0(own, cfg["data_dir"])
            restamp_accum_step0(own, cfg["accum"])
    elif job.get("resume_from_converted"):
        # Track S: start the re-warm from the converted SmolLM2 pre-decay checkpoint (fetched by plan_tracks).
        src = Path(runs) / "_converted" / "track_s" / "ckpt"
        if not (src / "ckpt.pt").exists():
            raise SystemExit(f"{job['name']}: converted checkpoint missing at {src}")
        shutil.copytree(src, own)
        restamp_step0(own, cfg["data_dir"])
        restamp_accum_step0(own, cfg["accum"])
        args += ["--resume_from", str(own)]
    elif job.get("resume_from_sweep"):
        # Seed 0: continue the sweep run at the chosen LR (a copy, so the sweep folder stays intact).
        src = ensure_local(sweep_run_name(cfg["peak_lr"], cfg["seed"]), runs, store)
        if src is None:
            raise SystemExit(f"{job['name']}: the seed-0 sweep run for lr={cfg['peak_lr']} is missing")
        shutil.copytree(src, own, ignore=shutil.ignore_patterns("snapshots", "segment.json", "stdout.log"))
        args += ["--resume_from", str(own)]
    if job.get("init_from") and "--resume_from" not in args:
        parent = ensure_local(job["init_from"], runs, store)
        if parent is None:
            raise SystemExit(f"{job['name']}: init_from {job['init_from']} is neither local nor in the repo")
        args += ["--init_from", str(parent)]
    return cfg, args


def already_done(folder, cfg):
    meta = Path(folder) / "ckpt.json"
    return meta.exists() and json.loads(meta.read_text())["tokens"] >= cfg["total_tokens"] \
        and (Path(folder) / "segment.json").exists()


def certain_failure(log_path, warmup_tokens, total_tokens):
    """A pre-registered stability clause that has already failed for good, or None (stable runs only)."""
    if not Path(log_path).exists():
        return None
    with Path(log_path).open() as f:
        # Drop a row read while the trainer was still writing it (Phase 1.5, 2026-12-29: one crashed this watch).
        rows = [r for r in csv.DictReader(f)
                if not any(r.get(k) in (None, "") for k in ("step", "tokens", "loss", "nonfinite"))]
    if not rows:
        return None
    tokens_per_step = float(rows[0]["tokens"]) / float(rows[0]["step"])
    planned_steps = total_tokens / tokens_per_step
    nonfinite = float(rows[-1].get("nonfinite") or 0)
    if nonfinite > 0.01 * planned_steps:
        return f"clause 1: {nonfinite:.0f} non-finite steps > 1% of {planned_steps:.0f} planned steps"
    running = float("inf")
    for r in rows:
        loss = float(r["loss"])
        if float(r["tokens"]) <= warmup_tokens or loss != loss:
            continue
        running = min(running, loss)
        if loss > 1.5 * running:
            return f"clause 2: step {r['step']} loss {loss:.4f} > 1.5 x running min {running:.4f}"
    return None


def wait_for_other_trainer(out, poll_seconds):
    """Seconds spent waiting while another process holds out/train.lock (a trainer left by an earlier chain)."""
    lock = Path(out) / "train.lock"
    started = time.monotonic()
    while lock.exists():
        with lock.open("a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(max(poll_seconds, 1))
                continue
            fcntl.flock(fh, fcntl.LOCK_UN)
        break
    return time.monotonic() - started


def run_job(job, ctx, watch_stability=False):
    cfg, extra = prepare(job, ctx.runs, ctx.data_dir, ctx.store)
    out = Path(ctx.runs) / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    waited = wait_for_other_trainer(out, ctx.poll_seconds)
    if waited:
        log("waited for an earlier trainer of this folder to exit", job=job["name"], seconds=round(waited))
    if already_done(out, cfg):
        log("job already finished, skipped", job=job["name"])
        ctx.order.append({"job": job["name"], "skipped": True})
        return 0, json.loads((out / "segment.json").read_text()), None
    (out / "job_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    cmd = [sys.executable, "-m", "train.pretrain", "--config", str(out / "job_config.json"), "--out", str(out),
           "--max_minutes", str(ctx.max_minutes), "--ckpt_minutes", str(ctx.ckpt_minutes), "--log_every", "20", *extra]
    if ctx.max_steps is not None:
        cmd += ["--max_steps_this_segment", str(ctx.max_steps)]
    log("job start", job=job["name"], args=extra, total_tokens=cfg["total_tokens"], peak_lr=cfg["peak_lr"])
    ctx.order.append({"job": job["name"], "skipped": False})
    if ctx.pusher:
        ctx.pusher.folders = [(out, job["name"])] + ctx.pod_folders()
    stdout = (out / "stdout.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=stdout,
                            stderr=subprocess.STDOUT)
    failure = None
    try:
        while proc.poll() is None:
            time.sleep(ctx.poll_seconds)
            if ctx.pusher and ctx.pusher.fatal:
                failure = "push_failed"
                proc.send_signal(signal.SIGTERM)
                break
            if watch_stability:
                reason = certain_failure(out / "train_log.csv", cfg["warmup_tokens"], cfg["total_tokens"])
                if reason:
                    failure = f"stable_failed: {reason}"
                    log("STABILITY CLAUSE FAILED: STOPPING THE STABLE RUN", job=job["name"], reason=reason)
                    proc.send_signal(signal.SIGTERM)
                    break
    except BaseException:
        # Never leave the trainer running without its chain: a restarted chain would start a second one on the same
        # folder (Phase 1.5, 2026-12-29: n-s4-stable ran twice for 40 minutes). SIGTERM checkpoints it cleanly.
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise
    code = proc.wait()
    stdout.close()
    if ctx.pusher and not ctx.pusher.push_now():
        failure = failure or "push_failed"
    segment = json.loads((out / "segment.json").read_text()) if (out / "segment.json").exists() else None
    log("job end", job=job["name"], returncode=code, failure=failure,
        segment={k: segment.get(k) for k in ("step", "tokens", "finished", "nonfinite", "seconds")} if segment else None)
    return code, segment, failure


class Ctx:
    def __init__(self, args, store, pusher, pod):
        self.runs, self.data_dir, self.store, self.pusher, self.pod = args.runs, args.data_dir, store, pusher, pod
        self.max_minutes, self.ckpt_minutes, self.max_steps = args.max_minutes, args.ckpt_minutes, args.max_steps
        self.rehearsal, self.poll_seconds = args.rehearsal, args.poll_seconds
        self.order = []
        self.hub_repo = getattr(args, "hub_repo", None)
        self.no_push = getattr(args, "no_push", False)

    def pod_folders(self):
        return [(self.pod.folder, self.pod.folder.name)] if self.pod else []


def run_jobs(jobs, ctx, watch_stability=False):
    for job in jobs:
        code, segment, failure = run_job(job, ctx, watch_stability)
        if failure and failure.startswith("push_failed"):
            return "push_failed"
        if failure:
            return "stable_failed"
        if code != 0:
            return "job_failed"
        if not (segment or {}).get("finished"):
            log("job stopped before its token budget (time/step limit); the chain stops here", job=job["name"])
            return "job_failed"
    return "ok"


def stable_clauses(run_dir):
    """Clauses 1, 2 and 4 of LR_SWEEP_PREREG.md applied to a whole stable run (amendment 6)."""
    import lr_pick
    rows, final, segment, warmup = lr_pick.load(Path(run_dir))
    result = lr_pick.checks(rows, final, segment, warmup)
    result["passed"] = result["rule1_nonfinite_ok"] and result["rule2_no_spike"] and result["rule4_no_upward_drift"]
    (Path(run_dir) / "stability.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def do_pick(ctx):
    import lr_pick
    out = lr_pick.pick(ctx.runs)
    folder = Path(ctx.runs) / "stage2-lr-pick"
    folder.mkdir(exist_ok=True)
    (folder / "lr_pick.json").write_text(json.dumps(out, indent=2) + "\n")
    log("LR PICK", pick=out["pick"], tolerance=out["tolerance"], best=out["best_final_val_mix"],
        stable={lr: r["stable"] for lr, r in out["runs"].items()})
    if ctx.pusher:
        ctx.pusher.folders = [(folder, folder.name)] + ctx.pod_folders()
        ctx.pusher.push_now()
    return out


def free_sweep_disk(ctx, keep):
    """Delete local sweep checkpoints except `keep`, only once the repo holds the identical file (§2.6)."""
    from train.hub_store import verified
    import lr_pick
    for name in [*lr_pick.SEED0.values(), lr_pick.NOISE]:
        folder = Path(ctx.runs) / name
        if name == keep or not (folder / "ckpt.pt").exists():
            continue
        if ctx.store is not None and verified(folder, ctx.store, "ckpt.pt"):
            (folder / "ckpt.pt").unlink()
            log("freed local sweep checkpoint (identical copy in the repo)", run=name)


def do_merge(ctx, seed, c_name=None, d_name=None):
    from train.hub_store import push
    from train.merge import merge
    c_run = Path(ctx.runs) / (c_name or f"{pre(seed)}-C")
    d_run = Path(ctx.runs) / (d_name or f"{pre(seed)}-D")
    if (d_run / "merge.json").exists():
        log("merge already done, skipped", run=d_run.name)
        return "ok"
    import torch
    record = merge(c_run, d_run, k=20, device="cuda" if torch.cuda.is_available() else "cpu")
    log("merge D done", eval=record.get("eval"), seconds=record["seconds"])
    ctx.order.append({"job": d_run.name, "skipped": False})
    if ctx.pusher:
        ctx.pusher.folders = [(d_run, d_run.name), (c_run, c_run.name)] + ctx.pod_folders()
        if not ctx.pusher.push_now():
            return "push_failed"
    elif ctx.store is not None and not ctx.no_push:
        push(d_run, ctx.store)
    return "ok"


def run_arms(ctx, seed, peak_lr, arms):
    """B and C first, then D (merge of C's snapshots), then the remaining arms, so the G1 numbers come first."""
    first = [a for a in arms if a in ("B", "C")]
    rest = [a for a in arms if a not in ("B", "C")]
    if first:
        status = run_jobs(load_jobs("arms", seed, peak_lr, ctx.rehearsal, only=arm_names(seed, first)), ctx)
        if status != "ok":
            return status
    if "C" in first:
        status = do_merge(ctx, seed)
        if status != "ok":
            return status
    if rest:
        return run_jobs(load_jobs("arms", seed, peak_lr, ctx.rehearsal, only=arm_names(seed, rest)), ctx)
    return "ok"


def seed_chain(ctx, seed, peak_lr, arms=LAUNCH_ARMS):
    status = run_jobs(load_jobs("stable", seed, peak_lr, ctx.rehearsal), ctx, watch_stability=True)
    if status != "ok":
        return status
    clauses = stable_clauses(Path(ctx.runs) / f"{pre(seed)}-stable")
    log("stable run clauses", seed=seed, **{k: clauses[k] for k in ("rule1_nonfinite_ok", "rule2_no_spike",
                                                                   "rule4_no_upward_drift", "passed")})
    if not clauses["passed"]:
        log("STABLE RUN FAILED A STABILITY CLAUSE: ARMS NOT STARTED (fallback needs the human's yes)")
        return "stable_failed"
    return run_arms(ctx, seed, peak_lr, arms)


def run_capped(cmd, minutes, log_path):
    """Run a post-stage command with a hard time cap (the pod bills by the hour); returns (code, timed_out)."""
    with Path(log_path).open("a") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=out,
                                stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=minutes * 60), False
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            return None, True


ALL_ARMS = ("B", "Bp", "C", "F", "E05", "E10", "E25", "E50")


def arm_paths(ctx, seed, optional=(), names=None):
    """Local paths of seed k's A (stable), B, C, D, pulled from the store when missing; None if any is absent.

    Arms in `optional` (B', F, E...) are added when the store holds a finished run of them. `names` overrides the run
    folder of an arm (the Track S C_S re-run: {"C": "s-C-r2", "D": "s-D-r2"})."""
    names = names or {}
    paths = {}
    for arm, run in (("A", f"{pre(seed)}-stable"), ("B", f"{pre(seed)}-B"), ("C", f"{pre(seed)}-C")):
        run = names.get(arm, run)
        folder = ensure_local(run, ctx.runs, ctx.store)
        if folder is None:
            return None
        paths[arm] = folder / "ckpt.pt"
    for arm in optional:
        folder = ensure_local(f"{pre(seed)}-{arm}", ctx.runs, ctx.store)
        if folder is not None and already_done(folder, json.loads((folder / "ckpt.json").read_text())["config"]):
            paths[arm] = folder / "ckpt.pt"
    d = Path(ctx.runs) / names.get("D", f"{pre(seed)}-D")
    if not (d / "merge.json").exists() and ctx.store is not None:
        from train.hub_store import pull
        pull(ctx.store, d.name, d)
    if not (d / "model.safetensors").exists():
        return None
    paths["D"] = d
    return paths


def post_measure(ctx, seeds, minutes, extra=(), names=None, out_name=None):
    """analysis.measure.run on each seed's A, B, C, D (time-capped; partial JSON is kept), pushed to runs/measure-*."""
    for seed in seeds:
        paths = arm_paths(ctx, seed, optional=[] if names else [a for a in ALL_ARMS if a not in ("B", "C")],
                          names=names)
        out = Path(ctx.runs) / (out_name or f"measure-{pre(seed)}")
        out.mkdir(parents=True, exist_ok=True)
        if paths is None:
            log("measure skipped: arms missing", seed=seed)
            continue
        cap = minutes * len(paths)  # minutes is per model
        track_s = ["--task_marker", "Final answer:", "--micro_batch", "2", "--no_spectra_values"] \
            if str(seed) == "s" else []  # D4 marker; the 135M model needs half the pods' micro-batch on 24 GB
        cmd = [sys.executable, "-m", "analysis.measure.run", "--models", *[f"{a}={p}" for a, p in paths.items()],
               "--eval_dir", str(Path(ctx.data_dir) / "val_mix"), "--out", str(out / "measure.json"), *extra, *track_s]
        log("measure start", seed=seed, models=sorted(paths), cap_minutes=cap)
        code, timed_out = run_capped(cmd, cap, out / "stdout.log")
        log("measure end", seed=seed, returncode=code, timed_out=timed_out)
        ctx.order.append({"job": out.name, "skipped": False, "timed_out": timed_out})
        if ctx.pusher:
            ctx.pusher.folders = [(out, out.name)] + ctx.pod_folders()
            ctx.pusher.push_now()


CALIB_ARGS = ("--problems", "16", "--n", "32")  # preliminary pass@k grid on every arm (the spec's table uses n=64)


def post_calibrate(ctx, seed, minutes, extra=CALIB_ARGS, arms=("A", "B", "C", "D"), names=None, out_name=None):
    """rl.calibrate sweep (brief §6.1) on seed k's A, then B, C, D with the same grid and sizes, time-capped.

    A's sweep also writes the frozen task_config.json (exit 3 when no cell is in both difficulty bands; that is a
    result, recorded, not an error). Running the same sweep on B, C and D gives the pre-RL pass@k of every arm on
    identical problems, preliminary (val split, n=32) until the formal report on the frozen config.
    """
    paths = arm_paths(ctx, seed, names=names)
    base = Path(ctx.runs) / (out_name or f"calib-{pre(seed)}")
    base.mkdir(parents=True, exist_ok=True)
    if paths is None:
        log("calibration skipped: arms missing", seed=seed)
        return
    started = time.monotonic()
    for arm in arms:
        left = minutes - (time.monotonic() - started) / 60
        if left <= 1:
            log("calibration stopped: time cap reached", arm=arm)
            break
        marker = ["--marker", "Final answer:"] if str(seed) == "s" else []  # D4: Track S's answer marker
        code, timed_out = run_capped([sys.executable, "-m", "rl.calibrate", "--model", str(paths[arm]), "--backend",
                                      "hf", "--out", str(base / arm), *extra, *marker], left, base / "stdout.log")
        log("calibration sweep end", seed=seed, arm=arm, returncode=code, timed_out=timed_out)
        if ctx.pusher:
            ctx.pusher.folders = [(base, base.name)] + ctx.pod_folders()
            ctx.pusher.push_now()
    ctx.order.append({"job": base.name, "skipped": False})


MEASURE_ARGS = ("--loss_sets", "val_mix")  # on the pod: the val_mix loss set at the spec's sizes (tasks set later)


def post_export(ctx, seeds):
    """fp16 weights of each seed's finished models to a private Kaggle dataset (train/export_kaggle.py)."""
    for seed in seeds:
        out = Path(ctx.runs) / f"kaggle-{pre(seed)}"
        cmd = [sys.executable, "-m", "train.export_kaggle", "--seed", str(seed), "--runs", str(ctx.runs)]  # seed: 0-2 or s
        if ctx.hub_repo:
            cmd += ["--hub_repo", ctx.hub_repo]
        code, timed_out = run_capped(cmd, 20, Path(ctx.runs) / f"export-{pre(seed)}.log")
        log("kaggle export end", seed=seed, returncode=code, timed_out=timed_out)
        ctx.order.append({"job": out.name, "skipped": False, "returncode": code})


def post_stage(ctx, args):
    """After a successful plan: time-capped measurements and calibration on this pod (prompt §6.1 on the 4090)."""
    if args.export_seeds:
        post_export(ctx, args.export_seeds)
    if args.measure_seeds:
        post_measure(ctx, args.measure_seeds, args.measure_minutes, MEASURE_ARGS)
    if args.calibrate_seed is not None:
        post_calibrate(ctx, args.calibrate_seed, args.calibrate_minutes)


def fetch_converted(ctx, kaggle_cmd=None):
    """Download the converted Track S checkpoint (kernel output, ckpt only) into <runs>/_converted unless present."""
    dest = Path(ctx.runs) / "_converted"
    if (dest / "track_s/ckpt/ckpt.pt").exists():
        return True
    kaggle_cmd = kaggle_cmd or [sys.executable, "-m", "kaggle"]
    out = subprocess.run([*kaggle_cmd, "kernels", "output", CONVERT_KERNEL, "-p", str(dest), "--force", "-q",
                          "--file-pattern", r"track_s/ckpt/"], capture_output=True, text=True)
    ok = (dest / "track_s/ckpt/ckpt.pt").exists()
    log("converted Track S checkpoint", ok=ok, returncode=out.returncode, stderr=out.stderr[-200:])
    return ok


def plan_tracks(ctx):
    """Track S: re-warm (arm A = s-stable) -> B, C -> merge D."""
    if ensure_local("s-stable", ctx.runs, ctx.store) is None and not fetch_converted(ctx):
        return "job_failed"
    jobs = load_jobs("tracks", 0, None, ctx.rehearsal)
    status = run_jobs([j for j in jobs if j["name"] == "s-stable"], ctx)
    if status != "ok":
        return status
    status = run_jobs([j for j in jobs if j["name"] in ("s-B", "s-C")], ctx)
    if status != "ok":
        return status
    return do_merge(ctx, "s")


TRACK_S_RERUN = {"C": "s-C-r2", "D": "s-D-r2"}  # configs/stage3/TRACK_S_C_RERUN.md


def plan_tracks_c2(ctx):
    """Track S C_S re-run (human, 2026-12-28, after s-C diverged at step 1,109; configs/stage3/TRACK_S_C_RERUN.md).

    s-C's exact job (config, seed, data, branch point s-stable) under the new name s-C-r2, so s-C stays in the record
    untouched; watched by the stable-run clauses (stopped early once one has certainly failed); then D = merge of
    s-C-r2's 20 snapshots as s-D-r2."""
    if ensure_local("s-stable", ctx.runs, ctx.store) is None:
        log("s-stable not found locally or in the repo")
        return "job_failed"
    (job,) = [j for j in load_jobs("tracks", 0, None, ctx.rehearsal) if j["name"] == "s-C"]
    job["name"] = TRACK_S_RERUN["C"]
    status = run_jobs([job], ctx, watch_stability=True)
    if status != "ok":
        return status
    return do_merge(ctx, "s", c_name=TRACK_S_RERUN["C"], d_name=TRACK_S_RERUN["D"])


def post_tracks_c2(ctx, args):
    """Measure A_S, B_S, C_S-r2, D_S-r2 (pod S's measurement failed: CUDA OOM) and calibrate the two new arms."""
    if args.measure_minutes > 0:
        post_measure(ctx, ["s"], args.measure_minutes, MEASURE_ARGS, names=TRACK_S_RERUN, out_name="measure-s-r2")
    if args.calibrate_minutes > 0:
        post_calibrate(ctx, "s", args.calibrate_minutes, arms=("C", "D"), names=TRACK_S_RERUN, out_name="calib-s-r2")


def plan_tracks15(ctx):
    """Phase 1.5 W7 (PREREG A5): re-warm at 1,048,576 tokens/step (arm A = s15-stable) -> s15-B, s15-C (C watched by the
    stable-run clauses, so a divergence stops it early; R6 is read from its log) -> D = merge of s15-C's snapshots."""
    if ensure_local("s15-stable", ctx.runs, ctx.store) is None and not fetch_converted(ctx):
        return "job_failed"
    jobs = load_jobs("tracks15", 0, None, ctx.rehearsal)
    status = run_jobs([j for j in jobs if j["name"] == "s15-stable"], ctx)
    if status != "ok":
        return status
    status = run_jobs([j for j in jobs if j["name"] == "s15-B"], ctx)
    if status != "ok":
        return status
    status = run_jobs([j for j in jobs if j["name"] == "s15-C"], ctx, watch_stability=True)
    if status != "ok":
        return status
    return do_merge(ctx, "s", c_name="s15-C", d_name="s15-D")


def plan_launch1(ctx):
    status = run_jobs(load_jobs("sweep", 0, None, ctx.rehearsal), ctx)
    if status != "ok":
        return status
    out = do_pick(ctx)
    if out["pick"] is None:
        log("NO STABLE LR: the chain stops (LR_SWEEP_PREREG.md: rerun the sweep at {5e-4, 1e-3} and report)")
        return "no_stable_lr"
    free_sweep_disk(ctx, keep=sweep_run_name(out["pick"], 0))
    return seed_chain(ctx, 0, out["pick"])


def describe(args):
    """--dry_run: the plan as jobs, configs, token counts, minutes at the benchmark rate, repo paths, pod env."""
    if args.plan == "launch1":
        stages = [("sweep", 0, None, None), ("stable", 0, "<pick>", None), ("arms", 0, "<pick>", arm_names(0))]
    elif args.plan == "seed":
        stages = [("stable", args.seed, args.peak_lr or "<pick>", None),
                  ("arms", args.seed, args.peak_lr or "<pick>", arm_names(args.seed, args.arms))]
    elif args.plan == "arms":
        stages = [("arms", args.seed, args.peak_lr, arm_names(args.seed, args.arms))]
    elif args.plan == "tracks":
        stages = [("tracks", 0, None, None)]
    elif args.plan == "tracks_c2":
        stages = [("tracks", 0, None, ["s-C"])]
    elif args.plan == "tracks15":
        stages = [("tracks15", 0, None, None)]
    else:
        stages = [(args.phase, args.seed, args.peak_lr, args.only)]
    rows, total_tokens = [], 0
    for phase, seed, lr, only in stages:
        jobs = load_jobs(phase, seed, 1.0 if isinstance(lr, str) else lr, args.rehearsal, only)
        for job in jobs:
            cfg = job["config"]
            start = 100_000_000 // (REHEARSAL_DIV if args.rehearsal else 1) if job.get("resume_from_sweep") else 0
            if job.get("init_from"):
                start = (800_000_000 if job["track"] == "N" else 52_428_800) // (REHEARSAL_DIV if args.rehearsal else 1)
            new = cfg["total_tokens"] - start
            total_tokens += new
            rows.append({"job": job["name"], "phase": phase, "peak_lr": lr if isinstance(lr, str) else cfg["peak_lr"],
                         "from": job.get("init_from") or ("sweep run at the pick" if job.get("resume_from_sweep")
                                                          else "scratch"),
                         "tokens_to_train": new, "est_minutes_at_176k": round(new / BENCH_TOK_S / 60, 1),
                         "repo_path": f"runs/{job['name']}/",
                         "config": {k: cfg.get(k) for k in ("seed", "total_tokens", "warmup_tokens",
                                                            "decay_start_tokens", "decay_shape", "decay_floor",
                                                            "micro_batch", "accum", "compile", "eval_every_tokens")}})
    if args.plan == "launch1" or (args.plan in ("seed", "arms") and "C" in args.arms):
        seed = 0 if args.plan == "launch1" else args.seed
        rows.append({"job": f"{pre(seed)}-D", "phase": "merge", "from": f"uniform average of n-s{seed}-C's 20 snapshots",
                     "tokens_to_train": 0, "repo_path": f"runs/n-s{seed}-D/"})
    hours = total_tokens / BENCH_TOK_S / 3600
    return {"plan": args.plan or args.phase, "hub_repo": args.hub_repo, "rehearsal": args.rehearsal, "jobs": rows,
            "tokens_to_train": total_tokens, "training_hours_at_176k": round(hours, 2),
            "training_cost_at_0.89_per_h": round(hours * RATE_PER_H, 2),
            "not_included": "setup (~15 min), one compile warm-up per job (~1-1.5 min), full-val pass per job (~1 min),"
                            " merge + snapshot evals (~5 min)",
            "pod_env_expected": {"HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }} (write access to the repo)",
                                 "KAGGLE_API_TOKEN": "{{ RUNPOD_SECRET_kaggle_api_token }}",
                                 "CODE_SHA": "commit pinned in runpod/PREFLIGHT.md", "POD_PLAN": args.plan,
                                 "POD_TAG": args.pod_tag, "HUB_REPO": args.hub_repo,
                                 "RUNPOD_POD_ID": "set by Runpod (used to self-terminate)"}}


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--plan", choices=["launch1", "seed", "arms", "tracks", "tracks_c2", "tracks15"])
    p.add_argument("--phase", choices=sorted(PHASES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peak_lr", type=float)
    p.add_argument("--hub_repo", help="Checkpoint repo (org/name or file:///dir); omit to keep runs local only")
    p.add_argument("--data_dir", default="/workspace/data/data/N")
    p.add_argument("--runs", default="/workspace/runs")
    p.add_argument("--pod_tag", default="local")
    p.add_argument("--max_minutes", type=float, default=100000)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--push_minutes", type=float, default=15)
    p.add_argument("--push_retry_seconds", type=float, default=60)
    p.add_argument("--poll_seconds", type=float, default=5)
    p.add_argument("--max_steps", type=int, help="Train at most this many steps per job segment (smoke/rehearsal)")
    p.add_argument("--only", nargs="*", help="With --phase: run only these job names")
    p.add_argument("--rehearsal", action="store_true", help="Tiny shape and token counts / 10,000 (CPU rehearsal)")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--pod_checks", action="store_true", help="Run train/pod_checks.py first (fail fast)")
    p.add_argument("--no_push", action="store_true",
                   help="Read from the checkpoint repo but never write to it (a VM whose disk outlives eviction)")
    p.add_argument("--measure_seeds", nargs="*", default=[],
                   help="After a successful plan: analysis.measure.run on these seeds' A, B, C, D")
    p.add_argument("--measure_minutes", type=float, default=6, help="Time cap per model in a measurement run")
    p.add_argument("--export_seeds", nargs="*", default=[],
                   help="After a successful plan: fp16 weights of these seeds to private Kaggle datasets")
    p.add_argument("--arms", nargs="*", default=list(LAUNCH_ARMS),
                   help="Arms for --plan seed / --plan arms (B C first, then D, then the rest)")
    p.add_argument("--calibrate_seed", help="After a successful plan: rl.calibrate on this seed's arms (0-2 or s)")
    p.add_argument("--calibrate_minutes", type=float, default=25, help="Time cap for calibration + pass@k reports")
    args = p.parse_args(argv)
    if bool(args.plan) == bool(args.phase):
        p.error("give exactly one of --plan or --phase")
    if args.plan == "seed" and (args.seed == 0 or args.peak_lr is None):
        p.error("--plan seed needs --seed 1|2 and --peak_lr (seed 0 runs inside --plan launch1)")
    if args.plan == "arms" and args.peak_lr is None:
        p.error("--plan arms needs --peak_lr (it branches from the seed's finished stable run)")
    return args


def main(argv=None):
    args = parse(argv)
    if args.dry_run:
        print(json.dumps(describe(args), indent=2))
        return 0
    from train.hub_store import open_store
    store = open_store(args.hub_repo, private=True) if args.hub_repo else None
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    pod = PodLog(args.runs, args.pod_tag, args.plan or args.phase, args.seed, args.runs)
    if args.pod_checks:
        from train import pod_checks
        extra = {}
        if args.plan in ("tracks", "tracks_c2", "tracks15"):
            extra = dict(TRACK_S_CHECKS, warmup_config=__import__("train.pretrain", fromlist=["x"]).default_config(
                **{k: v for k, v in load_jobs("tracks", 0, None)[0]["config"].items()}))
        if not pod_checks.run_all(store=store, data_root=Path(args.data_dir).parent.parent, runs=pod.folder, **extra):
            pod.close()
            if store is not None:
                try:  # record the failure remotely when the repo is writable at all
                    from train.hub_store import push
                    push(pod.folder, store)
                except Exception as exc:
                    log("could not push the pod folder", error=str(exc)[:200])
            return EXIT["pod_checks"]
    pusher = None
    if store is not None and not args.no_push:
        pusher = Pusher(store, args.push_minutes * 60, args.push_retry_seconds)
        pusher.folders = [(pod.folder, pod.folder.name)]
        pusher.start()
    ctx = Ctx(args, store, pusher, pod)
    log("chain start", plan=args.plan, phase=args.phase, seed=args.seed, peak_lr=args.peak_lr, hub=args.hub_repo,
        rehearsal=args.rehearsal)
    try:
        if args.plan == "launch1":
            status = plan_launch1(ctx)
        elif args.plan == "seed":
            status = seed_chain(ctx, args.seed, args.peak_lr, args.arms)
            if status == "ok":
                post_stage(ctx, args)
        elif args.plan == "arms":
            status = run_arms(ctx, args.seed, args.peak_lr, args.arms)
            if status == "ok":
                post_stage(ctx, args)
        elif args.plan == "tracks":
            status = plan_tracks(ctx)
            if status == "ok":
                post_stage(ctx, args)
        elif args.plan == "tracks_c2":
            status = plan_tracks_c2(ctx)
            if status == "ok":
                post_tracks_c2(ctx, args)
        elif args.plan == "tracks15":
            status = plan_tracks15(ctx)
        else:
            status = run_jobs(load_jobs(args.phase, args.seed, args.peak_lr, args.rehearsal, args.only), ctx,
                              watch_stability=args.phase == "stable")
    finally:
        pod.close()
        summary = {"plan": args.plan, "phase": args.phase, "seed": args.seed, "order": ctx.order,
                   "status": locals().get("status", "crashed"), "pushes": pusher.pushes if pusher else 0}
        (pod.folder / "chain.json").write_text(json.dumps(summary, indent=2) + "\n")
        if pusher:
            pusher.folders = ctx.pod_folders()
            pusher.push_now()
            pusher.stop()
    log("chain end", status=status, order=[o["job"] for o in ctx.order])
    return EXIT[status]


if __name__ == "__main__":
    sys.exit(main())
