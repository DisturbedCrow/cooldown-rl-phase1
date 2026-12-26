"""Live monitor for the Track N runs on Runpod: polls the checkpoint store, prints one table, draws live figures and
raises alerts.

    .venv/bin/python analysis/monitor.py --every 300 --status_file STATUS.md          # Hub repo (default below)
    .venv/bin/python analysis/monitor.py --hub_repo file:///tmp/store --once          # local-folder store

Reads only the small files of runs/<job>/ (train_log.csv, eval.jsonl, segment.json, config.json, merge.json,
snapshot_evals.jsonl) and runs/pod-<tag>/ (pod.json, gpu.csv, disk.csv); ckpt.pt, snapshots and model weights are never
downloaded. On the Hub, huggingface_hub reads HF_TOKEN from the environment; this script never prints, logs or passes
the token.

Push age is now minus the newest time of a job's files in the store: file mtime for a file:// store; on the Hub, the
date of the last commit that touched each file (get_paths_info expand=True; snapshots and model weights excluded),
and if the Hub returns no commit dates, the time column of the job's last log row. The table says which ("mtime",
"commit" or "log").

Alerts (printed in capitals, and appended once each, dated, under "## Blocked" of --status_file):
non-finite steps above 0.5% of steps; tok/s below 150k for 10 min; no push for 30 min (unfinished jobs); a rule-2
loss spike (analysis/lr_pick.py clause 2, on the job's own steps); GPU utilisation below 70% for 10 min while a
process holds >= 1 GiB of GPU memory (training, so data loading is the bottleneck; idle setup minutes do not count);
disk above 80%.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_stage2 as F  # noqa: E402
from fig_stage2 import INK, INK2, S1, S2, t  # noqa: E402

DEFAULT_REPO = "vivek008g/cooldown-rl-phase1-ckpts"
JOB_FILES = ("train_log.csv", "eval.jsonl", "segment.json", "config.json", "merge.json", "snapshot_evals.jsonl")
POD_FILES = ("pod.json", "gpu.csv", "disk.csv")
NONFINITE_MAX = 0.005
TOK_S_MIN = F.GUARD_TOK_S
WINDOW_S = 600
PUSH_MAX_S = 1800
GPU_UTIL_MIN = 70.0
GPU_BUSY_MIB = 1024.0
DISK_MAX = 0.80
SOURCE_NAME = {"mtime": "FILE MTIME", "commit": "HUB COMMIT TIME", "log": "LOG TIME COLUMN"}
COLUMNS = ("job", "phase", "step", "tokens", "loss EMA", "lr", "tok/s", "nonfinite", "last val_mix", "push age", "ETA",
           "pod spend")


# ---------------------------------------------------------------- stores

class FolderReader:
    """A file:///dir store (train/hub_store.LocalStore layout). Times are file mtimes."""
    source = "mtime"

    def __init__(self, root):
        self.root = Path(root)

    def listing(self):
        base = self.root / "runs"
        if not base.is_dir():
            return {}
        return {p.relative_to(self.root).as_posix(): p.stat().st_mtime for p in base.rglob("*") if p.is_file()}

    def read(self, path):
        return (self.root / path).read_text(encoding="utf-8")


class HubReader:
    """A Hugging Face model repo, read-only (no create_repo). Times are last-commit dates per path."""
    source = "commit"

    def __init__(self, repo, api=None, download=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()  # token: HF_TOKEN from the environment, read by huggingface_hub itself
        self.api, self.repo, self._download = api, repo, download

    def listing(self):
        try:
            entries = list(self.api.list_repo_tree(self.repo, path_in_repo="runs", recursive=True, repo_type="model"))
        except Exception as err:  # no runs/ folder yet
            if type(err).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
                return {}
            raise
        files = {e.path: None for e in entries if getattr(e, "size", None) is not None}
        dated = [p for p in files if p.count("/") == 2]  # runs/<name>/<file>: not snapshots/ or nested folders
        for i in range(0, len(dated), 50):
            for info in self.api.get_paths_info(self.repo, dated[i:i + 50], expand=True, repo_type="model"):
                commit = getattr(info, "last_commit", None)
                if commit is not None and getattr(commit, "date", None) is not None:
                    files[info.path] = commit.date.timestamp()
        return files

    def read(self, path):
        if self._download is not None:
            return self._download(path)
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(self.repo, path, repo_type="model")).read_text(encoding="utf-8")


def open_reader(repo):
    return FolderReader(repo[len("file://"):]) if repo.startswith("file://") else HubReader(repo)


# ---------------------------------------------------------------- one poll

def job_phase(name):
    if name.startswith("n-sweep-"):
        return "sweep"
    if name.endswith("-stable"):
        return "stable"
    return "arms" if re.fullmatch(r"n-s\d+-\w+", name) else "?"


def name_seed(name):
    m = re.match(r"n-s(\d+)-", name) or re.search(r"-s(\d+)$", name)
    return int(m.group(1)) if m else None


def loads(text, default):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def snapshot(reader, now):
    """Everything the table, alerts and figures need from one poll of the store."""
    groups = {}
    for path, mtime in reader.listing().items():
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] == "runs":
            groups.setdefault(parts[1], {})["/".join(parts[2:])] = (path, mtime)
    jobs, pods = [], []
    for name, files in sorted(groups.items()):
        is_pod = name.startswith("pod-")
        data = {f: reader.read(files[f][0]) for f in (POD_FILES if is_pod else JOB_FILES) if f in files}
        times = [m for _, m in files.values() if m is not None]
        newest = max(times) if times else None
        (pods if is_pod else jobs).append(load_pod(name, data, newest, now) if is_pod
                                         else load_job(name, data, newest, reader.source))
    logs = [j["rows"] for j in jobs if j["rows"]]
    for job in jobs:
        job["own"] = F.own_rows(job["rows"], logs)
        summarize(job, pods, now)
    return {"jobs": jobs, "pods": pods, "now": now}


def load_job(name, data, newest, source):
    merge = loads(data.get("merge.json"), None)
    return {"name": name, "phase": job_phase(name), "rows": F.parse_log(data.get("train_log.csv", "")),
            "evals": F.parse_jsonl(data.get("eval.jsonl", "")), "segment": loads(data.get("segment.json"), {}) or {},
            "config": {} if merge is not None else (loads(data.get("config.json"), {}) or {}),
            "merge": merge, "newest": newest, "source": source}


def load_pod(name, data, newest, now):
    info = loads(data.get("pod.json"), {}) or {}
    started, rate = info.get("started_unix"), info.get("rate_per_h")
    hours = max(now - started, 0) / 3600 if started is not None else None
    return {"name": name, "tag": info.get("tag") or name[len("pod-"):], "phase": info.get("phase"),
            "seed": info.get("seed"), "gpu_name": info.get("gpu"), "started": started, "hours": hours,
            "spend": rate * hours if rate is not None and hours is not None else None,
            "gpu": F.parse_gpu_csv(data.get("gpu.csv", "")), "disk": F.parse_disk_csv(data.get("disk.csv", "")),
            "newest": newest}


def summarize(job, pods, now):
    rows, cfg, seg = job["rows"], job["config"], job["segment"]
    last = rows[-1] if rows else {}
    job["seed"] = cfg.get("seed", name_seed(job["name"]))
    job["step"] = last.get("step")
    job["tokens"] = last.get("tokens")
    job["lr"] = last.get("lr")
    job["loss_ema"] = F.ema([r["loss"] for r in rows])[-1] if rows else None
    tail = [r["tok_per_s"] for r in rows[-20:] if "tok_per_s" in r]
    job["tok_s"] = statistics.median(tail) if tail else None
    count = last["nonfinite"] if "nonfinite" in last else seg.get("nonfinite")
    job["nonfinite"] = count
    job["nonfinite_frac"] = count / job["step"] if count is not None and job["step"] else None
    vals = [e for e in job["evals"] if e.get("val_mix") is not None]
    if job["merge"] is not None:
        job["val_mix"], job["val_full"] = (job["merge"].get("eval") or {}).get("val_mix"), True
    else:
        job["val_mix"] = vals[-1]["val_mix"] if vals else None
        job["val_full"] = bool(vals and vals[-1].get("full"))
    total = cfg.get("total_tokens")
    job["total"] = total
    if job["merge"] is not None:
        job["finished"] = True
    elif total and job["tokens"] is not None:
        job["finished"] = job["tokens"] >= total
    else:
        job["finished"] = bool(seg.get("finished"))
    job["eta_s"] = None if job["finished"] or not total or not job["tok_s"] else (total - job["tokens"]) / job["tok_s"]
    job["last_time"] = last.get("time")
    if job["newest"] is not None:
        job["push_age"], job["push_source"] = now - job["newest"], job["source"]
    elif job["last_time"] is not None:
        job["push_age"], job["push_source"] = now - job["last_time"], "log"
    else:
        job["push_age"], job["push_source"] = None, "-"
    job["pod"] = pod_for(job, pods)


def pod_for(job, pods):
    """The pod that ran the job: same seed (any seed for the sweep, whose noise run has seed 1), started before the
    job's last logged step; the latest such pod."""
    cands = [p for p in pods if p["started"] is not None]
    if job["phase"] != "sweep" and job["seed"] is not None:
        cands = [p for p in cands if p["seed"] is None or p["seed"] == job["seed"]]
    when = job["last_time"] or job["newest"]
    if when is not None:
        cands = [p for p in cands if p["started"] <= when]
    return max(cands, key=lambda p: p["started"]) if cands else None


# ---------------------------------------------------------------- alerts

def sustained(times, flags, window=WINDOW_S):
    """True when every sample of the trailing window is flagged and the samples reach back at least the window."""
    if not times:
        return False
    end = times[-1]
    start = next((i for i in range(len(times) - 1, -1, -1) if times[i] <= end - window), None)
    return start is not None and all(flags[start:])


def step_times(rows):
    """(rows, times): the time column where the log has it, else seconds rebuilt from tokens / tok_per_s per step."""
    if rows and "time" in rows[-1]:
        timed = [r for r in rows if "time" in r]
        return timed, [r["time"] for r in timed]
    out, clock, prev = [], 0.0, None
    for r in rows:
        if prev is not None and r.get("tok_per_s"):
            clock += max(r["tokens"] - prev, 0) / r["tok_per_s"]
        prev = r["tokens"]
        out.append(clock)
    return rows, out


def alerts(snap):
    """[(key, text)]: key identifies the condition (for de-duplication), text is the capitalised message."""
    out = []
    for j in snap["jobs"]:
        name = j["name"]
        if j["nonfinite_frac"] is not None and j["nonfinite_frac"] > NONFINITE_MAX:
            out.append((f"nonfinite {name}", f"{name}: NONFINITE STEPS {j['nonfinite_frac']:.2%} "
                        f"({j['nonfinite']:.0f} OF {j['step']:,.0f}), LIMIT 0.5%"))
        spike = next((s for s in F.spikes(j["rows"]) if j["own"] and s[0]["step"] >= j["own"][0]["step"]), None)
        if spike:
            row, running = spike
            out.append((f"spike {name}", f"{name}: RULE-2 LOSS SPIKE AT STEP {row['step']:,.0f}: LOSS {row['loss']:.3f} "
                        f"> 1.5 X RUNNING MIN {running:.3f}"))
        if j["finished"]:
            continue
        rows, times = step_times(j["own"])
        if sustained(times, [r.get("tok_per_s", math.inf) < TOK_S_MIN for r in rows]):
            out.append((f"slow {name}", f"{name}: TOK/S BELOW 150K FOR 10 MIN (LAST 20 STEPS MEDIAN "
                        f"{j['tok_s'] / 1000:.0f}K)"))
        if j["push_age"] is not None and j["push_age"] > PUSH_MAX_S:
            out.append((f"push {name}", f"{name}: NO PUSH IN {duration(j['push_age']).upper()} "
                        f"(BY {SOURCE_NAME.get(j['push_source'], j['push_source']).upper()}), JOB NOT FINISHED"))
    for p in snap["pods"]:
        g = p["gpu"]
        if sustained([r["time"] for r in g], [r["util"] < GPU_UTIL_MIN and r["mem_mib"] >= GPU_BUSY_MIB for r in g]):
            out.append((f"gpu {p['name']}", f"{p['name']}: GPU UTILISATION BELOW 70% FOR 10 MIN WHILE TRAINING "
                        f"(LAST {g[-1]['util']:.0f}%): DATA LOADING IS THE BOTTLENECK"))
        if p["disk"] and p["disk"][-1]["total_gb"]:
            d = p["disk"][-1]
            if d["used_gb"] / d["total_gb"] > DISK_MAX:
                out.append((f"disk {p['name']}", f"{p['name']}: DISK {d['used_gb'] / d['total_gb']:.0%} FULL "
                            f"({d['used_gb']:.1f} OF {d['total_gb']:.1f} GB), LIMIT 80%"))
    return out


def record_alerts(status_file, found, now):
    """Append each alert under '## Blocked' of the status file, dated, unless its key is already listed there.
    Returns the lines added. Removing a line re-arms its alert."""
    path = Path(status_file)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    head = next((i for i, line in enumerate(lines) if line.strip() == "## Blocked"), None)
    if head is None:
        lines += ([""] if lines else []) + ["## Blocked", ""]
        head = len(lines) - 2
    end = next((i for i in range(head + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = "\n".join(lines[head:end])
    stamp = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    new, seen = [], set()
    for key, text in found:
        if f"`{key}`" in section or key in seen:
            continue
        seen.add(key)
        new.append(f"- {stamp} monitor alert `{key}`: {text}")
    if new:
        at = end
        while at > head + 1 and not lines[at - 1].strip():
            at -= 1
        if at == head + 1:
            new = [""] + new
        lines[at:at] = new
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [line for line in new if line]


# ---------------------------------------------------------------- table

def duration(seconds):
    s = int(max(seconds, 0))
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 86400}d{s % 86400 // 3600:02d}h"


def cells(j):
    def num(v, fmt):
        return "-" if v is None else fmt(v)
    pod = j["pod"]
    return [j["name"], j["phase"], num(j["step"], lambda v: f"{v:,.0f}"), num(j["tokens"], lambda v: f"{v / 1e6:.1f}M"),
            num(j["loss_ema"], lambda v: f"{v:.3f}"), num(j["lr"], lambda v: f"{v:.1e}"),
            num(j["tok_s"], lambda v: f"{v / 1000:.1f}k"), num(j["nonfinite_frac"], lambda v: f"{v:.2%}"),
            num(j["val_mix"], lambda v: f"{v:.3f}" + (" full" if j["val_full"] else "")),
            num(j["push_age"], lambda v: f"{duration(v)} {j['push_source']}"),
            "done" if j["finished"] else num(j["eta_s"], duration),
            f"{pod['tag']} ${pod['spend']:.2f}" if pod and pod["spend"] is not None else "-"]


def table(snap):
    rows = [list(COLUMNS)] + [cells(j) for j in snap["jobs"]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(COLUMNS))]
    lines = ["  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))) for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if not snap["jobs"]:
        lines.append("(no jobs in the store yet)")
    for p in snap["pods"]:
        g, d = (p["gpu"][-1] if p["gpu"] else None), (p["disk"][-1] if p["disk"] else None)
        lines.append(f"{p['name']}: phase {p['phase']}, seed {p['seed']}, {p['gpu_name'] or 'gpu ?'}, "
                     + (f"{p['hours']:.2f} h, ${p['spend']:.2f} so far" if p["spend"] is not None else "no pod.json")
                     + (f"; GPU {g['util']:.0f}% {g['mem_mib'] / 1024:.1f} GiB" if g else "")
                     + (f"; disk {d['used_gb']:.1f}/{d['total_gb']:.1f} GB" if d else ""))
    total = sum(p["spend"] for p in snap["pods"] if p["spend"] is not None)
    if snap["pods"]:
        lines.append(f"pods total: ${total:.2f} (rate_per_h x wall-clock since started_unix)")
    return "\n".join(lines)


# ---------------------------------------------------------------- live figures

def loss_svg(jobs):
    """Small multiples, one panel per job: train loss EMA over the job's own steps and its periodic val_mix."""
    W, cols, pw, ph = 760, 2, 290, 120
    rows_n = math.ceil(len(jobs) / cols)
    leg, _ = F.legend(24, 84, [("train loss, EMA (β = 0.98)", S1, None), ("val_mix (eval.jsonl)", S2, None)])
    body = list(leg)
    for i, j in enumerate(jobs):
        left, top = 70 + (i % cols) * 370, 136 + (i // cols) * (ph + 76)
        own = j["own"] or j["rows"]
        e = F.ema([r["loss"] for r in j["rows"]])[len(j["rows"]) - len(own):]
        pts = list(zip((r["tokens"] for r in own), e))
        xlo, xhi = own[0]["tokens"], own[-1]["tokens"]
        vals = [(ev["tokens"], ev["val_mix"]) for ev in j["evals"] if ev.get("val_mix") is not None and xlo <= ev["tokens"] <= xhi]
        later = [v for x, v in pts if x >= F.WARMUP_TOKENS] or [v for _, v in pts]
        ax = F.Axes(f"loss{i}", (left, top, left + pw, top + ph), (xlo, xhi), F.padded(later + [v for _, v in vals]))
        ax.yaxis(F.nice_ticks(ax.ylo, ax.yhi, 3), lambda v: f"{v:g}")
        ax.xaxis(F.nice_ticks(xlo, xhi, 4), F.token_fmt(xhi))
        ax.line(F.thin(pts, 400), S1)
        ax.line(vals, S2)
        for x, v in vals:
            ax.dot(x, v, S2)
        ax.body.append(t(left, top - 12, f"{j['name']}  ·  EMA {j['loss_ema']:.3f}"
                         + (f"  ·  val_mix {j['val_mix']:.3f}" if j["val_mix"] is not None else ""), 12, INK, weight="600"))
        body += ax.body
    H = 136 + rows_n * (ph + 76) + 10
    body.append(t(24, H - 12, "Each panel: the job's own steps (a branch's copy of its parent's log is left out).", 11, INK2))
    return F.base.svg(W, H + 8, body, "Live: training loss per job", f"{len(jobs)} jobs in the checkpoint store.")


def live_figures(snap, fig_dir, bench=None):
    fig_dir = Path(fig_dir)
    written = []
    jobs = [j for j in snap["jobs"] if j["rows"]]
    if jobs:
        written += F.write_figure(loss_svg(jobs), fig_dir / "loss")
    series, untimed = F.tok_series({j["name"]: j["rows"] for j in jobs})
    if series:
        written += F.write_figure(F.throughput_svg(series, None, bench, "Live: training throughput per job",
                                                   "One-minute medians of per-step tok/s over wall-clock.",
                                                   ["Per-step tok/s excludes eval and checkpoint time."], untimed),
                                  fig_dir / "tok_per_s")
    for stem, key, title, ylim, ref, ref_label, value, fmt in (
            ("gpu_util", "gpu", "Live: GPU utilisation per pod", (0, 100), GPU_UTIL_MIN,
             "70%: alert while training", lambda r: r["util"], lambda v: f"{v:.0f}%"),
            ("disk", "disk", "Live: container disk used per pod", (0, 100), 100 * DISK_MAX, "80%: alert",
             lambda r: 100 * r["used_gb"] / r["total_gb"] if r["total_gb"] else None, lambda v: f"{v:.0f}%")):
        panels = [(p["name"], [(r["time"], value(r)) for r in p[key]]) for p in snap["pods"] if p[key]]
        if not panels:
            continue
        times = [x for _, pts in panels for x, _ in pts]
        body = []
        bottom = F.strips(body, panels, 80, 700, 100, (min(times), max(times) + 1), ylim, ref, ref_label, fmt,
                          prefix=key)
        body.append(t(80, bottom + 40, f"wall-clock, UTC, starting {F.utc_day(min(times))}", 12, INK2))
        sub = ("nvidia-smi every 30 s (pod clock read as UTC)." if key == "gpu" else "disk.csv every 5 min.")
        written += F.write_figure(F.base.svg(760, int(bottom + 60), body, title, sub), fig_dir / stem)
    return written


# ---------------------------------------------------------------- main

def run_once(reader, now=None, status_file=None, fig_dir=None, out=print):
    now = time.time() if now is None else now
    snap = snapshot(reader, now)
    found = alerts(snap)
    out(datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
    out(table(snap))
    for _, text in found:
        out(f"ALERT {text}")
    added = record_alerts(status_file, found, now) if status_file and found else []
    figs = live_figures(snap, fig_dir, F.bench_tok_s(F.base.RES)) if fig_dir else []
    return {"snapshot": snap, "alerts": found, "recorded": added, "figures": figs}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hub_repo", default=DEFAULT_REPO, help="org/name on the Hub, or file:///dir")
    p.add_argument("--every", type=float, default=300, help="seconds between polls")
    p.add_argument("--once", action="store_true")
    p.add_argument("--status_file", help="append alerts under its '## Blocked' heading (e.g. STATUS.md)")
    p.add_argument("--fig_dir", default=str(HERE / "fig/live"))
    args = p.parse_args(argv)
    reader = open_reader(args.hub_repo)
    while True:
        try:
            run_once(reader, status_file=args.status_file, fig_dir=args.fig_dir)
        except Exception as err:  # a failed poll (network, a half-written file) must not stop the monitor
            if args.once:
                raise
            print(f"poll failed: {type(err).__name__}: {err}", flush=True)
        if args.once:
            return
        sys.stdout.flush()
        try:
            time.sleep(args.every)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
