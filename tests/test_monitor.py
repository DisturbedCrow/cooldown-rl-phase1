"""analysis/monitor.py on a fake file:// store built from SYNTHETIC fixture logs (temp dirs only)."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import fig_stage2  # noqa: E402
import monitor  # noqa: E402

FIXTURE_NOW = 1_900_000_000.0  # synthetic clock shared by every fixture
FIXTURE_STEP_TOKENS = 131_072
FULL_COLUMNS = ("step", "tokens", "lr", "loss", "grad_norm", "tok_per_s", "mem_gb", "nonfinite", "time")
OLD_COLUMNS = FULL_COLUMNS[:7]


def fixture_loss(tokens):
    return 3.5 + 7.0 * math.exp(-tokens / 30e6)


def fixture_rows(n, step_tokens=FIXTURE_STEP_TOKENS, first_step=1, first_tokens=0, loss=None, tok_s=170_000.0,
                 end_time=FIXTURE_NOW - 60, nonfinite=None, lr=2e-3):
    """Synthetic train_log rows; times run backwards from end_time by step_tokens / tok_s per step."""
    rows = []
    for i in range(n):
        tokens = first_tokens + (i + 1) * step_tokens
        rows.append({"step": first_step + i, "tokens": tokens, "lr": lr(tokens) if callable(lr) else lr,
                     "loss": loss(i, tokens) if loss else fixture_loss(tokens), "grad_norm": 1.0,
                     "tok_per_s": tok_s(i) if callable(tok_s) else tok_s, "mem_gb": 18.0,
                     "nonfinite": nonfinite(i) if nonfinite else 0})
    clock = end_time
    for row in reversed(rows):
        row["time"] = clock
        clock -= step_tokens / row["tok_per_s"]
    return rows


def write_log(path, rows, columns=FULL_COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(columns) + "\n" + "".join(",".join(repr(r[c]) for c in columns) + "\n" for r in rows))


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in items))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def gpu_csv(start, end, util=97, mem=18900):
    lines = ["timestamp, utilization.gpu [%], memory.used [MiB], temperature.gpu, power.draw [W]"]
    t = start
    while t <= end:
        u = util(t) if callable(util) else util
        m = mem(t) if callable(mem) else mem
        stamp = datetime.fromtimestamp(t, timezone.utc).strftime("%Y/%m/%d %H:%M:%S.123")
        lines.append(f"{stamp}, {u} %, {m} MiB, 61, 380.12 W")
        t += 30
    return "\n".join(lines) + "\n"


def disk_csv(start, end, used=12.0, total=30.0):
    rows = ["time,used_gb,total_gb"]
    t = start
    while t <= end:
        rows.append(f"{t},{used(t) if callable(used) else used},{total}")
        t += 300
    return "\n".join(rows) + "\n"


def fixture_store(root, rows=None, columns=FULL_COLUMNS, push_age=240, total=800_000_000, segment=None,
                  util=97, mem=18900, used=12.0, job="n-s1-stable"):
    """A file:// store with one stable job and its pod; returns the store root."""
    rows = fixture_rows(1000) if rows is None else rows
    run = root / "runs" / job
    write_log(run / "train_log.csv", rows, columns)
    write_jsonl(run / "eval.jsonl", [{"step": 0, "tokens": 0, "val_mix": 10.9, "val_fwe": 10.9},
                                     {"step": 500, "tokens": 65_536_000, "lr": 2e-3, "val_mix": 5.123, "val_fwe": 5.0}])
    write_json(run / "config.json", {"peak_lr": 2e-3, "seed": 1, "total_tokens": total, "decay_start_tokens": None})
    if segment is not None:
        write_json(run / "segment.json", segment)
    (run / "ckpt.pt").write_bytes(b"fixture weights, must never be read")
    (run / "snapshots").mkdir()
    (run / "snapshots/tokens_000810000000.pt").write_bytes(b"fixture snapshot, must never be read")
    for p in run.rglob("*"):
        if p.is_file():
            os.utime(p, (FIXTURE_NOW - push_age, FIXTURE_NOW - push_age))
    pod = root / "runs/pod-seed1-a"
    write_json(pod / "pod.json", {"tag": "seed1-a", "phase": "stable", "seed": 1, "gpu": "RTX 4090", "rate_per_h": 0.89,
                                  "started_unix": FIXTURE_NOW - 7200})
    (pod / "gpu.csv").write_text(gpu_csv(FIXTURE_NOW - 3600, FIXTURE_NOW - 30, util, mem))
    (pod / "disk.csv").write_text(disk_csv(FIXTURE_NOW - 3600, FIXTURE_NOW - 30, used))
    return root


def poll(root):
    lines = []
    out = monitor.run_once(monitor.FolderReader(root), now=FIXTURE_NOW, out=lines.append)
    return out, "\n".join(lines)


def keys(root):
    return sorted(k for k, _ in poll(root)[0]["alerts"])


class TableTest(unittest.TestCase):
    def test_table_has_every_column_and_known_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            losses = [10.0 - 0.005 * i + (0.3 if i % 7 == 0 else 0.0) for i in range(1000)]
            rows = fixture_rows(1000, loss=lambda i, _: losses[i], tok_s=lambda i: 160_000.0 + (i % 3) * 1000.0,
                                nonfinite=lambda i: 3 if i >= 900 else 0)
            out, text = poll(fixture_store(Path(tmp), rows))
            job = out["snapshot"]["jobs"][0]
            expected = losses[0]
            for x in losses[1:]:
                expected = 0.98 * expected + 0.02 * x
            self.assertAlmostEqual(job["loss_ema"], expected, places=9)
            self.assertEqual(job["tok_s"], 161_000.0, "median of the last 20 steps' tok/s")
            self.assertAlmostEqual(job["nonfinite_frac"], 3 / 1000)
            self.assertAlmostEqual(job["eta_s"], (800_000_000 - 1000 * FIXTURE_STEP_TOKENS) / 161_000.0)
            self.assertAlmostEqual(job["push_age"], 240.0)
            self.assertEqual(job["push_source"], "mtime")
            self.assertAlmostEqual(job["pod"]["spend"], 0.89 * 2.0)
            header = text.splitlines()[1]
            for column in monitor.COLUMNS:
                self.assertIn(column, header)
            row = next(line for line in text.splitlines() if line.startswith("n-s1-stable"))
            for cell in ("stable", "1,000", "131.1M", f"{expected:.3f}", "2.0e-03", "161.0k", "0.30%", "5.123",
                         "4m mtime", "1h09m", "seed1-a $1.78"):
                self.assertIn(cell, row)
            self.assertIn("pods total: $1.78", text)

    def test_old_logs_without_nonfinite_and_time_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture_store(Path(tmp), fixture_rows(1000, tok_s=120_000.0), columns=OLD_COLUMNS,
                                 segment={"step": 1000, "tokens": 1000 * FIXTURE_STEP_TOKENS, "nonfinite": 7,
                                          "finished": False})
            out, _ = poll(root)
            job = out["snapshot"]["jobs"][0]
            self.assertAlmostEqual(job["nonfinite_frac"], 7 / 1000, msg="segment.json count when the column is missing")
            self.assertIsNone(job["last_time"])
            # 1000 steps at 120k tok/s last ~18 minutes by the tokens / tok_per_s clock: the slow alert still fires.
            self.assertEqual(keys(root), ["nonfinite n-s1-stable", "slow n-s1-stable"])

    def test_only_small_files_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader = monitor.FolderReader(fixture_store(Path(tmp)))
            read = []
            original = reader.read
            reader.read = lambda path: read.append(path) or original(path)
            monitor.run_once(reader, now=FIXTURE_NOW, out=lambda *_: None)
            self.assertTrue(read)
            self.assertFalse([p for p in read if p.endswith(".pt") or "/snapshots/" in p], read)


class AlertTest(unittest.TestCase):
    def test_clean_store_raises_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(keys(fixture_store(Path(tmp))), [])

    def test_each_alert_fires_on_its_fixture(self):
        cases = {
            "nonfinite n-s1-stable": dict(rows=fixture_rows(1000, nonfinite=lambda i: 6 if i > 500 else 0)),
            "slow n-s1-stable": dict(rows=fixture_rows(1000, tok_s=lambda i: 170_000.0 if i < 100 else 120_000.0)),
            "push n-s1-stable": dict(push_age=2400),
            "spike n-s1-stable": dict(rows=fixture_rows(1000, loss=lambda i, tok: 3 * fixture_loss(tok) if i == 900
                                                        else fixture_loss(tok))),
            "gpu pod-seed1-a": dict(util=lambda t: 50 if t > FIXTURE_NOW - 900 else 97),
            "disk pod-seed1-a": dict(used=25.0),
        }
        for key, kwargs in cases.items():
            with self.subTest(key), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(keys(fixture_store(Path(tmp), **kwargs)), [key])

    def test_near_misses_do_not_fire(self):
        cases = {
            "slow for 5 of 10 minutes": dict(rows=fixture_rows(1000, tok_s=lambda i: 120_000.0 if i >= 600 else 170_000.0)),
            "finished job, old push": dict(push_age=7200, total=1000 * FIXTURE_STEP_TOKENS),
            "spike only during warmup": dict(rows=fixture_rows(1000, loss=lambda i, tok: 30.0 if i == 30 else fixture_loss(tok))),
            "low util but no training process (setup)": dict(util=20, mem=0),
            "low util for 5 minutes": dict(util=lambda t: 50 if t > FIXTURE_NOW - 300 else 97),
            "disk at 80%": dict(used=24.0),
            "nonfinite at 0.5%": dict(rows=fixture_rows(1000, nonfinite=lambda i: 5 if i > 500 else 0)),
        }
        for name, kwargs in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(keys(fixture_store(Path(tmp), **kwargs)), [])

    def test_spike_inherited_from_a_parent_is_reported_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = fixture_rows(600, loss=lambda i, tok: 3 * fixture_loss(tok) if i == 400 else fixture_loss(tok),
                                  end_time=FIXTURE_NOW - 3000)
            child = parent + fixture_rows(400, first_step=601, first_tokens=600 * FIXTURE_STEP_TOKENS)
            root = fixture_store(Path(tmp), child, job="n-s1-B")
            write_log(root / "runs/n-s1-stable/train_log.csv", parent)
            write_json(root / "runs/n-s1-stable/config.json", {"seed": 1, "total_tokens": 600 * FIXTURE_STEP_TOKENS})
            self.assertEqual(keys(root), ["spike n-s1-stable"])

    def test_alerts_are_capitalised_and_appended_once_under_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture_store(Path(tmp) / "store", push_age=2400, used=25.0)
            status = Path(tmp) / "STATUS.md"
            status.write_text("# Status\n\n## Blocked\n\n- Every paid launch waits for the human's go.\n\n"
                              "## Needs human decision\n\n1. something\n")
            printed = []
            first = monitor.run_once(monitor.FolderReader(root), now=FIXTURE_NOW, status_file=status, out=printed.append)
            alert_lines = [p for p in printed if p.startswith("ALERT ")]
            self.assertEqual(len(alert_lines), 2)
            for line in alert_lines:
                message = line.split(": ", 1)[1]
                self.assertEqual(message, message.upper())
            self.assertEqual(len(first["recorded"]), 2)
            second = monitor.run_once(monitor.FolderReader(root), now=FIXTURE_NOW + 300, status_file=status,
                                      out=lambda *_: None)
            self.assertEqual(second["recorded"], [], "a listed alert is not appended again")
            lines = status.read_text().splitlines()
            blocked, needs = lines.index("## Blocked"), lines.index("## Needs human decision")
            listed = [i for i, line in enumerate(lines) if "monitor alert" in line]
            self.assertEqual(len(listed), 2)
            self.assertTrue(all(blocked < i < needs for i in listed))
            self.assertIn("- Every paid launch waits for the human's go.", lines)
            self.assertEqual(sum("`push n-s1-stable`" in line for line in lines), 1)
            self.assertEqual(sum("`disk pod-seed1-a`" in line for line in lines), 1)
            stamp = datetime.fromtimestamp(FIXTURE_NOW).astimezone().strftime("%Y-%m-%d %H:%M")
            self.assertTrue(all(lines[i].startswith(f"- {stamp}") for i in listed))

    def test_blocked_heading_is_created_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / "STATUS.md"
            status.write_text("# Status\n")
            added = monitor.record_alerts(status, [("disk pod-x", "pod-x: DISK 90% FULL")], FIXTURE_NOW)
            self.assertEqual(len(added), 1)
            text = status.read_text()
            self.assertIn("## Blocked", text)
            self.assertLess(text.index("## Blocked"), text.index("`disk pod-x`"))


class FigureAndCliTest(unittest.TestCase):
    def test_live_figures_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture_store(Path(tmp) / "store")
            fig = Path(tmp) / "fig"
            out = monitor.run_once(monitor.FolderReader(root), now=FIXTURE_NOW, fig_dir=fig, out=lambda *_: None)
            stems = ("loss", "tok_per_s", "gpu_util", "disk")
            for stem in stems:
                self.assertTrue((fig / f"{stem}.svg").read_text().startswith("<svg"), stem)
                if fig_stage2.RSVG:
                    self.assertEqual((fig / f"{stem}.png").read_bytes()[:4], b"\x89PNG", stem)
            self.assertEqual(len(out["figures"]), len(stems) * (2 if fig_stage2.RSVG else 1))

    def test_cli_once_on_a_file_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture_store(Path(tmp) / "store", util=lambda t: 50 if t > FIXTURE_NOW - 900 else 97)
            status = Path(tmp) / "STATUS.md"
            status.write_text("## Blocked\n")
            env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
            proc = subprocess.run([sys.executable, str(ROOT / "analysis/monitor.py"), "--hub_repo", f"file://{root}",
                                   "--once", "--status_file", str(status), "--fig_dir", str(Path(tmp) / "fig")],
                                  capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("push age", proc.stdout)
            self.assertIn("n-s1-stable", proc.stdout)
            # The CLI runs on the real clock; the GPU alert depends only on gpu.csv's own timestamps.
            self.assertIn("ALERT pod-seed1-a: GPU UTILISATION BELOW 70%", proc.stdout)
            self.assertIn("`gpu pod-seed1-a`", status.read_text())
            self.assertTrue((Path(tmp) / "fig/loss.svg").exists())


class HubReaderTest(unittest.TestCase):
    """HubReader against a stand-in for huggingface_hub.HfApi (no network)."""

    def fake(self, dated=True):
        root = fixture_store(Path(self.tmp.name))
        files = monitor.FolderReader(root).listing()

        class Entry:
            def __init__(self, path, date=None):
                self.path, self.size = path, 1
                self.last_commit = type("Commit", (), {"date": date})() if date else None

        class Api:
            def list_repo_tree(self, repo, path_in_repo, recursive, repo_type):
                return [Entry(p) for p in files]

            def get_paths_info(self, repo, paths, expand, repo_type):
                assert expand and len(paths) <= 50
                when = datetime.fromtimestamp(FIXTURE_NOW - 120, timezone.utc) if dated else None
                return [Entry(p, when) for p in paths]
        downloaded = []

        def download(path):
            downloaded.append(path)
            return (root / path).read_text()
        return monitor.HubReader("fixture/repo", api=Api(), download=download), downloaded

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_push_age_from_commit_dates_and_only_small_files(self):
        reader, downloaded = self.fake()
        job = monitor.snapshot(reader, FIXTURE_NOW)["jobs"][0]
        self.assertEqual((job["push_age"], job["push_source"]), (120.0, "commit"))
        self.assertFalse([p for p in downloaded if p.endswith(".pt") or "/snapshots/" in p], downloaded)
        self.assertIn("runs/n-s1-stable/train_log.csv", downloaded)

    def test_falls_back_to_the_log_time_column(self):
        reader, _ = self.fake(dated=False)
        job = monitor.snapshot(reader, FIXTURE_NOW)["jobs"][0]
        self.assertEqual((job["push_age"], job["push_source"]), (60.0, "log"))


if __name__ == "__main__":
    unittest.main()
