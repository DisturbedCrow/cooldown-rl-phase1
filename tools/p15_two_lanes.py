"""Two tools/colab_rl.py lanes on a 2-GPU machine (a Kaggle 2 x T4 session), one per GPU, printing whole lines only.

    python -m tools.p15_two_lanes --lanes '[[job, ...], [job, ...]]' [--work /tmp/p15]

Each lane is ``tools/colab_rl.py --jobs <its list> --work <work>/lane<i>`` with CUDA_VISIBLE_DEVICES=i; their output is
read line by line and printed under a lock, so a long ``@@RESULT`` line is never interleaved with the other lane's.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--lanes", required=True)
    p.add_argument("--work", default="/tmp/p15")
    p.add_argument("--max_minutes", default="690")
    args = p.parse_args(argv)
    lanes = json.loads(args.lanes)
    lock = threading.Lock()
    procs = []
    for i, jobs in enumerate(lanes):
        cmd = [sys.executable, str(ROOT / "tools/colab_rl.py"), "--jobs", json.dumps(jobs), "--work",
               f"{args.work}/lane{i}", "--max_minutes", args.max_minutes, "--min_start_minutes", "15"]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "PYTHONPATH": str(ROOT)}))

    def pump(i, proc):
        for line in proc.stdout:
            with lock:
                sys.stdout.write(line if line.startswith("@@") else f"[lane{i}] {line}")
                sys.stdout.flush()

    threads = [threading.Thread(target=pump, args=(i, pr)) for i, pr in enumerate(procs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return max(pr.wait() for pr in procs)


if __name__ == "__main__":
    sys.exit(main())
