"""Phase 1.5 calibration job, run ON a GPU VM by the queue (W4, W7): fetch a Track N init, run rl.calibrate's sweep.

    python tools/p15_calib_job.py --init n-s0-B.pt --seed 0 --grid '<json>' --out ~/p15/<name> [--set KEY=VALUE ...]

The sweep is rl.calibrate's (val split, --problems 32 per cell, --n 64 samples, T = 1, 256 new tokens; PREREG R4);
its calibration.json/.csv go to <out>/calib/. The frozen config is written afterwards by ``rl.calibrate --freeze-r4``.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--init", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid", required=True)
    p.add_argument("--marker")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    init = Path(args.init)
    if not init.exists():
        from tools import colab_prerl as fetch
        fetch.WORK = Path.home() / "prerl"
        init = fetch.weights(args.seed, args.init)
    out = Path(args.out).expanduser() / "calib"
    cmd = [sys.executable, "-m", "rl.calibrate", "--model", str(init), "--backend", "vllm", "--out", str(out),
           "--grid", args.grid, "--problems", "32", "--n", "64", *(["--marker", args.marker] if args.marker else []),
           "--set", *args.set]
    print(json.dumps({"cmd": cmd[1:]}), flush=True)
    code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    # Sweep mode exits 3 when no cell meets the Phase 1 band; that band is not R4's, so it is not a failure here.
    return 0 if code in (0, 3) and (out / "calibration.json").exists() else (code or 1)


if __name__ == "__main__":
    sys.exit(main())
