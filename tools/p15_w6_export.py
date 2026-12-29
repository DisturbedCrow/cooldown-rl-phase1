"""W6 (PREREG A9.3): export each new seed's models to its public Kaggle weights dataset once its pretraining is done.

    python tools/p15_w6_export.py --seeds 3 4 5 --out ~/p15/<name>

The RL lanes (Azure VMs, Azure ML, Colab) take init weights anonymously from `vivekgupta008/cooldown-phase1-n-s<k>-
weights` (tools/colab_prerl.py), so seeds 3-5 need theirs. Waits for tools/p15_pretrain_job.py's `seed<k>.done`, then
runs Phase 1's exporter (train.export_kaggle: fp16 `<run>.pt` per finished arm, created --public), which pulls a run's
checkpoint back from the Hub when the pretraining job has already pruned it from the VM; the pulled files are deleted
again afterwards (they are the Hub's copies). Runs under ~/venv-pt (Phase 1's pod software, which has kaggle).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
RUNS = Path("/workspace/runs15")
DONE = Path.home() / "p15/p15-w6-pretrain"
PY = str(Path.home() / "venv-pt/bin/python")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--poll", type=int, default=120)
    a = p.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        marker = out / f"export{seed}.done"
        if marker.exists():
            continue
        while not (DONE / f"seed{seed}.done").exists():
            time.sleep(a.poll)
        code = subprocess.run([PY, "-m", "train.export_kaggle", "--seed", str(seed), "--runs", str(RUNS), "--hub_repo",
                               HUB], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
        if code:
            return code
        for path in RUNS.glob(f"n-s{seed}-*/**/*"):
            if path.is_file() and path.stat().st_size >= (8 << 20):
                path.unlink()
        export = RUNS / f"kaggle-n-s{seed}" / "export.json"
        marker.write_text(export.read_text() if export.exists() else json.dumps({"seed": seed}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
