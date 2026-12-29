"""W6 pre-RL measurements in a VM slot (PREREG A26): tools/colab_prerl.py passk, then measure, for some models.

    python tools/p15_prerl_job.py --models s5:A s5:B --out ~/p15/<job>

The same tool and settings as the Azure ML lanes (passk; measure with -- --micro_batch 2 on a 15 GB T4). Every
@@RESULT line is also written to <out>/results.txt; once the queue has copied the job back, runs/watch/w6_prerl_vm.sh
hands that file to the collector (runs/watch/colab_vm_<job>.txt -> tools/colab_collect.py).
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--parts", nargs="+", choices=("passk", "measure"), default=["passk", "measure"],
                   help="passk only for W6's E arms (A27: the dose mediation reads pre-RL pass@64, not the measures)")
    a = p.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PRERL_WORK": str(Path.home() / "prerl-vm" / out.name)}
    status = 0
    with (out / "results.txt").open("a") as res:
        cmds = {"passk": ["passk", "--models", *a.models],
                "measure": ["measure", "--models", *a.models, "--", "--micro_batch", "2"]}
        for cmd in (cmds[part] for part in a.parts):
            proc = subprocess.Popen([sys.executable, str(ROOT / "tools/colab_prerl.py"), *cmd], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                if line.startswith("@@RESULT "):
                    res.write(line)
                    res.flush()
            status = status or proc.wait()
    return status


if __name__ == "__main__":
    sys.exit(main())
