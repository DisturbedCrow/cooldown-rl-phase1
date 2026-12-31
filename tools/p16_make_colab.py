"""Writes a Phase 1.6 Colab lane notebook (colab/p16_lane_<lane>.ipynb) and holds its jobs from the VM queue.

    python tools/p16_make_colab.py --lane cA --sha <commit> --jobs rl-p16-d-n-s0-D-lr3e-5 ...

The notebook: GPU check; HF_TOKEN from Colab's Secrets panel (printed only as set / not set); a clone of the repository
at <sha>; the lanes' vLLM / transformers pair; tools/p16_colab_lane.py on the jobs (300-step segments pushed to the Hub).
The jobs are added to runs/dispatch16/held_colab.json (the VM queue skips them; tools/p16_colab_collect.py copies a
finished run's logs from the Hub into results/phase16 and releases it).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "runs/dispatch16/held_colab.json"


def notebook(lane, sha, jobs):
    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(True)}
    md = (f"# Phase 1.6 Part 3, Colab lane {lane}\n\nRuntime: **T4 GPU**. Needs a secret **HF_TOKEN** (write access to "
          f"vivek008g) in the Secrets panel (key icon, left), notebook access on. Then *Run all*. Jobs: {', '.join(jobs)}. "
          f"Each run is pushed to the Hub after every 300 steps; a disconnect loses at most one segment — just run all "
          f"again (it resumes from the Hub). Code pinned at `{sha}`.")
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)},
                      code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
                      code("import os\nfrom google.colab import userdata\nos.environ['HF_TOKEN'] = userdata.get('HF_TOKEN') "
                           "or ''\nprint('HF_TOKEN set:', bool(os.environ['HF_TOKEN']))"),
                      code(f"!rm -rf /content/code && git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 "
                           f"/content/code\n!cd /content/code && git checkout -q {sha} && git log -1 --format='%H %s'"),
                      code("!pip install -q vllm==0.35.0 transformers==5.25.1 2>&1 | tail -3"),
                      code(f"!cd /content/code && PYTHONPATH=/content/code python tools/p16_colab_lane.py --jobs "
                           f"{' '.join(jobs)} --hours 11.5")],
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--lane", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--jobs", nargs="+", required=True)
    a = p.parse_args(argv)
    out = ROOT / "colab" / f"p16_lane_{a.lane}.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(notebook(a.lane, a.sha, a.jobs), indent=1) + "\n")
    held = json.loads(HELD.read_text()) if HELD.exists() else {}
    for j in a.jobs:
        held[j] = a.lane
    HELD.parent.mkdir(parents=True, exist_ok=True)
    HELD.write_text(json.dumps(held, indent=1))
    print(out)


if __name__ == "__main__":
    main()
