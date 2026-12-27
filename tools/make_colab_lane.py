"""Write one Colab RL lane: colab/lanes/<lane>.json (its jobs) and colab/rl_lane_<lane>.ipynb (pinned to a commit).

    python tools/make_colab_lane.py --lane c0 --sha <code commit> --jobs '[{"name": ..., "init": ..., "lr": ...}, ...]'

The notebook clones the repository at <sha>, installs the same vLLM / transformers pair as the Kaggle lanes, and runs
tools/colab_rl.py on the lane's jobs, written into the cell itself (the lane file is a record; it is committed after
<sha>, so the clone does not contain it). Each job is skipped if another lane already finished it.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook(lane, sha, jobs):
    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(True)}
    names = ", ".join(j["name"] for j in jobs)
    md = (f"# Stage 4 GRPO, Colab lane {lane}\n\nRuntime: T4 GPU. Run all. Jobs (in order, each skipped if another lane "
          f"already finished it): {names}. Each finished run prints one `@@RESULT rl-...` line; "
          f"`tools/colab_collect.py` decodes it. Code pinned at `{sha}`.")
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)},
                      code("!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
                      code(f"!rm -rf /content/code && git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 "
                           f"/content/code\n!cd /content/code && git checkout -q {sha} && git log -1 --format='%H %s'"),
                      code("!pip install -q vllm==0.35.0 transformers==5.25.1 2>&1 | tail -3\n"
                           "!python -c \"import torch, transformers; print(torch.__version__, transformers.__version__, "
                           "torch.cuda.is_available())\""),
                      code(f"!cd /content/code && python tools/colab_rl.py --jobs '{json.dumps(jobs)}'")],
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--lane", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--jobs", required=True)
    args = p.parse_args(argv)
    jobs = json.loads(args.jobs)
    (ROOT / "colab/lanes").mkdir(parents=True, exist_ok=True)
    (ROOT / f"colab/lanes/{args.lane}.json").write_text(json.dumps(jobs) + "\n")
    (ROOT / f"colab/rl_lane_{args.lane}.ipynb").write_text(json.dumps(notebook(args.lane, args.sha, jobs), indent=1) + "\n")
    print(f"colab/rl_lane_{args.lane}.ipynb: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
