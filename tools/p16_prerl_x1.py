"""Phase 1.6 P3.2 (R2 input): pre-RL pass@64 on the X1 task set for A, B, C x seeds 0-2, ON a GPU VM.

    python tools/p16_prerl_x1.py --out ~/p15/<job>

rl.passk_after (64 samples x the 512 X1 eval problems, T = 1) on each init -> <out>/n-s<seed>-<arm>/passk_after.json.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--vllm_mem", default="0.08")
    a = p.parse_args(argv)
    from rl import passk_after
    from tools.p16_curv import weights
    out = Path(a.out).expanduser()
    for seed in (0, 1, 2):
        for arm, f in (("A", f"n-s{seed}-stable.pt"), ("B", f"n-s{seed}-B.pt"), ("C", f"n-s{seed}-C.pt")):
            dest = out / f"n-s{seed}-{arm}"
            if (dest / "passk_after.json").exists():
                continue
            passk_after.run(str(weights(f, seed)), str(ROOT / "configs/stage4/task_config_x1.json"), dest, "vllm", 64,
                            settings={"vllm_gpu_memory_utilization": float(a.vllm_mem)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
