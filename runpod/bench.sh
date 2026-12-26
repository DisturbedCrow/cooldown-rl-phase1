#!/usr/bin/env bash
# Step 0b benchmark on a fresh Runpod PyTorch pod. Paste into the Web Terminal, or:
#   curl -sL https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/runpod/bench.sh \
#     | CODE_SHA=<sha> GPU_USD=<price per hour> bash
# STEPS / TIMED_FROM default to 20 / 8 (not the script's 30 / 10) to keep two GPUs under the $1 Step 0 cap.
set -euo pipefail
git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /workspace/code && cd /workspace/code
git checkout -q "${CODE_SHA:?set CODE_SHA to the commit you want}"
pip install -q "transformers==4.57.6" numpy
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
STEPS="${STEPS:-20}"; TIMED_FROM="${TIMED_FROM:-8}"
python -m train.benchmark_gpu --shapes nano_50m --micro_batches 8 16 32 64 128 --variants baseline compile \
    --steps "$STEPS" --timed_from "$TIMED_FROM" --gpu_usd_per_hour "${GPU_USD:?}" --out /workspace/bench_n
python -m train.benchmark_gpu --shapes smollm2_135m --micro_batches 4 8 16 32 64 --variants baseline compile \
    --steps "$STEPS" --timed_from "$TIMED_FROM" --gpu_usd_per_hour "${GPU_USD:?}" --out /workspace/bench_s
python - <<'PY'
import json; print("BENCH_JSON " + json.dumps({"n": json.load(open("/workspace/bench_n/benchmark.json")),
                                "s": json.load(open("/workspace/bench_s/benchmark.json"))}))
PY
