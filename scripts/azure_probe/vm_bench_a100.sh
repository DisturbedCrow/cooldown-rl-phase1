#!/usr/bin/env bash
# Runs on the probe VM: installs torch, clones repo, runs reduced benchmark (fits the 25-min GPU cap).
set -x
PRICE="${1:-0.179}"
cd ~
python3 -m pip --version || (curl -sS https://bootstrap.pypa.io/get-pip.py | python3 - --user -q)
export PATH=$HOME/.local/bin:$PATH
python3 -m pip install -q --user torch "transformers==4.57.6" numpy 2>&1 | tail -3
python3 -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())"
[ -d code ] || git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 code
cd code && git rev-parse --short HEAD
nvidia-smi --query-gpu=name,memory.total --format=csv
timeout 600 python3 -m train.benchmark_gpu --shapes nano_50m --micro_batches 8 16 32 64 --variants baseline compile --steps 6 --timed_from 3 --gpu_usd_per_hour "$PRICE" --out /tmp/bench_n
timeout 600 python3 -m train.benchmark_gpu --shapes smollm2_135m --micro_batches 8 16 32 --variants baseline compile --steps 6 --timed_from 3 --gpu_usd_per_hour "$PRICE" --out /tmp/bench_s
echo BENCH_DONE
