set -euo pipefail
git clone https://github.com/DisturbedCrow/cooldown-rl-phase1 /workspace/code && cd /workspace/code
git checkout "${CODE_SHA:?set CODE_SHA to the commit you want}"
pip install -q "transformers==4.57.6" numpy
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m train.benchmark_gpu --shapes nano_50m --micro_batches 8 16 32 64 128 --variants baseline compile \
    --gpu_usd_per_hour "${GPU_USD:?}" --out /workspace/bench_n
python -m train.benchmark_gpu --shapes smollm2_135m --micro_batches 4 8 16 32 64 --variants baseline compile \
    --gpu_usd_per_hour "${GPU_USD:?}" --out /workspace/bench_s
python - <<'EOF'
import json; print(json.dumps({"n": json.load(open("/workspace/bench_n/benchmark.json")),
                                "s": json.load(open("/workspace/bench_s/benchmark.json"))}))
EOF
