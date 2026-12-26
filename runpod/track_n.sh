#!/usr/bin/env bash
# One Track N phase on one Runpod pod (RTX 4090, PyTorch 2.8 image). Paste into the Web Terminal after:
#   export CODE_SHA=<commit> PHASE=<sweep|stable|arms> SEED=<0|1|2> PEAK_LR=<from the sweep; not for PHASE=sweep>
#   export HUB_REPO=<org/name> HF_TOKEN=<write token>   # checkpoint transport (private model repo)
#   export ONLY="n-s0-B n-s0-C"                        # optional: run only these jobs of the phase
#   export KAGGLE_API_TOKEN=<token>                     # only to fetch the Stage 1 data from Kaggle
# Runs are resumable: rerunning this on a new pod continues every job from its last pushed checkpoint.
set -euo pipefail
: "${CODE_SHA:?}" "${PHASE:?}" "${HUB_REPO:?}" "${HF_TOKEN:?}"
[ -d /workspace/code ] || git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /workspace/code
cd /workspace/code && git fetch -q && git checkout -q "$CODE_SHA"
pip install -q "transformers==4.57.6" numpy huggingface_hub kaggle
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [ ! -f /workspace/data/data/N/manifest.json ]; then
  : "${KAGGLE_API_TOKEN:?needed once to download the Stage 1 data}"
  python -m kaggle kernels output vivekgupta008/cooldown-phase1-s1-data-n -p /workspace/data --force
fi
python - <<'PY'
import json, hashlib, pathlib
root = pathlib.Path("/workspace/data")
m = json.loads((root / "data/N/manifest.json").read_text())
bad = [f["file"] for f in m["files"] if hashlib.sha256((root / "data" / f["file"]).read_bytes()).hexdigest() != f["sha256"]]
print("data shards verified" if not bad else f"HASH MISMATCH: {bad}"); assert not bad
PY
python -m train.runpod_chain --phase "$PHASE" --seed "${SEED:-0}" ${PEAK_LR:+--peak_lr "$PEAK_LR"} \
    ${ONLY:+--only $ONLY} --hub_repo "$HUB_REPO" --data_dir /workspace/data/data/N --runs /workspace/runs 2>&1 | tee -a /workspace/chain.log
