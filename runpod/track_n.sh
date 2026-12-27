#!/usr/bin/env bash
# One Track N pod plan on one Runpod RTX 4090 (PyTorch 2.8 image). Started from the pod's Web Terminal with
#   nohup bash -c 'curl -sL https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/$CODE_SHA/runpod/track_n.sh | bash' \
#     > /workspace/track_n.out 2>&1 &
# Pod environment (set at pod creation; tokens as Runpod secrets, never typed):
#   CODE_SHA=<commit pinned in runpod/PREFLIGHT.md>  POD_PLAN=launch1|seed|arms|tracks|measure|rl  POD_TAG=seed0-a|seed1
#   SEED=<1|2, plan seed only>  PEAK_LR=<the pick, plan seed only>  HUB_REPO=vivek008g/cooldown-rl-phase1-ckpts
#   ARMS="B C Bp F E05 E10 E25 E50" (plan seed; required for plan arms)
#   POST_ARGS="--export_seeds 1 --measure_seeds 1 --calibrate_seed 0"   (optional: post stage after the plan)
#   HF_TOKEN={{ RUNPOD_SECRET_hf_token }}  KAGGLE_API_TOKEN={{ RUNPOD_SECRET_kaggle_api_token }}
# What it does: clone at CODE_SHA, pinned pip installs, then train/runpod_chain.py with --pod_checks (GPU, disk,
# Hub write probe, Kaggle read, data download + sha256, eval token counts, 20-step warm-up >= 150k tok/s), then the
# plan. Everything is pushed to HUB_REPO every 15 minutes. When the chain ends the pod terminates itself: at once on
# success, after FAIL_GRACE_MIN minutes (default 10, so the log can be read) on any failure.
set -euo pipefail
# Presence checks BEFORE xtrace, so no token value is ever echoed into a log.
for v in CODE_SHA POD_PLAN POD_TAG HUB_REPO HF_TOKEN KAGGLE_API_TOKEN; do
  if [ -z "${!v:-}" ]; then echo "MISSING ENV $v" >&2; exit 2; fi
done
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation (an eval OOM showed 8.6 GB reserved-unused)
export PS4='+ $(date -u +%Y-%m-%dT%H:%M:%SZ) '
set -x
mkdir -p "/workspace/runs/pod-${POD_TAG}"
exec > >(tee -a "/workspace/runs/pod-${POD_TAG}/chain.log") 2>&1
terminate() {
  local code=$?
  set +e
  echo "CHAIN EXIT CODE ${code} at $(date -u +%FT%TZ)"
  if [ "${code}" != "0" ]; then sleep "$(( ${FAIL_GRACE_MIN:-10} * 60 ))"; fi
  if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl remove pod "${RUNPOD_POD_ID}" || echo "SELF-TERMINATE FAILED: terminate ${RUNPOD_POD_ID} from the console"
  else
    echo "SELF-TERMINATE UNAVAILABLE (no runpodctl or RUNPOD_POD_ID): terminate the pod from the console"
  fi
}
trap terminate EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -d /workspace/code ] || git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /workspace/code
cd /workspace/code && git fetch -q && git checkout -q "${CODE_SHA}"
pip install -q "transformers==4.57.6" "huggingface_hub==0.36.2" "hf-xet==1.8.2" "kaggle==2.2.5" "safetensors==0.8.0" pyyaml
python -c "import torch, transformers, huggingface_hub; print(torch.__version__, torch.version.cuda, transformers.__version__, huggingface_hub.__version__)"
if [ "${POD_PLAN}" = rl ]; then   # RL overflow (train/rl_pod.py): RL_JOBS empty = 10-step timing probe
  pip install -q "vllm==0.35.0" "transformers==5.25.1"   # the pair every Kaggle/Colab lane uses
  python -m train.rl_pod --hub_repo "${HUB_REPO}" --pod_tag "${POD_TAG}" --jobs "${RL_JOBS:-}" ${POST_ARGS:-}
  exit $?
fi
if [ "${POD_PLAN}" = measure ]; then   # pod M (train/measure_pod.py): public Kaggle weights, no training data
  python -m train.measure_pod --pod_checks --pod_tag "${POD_TAG}" --hub_repo "${HUB_REPO}" --runs /workspace/runs \
    ${POST_ARGS:-}
  exit $?
fi
DATA_TRACK=N; if [ "${POD_PLAN}" = tracks ]; then DATA_TRACK=S; fi   # Track S data: data/S (manifest, train, val_mix)
case "${POD_PLAN}" in
  launch1) PLAN_ARGS=(--plan launch1) ;;
  seed)    PLAN_ARGS=(--plan seed --seed "${SEED:?}" --peak_lr "${PEAK_LR:?}" --arms ${ARMS:-B C}) ;;
  arms)    PLAN_ARGS=(--plan arms --seed "${SEED:?}" --peak_lr "${PEAK_LR:?}" --arms ${ARMS:?}) ;;
  tracks)  PLAN_ARGS=(--plan tracks) ;;
  *) echo "unknown POD_PLAN ${POD_PLAN}"; exit 2 ;;
esac
python -m train.runpod_chain "${PLAN_ARGS[@]}" --pod_checks --pod_tag "${POD_TAG}" --hub_repo "${HUB_REPO}" \
  --data_dir "/workspace/data/data/${DATA_TRACK}" --runs /workspace/runs ${POST_ARGS:-}
