#!/usr/bin/env bash
# A Colab lane from a job list in the repo (notebooks/lanes/<lane>.json): bash tools/run_lane.sh <lane>
set -u
cd "$(dirname "$0")/.."
python tools/colab_rl.py --jobs "$(cat notebooks/lanes/$1.json)"
