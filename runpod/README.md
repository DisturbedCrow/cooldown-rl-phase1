# Step 0b: benchmark one GPU on Runpod

1. Runpod console → **Pods** → **Deploy** → **Community Cloud** → choose the GPU (RTX 4090, then A100 80GB PCIe).
2. Template **Runpod PyTorch 2.x**, **20 GB** container disk, no volume, **On-Demand**. Note the price per hour.
3. **Connect** → **Web Terminal**, then:
   ```bash
   export CODE_SHA=<commit> GPU_USD=<price per hour>
   ```
   then paste `runpod/bench.sh` (or `curl -sL https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/<commit>/runpod/bench.sh | bash`).
4. Copy the final JSON line into `results/stage0/runpod-bench-<gpu-slug>.json`.
5. **Terminate** the pod (not Stop: a stopped pod still bills for its disk). Check it is gone from the Pods list.

Expect about 20–30 minutes and under $0.50 per GPU. Every configuration runs the real training loop
(`train.pretrain`) on random tokens at 131,072 tokens per optimizer step; see `train/benchmark_gpu.py`.

# Launch 1 and pod 2: Track N pretraining pods

Spec and costs: `runpod/PLAN.md`; the gate is `runpod/PREFLIGHT.md` (every row PASS, `CODE_SHA` pinned there).

1. Console → **Pods** → **Deploy**: 1 × RTX 4090, On-Demand, template PyTorch 2.8 (`runpod/pytorch:3.1.1-cu1300-torch280-ubuntu2404`),
   **30 GB** container disk, no volume. Environment variables (secrets were added once by the human; the agent never
   types a token):

   | Key | Pod 1 (seed0-a) | Pod 2 (seed1) |
   | --- | --- | --- |
   | `CODE_SHA` | from PREFLIGHT.md | same |
   | `POD_PLAN` | `launch1` | `seed` |
   | `POD_TAG` | `seed0-a` | `seed1` |
   | `SEED` | (unset) | `1` |
   | `PEAK_LR` | (unset) | the pick in `results/stage2/lr_pick.json` |
   | `HUB_REPO` | `vivek008g/cooldown-rl-phase1-ckpts` | same |
   | `HF_TOKEN` | `{{ RUNPOD_SECRET_hf_token }}` | same |
   | `KAGGLE_API_TOKEN` | `{{ RUNPOD_SECRET_kaggle_api_token }}` | same |
2. **Connect → Web Terminal**:
   ```bash
   nohup bash -c "curl -sL https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/$CODE_SHA/runpod/track_n.sh | bash" > /workspace/track_n.out 2>&1 &
   tail -f /workspace/track_n.out
   ```
   The first lines are the seven `[PREFLIGHT k/7]` checks; any FAIL stops the pod (it terminates itself after 10 minutes).
3. Watch from the laptop: `python analysis/monitor.py --hub_repo vivek008g/cooldown-rl-phase1-ckpts --every 300`.
4. The pod terminates itself when the chain ends (`runpodctl remove pod $RUNPOD_POD_ID`); confirm in the console's
   Pods list that it is gone, then record the billed spend from the balance.
