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
