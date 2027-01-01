# 12. Spend, hardware, checkpoints and invalidated results

*Included unchanged from [analysis/phase16/SPEND16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/SPEND16.md) (generated; do not edit here).*


Computed 2027-01-01 14:29 IST by `analysis/phase16/spend16.py`.

| resource | GPU | hours | USD |
| --- | --- | --- | --- |
| crl-t4-01 | T4 | 33.73 | 6.04 |
| crl-t4-02 | T4 | 29.29 | 5.24 |
| crl-t4-03 | T4 | 30.28 | 5.42 |
| crl-t4-04 | T4 | 26.59 | 4.76 |
| crl-a100-01 | A100 | 29.56 | 28.67 |
| Azure ML aml16-smoke (Canceled) | T4 low priority | 0.05 | 0.01 |
| Azure ML aml16-c1 (Completed) | T4 low priority | 10.79 | 1.93 |
| Azure ML aml16-q1 (Completed) | T4 low priority | 2.58 | 0.46 |
| Azure ML aml16-c2 (Completed) | T4 low priority | 10.37 | 1.86 |
| Azure ML aml16-c3 (Completed) | T4 low priority | 8.25 | 1.48 |
| Azure ML aml16-c4 (Completed) | T4 low priority | 7.33 | 1.31 |
| Azure ML aml16-q2 (Completed) | T4 low priority | 0.97 | 0.17 |
| Azure ML aml16-q3 (Completed) | T4 low priority | 0.86 | 0.15 |
| Azure ML aml16-q4 (Completed) | T4 low priority | 1.62 | 0.29 |
| Azure ML aml16-m1 (Completed) | T4 low priority | 2.30 | 0.41 |
| Azure ML aml16-m2 (Completed) | T4 low priority | 2.01 | 0.36 |
| Azure ML aml16-x1 (Completed) | T4 low priority | 1.85 | 0.33 |
| Azure ML p16d0 (Completed) | T4 low priority | 7.78 | 1.39 |
| Azure ML p16d1 (Completed) | T4 low priority | 7.71 | 1.38 |
| Azure ML p16d2 (Completed) | T4 low priority | 7.37 | 1.32 |
| Azure ML p16d3 (Completed) | T4 low priority | 7.84 | 1.40 |
| Azure ML p16d4 (Completed) | T4 low priority | 7.78 | 1.39 |
| Azure ML p16d5 (Completed) | T4 low priority | 7.86 | 1.41 |
| Azure ML p16x1 (Completed) | T4 low priority | 0.15 | 0.03 |
| Azure ML p16x2 (Canceled) | T4 low priority | 0.19 | 0.03 |
| Azure ML p16x3 (Canceled) | T4 low priority | 0.19 | 0.03 |
| Azure ML p16x4 (Canceled) | T4 low priority | 0.20 | 0.04 |
| Azure ML p16x5 (Completed) | T4 low priority | 11.96 | 2.14 |
| Azure ML p16x6 (Completed) | T4 low priority | 12.19 | 2.18 |
| Azure ML p16x1r (Completed) | T4 low priority | 10.02 | 1.79 |
| Azure ML p16x2r (Completed) | T4 low priority | 10.20 | 1.83 |
| Azure ML p16x3r (Completed) | T4 low priority | 10.89 | 1.95 |
| Azure ML p16x4r (Completed) | T4 low priority | 9.48 | 1.70 |
| **total** | | | **78.91** of the $60 cap |

## Where the final measurements ran (fm.json host)

| host | measurements |
| --- | --- |
| Azure ML node | 11 |
| crl-a100-01 | 49 |
| crl-t4-01 | 1 |
| crl-t4-02 | 3 |
| crl-t4-03 | 1 |
| crl-t4-04 | 1 |

## Results declared invalid (`configs/phase16/invalid_results.json`)

```json
{
 "note": "PREREG A38: results measured with transformers hub kernels swapped in (double backprop through the hub SiLU kernel returns zero); kept for audit, excluded from every analysis",
 "files": {
  "results/phase16/curv/p16-curv-theta0-07/curv-s-D.json": "hub:s15-D is an HF safetensors directory; trace 81.7 vs 1110-1233 for s-A/B/C, MLP-block trace 0.20; A100 re-test: v^T H v 76.0 vs central difference 861.8",
  "results/phase16/p2/p16-p2-smoke-360M/smoke.json#items.curvature": "converted SmolLM2-360M HF directory; curv.log shows the silu_backward autograd warning",
  "results/phase16/p2/p16-p2-smoke-1700M/smoke.json#items.grpo_vllm_ladder0": "died 5 s after start (rc 120: stdout flush failed) while the A100 root disk was full (18:30)",
  "results/phase16/p2/p16-p2-smoke-1700M/smoke.json#items.grpo_hf_reference.peak_mib": "nvidia-smi peak shared with two P1.2 k = 16 runs on the same GPU until 18:40",
  "results/phase16/p2/p16-p2-smoke-1700M/smoke.json#items.curvature": "converted 1.7B HF directory loaded with hub kernels (silu_backward warning in curv.log); A38",
  "results/phase16/p2/p16-p2-smoke-1700M/smoke.json#items.lm_eval": "not run: the job was stopped during lm-eval (19:0x) to free the A100 for the A38 test",
  "results/phase16/p2/p16-p2-gsm-1700M/smoke_gsm.json": "a leftover process (pid 22403, 15.12 GiB) held GPU memory through every ladder step and SFT (named in each OOM message); R12's OOM verdict is not a measurement of the 1.7B; re-run as p16-p2-gsm-1700M-r2 with leftovers cleared",
  "results/phase16/p2/p16-p2-smoke-1700M-r2/smoke.json#items.*.peak_mib,seconds": "attempt 3 found attempt 2's finished run folders and exited at once: its peak_mib/seconds are of those no-op re-checks; the rows (step times, sync_err, mem_used_gb) are attempt 2's, run alone (23:48-00:2x)",
  "results/phase16/p2/p16-p2-smoke-1700M-r2/smoke.json#items.curvature": "OOM at micro-batch 2 with hub kernels off (79.18 GiB); re-run as p16-p2-recurv-1700M at micro-batch 1",
  "results/phase16/p2/p16-p2-trainrate-1700M/trainrate.json#tries.micro2-8": "the first trainrate kept the OOM'd step's graph referenced, so the smaller micro-batches inherited its memory; micro-batch 1's rate (7,024 tok/s) is a lower bound; re-measured as p16-p2-trainrate-1700M-r2"
 }
}
```

## Decision-log summary (docs/PHASE16.md)

*From [docs/PHASE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE16.md), section “Decision log (results/phase16/decisions.jsonl)”.*


| time | rule | outcome | runs |
| --- | --- | --- | --- |
| 2026-12-31T04:56:49+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-c-n-s3-A-lr3e-5, rl-p16-c-n-s4-A-lr3e-5, rl-p16-c-n-s5-A-lr3e-5, rl-p16-x1-n-s0-A-lr3e-5 … |
| 2026-12-31T05:13:37+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-c-n-s3-A-lr3e-5, rl-p16-c-n-s4-A-lr3e-5, rl-p16-c-n-s5-A-lr3e-5, rl-p16-x1-n-s0-A-lr3e-5 … |
| 2026-12-31T06:31:12+0530 | R11 | healthy | rl-p16-k-n-s0-A-lr3e-5-k2 |
| 2026-12-31T06:52:28+0530 | R11 | healthy | rl-p16-k-n-s0-B-lr3e-5-k2 |
| 2026-12-31T06:52:28+0530 | R11 | healthy | rl-p16-k-n-s1-A-lr3e-5-k2 |
| 2026-12-31T06:52:28+0530 | R11 | healthy | rl-p16-k-n-s1-B-lr3e-5-k2 |
| 2026-12-31T08:18:16+0530 | R11 | healthy | rl-p16-k-n-s2-A-lr3e-5-k2 |
| 2026-12-31T08:18:16+0530 | R11 | healthy | rl-p16-k-n-s2-B-lr3e-5-k2 |
| 2026-12-31T10:59:44+0530 | R11 | healthy | rl-p16-k-n-s0-A-lr3e-5-k8 |
| 2026-12-31T10:59:44+0530 | R11 | healthy | rl-p16-k-n-s0-B-lr3e-5-k8 |
| 2026-12-31T11:54:39+0530 | R14 | part-3 measurement started on an Azure ML node: no part-1 job eligible for that lane | p16-x1prerl |
| 2026-12-31T12:19:48+0530 | R11 | healthy | rl-p16-k-n-s1-A-lr3e-5-k8 |
| 2026-12-31T13:04:52+0530 | R11 | healthy | rl-p16-k-n-s1-B-lr3e-5-k8 |
| 2026-12-31T13:26:08+0530 | R11 | healthy | rl-p16-k-n-s0-A-lr3e-5-k4-negzero |
| 2026-12-31T13:26:08+0530 | R11 | healthy | rl-p16-k-n-s0-B-lr3e-5-k4-negzero |
| 2026-12-31T15:17:33+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-c-n-s5-A-lr3e-5, rl-p16-x1-n-s0-A-lr3e-5, rl-p16-x1-n-s0-B-lr1e-5, rl-p16-x1-n-s0-C-lr1e-5 … |
| 2026-12-31T15:17:39+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-c-n-s5-A-lr3e-5, rl-p16-x1-n-s0-A-lr3e-5, rl-p16-x1-n-s0-B-lr1e-5, rl-p16-x1-n-s0-C-lr1e-5 … |
| 2026-12-31T15:34:50+0530 | R11 | healthy | rl-p16-k-n-s1-A-lr3e-5-k4-negzero |
| 2026-12-31T15:34:50+0530 | R11 | healthy | rl-p16-k-n-s1-B-lr3e-5-k4-negzero |
| 2026-12-31T15:55:47+0530 | R11 | healthy | rl-p16-k-n-s2-B-lr3e-5-k4-negzero |
| 2026-12-31T16:16:18+0530 | R11 | healthy | rl-p16-k-n-s2-A-lr3e-5-k4-negzero |
| 2026-12-31T17:18:10+0530 | R11 | healthy | rl-p16-k-n-s2-B-lr3e-5-k8 |
| 2026-12-31T17:38:36+0530 | R11 | healthy | rl-p16-k-n-s2-A-lr3e-5-k8 |
| 2026-12-31T17:38:36+0530 | R11-k16 | {"A": {"`k8_collapsed_seeds`": 0, "outcome": "add k = 16"}, "B": {"`k8_collapsed_seeds`": 0, "outcome": "add k = 16"}} | rl-p16-k-n-s0-A-lr3e-5-k16, rl-p16-k-n-s1-A-lr3e-5-k16, rl-p16-k-n-s2-A-lr3e-5-k16, rl-p16-k-n-s0-B-lr3e-5-k16 … |
| 2026-12-31T23:43:26+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-x1-n-s0-C-lr1e-5, rl-p16-x1-n-s1-A-lr3e-5, rl-p16-x1-n-s1-C-lr1e-5, p16-fm-p34-300 … |
| 2027-01-01T00:10:45+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-x1-n-s0-C-lr1e-5, rl-p16-x1-n-s1-A-lr3e-5, rl-p16-x1-n-s1-C-lr1e-5 |
| 2027-01-01T01:13:06+0530 | R11 | healthy | rl-p16-k-n-s0-A-lr3e-5-k16 |
| 2027-01-01T01:19:35+0530 | R14 | part-3 job held: a part-1/2 job took the lane | rl-p16-x1-n-s1-A-lr3e-5, rl-p16-x1-n-s1-C-lr1e-5, p16-fm-p34-300, p16-fm-p34-1500 |
| 2027-01-01T01:44:28+0530 | R14 | part-3 job held: a part-1/2 job took the lane | p16-fm-p34-300, p16-fm-p34-1500 |
| 2027-01-01T05:02:35+0530 | R11 | healthy | rl-p16-k-n-s0-B-lr3e-5-k16 |
| 2027-01-01T05:02:35+0530 | R11 | healthy | rl-p16-k-n-s1-B-lr3e-5-k16 |
| 2027-01-01T06:24:26+0530 | R11 | healthy | rl-p16-k-n-s2-B-lr3e-5-k16 |
| 2027-01-01T07:05:22+0530 | R11 | healthy | rl-p16-k-n-s2-A-lr3e-5-k16 |
| 2027-01-01T09:28:33+0530 | R11 | healthy | rl-p16-k-n-s1-A-lr3e-5-k16 |
