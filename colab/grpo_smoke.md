# GRPO T4 smoke on Colab

The same smoke as the Kaggle kernel `rl.smoke`: 10 GRPO steps on `HuggingFaceTB/SmolLM2-135M` (pinned revision)
with the `hf` backend, then `pip install vllm==0.35.0` in a separate process, then the same 10 steps with the `vllm`
backend. Each step is the full recipe (64 prompts × 8 rollouts, up to 256 new tokens, fp16 autocast + GradScaler);
only the run length and the eval size are reduced. The tasks are a fixed, uncalibrated mix with 3 solved examples in
the prompt, so the rewards it prints are **not** a result: the deliverable is the step-time table.

## Before you start

- Runtime → Change runtime type → **T4 GPU**.
- Use a fresh runtime. The smoke installs vLLM, which replaces Colab's PyTorch; after it finishes, use
  Runtime → Disconnect and delete runtime before doing anything else in that session.
- Do not `import torch` in the notebook. Every phase runs in its own process; the notebook only runs shell commands.
- Expect roughly 30–60 minutes (the vLLM install alone took about 4 minutes on Kaggle). Keep the tab open.

## Cells

Paste each block into its own cell and run them in order. Put the commit you were asked to test in `SHA`
(the full 40-character hash).

```python
# Cell 1: which GPU did Colab give us?
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

```python
# Cell 2: the code at the pinned commit
SHA = "PUT_THE_COMMIT_SHA_HERE"
!rm -rf /content/code && git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /content/code
!cd /content/code && git checkout -q {SHA} && git log -1 --format='%H %s'
```

```python
# Cell 3: pinned transformers for the hf phase (vLLM is installed later by the smoke itself)
!pip install -q transformers==4.57.6
```

```python
# Cell 4: the smoke: hf phase, vLLM install, vllm phase; writes /content/rl_smoke
!cd /content/code && python -m rl.smoke --out /content/rl_smoke
```

```python
# Cell 5: everything to paste back
!cat /content/rl_smoke/step_time.md
!cat /content/rl_smoke/step_time.json
!for f in hf pip-vllm vllm; do echo "===== $f.log"; tail -n 40 /content/rl_smoke/$f.log; done
```

## What to paste back

1. The output of Cell 1 (GPU name and memory) and the commit line printed by Cell 2.
2. The whole output of Cell 5: `step_time.md` (the table), `step_time.json`, and the last 40 lines of each phase log.
3. If a phase failed (its row says `NO`, or Cell 4 printed a non-zero exit), also the full log of that phase:
   `!cat /content/rl_smoke/<phase>.log` (`hf`, `pip-vllm` or `vllm`).

The table gives, per backend, the mean generate / train / sync seconds per step over steps 2–10 (step 1 is warm-up),
generated tokens per second, peak GPU memory (PyTorch's peak allocation and the device-wide use), the eval time, and a
projection for a full 300-step run that is labelled as an estimate. For `vllm`, `sync_err_max` in `step_time.json` is
the largest mean |engine − policy| log-probability gap seen after a weight sync and `sync_err_ref_last` the same gap
against the starting weights; a working sync keeps `sync_err_max` small (fp16 rounding, about 1e-2 or less).
