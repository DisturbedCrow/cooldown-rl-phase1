# Colab T4 check of the pod code before Runpod (no secrets, ~5 min)

Runtime → Change runtime type → T4 GPU, then one cell:

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!rm -rf /content/code && git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /content/code
%cd /content/code
!git checkout -q CODE_SHA && git log --oneline -1
!pip install -q transformers==4.57.6 huggingface_hub==0.36.2 hf-xet==1.8.2 safetensors==0.8.0 kaggle==2.2.5
!python tools/gpu_smoke.py
!python -m unittest tests.test_rehearsal tests.test_post_stage tests.test_export_kaggle tests.test_merge tests.test_chain 2>&1 | tail -4
```

Pass = `[GPU-SMOKE] ALL PASS` and `OK` from unittest (the rehearsal then runs its tiny jobs on CUDA with fp16,
fused AdamW and torch.compile).
