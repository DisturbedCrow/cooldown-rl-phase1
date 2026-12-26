"""Small Kaggle kernel that records actual hardware and tests kernel input chaining."""
import json
from pathlib import Path
import subprocess
import sys
import time

out = Path("/kaggle/working")
out.mkdir(exist_ok=True)
start = time.monotonic()
code = Path("/kaggle/temp/code")
subprocess.run(["git", "clone", "--quiet", "__REPO_URL__", str(code)], check=True)
subprocess.run(["git", "checkout", "--quiet", "__CODE_SHA__"], cwd=code, check=True)
info = {"stage": 0, "code_sha": "__CODE_SHA__", "nvidia_smi": subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True, check=False).stdout.strip()}
try:
    import torch
    info["torch"] = torch.__version__
    info["gpu_count"] = torch.cuda.device_count()
    if info["gpu_count"]:
        x = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        t = time.monotonic()
        for _ in range(20):
            x = x @ x
        torch.cuda.synchronize()
        info["matmul_seconds"] = time.monotonic() - t
        info["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
except Exception as exc:
    info["torch_error"] = str(exc)
parents = list(Path("/kaggle/input").rglob("stage0.json"))
info["parent_stage0_files"] = len(parents)
info["parent_ids"] = [json.loads(p.read_text()).get("kernel_id") for p in parents]
info["kernel_id"] = "__KERNEL_ID__"
if __BENCHMARK__:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "transformers==4.57.6"], check=True)
    sys.path.insert(0, str(code))
    from train.benchmark import run
    info["benchmarks"] = run()
if __VLLM__:
    # Fresh process: the install swaps PyTorch, so it must not share this one.
    subprocess.run([sys.executable, str(code / "kaggle_harness/vllm_probe.py"), str(out / "vllm.json")], check=False)
    info["vllm"] = json.loads((out / "vllm.json").read_text()) if (out / "vllm.json").exists() else {"ok": False, "error": "probe wrote nothing"}
if __RESUME__:
    # Real checkpoint-resume chain: each segment trains 30 steps of the nano
    # model and stops; a child kernel finds the parent's ckpt.pt in /kaggle/input.
    sys.path.insert(0, str(code))
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "transformers==4.57.6"], check=True)
    from train.pretrain import default_config, train
    cfg = default_config(shape="nano_50m", micro_batch=8, accum=2, peak_lr=1e-3,
                         warmup_tokens=10 * 8 * 2 * 1024, total_tokens=60 * 8 * 2 * 1024)
    info["resume"] = train(cfg, out, resume_from=["/kaggle/input"], max_steps_this_segment=30, ckpt_minutes=1.0)
info["elapsed_seconds"] = time.monotonic() - start
(out / "stage0.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info))
