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
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "vllm==0.35.0"], check=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model="HuggingFaceTB/SmolLM2-135M", dtype="float16",
              max_model_len=128, gpu_memory_utilization=0.3,
              enforce_eager=True, attention_backend="TRITON_ATTN")
    outputs = llm.generate(["2 + 2 ="], SamplingParams(max_tokens=16, temperature=0))
    info["vllm"] = {"version": __import__("vllm").__version__,
                    "generated_tokens": len(outputs[0].outputs[0].token_ids)}
info["elapsed_seconds"] = time.monotonic() - start
(out / "stage0.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info))
