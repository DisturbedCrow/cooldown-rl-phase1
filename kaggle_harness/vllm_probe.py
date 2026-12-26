"""vLLM-on-T4 probe. Run as its own process, before anything imports torch.

Installing vLLM replaces the image's PyTorch, so the install has to finish
before torch is first imported; the first probe imported torch earlier in the
same process and failed on the mixed versions. Writes one JSON file and always
exits 0 so the caller records failures instead of losing them.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

VLLM = "vllm==0.35.0"


def main(out_path):
    info = {"requested": VLLM}
    try:
        start = time.monotonic()
        pip = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", VLLM],
                             capture_output=True, text=True)
        info["install_seconds"] = time.monotonic() - start
        info["install_returncode"] = pip.returncode
        info["install_stderr_tail"] = pip.stderr[-1500:]
        if pip.returncode:
            raise RuntimeError("pip install failed")
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        info["vllm"], info["torch_after_install"] = vllm.__version__, torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        start = time.monotonic()
        llm = LLM(model="HuggingFaceTB/SmolLM2-135M", dtype="float16", max_model_len=512,
                  gpu_memory_utilization=0.5, enforce_eager=True)
        info["load_seconds"] = time.monotonic() - start
        prompts = [f"{a} + {b} =" for a in range(8) for b in range(8)]
        start = time.monotonic()
        outputs = llm.generate(prompts, SamplingParams(max_tokens=64, temperature=1.0, seed=0))
        seconds = time.monotonic() - start
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        info.update(prompts=len(prompts), generated_tokens=tokens, generate_seconds=seconds,
                    generated_tokens_per_second=tokens / seconds, ok=True)
    except BaseException as exc:
        info.update(ok=False, error=repr(exc)[:500], traceback=traceback.format_exc()[-3000:])
    Path(out_path).write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1])
