"""Phase 1.6 P1.5 (PREREG R13), ON a GPU VM: 4-bit quantisation robustness of pre-fine-tuning models.

    python tools/p16_quant.py --models n-s0-B=n-s0-B.pt@0 s-B=hub:s15-B@0 ... --out ~/p15/<job>

Per model: the fp16 baseline and the int4 copy (analysis/phase16/quant.py), each saved as an HF folder; then
  * loss.json: analysis.measure.run --measures loss on [base, q]: val_fwe on L512 (32 x 16 x 1,024, seed 4242) and L32
    (loss32.json); Track N's val_fwe shard, Track S's FineWeb-Edu shard (A22);
  * passk-<base|q>/passk_after.json: rl.passk_after with 8 samples (greedy pass@1 on the 512 eval problems of the
    model's frozen task config; vLLM fp16 on the saved weights, the same for every model);
  * quant.json: what was quantised, weight hashes, return codes. The saved folders are deleted after the model.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import p15_w1 as W  # noqa: E402
from tools.p16_curv import TC_N, TC_S, fwe_dir, track_of, weights  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", required=True, metavar="LABEL=FILE@SEED")
    p.add_argument("--vllm_mem", default="0.08")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import torch
    from analysis.phase16 import quant
    from rl.policy import load_policy, state_sha256
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    for item in args.models:
        label, _, rest = item.partition("=")
        spec, _, seed = rest.rpartition("@")
        mine = out / label
        if (mine / "quant.json").exists() and json.loads((mine / "quant.json").read_text()).get("ok"):
            print("skip", label, flush=True)
            continue
        logs = mine / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        t = time.time()
        track = track_of(spec)
        path = weights(spec, int(seed))
        model, tok, _, _ = load_policy(str(path), device="cpu")
        model.eval()
        base, q = mine / "base_fp16", mine / "q_int4"
        mb = quant.fp16_copy(model)
        mq, report = quant.quantized_copy(model)
        for m, d in ((mb, base), (mq, q)):
            m.save_pretrained(d, safe_serialization=True)
            tok.save_pretrained(d)
        rec = {"label": label, "spec": spec, "seed": int(seed), "track": track, "fp32_state_sha256": state_sha256(model),
               "base_state_sha256": state_sha256(mb), "q_state_sha256": state_sha256(mq), "report": report,
               "host": os.uname().nodename, "steps": {}}
        del model, mb, mq
        fwe = str(fwe_dir(track))
        tc = str(TC_S if track == "S" else TC_N)
        cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"base={base}", f"q={q}", "--measures", "loss",
               "--loss_sets", "val_fwe", "--fwe_dir", fwe, "--seq", "1024", "--micro_batch", "4", "--batch_size", "16"]
        rec["steps"]["loss512"] = W.run(cmd + ["--batches", "32", "--out", str(mine / "loss.json")], logs / "loss.log")
        rec["steps"]["loss32"] = W.run(cmd + ["--batches", "2", "--out", str(mine / "loss32.json")], logs / "loss32.log")
        for tag, d in (("base", base), ("q", q)):
            pk = [sys.executable, "-m", "rl.passk_after", "--model", str(d), "--task-config", tc, "--backend", "vllm",
                  "--out", str(mine / f"passk-{tag}"), "--n", "8", "--set", f"vllm_gpu_memory_utilization={args.vllm_mem}"]
            rec["steps"][f"passk_{tag}"] = W.run(pk, logs / f"passk-{tag}.log")
        rec["ok"] = all(code == 0 for code, _ in rec["steps"].values())
        rec["seconds"] = time.time() - t
        status = status or (0 if rec["ok"] else 1)
        (mine / "quant.json").write_text(json.dumps(rec, indent=1) + "\n")
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(q, ignore_errors=True)
        torch.cuda.empty_cache()
        print("done", label, rec["steps"], flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
