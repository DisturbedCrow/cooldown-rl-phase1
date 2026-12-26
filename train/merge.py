"""Arm D: the uniform average of arm C's last k fp16 snapshots, saved as a Hugging Face model directory.

    python -m train.merge --run /workspace/runs/n-s0-C --out /workspace/runs/n-s0-D [--k 20] [--device cuda]

Brief §5 / configs/stage3/arms_seed*.json: D is the uniform weight average of C's 20 snapshots (every 10M
tokens from 810M to 1.0B). The average is taken in fp32 over the fp16 snapshots and saved in fp32 safetensors
(`save_pretrained`), loadable with transformers.AutoModelForCausalLM or train.load.load_model.

Evaluation, with the eval sets named in C's config.json (val_mix, val_fwe):
- D itself gets the full-validation pass (pretrain.evaluate_full: every token of each eval set), written to
  <out>/merge.json under "eval" (these are the G1/H5 numbers).
- Each snapshot, and the running uniform merge of all snapshots up to and including it, get the cheap periodic
  eval (pretrain.evaluate: the same 20 fixed batches every arm uses), one JSON line per snapshot in
  <run>/snapshot_evals.jsonl with "full": false (for the stage3_merge figure; not G1 numbers).
--no_eval skips both (tests of the averaging alone).
"""
import argparse
import json
from pathlib import Path
import time


def snapshot_paths(run):
    return sorted((Path(run) / "snapshots").glob("tokens_*.pt"))


def average(paths):
    import torch
    total = None
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if total is None:
            total = {k: v.float().clone() for k, v in state.items()}
        else:
            for k, v in state.items():
                total[k] += v.float()
    return {k: v / len(paths) for k, v in total.items()}


def model_from(state, cfg, device):
    from train.pretrain import build_model
    model = build_model(cfg)
    model.load_state_dict(state)
    return model.to(device).eval()


def merge(run, out, k=20, device="cpu", evaluate=True):
    import torch
    from train import pretrain
    run, out = Path(run), Path(out)
    paths = snapshot_paths(run)
    if len(paths) < k:
        raise SystemExit(f"{run}: {len(paths)} snapshots, the merge needs {k}")
    cfg = json.loads((run / "config.json").read_text())
    cfg.pop("branched_from", None)
    use_amp = device.startswith("cuda")
    started = time.monotonic()
    if evaluate and cfg.get("eval_dirs"):
        lines = []
        running = None
        for i, path in enumerate(paths, start=1):
            state = {kk: v.float() for kk, v in torch.load(path, map_location="cpu", weights_only=True).items()}
            running = {kk: v.clone() for kk, v in state.items()} if running is None else \
                {kk: running[kk] + state[kk] for kk in running}
            single = pretrain.evaluate(model_from(state, cfg, device), cfg, device, use_amp)
            merged = pretrain.evaluate(model_from({kk: v / i for kk, v in running.items()}, cfg, device),
                                       cfg, device, use_amp)
            tokens = int(path.stem.split("_")[1])
            lines.append({"tokens": tokens, **single, "merge_last_k": i,
                          **{f"merge_{name}": value for name, value in merged.items()},
                          "full": False, "eval_batches": cfg["eval_batches"]})
        (run / "snapshot_evals.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    chosen = paths[-k:]
    model = model_from(average(chosen), cfg, device)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    record = {"arm": "D", "sources": [str(p.relative_to(run.parent)) for p in chosen], "k": k,
              "source_run": run.name, "config": cfg}
    if evaluate and cfg.get("eval_dirs"):
        record["eval"] = {"full": True, **pretrain.evaluate_full(model, cfg, device, use_amp,
                                                                  cfg.get("final_eval_batches"))}
    record["seconds"] = time.monotonic() - started
    (out / "merge.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="Arm C run folder holding snapshots/")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--device", default=None)
    p.add_argument("--no_eval", action="store_true")
    args = p.parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    record = merge(args.run, args.out, args.k, device, evaluate=not args.no_eval)
    print(json.dumps({k: v for k, v in record.items() if k != "config"}))


if __name__ == "__main__":
    main()
