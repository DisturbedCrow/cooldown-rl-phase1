"""pass@k after RL (or SFT) on the same 512 eval problems as the pre-RL pass@k, plus KL to the init (Phase 1.5 W0.6).

    python -m rl.passk_after --model <checkpoint dir> --task-config <frozen config> --backend vllm --out <dir> \\
        [--n 64] [--ref <init checkpoint>] [--kl_prompts 256]

pass@k is ``rl.calibrate``'s report mode, exactly the call that produced the pre-RL table
(``results/stage3/passk-colab/``: test split, ``eval_seed`` 0, 512 problems split over the config's cells, 64
samples at T = 1, 256 new tokens unless the frozen config says otherwise); its calibration.json/.csv go to
``<out>/calib/``. ``passk_after.json`` holds the overall pass@1/8/64 and greedy pass@1 (means over the 512 problems),
the per-cell values, the eval-question hash, the model's weights hash and, with ``--ref``, KL(π ‖ π_0)
(``rl.klmeasure``: exact per-token KL along π's greedy completions of the first ``--kl_prompts`` eval prompts).
"""
import argparse
import json
from pathlib import Path

from rl import calibrate, problems as P
from rl.generation import seed_of


def overall(cells):
    n = sum(c["problems"] for c in cells if c.get("problems"))
    keys = [k for k in ("pass1", "pass8", "pass64", "pass1_greedy") if all(k in c for c in cells if c.get("problems"))]
    return {k: sum(c[k] * c["problems"] for c in cells if c.get("problems")) / n for k in keys} | {"problems": n}


def run(model, task_config, out, backend="vllm", n=64, ref=None, kl_prompts=256, device=None, generator=None,
        tokenizer=None, eval_problems=512, settings=None):
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frozen = P.load_task_config(task_config)
    max_new = frozen.get("max_new_tokens", 256)
    cells, _ = calibrate.run(str(model), out / "calib", backend=backend, task_config=task_config, n=n,
                             max_new_tokens=max_new, settings={"eval_problems": eval_problems, **(settings or {})}, device=device,
                             generator=generator, tokenizer=tokenizer)
    evalset = P.eval_problems(frozen["tasks"], eval_problems, 0)
    from rl.policy import load_policy, state_sha256
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    policy, tok, eos_id, pad_id = load_policy(str(model), None, device, tokenizer)
    policy.eval()
    result = {"model": str(model), "weights_sha256": state_sha256(policy), "task_config": frozen,
              "eval_questions_hash": seed_of(*[p["question"] for p in evalset]), "samples": n,
              "max_new_tokens": max_new, "overall": overall(cells),
              "by_task": {f"{c['kind']}-{c['size']}": {k: v for k, v in c.items() if k != "correct"} for c in cells}}
    if ref is not None:
        from rl.generation import HFGenerator
        from rl.klmeasure import greedy_kl
        from rl.policy import encode
        reference, _, _, _ = load_policy(str(ref), None, device, tok)
        reference.eval()
        prompter = P.Prompter(frozen["tasks"])
        prompts = [encode(tok, prompter.prompt(p)) for p in evalset[:kl_prompts]]
        use_amp = device.startswith("cuda")
        gen = HFGenerator(policy, eos_id, pad_id, batch=64, use_amp=use_amp)
        result["kl"] = {**greedy_kl(policy, reference, gen, prompts, max_new, pad_id, use_amp),
                        "ref": str(ref), "ref_sha256": state_sha256(reference)}
    (out / "passk_after.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--task-config", required=True)
    p.add_argument("--backend", default="vllm", choices=("hf", "vllm"))
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--ref", help="the init (pi_0): adds KL(pi || pi_0)")
    p.add_argument("--kl_prompts", type=int, default=256)
    p.add_argument("--device")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="engineering values for the generator (rl.grpo DEFAULTS, e.g. vllm_gpu_memory_utilization=0.08)")
    args = p.parse_args(argv)
    from rl.grpo import parse_set
    r = run(args.model, args.task_config, args.out, args.backend, args.n, args.ref, args.kl_prompts, args.device,
            settings=parse_set(args.set))
    print(json.dumps({"overall": r["overall"], "kl": r.get("kl", {}).get("kl_exact")}))


if __name__ == "__main__":
    main()
