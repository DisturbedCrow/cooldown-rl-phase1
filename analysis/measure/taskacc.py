"""Task pass@1 of the model in memory, for the second solution-density condition (spec §8, D1 amendment).

Greedy decoding (deterministic, so a perturbed draw is compared with the clean model on identical problems and
identical decoding) of ``n`` held-out problems of a frozen task config (default: the Stage 4 config, mul 3 + sort 8),
drawn with ``rl.problems.eval_problems`` (test split, round-robin over the task entries) and scored by the hardened
verifier (reward 1.0 = correct). Zero-shot prompts ``Q: <question>\\nA:``, at most ``max_new_tokens`` new tokens.

``make_task_pass1(model, tokenizer, ...)`` (tokenizer: ``common.get_tokenizer``'s wrapper) returns ``(fn, info)``: ``fn()`` scores the model's *current* weights
(density perturbs them in place) and ``info`` describes the problem set for the JSON.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_CONFIG = ROOT / "configs/stage4/task_config_track_n.json"


def make_task_pass1(model, tokenizer, n=64, task_config=DEFAULT_TASK_CONFIG, seed=0, max_new_tokens=256, batch=128,
                    use_amp=False):
    from rl import problems as P
    from rl.generation import HFGenerator
    from tasks import verify
    task_cfg = P.load_task_config(task_config)
    tasks, marker = task_cfg["tasks"], P.marker_of(task_cfg)
    problems = P.eval_problems(tasks, n=n, seed=seed)
    prompter = P.Prompter(tasks)
    prompts = [list(tokenizer.encode(prompter.prompt(p))) for p in problems]
    eos_id = tokenizer.eos_token_id
    pad_id = eos_id  # as in rl.policy.load_policy (the SmolLM2 tokenizer has no pad token)
    for conf in (model.config, model.generation_config):
        conf.eos_token_id, conf.pad_token_id = eos_id, pad_id
    generator = HFGenerator(model, eos_id, pad_id, batch=batch, use_amp=use_amp)

    def fn():
        outs = generator.generate(prompts, 1, 0, max_new_tokens, 0)
        texts = [tokenizer.decode(o[0], skip_special_tokens=True) for o in outs]
        return sum(verify.correct(t, p["answer"], marker) for t, p in zip(texts, problems)) / len(problems)

    questions = "\n".join(p["question"] for p in problems)
    info = {"definition": "greedy pass@1 (verifier reward 1.0) on held-out test-split problems of the task config",
            "task_config": str(Path(task_config).relative_to(ROOT)) if Path(task_config).is_relative_to(ROOT)
            else str(task_config),
            "tasks": tasks, "n_problems": len(problems), "seed": seed, "max_new_tokens": max_new_tokens,
            "fp16_autocast": bool(use_amp),
            "questions_sha256": hashlib.sha256(questions.encode()).hexdigest()}
    return fn, info


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps({"default_task_config": str(DEFAULT_TASK_CONFIG)}))
