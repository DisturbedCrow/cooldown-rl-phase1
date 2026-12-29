"""Phase 2 compute estimate (prompt section 5) from rates measured in Phase 1.5; writes results/phase15/phase2_estimate.json
and analysis/phase15/PHASE2_ESTIMATE.md (included in docs/PHASE2_DESIGN.md).

    python3 tools/phase2_estimate.py

Measured inputs (each read from a committed record):
- pretraining throughput of the 81M model alone on the A100 (n-s4-B, n-s5-C: tokens / seconds of the segment),
- RL seconds per step: 81M on the A100 (W3b hardware replicate), 81M on a T4 (W6 seed 3 B), 135M Track S on a T4 (W7 B_S),
- SFT and off-policy (k = 4) run times relative to RL on the same GPU type (W2 on T4, W5 on T4),
- Azure retail prices (prices.azure.com, fetched 2026-12-30): A100 NC24ads v4 Spot, Southeast Asia.
Assumptions (stated in the output): pretraining at the 81M model's measured MFU (upper bound on hours) or at 40% MFU
(typical for 1-2B dense models; not measured here); RL step time ∝ N^alpha with alpha from the two T4 sizes (range
0.5-1.0 reported); +20% for Spot evictions (Phase 1.5 saw at least five A100 evictions and several per T4 VM on 2026-12-29).
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/phase15"
A100_PEAK = 312e12  # bf16 dense
PRICE_A100_SPOT = 0.97028  # $/h, Standard_NC24ads_A100_v4 Spot, southeastasia (retail API, 2026-12-30)
N81, N135 = 81_032_320, 134_515_008  # parameter counts printed by analysis.measure (W5 loss.log, W7 measure.log)
SIZES = {"360M": 361_821_120, "1.7B": 1_711_376_384}  # huggingface_hub.model_info(SmolLM2-360M / -1.7B).safetensors.total
EVICTION = 1.20
EVAL_H = {"360M": 0.15, "1.7B": 0.5}  # forgetting evals per final (HellaSwag/ARC-e/MMLU subset + val_fwe): assumption


def seg(path):
    return json.loads((ROOT / path / "segment.json").read_text())


def main():
    # pretraining throughput, 81M alone on the A100
    from huggingface_hub import hf_hub_download
    rates = []
    for run in ("n-s4-B", "n-s5-C"):
        s = json.load(open(hf_hub_download("vivek008g/cooldown-rl-phase1-ckpts", f"runs/{run}/segment.json")))
        c = json.load(open(hf_hub_download("vivek008g/cooldown-rl-phase1-ckpts", f"runs/{run}/config.json")))
        rates.append(s["steps_this_segment"] * c["micro_batch"] * c["accum"] * c["seq"] / s["seconds"])
    tok81 = sum(rates) / len(rates)
    mfu81 = 6 * N81 * tok81 / A100_PEAK
    # RL seconds per step
    a = seg("results/phase15/w3b/rl-p15-w3b-n-s0-A-lr3e-5-a100")
    rl81_a100 = a["seconds"] / a["steps_this_segment"]
    t = seg("results/phase15/w6/rl-p15-w6-n-s3-B-lr1e-5")
    rl81_t4 = t["seconds"] / t["steps_this_segment"]
    s = seg("results/phase15/w7/rl-p15-w7-s-B-lr1e-5")
    rl135_t4 = s["seconds"] / s["steps_this_segment"]
    alpha = math.log(rl135_t4 / rl81_t4) / math.log(N135 / N81)
    # SFT and off-policy relative cost (same GPU type, T4)
    sft = seg("results/phase15/w2/p15-w2-n-s0-B-lr3e-5/run")
    sft_ratio = sft["seconds"] / (300 * rl81_t4)
    k4 = seg("results/phase15/w5/rl-p15-w5-n-s0-A-lr3e-5-k4")
    k4_ratio = (k4["seconds"] / k4["steps_this_segment"]) / rl81_t4

    def pre_h(n, mfu):  # A100-hours per 1B-token branch
        return 1e9 / (mfu * A100_PEAK / (6 * n)) / 3600

    def rl_step(n, al):
        return rl81_a100 * (n / N81) ** al

    matrix = {"2a gate pilot (360M: G3 again)": {"360M": dict(branch_seeds=3, rl_main=0, rl_ood=0, sft=27, offpolicy=0),
                                               "1.7B": dict(branch_seeds=0, rl_main=0, rl_ood=0, sft=0, offpolicy=0)},
              "full": {"360M": dict(branch_seeds=3, rl_main=5 * (3 + 2), rl_ood=9, sft=25, offpolicy=6),
                       "1.7B": dict(branch_seeds=1, rl_main=5 * (1 + 2), rl_ood=9, sft=25, offpolicy=6)},
              "half": {"360M": dict(branch_seeds=2, rl_main=5 * (2 + 1), rl_ood=6, sft=15, offpolicy=4),
                       "1.7B": dict(branch_seeds=1, rl_main=5 * 2, rl_ood=0, sft=10, offpolicy=0)}}
    out = {"measured": {"pretrain_tok_s_81M_A100": tok81, "mfu_81M": mfu81, "rl_s_per_step_81M_A100": rl81_a100,
                        "rl_s_per_step_81M_T4": rl81_t4, "rl_s_per_step_135M_T4": rl135_t4, "alpha_T4": alpha,
                        "sft_over_rl_300": sft_ratio, "k4_over_k1_step": k4_ratio, "price_A100_spot": PRICE_A100_SPOT},
           "plans": {}}
    for plan, sizes in matrix.items():
        for mfu_name, mfu in (("measured MFU", mfu81), ("40% MFU", 0.40)):
            for al_name, al in (("alpha measured", alpha), ("alpha 1.0", 1.0)):
                tot, rows = 0.0, {}
                for size, m in sizes.items():
                    n = SIZES[size]
                    step = rl_step(n, al)
                    rl1500, rl300 = 1500 * step / 3600, 300 * step / 3600
                    h = {"pretraining": 2 * m["branch_seeds"] * pre_h(n, mfu),
                         "rl_main": m["rl_main"] * rl1500, "rl_ood": m["rl_ood"] * rl1500,
                         "sft": m["sft"] * sft_ratio * rl300, "offpolicy": m["offpolicy"] * k4_ratio * rl300,
                         "evals": (m["rl_main"] + m["rl_ood"] + m["sft"] + m["offpolicy"]) * EVAL_H[size]}
                    sub = sum(h.values()) * EVICTION
                    rows[size] = {"step_s": step, "pre_h_per_branch": pre_h(n, mfu), "hours": h, "total_h": sub}
                    tot += sub
                out["plans"][f"{plan} | {mfu_name} | {al_name}"] = {"sizes": rows, "total_A100_h": tot,
                                                                     "cost_usd": tot * PRICE_A100_SPOT}
    (RES / "phase2_estimate.json").write_text(json.dumps(out, indent=1) + "\n")
    M = out["measured"]
    L = ["# Phase 2 compute estimate (from Phase 1.5's measured rates)", "",
         "Source: `results/phase15/phase2_estimate.json` (`python3 tools/phase2_estimate.py`).", "",
         "**Measured.** 81M pretraining alone on the A100: "
         f"{M['pretrain_tok_s_81M_A100']:,.0f} tokens/s, i.e. {100 * M['mfu_81M']:.1f}% of bf16 peak (6N FLOPs/token). "
         f"RL seconds per step: 81M {M['rl_s_per_step_81M_A100']:.2f} (A100), {M['rl_s_per_step_81M_T4']:.2f} (T4); "
         f"135M {M['rl_s_per_step_135M_T4']:.2f} (T4), so step time ∝ N^{M['alpha_T4']:.2f} on the T4. SFT 300 steps = "
         f"{M['sft_over_rl_300']:.2f} × RL 300 steps; an off-policy k = 4 batch = {M['k4_over_k1_step']:.2f} × an RL step. "
         f"A100 Spot ${M['price_A100_spot']:.3f}/h (NC24ads A100 v4, Southeast Asia, retail API 2026-12-30).", "",
         "**Assumed.** Pretraining at the 81M model's MFU (an upper bound on hours: MFU usually rises with size) or "
         "at 40%; RL step time ∝ N^α from the A100's 81M rate, α measured or 1.0; +20% for Spot evictions; "
         f"forgetting evals {EVAL_H['360M']} h (360M) / {EVAL_H['1.7B']} h (1.7B) per final.", "",
         "| plan | pretraining | RL step scaling | 360M A100-h | 1.7B A100-h | total A100-h | Spot cost |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in out["plans"].items():
        plan, mfu, al = k.split(" | ")
        L.append(f"| {plan} | {mfu} | {al} | {v['sizes']['360M']['total_h']:,.0f} | {v['sizes']['1.7B']['total_h']:,.0f} | "
                 f"{v['total_A100_h']:,.0f} | ${v['cost_usd']:,.0f} |")
    c = out["plans"]["full | measured MFU | alpha measured"]["sizes"]
    L += ["", "Per-unit rates in the central case (measured MFU, measured α): pretraining "
          f"{c['360M']['pre_h_per_branch']:.1f} A100-h (360M) / {c['1.7B']['pre_h_per_branch']:.1f} A100-h (1.7B) per "
          f"1B-token branch; RL {c['360M']['step_s']:.0f} s (360M) / {c['1.7B']['step_s']:.0f} s (1.7B) per step, so "
          f"300 steps = {300 * c['360M']['step_s'] / 3600:.1f} / {300 * c['1.7B']['step_s'] / 3600:.1f} A100-h."]
    (ROOT / "analysis/phase15/PHASE2_ESTIMATE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
