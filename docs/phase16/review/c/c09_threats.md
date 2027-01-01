# 9. Where the Paper C reading could be wrong, and checks not yet run

*For the reviewer. Numbers here are formatted at build time from results/phase16/paperc/paperc.json, the runs' eval.jsonl and the X1 pre-RL files; nothing is new.*

## A. Comparisons mix the arm with the RL learning rate

1. **Each arm runs at its own R3-picked LR** (main set: A 3e-5, B 1e-5, C 3e-5; X1: A 3e-5, B 1e-5, C 1e-5). So B − A and B − C compare arm *and* LR. At step 1,500 B has moved ‖Δθ‖ 3.59–4.01 against A 9.01–10.08 and C 8.44–9.64 (P3.4). "B keeps a lead" and "B learns less per step" cannot be separated without B at 3e-5 (or A and C at 1e-5) run to 1,500.

## B. Ceiling and saturation

2. **The main set is near its ceiling.** Step-1,500 pass@1: A 0.867–0.911, B 0.894–0.929, C 0.896–0.941; pass@64 at 1,500 is ≥ 0.971 for every measured run (P3.4 table); rollout entropy over steps 1451–1500 is 0.003–0.014 (page 6), i.e. near-deterministic policies. R1 still says "not saturated at the cap" for both sets, so the gaps at 1,500 are not end states.
3. **P3.1 at 1,500:** B − A +0.019 (6/6 > 0), B − C -0.008 (2/6 > 0): C has caught up with B; A has not (C − A +0.028). Whether A's deficit is "no cooldown" or "the 0.8B-token checkpoint saw 20% fewer tokens" is not separable here (A is the branch point, B and C both trained 0.2B tokens more).

## C. X1 (the harder set)

4. **Headroom differs by arm.** Pre-RL pass@64 on X1: A 0.270–0.461, B 0.934–0.988, C 0.480–0.654. B starts close to its pass@64 ceiling; its pass@1 gain from step 0 to 1,500 is 0.272–0.368 against A 0.647–0.747 and C 0.574–0.630. B's X1 lead may be what it knew before RL, not what RL taught it.
5. **Three seeds.** X1 B − A at 1,500: +0.031, 95% CI [-0.022, +0.084] (3/3 > 0); B − C +0.055, CI [+0.040, +0.070]. The pre-registered reading ("unsaturated at the cap") does not say whether the gap would close.
6. **Segments on mixed hardware (P3.0, A39–A41).** Each X1 run was re-executed from step 0 and ran in 2–5 segments (preemptions, moves) across Colab, Azure ML nodes and the queue's VMs (one moved from an A100 slot to a T4 mid-run); page 6 lists the lane of the last segment. `init_sha256` matches Phase 1's X1 run on 9/9. The step-300 re-execution against Phase 1's own X1 run differs by up to 0.066 pass@1 (page 3's replicate table), which is the scale of run-to-run noise to compare the X1 gaps with.

## D. D against B

7. **The TOST is read at D's saturation step (600)**, as pre-registered. Later, D − B is positive on most seeds: at 1,500, 5/6 seeds > 0, mean +0.0162 (page 4's table, descriptive). Whether "D ≈ B" should be read at 600 or at the cap is a judgment.

## E. Measurement

8. **R2 (collapse) only looks for entropy collapse**; no run collapsed (0 of the R2 applications), but entropy blow-up is not checked (see the Papers A/B pack, P1.2).
9. **pass@1 uses 8 samples on 512 problems every 25 steps**; the per-step curves (page 2) show the eval-to-eval noise a reviewer should compare the gaps with.
10. **P3.4:** `rl-p15-w3c-n-s2-C-lr3e-5` has no step-1,500 checkpoint, so C at 1,500 has five seeds.

## F. Checks a reviewer may want next

- B at RL LR 3e-5 (and A, C at 1e-5) to 1,500 on the main set and X1 — separates LR from arm (item 1).
- X1 beyond 1,500 steps, or more X1 seeds (items 4–5).
- A token-matched A (A trained 0.2B more tokens at its stable LR) — separates "no cooldown" from "fewer tokens" (item 3).
- Forgetting of the X1 finals (their checkpoints are on the Hub once the copy finishes).
