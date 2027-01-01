# 7. Decision log for Part 3

*R1 and R2 for Part 3 are applied by [analysis/phase16/paperc.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py) from the logs each time it runs (pages 2–4); they are not appended to decisions.jsonl. The 9 R14 entries (a Part 3 job held because Part 1 or 2 took the lane) are below, verbatim.*

## 1. 2026-12-31 04:56 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "T4", "vm": "crl-t4-01", "given_to": "rl-p16-k-n-s0-A-lr3e-5-k2", "given_part": 1, "held": ["rl-p16-c-n-s3-A-lr3e-5", "rl-p16-c-n-s4-A-lr3e-5", "rl-p16-c-n-s5-A-lr3e-5", "rl-p16-x1-n-s0-A-lr3e-5", "rl-p16-x1-n-s0-B-lr1e-5", "rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-B-lr1e-5", "rl-p16-x1-n-s1-C-lr1e-5", "rl-p16-x1-n-s2-A-lr3e-5"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-c-n-s3-A-lr3e-5`, `rl-p16-c-n-s4-A-lr3e-5`, `rl-p16-c-n-s5-A-lr3e-5`, `rl-p16-x1-n-s0-A-lr3e-5`, `rl-p16-x1-n-s0-B-lr1e-5`, `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-B-lr1e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `rl-p16-x1-n-s2-A-lr3e-5`

## 2. 2026-12-31 05:13 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "A100", "vm": "crl-a100-01", "given_to": "p16-sft-n-s0-A-lr3e-5", "given_part": 1, "held": ["rl-p16-c-n-s3-A-lr3e-5", "rl-p16-c-n-s4-A-lr3e-5", "rl-p16-c-n-s5-A-lr3e-5", "rl-p16-x1-n-s0-A-lr3e-5", "rl-p16-x1-n-s0-B-lr1e-5", "rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-B-lr1e-5", "rl-p16-x1-n-s1-C-lr1e-5", "rl-p16-x1-n-s2-A-lr3e-5"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-c-n-s3-A-lr3e-5`, `rl-p16-c-n-s4-A-lr3e-5`, `rl-p16-c-n-s5-A-lr3e-5`, `rl-p16-x1-n-s0-A-lr3e-5`, `rl-p16-x1-n-s0-B-lr1e-5`, `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-B-lr1e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `rl-p16-x1-n-s2-A-lr3e-5`

## 3. 2026-12-31 11:54 — R14

**Outcome:** part-3 measurement started on an Azure ML node: no part-1 job eligible for that lane

**Inputs:**

```json
{"lane": "Azure ML (A35)", "job": "p16-x1prerl", "part": 3}
```

**Result:**

```json
null
```

*Runs:* `p16-x1prerl`

## 4. 2026-12-31 15:17 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "T4", "vm": "crl-t4-03", "given_to": "rl-p16-k-n-s2-A-lr3e-5-k4-negzero", "given_part": 1, "held": ["rl-p16-c-n-s5-A-lr3e-5", "rl-p16-x1-n-s0-A-lr3e-5", "rl-p16-x1-n-s0-B-lr1e-5", "rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-B-lr1e-5", "rl-p16-x1-n-s1-C-lr1e-5", "rl-p16-x1-n-s2-A-lr3e-5", "rl-p16-x1-n-s2-B-lr1e-5", "rl-p16-x1-n-s2-C-lr1e-5"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-c-n-s5-A-lr3e-5`, `rl-p16-x1-n-s0-A-lr3e-5`, `rl-p16-x1-n-s0-B-lr1e-5`, `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-B-lr1e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `rl-p16-x1-n-s2-A-lr3e-5`, `rl-p16-x1-n-s2-B-lr1e-5`, `rl-p16-x1-n-s2-C-lr1e-5`

## 5. 2026-12-31 15:17 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "A100", "vm": "crl-a100-01", "given_to": "rl-p16-k-n-s2-A-lr3e-5-k8", "given_part": 1, "held": ["rl-p16-c-n-s5-A-lr3e-5", "rl-p16-x1-n-s0-A-lr3e-5", "rl-p16-x1-n-s0-B-lr1e-5", "rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-B-lr1e-5", "rl-p16-x1-n-s1-C-lr1e-5", "rl-p16-x1-n-s2-A-lr3e-5", "rl-p16-x1-n-s2-B-lr1e-5", "rl-p16-x1-n-s2-C-lr1e-5"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-c-n-s5-A-lr3e-5`, `rl-p16-x1-n-s0-A-lr3e-5`, `rl-p16-x1-n-s0-B-lr1e-5`, `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-B-lr1e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `rl-p16-x1-n-s2-A-lr3e-5`, `rl-p16-x1-n-s2-B-lr1e-5`, `rl-p16-x1-n-s2-C-lr1e-5`

## 6. 2026-12-31 23:43 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "A100", "vm": "crl-a100-01", "given_to": "p16-p2-smoke-1700M-r2", "given_part": 2, "held": ["rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-C-lr1e-5", "p16-fm-p34-300", "p16-fm-p34-1500"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `p16-fm-p34-300`, `p16-fm-p34-1500`

## 7. 2027-01-01 00:10 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "T4", "vm": "crl-t4-03", "given_to": "rl-p16-k-n-s0-A-lr3e-5-k16", "given_part": 1, "held": ["rl-p16-x1-n-s0-C-lr1e-5", "rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-C-lr1e-5"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-x1-n-s0-C-lr1e-5`, `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-C-lr1e-5`

## 8. 2027-01-01 01:19 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "A100", "vm": "crl-a100-01", "given_to": "p16-p2-recurv-1700M", "given_part": 2, "held": ["rl-p16-x1-n-s1-A-lr3e-5", "rl-p16-x1-n-s1-C-lr1e-5", "p16-fm-p34-300", "p16-fm-p34-1500"]}
```

**Result:**

```json
null
```

*Runs:* `rl-p16-x1-n-s1-A-lr3e-5`, `rl-p16-x1-n-s1-C-lr1e-5`, `p16-fm-p34-300`, `p16-fm-p34-1500`

## 9. 2027-01-01 01:44 — R14

**Outcome:** part-3 job held: a part-1/2 job took the lane

**Inputs:**

```json
{"slot_gpu": "A100", "vm": "crl-a100-01", "given_to": "p16-p2-lmeval-1700M", "given_part": 2, "held": ["p16-fm-p34-300", "p16-fm-p34-1500"]}
```

**Result:**

```json
null
```

*Runs:* `p16-fm-p34-300`, `p16-fm-p34-1500`
