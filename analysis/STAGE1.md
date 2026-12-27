# Stage 1 — data

Status: **done** (2026-12-26). Builds: `vivekgupta008/cooldown-phase1-s1-data-n` (40 min, CPU), `gvivek008/cooldown-phase1-s1-data-n` (37 min), `gvivek008/cooldown-phase1-s1-data-s` (21 min). Manifests and samples: `results/stage1/`. Figures: `python3 analysis/figures.py`.

## Token counts per source

| Track | Split | Source | Documents | Tokens |
| --- | --- | --- | ---: | ---: |
| N | train | FineWeb-Edu (sample-10BT) | 1,060,315 | 1,110,000,000 |
| N | train | Synthetic tasks | 987,073 | 90,000,000 |
| N | val_mix | FineWeb-Edu | 17,330 | 18,500,000 |
| N | val_mix | Synthetic tasks (val split) | 16,434 | 1,500,000 |
| N | val_fwe | FineWeb-Edu | 4,795 | 5,000,000 |
| S | train | smollm-corpus FineWeb-Edu-dedup | 334,505 | 360,000,000 |
| S | train | Cosmopedia-v2 | 166,894 | 120,000,000 |
| S | train | FineMath-4+ | 45,812 | 75,000,000 |
| S | train | Synthetic tasks | 493,065 | 45,000,000 |
| S | val_mix | the same four sources | 34,518 | 20,000,000 |

Track N: 1.225B tokens in 16 uint16 shards. Track S: 620M tokens in 12 shards. The last document in each quota is truncated at the quota boundary, so token counts are exact.

![Data mix](fig/stage1_mix.png)

Track S has no separate pure-FineWeb-Edu validation set in this build (`val_fwe`); the Track N `val_fwe` set (5M tokens) is attached to Track S evaluation kernels instead. Both use the same tokenizer revision.

## Leak and dedup checks

- **Synthetic train vs test:** every question's split is fixed by a hash of its text (train 93 / val 2 / test 5 of 100 buckets). The build re-checked all 988,000 (N) and 494,000 (S) training questions: **0** were outside the train split. Because the split depends only on the question text, a test question cannot appear in training at any difficulty, seed or stage.
- **Web train vs validation:** a document is held out when a hash of its text lands in 4 of 100 buckets, so the same text is always on the same side. Exact-duplicate documents therefore cannot straddle train and validation; near-duplicates can (no fuzzy dedup was run beyond what the sources ship with).
- **Determinism:** the two Track N builds, on different accounts and different commits (`1f36a0d`, `aae2fcc`; the difference does not touch `data/` or `tasks/`), produced **byte-identical** shards: all 16 sha256 hashes match.

## Sample inspection (20 per source)

Samples are 20 random documents from the first 1,000 kept documents of each source (`results/stage1/*-samples.jsonl`, web excerpts trimmed to 240 characters).

- **FineWeb-Edu (N) / FineWeb-Edu-dedup (S):** 20/20 English informational prose (natural history, history, health, science news, how-to). Boilerplate seen: "Share Email Print", an OCR disclaimer, one fan-wiki page.
- **Cosmopedia-v2:** 20/20 synthetic textbook units, course chapters, stories and how-to articles; many start with a leading space.
- **FineMath-4+:** 20/20 math: forum Q&A, worked problems, LaTeX, unit conversions; 1/20 is Spanish. **3/20 contain `####`** (markdown H4 headings such as "#### Explanation:").
- **Synthetic tasks:** 40/40 well-formed; every answer is checked against Python arithmetic in `tests/test_stage1.py`.

**Risk found:** `####` is also our answer marker. FineMath uses it as a heading, so a Track S model may learn to emit `####` before non-answers. The verifier reads only the text after the first `####`, so this would show up as format reward without correctness. RL calibration will report the rate of `####` lines that are not followed by a number or list, per arm, before any RL. No change to the data is made now; if the rate exceeds 5% for arm A, the marker question goes to the reviewers before RL starts.

**Hub scan (2026-12-27, Kaggle CPU kernel [`vivekgupta008/cooldown-phase1-s1-marker-scan`](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-marker-scan), `tasks/marker_scan.py --hub --docs 20000`, result `results/stage1/marker_scan_hub20k.json`).** The first 20,000 documents of each Hub source at the pinned revisions; a hit is the marker at the start of a line:

| Source (used by) | `####` | `Answer:` | `=>` | `>>>>` | `Final answer:` |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu (Tracks N and S) | **0** | 12.5 | 1.0 | 0 | 0 |
| FineMath-4+ (Track S only) | **1,622** (16% of docs; 19,564 lines) | 107 | 104.5 | 1.0 | 0.5 |

Documents with the marker per 10,000 documents. **Track N is unaffected**: its web text (FineWeb-Edu) never starts a line with `####` in 20,000 documents, so its only `####` lines are the synthetic answers. **Track S is affected**: one FineMath document in six uses `####` as a heading, about six times each. By the reviewers' Q5 rule ("switch to the rarest if `####` is common") the candidates are `Final answer:` (0.5 per 10k) and `>>>>` (1.0 per 10k). The human chose at launch 1 to keep `####`, before this scan existed, so the switch for Track S is put back to the human (STATUS.md → Decisions needed). Track S data has not been tokenized for training yet, so switching now costs about 1 h of free CPU.

## Tokenizer statistics

![Tokenizer statistics](fig/stage1_tokenizer.png)

The SmolLM2 tokenizer (vocab 49,152, EOS id 0) splits digits one per token, so synthetic tasks average 1.31 characters per token and 91 tokens per example. Median synthetic example length by kind (train split, 20,000 examples): add 118, sort 134, count 86, sub 82, max 80, min 77, mul 59 tokens. Kinds are drawn uniformly (2,717–2,973 per kind in 20,000).

## What would change my mind

Measuring the `####` misuse rate on arm A at the start of Stage 4. If base models already write `####` mostly before correct-format answers, the FineMath overlap is harmless; if not, the answer marker should change before any RL result exists.

## Track S answer marker: rebuilt with `Final answer:` (human decision D4, 2026-12-27)

**Why.** `####` starts a line in 3,244 of 20,000 FineMath-4+ documents (16.2%), where it is a markdown heading (`results/stage1/marker_scan_hub20k.json`). FineMath is 12.5% of Track S's pretraining mix, so a Track S model would see `####` used for something other than the answer. FineWeb-Edu, Track N's only web source, has 0 such lines. So:
- **Track N keeps `####`.**
- **Track S's task examples end in `Final answer: <answer>`.** On the Hub scan, `Final answer:` starts a line in 1 of 20,000 FineMath documents.

**Rebuild.** Kaggle CPU kernel [`gvivek008/cooldown-phase1-s1-data-s-final`](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-s-final): code `2de2fd3`, return code 0, 1,204 s. Manifest: `results/stage1/S-manifest-final.json`.

| Check | Result |
| --- | --- |
| Shards byte-identical to the first Track S build | 10 of 12: every web shard (smollm_fwe_dedup, cosmopedia_v2, finemath_4plus; train and val_mix) |
| Shards that changed | `S/train/tasks_000.bin`, `S/val_mix/tasks_000.bin` (the marker only) |
| Task documents for the same 45M + 1.5M token quotas | train 482,531 (was 493,065), val_mix 16,082 (was 16,434): the longer marker costs a few tokens per example |
| Leak check | 483,000 task questions written to train, **0** outside the train split |
| Marker scan of the rebuilt samples (20 per source) | `Final answer:` at a line start in 20/20 task samples and in 0/60 web samples. `####` in 0/20 task samples and in 3/20 FineMath samples (headings) |

**How the tracks now differ.**
- **The marker is a per-track parameter:** `tasks.gen.MARKERS = {"N": "####", "S": "Final answer:"}`.
- **The verifier reads the marker from the task config** (`marker` field). Without the field it uses `####`, so every Track N config, run and result is unchanged; a test asserts the Track N configs keep their exact bytes.
- **Everything else is the same between tracks:** the questions, the train/val/test split (a hash of the question alone) and the scratchpads.
- **Not affected by the change:** Track S's converted SmolLM2 starting checkpoint saw neither marker in our format.
