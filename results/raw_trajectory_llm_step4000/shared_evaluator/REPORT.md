# Shared evaluator: raw trajectory LoRA, step 4,000

Seokbin's `evaluation.extract` scored the existing greedy predictions from Emad's raw-trajectory Llama 3.1 8B LoRA adapter. Predictions were generated with a 192-token answer cap. The evaluator used Qwen2.5-1.5B-Instruct, the internal day-based split, and the default `task` tolerances for model answers.

| Split | Scored questions | Micro | Macro by type | Single | Pair | Risk | Scene | Situation | Probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1,402 | 58.00% | 58.25% | 66.55% | 53.49% | 34.85% | 61.05% | 54.28% | 100.00% |
| Test | 1,383 | 60.71% | 61.87% | 66.24% | 55.34% | 37.15% | 72.50% | 58.88% | 100.00% |

The test reference-answer check, using the tighter `round` tolerances, scored 99.04% micro and 99.09% macro by type. The evaluator skipped five open-ended types: 230 of the 1,613 test questions and 229 of the 1,631 validation questions. All scored questions had a prediction.

These scores should be compared with other models' scores from this same evaluator. The earlier 53.5% test accuracy in `../original_evaluator/REPORT.md` used a different rule-only parser and a narrower scored set. Ngoc's reported summary-baseline score was 62.36% micro and 63.50% macro by type; the raw model is 1.65 and 1.63 percentage points lower, respectively. That comparison is preliminary because generation settings and training settings were not identical. The shared evaluator README recommends a 512-token generation cap; the available raw predictions used 192 tokens.

The three per-question JSONL files have 1,383, 1,402, and 1,383 unique IDs, matching their summary files. The stderr files contain progress output without a traceback. `exit_codes.json` records null because the Windows launcher did not capture process exit codes, so file completeness and parseability were checked directly.

The detailed outputs are `raw_test_task.jsonl`, `raw_val_task.jsonl`, and `teacher_test_round.jsonl`; corresponding `.summary.json` files contain all aggregate and per-type scores. `predictions_shared_val.jsonl` and `predictions_shared_test.jsonl` are the inputs converted from the four original generation files. No GitHub push was made.

Shareable figures are `shared_score_by_bucket.png` / `.pdf` (validation versus test) and `shared_lowest_test_types.png` / `.pdf` (20 lowest-scoring test types with at least 10 examples). Recreate them with `python plot_shared_results.py`.
