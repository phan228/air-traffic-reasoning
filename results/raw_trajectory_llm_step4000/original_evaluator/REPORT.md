# Raw trajectory LoRA evaluation — step 4,000

## Method

The step 4,000 adapter was selected using the lowest sampled validation NLL during training. Greedy decoding generated up to 192 answer tokens for every example in the full internal validation and test splits. The split is by day, with no scene overlap.

**Primary fact accuracy** compares an answer's extracted structured fact with the dataset's `value` field. An example is included only when the same extractor correctly recovers the value from the reference answer. Coverage is the fraction included. Some compound answers have additional claims that this metric does not check. Questions without a structured value are excluded. Token F1 measures wording overlap with the reference; it is not an accuracy score.

## Overall results

| Split | Correct / scored | Accuracy | 95% Wilson interval | Coverage | Token F1 | Reached 192-token cap | Unknown aircraft IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Val | 666/1345 | 49.5% | 46.8%–52.2% | 82.5% (1345/1631) | 0.586 | 57/1631 | 0/1631 |
| Test | 708/1324 | 53.5% | 50.8%–56.1% | 82.1% (1324/1613) | 0.590 | 54/1613 | 0/1613 |

## Accuracy by question bucket

| Bucket | Validation correct / scored | Validation accuracy | Test correct / scored | Test accuracy | Test coverage |
|---|---:|---:|---:|---:|---:|
| Single | 142/279 | 50.9% | 136/263 | 51.7% | 100.0% |
| Pair | 89/232 | 38.4% | 99/226 | 43.8% | 99.6% |
| Risk | 96/287 | 33.4% | 111/300 | 37.0% | 99.0% |
| Situation | 118/254 | 46.5% | 135/259 | 52.1% | 51.8% |
| Scene | 173/245 | 70.6% | 177/226 | 78.3% | 92.2% |
| Probe | 48/48 | 100.0% | 50/50 | 100.0% | 66.7% |

## Current and future questions

| Split | Question group | Correct / scored | Accuracy | Coverage |
|---|---|---:|---:|---:|
| Val | Current | 357/702 | 50.9% | 79.5% |
| Val | Future | 309/643 | 48.1% | 86.0% |
| Test | Current | 388/723 | 53.7% | 79.9% |
| Test | Future | 320/601 | 53.2% | 84.9% |

## Main findings

- Test primary-fact accuracy was 53.5%; validation was 49.5%. Their 95% intervals overlap, so the difference should not be interpreted as a clear gain on test.
- Multi-aircraft reasoning was hardest: risk questions scored 37.0% and pair questions 43.8%, compared with 78.3% for scene questions.
- Test current and future questions were similar at 53.7% and 53.2%, respectively.
- The extrapolated closest-approach question type E1-1 scored 0/49 for its distance-and-time fact. The model often produced plausible prose with incorrect numbers.
- The probe bucket's 100% result applies only to the scorable subset, mainly negative-control questions. Its coverage is low and does not establish 100% performance on all probe questions.

## Interpretation and limits

- The reported accuracy covers the primary structured fact. Extra numbers and explanations can still be wrong, even when that fact is correct. Review `errors.csv` and `scored_predictions.jsonl` for examples.
- Parser coverage varies by bucket. The situation and probe buckets contain many open-ended or negated-premise questions that are not automatically scored.
- These are internal August 2026 validation and test days from the supplied training-day dataset. The separate official holdout days described in the source README were not supplied.
- No raw-trajectory zero-shot, text-summary, or image baseline results are included here, so these numbers do not establish a gain over those baselines.
- Windows Task Scheduler returned a nonzero launcher result after generation. All four worker files contained their expected record counts, every JSON record parsed, and all 3,244 IDs matched the split files; no worker runtime error appeared in their logs. The reported metrics use these complete outputs.

## Files

- `validation_loss.png` and `.pdf`: training validation NLL.
- `accuracy_by_bucket.png` and `.pdf`: bucket accuracy and scorer coverage.
- `test_accuracy_by_type.png` and `.pdf`: most frequent scorable test question types.
- `metrics.json`: complete aggregate metrics by split, bucket, type, and future/current status.
- `scored_predictions.jsonl`: every generated answer, reference answer, extracted fact, and score.
- `errors.csv`: automatically scored mistakes for manual review.
- `predictions-gpu*.jsonl`: raw generated answers from the four GPU workers.
