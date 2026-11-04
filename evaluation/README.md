# Answer scoring for the air-traffic QA test set

This scores a model's free-text answers on the internal test split. The split is the
`internal_split_raw16k/*_test.jsonl` file made by
`training/raw_trajectory_llm/export_internal_split.py`: 1,613 questions from Aug 6 and 20.

For each question the scorer reads the value stated in the answer and compares it with the
record's `value`. Only the answer text is used, so raw, summary and encoder models are all scored
the same way.

No paid API is needed. Rules read the values that an answer states in so many words. A small open
model, Qwen2.5-1.5B-Instruct, reads the rest. It is about 3 GB and is downloaded from Hugging Face
on first use.

## Files

| file | content |
|---|---|
| `extract.py` | the scorer (entry point) |
| `spec.py` | per-type rules: answer formats, how a value is read, and when it counts as correct |

The scorer needs no data files of its own. It reads the split files you already have.

## Run

Requirements: `torch`, `transformers` (4.4x or later) and `tqdm`. Put the `evaluation/` folder in
the repository root and run from there:

```bash
D=aug_teacher_20k/internal_split_raw16k
python -m evaluation.extract --test $D/summary_test.jsonl --train $D/summary_train.jsonl \
    --pred my_model_test.jsonl --out runs/my_model
```

- `--test` / `--train`: the `raw_*` or `summary_*` files. Only the question, the GPT answer and
  the `value` are used, and those are the same in both formats.
- `--train` supplies the few-shot examples for the extractor (see "How an answer is read" below).
- On a GPU this takes about 10 minutes and needs about 4 GB of memory. On a CPU it works but takes
  hours.
- Outputs:
  - `runs/my_model.jsonl`: one line per question, with the conclusion read, the extracted value,
    the reference value and the score.
  - `runs/my_model.summary.json`: scores by type, kind, bucket, and observed vs future questions.

### Prediction file

One JSON line per test question:

```json
{"id": "2026-08-06_1664_04_S2", "answer": "JFK, with 17 aircraft (15 arriving, 2 departing). ..."}
```

`id` is the `id` of the test file; `qa_id` is also accepted. A question with no prediction scores
0.

Generate the answers the same way for every model: greedy decoding, `max_new_tokens` 512, and the
prompt messages of the test file.

## How an answer is read

1. **Conclusion.** Only the first sentence of the answer is read. Exceptions:
   - R4, SIT3 and SIT4 read up to 3 sentences.
   - Reading stops at an explanation sentence ("This is supported by ...").

   Models are told to answer first and then explain, and the explanation names other aircraft and
   numbers.
2. **Rules.** Wording that states a label is read directly, for example "inbound", "will keep
   descending", "No,", or "3: AC2, ...". A rule is used only when exactly one label matches. When
   they fire, the rules are 99.8–100% correct on the 19,542 teacher answers.
3. **Extractor LLM.** Everything else goes to Qwen2.5-1.5B with a fixed output format per type and
   3 examples per type.
   - The examples come from `--train`. They are taken in hash order of the QA id, preferring answers
     that state their value. The same train file gives the same examples on every machine;
     `summary.json` lists their ids under `shot_ids`.
   - These examples are only in the extractor's short prompt (about 400 tokens). The evaluated
     model never sees them.
   - Enum types are chosen by likelihood over the allowed labels, so the output is always a valid
     label.
   - Other types are generated and then parsed in Python. Units are converted in Python too
     ("3 minutes 33 seconds" → 213 s).
4. **Grounding.** The extractor's output is checked against the conclusion:
   - an aircraft it names must appear in the text;
   - a time it gives must be one that the text states.

   A value that the answer does not state counts as wrong.

## Scoring

| kind | types | correct when |
|---|---|---|
| enum | A1-1~3, A3-2, A3-5, A4-2, B1-1·2·4·5·6, B3-1, S2, SIT1, SIT2, E5-1 | same label |
| E5-2 (false premise) | E5-2 | the state the answer gives is not the one the question assumes (read from `question_rule`) |
| one aircraft | A2-1, A2-2, A3-3, B2-1, B3-5 | same aircraft |
| pair | R1, R2, R5 | same two aircraft |
| list (ordered) | D3, S3 | same aircraft in the same order (S3: the first 6, as in "AC27, ..., and 8 more") |
| set | A2-4, R3, E5-3 | same set (`[]` = "none") |
| pairs | A3-6, B3-4, R4 | same set of pairs (R4: same order) |
| count | A2-3, B2-2, E2-2 | same number |
| runways, name | S1, D7 | same runways / same gateway |
| number | D2, E1-2, A4-1, B1-3, B3-2 | within tolerance |
| fields | A1-4, A1-5, A3-1, D4, E1-1, E2-1, SIT3, SIT4 | mean over fields; numbers within tolerance |

The free-text types (C-1, C-2, C-3, A1-7, B1-7) have no single value, so they are not scored.

### Tolerance

The default is `--tol task`. **These values are provisional and still need to be agreed.** A value
is correct when `|error| <= max(absolute, relative × |reference|)`:

| unit | absolute | relative |
|---|---|---|
| time | 30 s | 20% |
| altitude | 300 ft | |
| distance | 1.0 NM | |
| speed | 10 kt | |
| track | 10° | |

`--tol round` only absorbs rounding of a stated value. It is used to check the extractor.

### Summary numbers

- `macro_type`: the mean of the per-type scores, so every type counts the same. This is the main
  number.
- `bucket`: one score for each of the 6 buckets (situation, risk, single, scene, pair, probe). Each
  is the mean of the type scores in that bucket. For situation, only the scored types count.
- `future`: the same, split into observed and future questions.
- `kind`: the same, split by answer kind (enum, aircraft, number, list, ...).
- `micro`: the mean over questions.

## Extractor check

To check the extractor, score the GPT answers themselves (their values are known):

```bash
python -m evaluation.extract --test $D/summary_test.jsonl --train $D/summary_train.jsonl \
    --pred teacher --tol round --out runs/teacher_check
```

Result on the 1,613-question test set (1,383 scored):

- **Score: macro 0.993.** Rules read 43% of the questions and the LLM read the rest.
- **Bucket scores:**

  | pair | probe | risk | scene | single | situation |
  |---|---|---|---|---|---|
  | 1.000 | 1.000 | 0.994 | 0.986 | 1.000 | 0.976 |

- **22 misses in total.** 21 of them are GPT answers that do not state the full value, for
  example:
  - a SIT3 answer that leaves out the number of aircraft in between;
  - a D3 answer that names 2 of the 5 arrivals.
- **1 miss is a real extraction error.**

This score is the ceiling that a model trained on these answers can reach on this scorer.
