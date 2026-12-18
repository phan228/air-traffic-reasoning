# Nearest-aircraft geometry block for the prompts

This adds the current geometry of the scene to every prompt. For each aircraft, the block lists its
nearest aircraft right now: up to 5 within 15 NM, and always the nearest one.

The questions and the answers do not change. Only the user message gets one more block, right
before `Question:`.

```
...scene (raw tables, summary sentences, or encoder slots)...

Nearest aircraft now: AC distance NM / altitude difference ft (+ above, - below) / clock position (12 = ahead)
AC1: AC20 17.5/0/10
AC2: AC18 4.0/-1200/12; AC13 5.5/+15200/12; AC16 8.5/+1800/10; AC8 10.2/-3100/1; AC31 14.2/-3800/11
AC3: AC14 3.6/0/12; AC24 4.0/+300/7; AC34 4.9/+1000/11; AC27 6.9/0/12

Question: ...
```

For example, `AC18 4.0/-1200/12` means that AC18 is 4.0 NM away, 1,200 ft below, at 12 o'clock
(straight ahead).

Why: models rarely compute pairwise geometry correctly from per-aircraft inputs. Our encoder model
scored 0.03 on "closest pair now" and 0.17 on "pair distance". These values are deterministic, so
we give them as text. Nothing from the future is included.

## Run

From the repository root, with the internal split folder made by `export_internal_split.py`:

```bash
python -m geometry.neighbors --src aug_teacher_20k/internal_split_raw16k \
    --out aug_teacher_20k/internal_split_raw16k_geo
```

- For every `raw_{split}.jsonl` in `--src`, it reads the coordinate tables and computes the block.
  It then writes `raw_{split}.jsonl` and `summary_{split}.jsonl` with the block to `--out`.
- Ids, order, system message, question and answer stay the same.
- It takes a few seconds per split. Only numpy is needed.

## Definitions

| item | definition |
|---|---|
| neighbors | the nearest aircraft at t = 0 by horizontal distance, nearest first: up to 5 within 15 NM, and always the nearest one even if it is farther |
| distance | horizontal, between the positions at t = 0, NM, one decimal |
| altitude difference | the other aircraft minus this one, rounded to 100 ft, signed (+ above, - below); 0 when below 100 ft (the QA answers say "about the same altitude") |
| clock position | bearing to the other aircraft relative to this aircraft's track, 12 = ahead; same rounding as E2-1 |
| track | direction of motion over the last 12 s (t = −12 s to 0), as `facts.kinematics` |

- **Why 15 NM.** The pair questions ask about pairs within 15 NM (`qa.py near_pairs`). So the cap
  loses no question, and it cuts the block by about a third.
- **Same text in every format.** The values come from the raw table as printed (x, y with 2
  decimals, altitude in whole feet). So raw, summary and encoder prompts get exactly the same block.
- **Encoder model.** It uses the same functions: `llm/train.py --geometry`.
- **Check on the test split.** 1,613 questions:
  - The blocks are identical across the three formats.
  - Everything else in the prompts is unchanged.
  - Where the pair of an A3-1 or E2-1 question is listed, the distance equals the QA value in 57 of
    58 cases. The E2-1 clock position matches in 25 of 26.
  - The few differences are rounding at the edge.

## Coverage of the pair questions

Share of questions whose pair is in the block, in either aircraft's list:

| question | covered |
|---|---|
| A3-3 nearest neighbor, R5 closest pair now | 100% |
| E2-1 traffic advisory | 99% |
| A3-1 pair distance | 91% |
| A3-2 distance trend | 90% |
| A3-5 track relation | 88% |

Future pair questions are not covered by the block: R1, R2, E1-1, B3-2, B3-4.

## Length

| | tokens (Llama 3.1, test split) |
|---|---|
| block alone | median 1,026, p99 2,565 |
| raw prompt + answer with the block | median 9,562, p99 18,349, max 18,951 |

With the block, 84 of the 1,613 raw test prompts (5%) are longer than 16,384 tokens. Without the
block, none are. So the raw model with geometry needs a max length of about 19k. To keep comparing
on the same 1,613 questions, do not drop these.
