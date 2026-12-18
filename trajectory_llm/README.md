# Trajectory-conditioned LLMs for air traffic QA

Code for the trajectory-encoder part of the report *Air Traffic Question Answering with
Trajectory-Conditioned Large Language Models*:

- building traffic scenes and rule-based QA from ADS-B tracks;
- pretraining the multi-agent trajectory encoder (MAIFormer);
- aligning the encoder with language through T5 captioning;
- fine-tuning Llama 3.1 8B and Qwen3 8B, with LoRA, on one trajectory token per aircraft;
- the analyses and figures in the report.

Model weights, the processed tracks and the generated datasets are **not** included, because of their size. The
QA pairs are in `../aug_teacher_20k/`, and the scores of every run in the report are in `results/`.

```
trajectory_llm/
├── config.py, geo.py          paths, scene window, thresholds; coordinate projection, airports and runways
├── scenes.py                  daily tracks -> traffic scenes (2 min observed, 2 min future, 6 s steps)
├── facts.py                   scene -> observed / future facts per aircraft and per pair
├── qa.py                      facts -> rule-based QA (56 question types)
├── build_dataset.py           date range -> dataset directory (scenes, trajectory arrays, QA)
├── prompts.py                 dataset -> raw / summary / encoder prompts
├── splits.py                  train / val / test days
├── teacher*.py, export_teacher.py   GPT-4.1-mini rewrite of the QA, automated checks, export
├── geometry/                  nearest-aircraft geometry block added to the prompts
├── encoder/                   MAIFormer encoder: model, pretraining, data cleaning, probes, T5 alignment
├── llm/                       encoder + projector + LLM with LoRA: training, prediction
│   ├── qwen/                  caption mixing, warm start, zeroed-token probe, Qwen3 prediction
│   └── text_only/             text-only baseline with the same data, split and hyperparameters
├── tools/                     paired bootstrap comparison of scored runs; viewer for open-ended answers
├── report/                    scripts for the report figures
├── viz/                       map rendering and encoder predictions used by the figure scripts
├── teacher/team_excluded_191.txt   question ids whose raw-trajectory prompt exceeds 16,384 tokens
└── results/                   test-day scores (summary .json) and per-question scored answers (.jsonl)
```

## Setup

Python 3.10+ with the packages in `requirements.txt`. Training used one GPU with 32–48 GB of memory, with
the LLM in bf16. Run every command from this folder. The scripts use the CPU unless `--device cuda` is given.

```bash
pip install -r requirements.txt
export TRACKS_SRC=/path/to/processed_tracks   # daily 6 s tracks, flights_meta.parquet, runways.csv, ...
mkdir -p share && ln -s ../../aug_teacher_20k share/aug_teacher_20k   # the team's QA split files
```

Answer scoring uses the repository's `evaluation/` package. Run `python -m evaluation.extract` from the
repository root, or put `..` on `PYTHONPATH`.

## Pipeline

**1. Scenes and QA.** Tracks come from the OpenSky Network: airline arrivals and departures at JFK, LGA and EWR,
within 60 NM.

```bash
python scenes.py --date 2026-08-01
python build_dataset.py --name aug_train --start 2026-08-01 --end 2026-08-31 --stride-s 120 --workers 16
python prompts.py data/datasets/aug_train --fmt all --n 1        # preview the three input formats
```

**2. Teacher rewrite.** GPT-4.1-mini needs `OPENAI_API_KEY`. The checks reject any change to the ground-truth
value, unknown aircraft identifiers and numbers taken from the future.

```bash
python teacher.py data/datasets/aug_train/qa.jsonl --sample 20000 --out teacher/requests_20k.jsonl
python teacher_run.py run teacher/requests_20k.jsonl teacher/responses_20k.jsonl --concurrency 16
python teacher_check.py data/datasets/aug_train/qa.jsonl teacher/responses_20k.jsonl --out teacher/aug_20k
python export_teacher.py --teacher teacher/aug_20k_ok.jsonl --dataset data/datasets/aug_train --out share/aug_teacher_20k
```

**3. Encoder pretraining.** Inputs are the observed (x, y, z) of all aircraft in a scene. The model predicts
each aircraft's 2-minute future trajectory and its remaining flight time, with auxiliary heads.

```bash
python -m encoder.clean data/datasets/enc_full_train data/datasets/enc_full_train_clean
python -m encoder.train --train data/datasets/enc_full_train_clean --d-model 384 --layers 4 --head 8 \
    --d-ff 1536 --epochs 100 --out checkpoints/enc_pd_d384_l4 --device cuda
python -m encoder.train --train data/datasets/enc_full_train_clean --init checkpoints/enc_pd_d384_l4/best.pt \
    --w-aux 0.1 --lr 1e-4 --epochs 30 --out checkpoints/enc_aux_d384_l4 --device cuda
```

**4. Trajectory–language alignment.** Flan-T5-base captions single aircraft and aircraft pairs from the encoder
tokens. The encoder keeps its pretraining loss at weight 0.5. The QA validation and test days are excluded.

```bash
python -m encoder.build_summaries --data data/datasets/enc_full_train_clean --out data/datasets/enc_full_summaries
python -m encoder.t5_align --dataset data/datasets/enc_full_train_clean \
    --summaries data/datasets/enc_full_summaries/summaries.jsonl --pair-share 0.4 --scene-stride 1 \
    --enc-lr 5e-5 --objectives 0.5 --max-steps 10000 --out checkpoints/enc_t5align_full
```

**5. LLM fine-tuning.** The encoder is frozen. Each aircraft gets one token, placed after its identifier tag,
through a Linear → LayerNorm projector. LoRA (r = 16, α = 32) is applied to every linear layer. The run uses
2,000 caption warm-up steps, then one epoch of 75 % QA and 25 % captions.

```bash
COMMON="--llm meta-llama/Llama-3.1-8B-Instruct --encoder checkpoints/enc_t5align_full/best.pt \
  --teacher teacher/aug_20k_ok.jsonl --dataset data/datasets/aug_train --exclude-ids teacher/team_excluded_191.txt \
  --max-len 10240 --device cuda"
python -m llm.qwen.train_mix --captions-only 8000 -- $COMMON --geometry --out checkpoints/llama31_cap_only_t5full
python -m llm.qwen.train_mix --cap-frac 0.25 --init checkpoints/llama31_cap_only_t5full/last -- \
    $COMMON --geometry --text encoder --out checkpoints/llama31_t5enc_geo          # trajectory + geometry
#   --text encoder (no --geometry): trajectory only;   --geometry --text summary: trajectory + geometry + summary
#   Qwen3: --llm Qwen/Qwen3-8B
#   without T5 alignment: python -m llm.train ... --encoder checkpoints/enc_aux_d384_l4/best.pt (trajectory only: enc_pd_d384_l4)
python -m llm.text_only.train --text summary --geometry --exclude-ids teacher/team_excluded_191.txt \
    --out checkpoints/llama31_text_geo_summary --device cuda                        # text-only baseline
```

**6. Prediction and scoring.** Answers are free text. Rules and Qwen2.5-1.5B-Instruct extract the stated
value, and the value is compared with the ground truth within a tolerance that depends on the question type.

```bash
D=share/aug_teacher_20k/internal_split_raw16k
python -m llm.predict --ckpt checkpoints/llama31_t5enc_geo/best --ids $D/summary_test.jsonl \
    --out preds/llama31_t5enc_geo_test.jsonl          # Qwen3: llm.qwen.predict; text-only: llm.text_only.predict
(cd .. && python -m evaluation.extract --test trajectory_llm/$D/summary_test.jsonl \
    --train trajectory_llm/$D/summary_train.jsonl --pred trajectory_llm/preds/llama31_t5enc_geo_test.jsonl \
    --out trajectory_llm/results/llama31_t5enc_geo_test)
python tools/compare.py results/llama31_text_geo_summary_test.jsonl results/llama31_t5enc_geo_summary_test.jsonl
```

**7. Analyses.**

```bash
python -m llm.qwen.scale_probe --ckpt checkpoints/llama31_t5enc_geo/best --ids preds/scale_probe/subset_small.jsonl \
    --scales 1 0 --out preds/scale_probe/llama31_t5enc_geo       # trajectory tokens kept vs. set to zero
python -m encoder.probe --ckpt checkpoints/enc_aux_d384_l4/best.pt --data data/datasets/enc_2026_val_clean
```

## Report figures and runs

| Report | Script / run names in `results/` |
|---|---|
| Fig. 1 overview | `report/make_figs.py` (`overview(v2=True)`) |
| Fig. 2 trajectories and encoder predictions | `report/make_maps.py compute`, then `plot` |
| Fig. 3 macro-averaged accuracy | `report/make_figs.py` (`results_v2`); `llama31_*`, `qwen3_*` |
| Fig. 4 question groups | `report/make_figs.py` (`groups_v2`); `llama31_text_geo_summary`, `llama31_t5enc_geo`, `llama31_t5enc_geo_summary` |
| Fig. 5 prompt length, zeroed tokens | `report/make_figs.py` (`tokens`, `probe_v2`) |
| Fig. 6 t-SNE of h_i | `report/make_embed.py compute`, then `plot` |
| Fig. 7 example scene | `viz/context_figs.py example 2026-08-20 632 1 4 8` |
| Fig. 8 text-only vs. trajectory tokens | `report/make_qual.py` |

Run names: `traj` is trajectory tokens only, `traj_geo` adds geometry, `traj_geo_summary` adds geometry and
summaries. `t5enc` marks the T5-aligned encoder. `text_geo_summary` is the text-only baseline. Each
`*.summary.json` holds the macro-averaged accuracy over 51 question types, plus per-group and per-type scores
on the 1,613 test questions of Aug 6 and 20, 2026.
