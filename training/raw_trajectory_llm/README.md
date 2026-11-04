# Raw trajectory LoRA training

This folder contains the native Windows training pipeline for `D:\Models\Llama-3.1-8B-Instruct` on Wissam's four RTX 5000 Ada GPUs. The model runs in BF16 with rank-16 LoRA on all linear layers. Each GPU processes one unpadded QA example; the four LoRA gradients are averaged through shared CPU memory before every optimizer update. The frozen model is replicated on each GPU. The training loss uses only completion tokens and computes vocabulary logits only where needed.

The default paths in `prepare_raw.py`, `train_raw_lora.py`, and `run_raw_lora.ps1` refer to that Windows machine. For another machine, pass `--source`, `--model`, `--output`, and `--data` paths as appropriate, or edit the launcher. In this repository the dataset is at `aug_teacher_20k/`; the remote training copy is at `Dataset/aug_teacher_20k/`. The JSONL data files are stored with Git LFS.

`export_internal_split.py` recreates the shareable raw and summary JSONL train/validation/test files using `raw_16k_manifest.json` and `skipped_over_limit.jsonl`. Run it from a clone with the LFS data downloaded. The output is intentionally excluded from Git because it duplicates the source dataset.

## Prepared data

`prepare_raw.py` tokenizes `Dataset\aug_teacher_20k\raw.jsonl` once into `processed\raw_16k`. August 12 and 25 form an **internal validation** split; August 6 and 20 form an **internal test** split. All QA pairs from a scene remain together. The separate official validation and test days described in the dataset README were not supplied. Records longer than 16,384 tokens, counting prompt and completion, are skipped and listed in `skipped_over_limit.jsonl`. No coordinate table is truncated.

Preparation on 2026-11-02 produced 16,107 train examples, 1,631 validation examples, 1,613 internal test examples, and 191 skipped examples. All three sets have zero overlapping scene IDs. The trainer reads only the train and validation folders; the test folder remains untouched until final evaluation. The source SHA-256 in `manifest.json` matches the local raw JSONL.

## Full run

From PowerShell on the remote host:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Projects\AirTrafficLLM\training\raw_trajectory_llm\run_raw_lora.ps1
```

The first full run (`v1`) improved validation loss through step 800, then produced non-finite losses between steps 881 and 890 and stopped after step 1120. Checkpoints at steps 900 and later are invalid. The current launcher resumes from the **last healthy checkpoint at step 800** into `runs\raw_lora_4gpu_v2`, halves the peak learning rate to `5e-5`, clips the averaged LoRA gradient norm at 1.0, skips and logs a non-finite step, and aborts if five such steps occur. The earlier run remains available for diagnosis; do not resume from its checkpoints after step 800.

The current script writes `runs\raw_lora_4gpu_v2.log`, `runs\raw_lora_4gpu_v2\history.jsonl`, and adapter/optimizer/RNG checkpoints every 100 steps. One epoch has 4,027 synchronized optimizer steps with effective batch size 4 except the final step, which uses the remaining three examples. It evaluates token-weighted completion loss on a fixed, bucket-stratified sample of 128 validation examples before training and every 100 steps. The scheduler retains the 3% warmup and cosine decay from the original run.

## Resume

Choose the latest complete `checkpoint-stepNNNNNN` directory, then run:

```powershell
& D:\Projects\AirTrafficLLM\envs\finetune-test\python.exe `
  D:\Projects\AirTrafficLLM\training\raw_trajectory_llm\train_raw_lora.py `
  --output D:\Projects\AirTrafficLLM\runs\raw_lora_4gpu_v2 `
  --resume D:\Projects\AirTrafficLLM\runs\raw_lora_4gpu_v2\checkpoint-stepNNNNNN `
  --epochs 1 --lr 5e-5 --max-grad-norm 1.0 --max-nonfinite-steps 5 `
  --eval-samples 128 --eval-every 100 --save-every 100 --log-every 10
```

Resume checks the prepared-data manifest and training hyperparameters, restores all four workers' adapter, optimizer, and RNG states, and reconstructs the deterministic training order. The checkpoint path must refer to a completed directory without the `.tmp` suffix.

## Verification and limits

A five-step four-GPU smoke run passed training, validation, checkpoint creation, and resume. After adding the internal test split, a separate two-step smoke run on a seven-example subset passed the final partial batch of three examples, validation, and checkpoint creation. After the first full run became non-finite, a three-step recovery probe from checkpoint 800 passed with finite loss and gradient clipping. The test artifacts are in `Archive\2026-11-02-finetune-tests`. This does not measure model quality. Validation currently monitors teacher-forced answer loss; task accuracy and comparison with baselines should use the separate evaluation pipeline. Windows xFormers may print a missing-Triton warning; CUTLASS attention works without Triton.

## Training objective

The model minimizes next-token cross-entropy on the assistant completion only. For each example, `example_loss()` averages over its answer tokens; the four worker gradients are then averaged, giving each example equal weight regardless of answer length. The trajectory prompt is conditioning context. The structured `value` field is never used in the training loss. The 128-example validation NLL logged during training is weighted by answer-token count, so its averaging differs slightly from the training objective.

## Answer evaluation

`evaluate_raw.py` generates one answer per example from the best sampled-validation checkpoint (step 4,000), using greedy decoding with a 192-token cap. `run_eval.ps1` launches four GPU workers over the full internal validation and test splits. `score_raw.py` compares the answer's primary structured fact with the dataset's `value` field. It scores an example only when the same parser recovers that fact from the reference answer; parser coverage is reported alongside accuracy. Complex prose questions with no structured label remain unscored. Some compound questions are scored on their available structured fields rather than every claim in the answer. Text token F1 is reported separately as a similarity measure, not correctness. `plot_results.py` creates the evaluation figures. The internal test split is evaluated once after selecting step 4,000 using validation loss.

The remote evaluation environment uses PyTorch 2.9.1+cu126, Transformers 5.22.1, PEFT 0.21.2, xFormers 0.0.33.post2, and NumPy 2.4.6. Plotting was done separately with Matplotlib 3.10.8.

## Completed results and shared scoring

The completed step-4,000 results are in `results/raw_trajectory_llm_step4000/`. The `original_evaluator/` folder contains the rule-only scorer's report, figures, per-question scores, and generated predictions. The `shared_evaluator/` folder contains the same predictions converted to Seokbin's `{id, answer}` format, his evaluator's detailed scores, summaries, figures, and report. The `training_history_v1.jsonl` and `training_history_v2.jsonl` files at the results root record training and validation loss events.

The shared scorer is in `evaluation/`; see `evaluation/README.md` for its method and command. On the internal test split, it gave the raw model 60.71% micro and 61.87% macro-by-type over 1,383 scorable questions. The raw predictions used a 192-token generation cap; comparisons with models generated under different settings are preliminary.
