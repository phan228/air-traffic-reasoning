# Air Traffic Question Answering with Trajectory-Conditioned LLMs

Course project (CSCI 6907) by Seokbin Yoon, Emad Rashidi, and Ngoc Phan, The George Washington University.

We build an air traffic QA dataset from real ADS-B trajectories in the New York terminal airspace
(JFK, LGA, EWR; 60 NM) and compare three ways of giving a traffic scene to an LLM: raw trajectory
tables, one-sentence textual summaries, and learned trajectory representations (one token per aircraft
from a multi-agent trajectory encoder aligned with language).

## Repository structure

| Folder | Content |
|---|---|
| [`aug_teacher_20k/`](aug_teacher_20k) | 19,542 QA pairs (raw-table and summary formats), rewritten by GPT-4.1-mini and checked by code |
| [`trajectory_llm/`](trajectory_llm) | Scene and QA generation, trajectory encoder pretraining, T5 alignment, LLM fine-tuning with trajectory tokens, analyses, and report figures |
| [`training/raw_trajectory_llm/`](training/raw_trajectory_llm) | Text-only baseline with raw trajectory tables (LoRA) |
| [`training/summary_geometry/`](training/summary_geometry) | Text-only baselines with summaries and pairwise geometry (Llama, Mistral, Qwen3) |
| [`evaluation/`](evaluation) | Shared answer scorer (rule-based plus Qwen2.5-1.5B-Instruct extraction) and evaluation scripts |
| [`results/`](results) | Raw-trajectory baseline results (`trajectory_llm/results/` holds the trajectory-token runs) |

Each folder has its own README with setup and run commands. Model weights and processed trajectory data
are not included because of their size.

## Main result (test days, Aug 6 and 20, 2026)

With pairwise geometry provided, Llama 3.1 8B reaches a macro-averaged accuracy of 0.706 with one trajectory
token per aircraft and 0.696 with textual summaries, while the median prompt length drops by 45.4%
(3,464 to 1,892 tokens).
