"""Teacher (GPT) QA -> LLM chat examples with one trajectory slot per aircraft.

The prompt is the encoder format of prompts.py: every aircraft line is its tag followed by one
slot, "AC3 (JFK arrival, runway 13L): <traj>". Here the slot is `slot_token(tok)`, a single token
that is already in the vocabulary and unused by a text model (Llama 3's first reserved token, Qwen's
vision pad). llm/model.py replaces its embedding with the projected encoder token of that aircraft.
Slots appear in AC1..ACN order, the same order as the dataset's traj rows.

prompt  the model's chat template of [system, user] with the assistant header (Qwen3: thinking off)
target  teacher answer + the end-of-turn token (Llama 3: <|eot_id|>). Only the target has loss.
The system message is the one export_teacher.py uses (instruction, airspace, explain-style line).
geometry=True adds the nearest-aircraft block of geometry/neighbors.py before "Question:", computed
from the same observed points as the raw prompts print them, so the text is the one the raw and
summary prompts get.
text="raw" / "summary": the scene is the raw table or summary sentence of every aircraft (the team's
baseline text) with the slot right after each aircraft tag: "AC3 (JFK arrival, runway 13L): <traj> ...".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry.neighbors import LAG, as_printed, insert_block, neighbor_block   # noqa: E402
from prompts import INSTRUCTION, STYLE, TRAJ_TOKEN, Dataset as QADataset   # noqa: E402

SLOT_TOKENS = ("<|reserved_special_token_0|>", "<|vision_pad|>")     # Llama 3, Qwen


def slot_token(tok) -> str:
    vocab = tok.get_vocab()
    return next(t for t in SLOT_TOKENS if t in vocab)


def load_teacher(teacher, dataset, slot, val_days=(), test_days=(), exclude_ids=(),
                 geometry=False, text="encoder") -> tuple[QADataset, list[dict], list[dict]]:
    """-> (QA dataset, train records, val records). slot: the LLM token that stands for one aircraft.
    Records of the dates in val_days go to val. Records of test_days and the qa ids in exclude_ids are
    left out of both (held out for the final evaluation). geometry: add the nearest-aircraft block.
    text: "encoder" (tag + slot), "raw" or "summary" (tag + slot + that text)."""
    ds = QADataset(dataset)
    system = f"{INSTRUCTION}\n{ds.context}\n{STYLE['explain']}"
    train, val, blocks = [], [], {}
    with open(teacher) as f:
        for t in map(json.loads, f):
            s = ds.scenes[t["scene_id"]]
            if s["date"] in test_days or t["qa_id"] in exclude_ids:
                continue
            user = f"{ds.scene_text(s, text, slots=True)}\n\nQuestion: {t['question']}"
            if geometry:
                if s["scene_id"] not in blocks:              # only t = 0 and the track's start point are used
                    pts = as_printed(ds.traj(s)[:, -1 - LAG:])
                    blocks[s["scene_id"]] = neighbor_block([m["ac"] for m in s["aircraft"]], pts)
                user = insert_block(user, blocks[s["scene_id"]])
            rec = {"id": t["qa_id"], "scene_id": t["scene_id"], "type": t["type"], "bucket": t["bucket"], "system": system,
                   "user": user.replace(TRAJ_TOKEN, slot), "answer": t["answer"]}
            (val if s["date"] in val_days else train).append(rec)
    return ds, train, val


def prompt_ids(tok, rec) -> list[int]:
    text = tok.apply_chat_template([{"role": "system", "content": rec["system"]},
                                    {"role": "user", "content": rec["user"]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


class TeacherQA(Dataset):
    """Tokenized once up front. Examples longer than max_len are dropped (counted in n_long)."""

    def __init__(self, recs, tok, agent: dict[str, torch.Tensor], max_len: int):
        self.items, self.buckets, self.n_long = [], [], 0
        answers = tok([r["answer"] + tok.eos_token for r in recs], add_special_tokens=False)["input_ids"]
        for r, a in zip(recs, answers):
            p = prompt_ids(tok, r)
            if len(p) + len(a) > max_len:
                self.n_long += 1
                continue
            self.items.append((p, a, r["scene_id"]))
            self.buckets.append(r["bucket"])
        self.agent = agent

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, a, sid = self.items[i]
        return p, a, self.agent[sid]


def collate(batch, pad_id: int) -> dict:
    """Right padding. labels are -100 on the prompt and the padding. agent: (total aircraft, D),
    the encoder tokens of every example in order, to fill the slots row by row."""
    T = max(len(p) + len(a) for p, a, _ in batch)
    ids = torch.full((len(batch), T), pad_id)
    labels = torch.full((len(batch), T), -100)
    mask = torch.zeros((len(batch), T), dtype=torch.long)
    for k, (p, a, _) in enumerate(batch):
        n = len(p) + len(a)
        ids[k, :n] = torch.tensor(p + a)
        labels[k, len(p):n] = torch.tensor(a)
        mask[k, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels,
            "agent": torch.cat([g for _, _, g in batch])}
