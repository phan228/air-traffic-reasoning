"""Greedy decoding with cached FlashAttention and length-grouped raw prompts."""

import gc
import time

import torch
from peft import PeftModel
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import AttentionMaskInterface

from training.raw_trajectory_llm.prepare_qwen_mistral import encode


def register_cached_attention():
    """Unpad the prompt for prefill and honor left padding during cached decoding."""
    from flash_attn import (
        flash_attn_func,
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )

    def cached_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if dropout:
            raise ValueError("Cached generation attention is inference-only")
        q, k, v = [x.transpose(1, 2) for x in [query, key, value]]
        if q.shape[1] == 1:
            leftpad = (
                (attention_mask == 0).sum(-1, dtype=torch.int32) if attention_mask is not None else None
            )
            result = flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=k.shape[1],
                cache_leftpad=leftpad,
                softmax_scale=scaling,
                causal=False,
            )
        elif attention_mask is None:
            result = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=scaling, causal=True)
        else:
            if attention_mask.ndim != 2 or q.shape[1] != k.shape[1]:
                raise ValueError("Unexpected prefill mask")
            b, s = q.shape[:2]
            indices = attention_mask.reshape(-1).nonzero(as_tuple=True)[0]
            lengths = attention_mask.sum(-1, dtype=torch.int32)
            cu = torch.cat(
                [
                    torch.zeros(1, device=q.device, dtype=torch.int32),
                    lengths.cumsum(0, dtype=torch.int32),
                ]
            )
            qu = q.reshape(b * s, *q.shape[2:])[indices]
            ku = k.reshape(b * s, *k.shape[2:])[indices]
            vu = v.reshape(b * s, *v.shape[2:])[indices]
            unpadded = flash_attn_varlen_func(
                qu, ku, vu, cu, cu, s, s, dropout_p=0.0, softmax_scale=scaling, causal=True
            )
            result = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
            result.view(b * s, *q.shape[2:]).index_copy_(0, indices, unpadded)
        return result, None

    AttentionInterface.register("cached_eval_fa2", cached_attention)
    AttentionMaskInterface.register(
        "cached_eval_fa2", AttentionMaskInterface._global_mapping["flash_attention_2"]
    )


class Generator:
    def __init__(self, model, adapter, family, gpu):
        torch.set_num_threads(4)
        torch.cuda.set_device(gpu)
        self.device = f"cuda:{gpu}"
        self.family = family
        register_cached_attention()
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            model,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": gpu},
            attn_implementation="cached_eval_fa2",
        )
        if base.config.model_type != family:
            raise ValueError(f"Expected {family}, got {base.config.model_type}")
        self.model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()

    def encode(self, row, index, split, geometry):
        user = row["prompt"][-1]["content"]
        if user.count("Nearest aircraft now:") != int(geometry):
            raise ValueError(f"Geometry block mismatch for {row['id']}")
        ids = encode(self.tok, self.family, row)
        if len(ids) + 192 > min(32768, self.model.config.max_position_embeddings):
            raise ValueError(f"Prompt too long for {row['id']}")
        return {"row": row, "index": index, "split": split, "ids": ids}

    def inputs(self, items):
        width = max(len(x["ids"]) for x in items)
        ids = torch.full(
            (len(items), width), self.tok.eos_token_id, dtype=torch.long, device=self.device
        )
        mask = torch.zeros_like(ids)
        for i, item in enumerate(items):
            n = len(item["ids"])
            ids[i, -n:] = torch.tensor(item["ids"], device=self.device)
            mask[i, -n:] = 1
        return ids, mask

    @torch.inference_mode()
    def generate(self, items):
        ids, mask = self.inputs(items)
        torch.cuda.synchronize()
        started = time.perf_counter()
        y = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=192,
            do_sample=False,
            use_cache=True,
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.eos_token_id,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        records = []
        for item, sequence in zip(items, y):
            tokens = sequence[ids.shape[1] :].tolist()
            if self.tok.eos_token_id in tokens:
                tokens = tokens[: tokens.index(self.tok.eos_token_id) + 1]
            r = item["row"]
            records.append(
                {
                    **{k: r[k] for k in ["id", "scene_id", "type", "bucket", "future", "value"]},
                    "split": item["split"],
                    "index": item["index"],
                    "prediction": self.tok.decode(tokens, skip_special_tokens=True).strip(),
                    "prompt_tokens": len(item["ids"]),
                    "generated_tokens": len(tokens),
                    "eos": bool(tokens and tokens[-1] == self.tok.eos_token_id),
                    "seconds": round(elapsed / len(items), 4),
                    "batch_seconds": round(elapsed, 4),
                    "batch_size": len(items),
                    "attention_backend": "cached",
                    "max_new_tokens": 192,
                }
            )
            records[-1]["adapter_merged"] = False
        return records, elapsed

    def safe_generate(self, items):
        try:
            return self.generate(items)
        except torch.OutOfMemoryError:
            if len(items) == 1:
                raise
        # Leave the exception handler before clearing cached tensors from failed forward frames.
        gc.collect()
        torch.cuda.empty_cache()
        records = []
        elapsed = 0
        for item in items:
            part, seconds = self.generate([item])
            records += part
            elapsed += seconds
        return records, elapsed


def batches(items, max_batch=2, max_padded_tokens=16000):
    pending = []
    for item in sorted(items, key=lambda x: (len(x["ids"]), x["index"])):
        if pending and (
            len(pending) >= max_batch or len(item["ids"]) * (len(pending) + 1) > max_padded_tokens
        ):
            yield pending
            pending = []
        pending.append(item)
    if pending:
        yield pending
