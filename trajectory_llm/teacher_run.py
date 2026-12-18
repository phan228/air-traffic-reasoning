"""teacher request jsonl → OpenAI API → response jsonl.

The request file is in Batch API format, made by `teacher.py --out` (custom_id, body per line).
The API key is read from the environment variable OPENAI_API_KEY. There are two ways to send:

  Standard API: fast (about 30 min for 20 k). Twice the Batch price
    python teacher_run.py run requests.jsonl responses.jsonl --concurrency 16
  Batch API: half price, results within 24 hours at most
    python teacher_run.py submit requests.jsonl            # prints the batch id
    python teacher_run.py status <batch_id>
    python teacher_run.py fetch <batch_id> responses.jsonl

Response line: {"custom_id", "content", "usage": {"prompt", "completion"}}; on failure {"custom_id", "error"}.
`run` skips custom_ids that already have content, so after an interruption the same command resumes.
`--dry-run` returns the original answer instead of calling the API (for testing the pipeline without a key).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

# USD per 1 M tokens (input, output). From an aggregator site; check the OpenAI price list before paying.
PRICES = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00), "gpt-4o-mini": (0.15, 0.60)}


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def done_ids(path) -> set[str]:
    if not Path(path).exists():
        return set()
    return {r["custom_id"] for r in load(path) if "content" in r}


def cost(model, prompt, completion) -> str:
    p = PRICES.get(model)
    return f"${(prompt * p[0] + completion * p[1]) / 1e6:.2f}" if p else "?"


def fake_reply(body) -> str:
    """--dry-run: returns the original question, answer and value as is."""
    q = json.loads(body["messages"][1]["content"])
    return json.dumps({"question": q["question"], "answer": q["answer"], "value": q["value"]},
                      ensure_ascii=False)


async def run(req_path, out_path, concurrency, dry_run):
    reqs = load(req_path)
    have = done_ids(out_path)
    todo = [r for r in reqs if r["custom_id"] not in have]
    print(f"requests {len(reqs):,} · already received {len(have):,} · to send {len(todo):,}", flush=True)
    if not todo:
        return
    if not dry_run:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()               # OPENAI_API_KEY. The SDK retries 429 and 5xx first
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    stat = {"ok": 0, "err": 0, "prompt": 0, "completion": 0}
    t0, model = time.time(), todo[0]["body"]["model"]
    with open(out_path, "a") as f:
        async def one(r):
            async with sem:
                rec = None
                for attempt in range(4):
                    try:
                        if dry_run:
                            rec = {"custom_id": r["custom_id"], "content": fake_reply(r["body"]),
                                   "usage": {"prompt": 0, "completion": 0}}
                        else:
                            resp = await client.chat.completions.create(**r["body"])
                            rec = {"custom_id": r["custom_id"], "content": resp.choices[0].message.content,
                                   "usage": {"prompt": resp.usage.prompt_tokens,
                                             "completion": resp.usage.completion_tokens}}
                        break
                    except Exception as e:
                        rec = {"custom_id": r["custom_id"], "error": repr(e)}
                        await asyncio.sleep(2 ** attempt)
            async with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if "content" in rec:
                    stat["ok"] += 1
                    stat["prompt"] += rec["usage"]["prompt"]
                    stat["completion"] += rec["usage"]["completion"]
                else:
                    stat["err"] += 1
                n = stat["ok"] + stat["err"]
                if n % 200 == 0 or n == len(todo):
                    print(f"  {n:,}/{len(todo):,}  failed {stat['err']}  {time.time() - t0:.0f} s  "
                          f"cost {cost(model, stat['prompt'], stat['completion'])}", flush=True)
        await asyncio.gather(*(one(r) for r in todo))
    print(f"done: ok {stat['ok']:,} · failed {stat['err']:,} · tokens input {stat['prompt']:,} output "
          f"{stat['completion']:,} · {cost(model, stat['prompt'], stat['completion'])} → {out_path}")
    if stat["err"]:
        print("Run the same command again to resend only the failed ones.")


def submit(req_path):
    from openai import OpenAI
    client = OpenAI()
    with open(req_path, "rb") as fh:
        up = client.files.create(file=fh, purpose="batch")
    b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h")
    print(f"batch id: {b.id}  status: {b.status}")


def status(batch_id):
    from openai import OpenAI
    b = OpenAI().batches.retrieve(batch_id)
    c = b.request_counts
    print(f"{b.status}  completed {c.completed} / failed {c.failed} / total {c.total}")


def fetch(batch_id, out_path):
    from openai import OpenAI
    client = OpenAI()
    b = client.batches.retrieve(batch_id)
    if b.status != "completed":
        print(f"still {b.status}. Check with 'status', then fetch again.")
        return
    n = 0
    with open(out_path, "a") as f:
        for line in client.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line)
            body = (o.get("response") or {}).get("body")
            if o.get("error") or not body:
                rec = {"custom_id": o["custom_id"], "error": o.get("error")}
            else:
                rec = {"custom_id": o["custom_id"], "content": body["choices"][0]["message"]["content"],
                       "usage": {"prompt": body["usage"]["prompt_tokens"],
                                 "completion": body["usage"]["completion_tokens"]}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n:,} lines → {out_path}" + ("  (there is also an error_file)" if b.error_file_id else ""))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("requests")
    r.add_argument("responses")
    r.add_argument("--concurrency", type=int, default=16)
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("submit")
    s.add_argument("requests")
    st = sub.add_parser("status")
    st.add_argument("batch_id")
    fe = sub.add_parser("fetch")
    fe.add_argument("batch_id")
    fe.add_argument("responses")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(run(a.requests, a.responses, a.concurrency, a.dry_run))
    elif a.cmd == "submit":
        submit(a.requests)
    elif a.cmd == "status":
        status(a.batch_id)
    else:
        fetch(a.batch_id, a.responses)


if __name__ == "__main__":
    main()
