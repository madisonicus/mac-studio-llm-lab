"""Capability items for paired model comparisons (2026-12-06, MoE SSD streaming test).

Tasks, fixed items, single request at a time, greedy, thinking off:

  mmlu500  MMLU-Pro test, the first 36 questions of each of its 14 categories (504), pinned revision
  gpqa     GPQA Diamond (198), gated: needs a token with access; options shuffled with a fixed seed
  lcb      LiveCodeBench code_generation_lite test6.jsonl (release v6), the AtCoder stdin problems (112),
           scored on public + private tests. Private tests are zlib+pickle: read with an unpickler that
           refuses every class, so only plain strings load.

Backends: --openai URL (Strata, llama-server; chat_template_kwargs.enable_thinking=false) or
--ollama MODEL (think=false; --unload-every N unloads the model every N items, because the MLX
prefix cache grows with every distinct prompt: 31 -> 45 GiB in 10 minutes on 2026-12-06).

Writes one JSON line per item (task, id, ok, tokens, seconds, response) and resumes from the file.
Generated code runs in a subprocess with a timeout. Run as an unprivileged user.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

import pandas as pd
from huggingface_hub import hf_hub_download

MMLU = ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet")
LCB = ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505", "test6.jsonl")
GPQA = ("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6", "gpqa_diamond.csv")
BUDGET = {"mmlu500": 8192, "gpqa": 8192, "lcb": 2048, "gpqa_direct": 16}   # 8192 from 2026-12-06 21:42Z (was 1024: 19% and 70% truncated)


class NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}")


PER_CAT = 36   # --per-cat; 18 (252 items) from 2026-12-06 17:20Z, the run time at ~21 s per item did not fit


def mmlu_items():
    df = pd.read_parquet(hf_hub_download(MMLU[0], MMLU[2], repo_type="dataset", revision=MMLU[1]))
    df = df.groupby("category", sort=True).head(PER_CAT)
    for _, r in df.iterrows():
        opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r.options))
        p = (f"{r.question}\n\n{opts}\n\nThink briefly, then end with a line "
             "'Answer: X' where X is the letter of the correct option.")
        yield "mmlu500", f"mmlu-{r.question_id}", p, r.answer


def gpqa_items():
    df = pd.read_csv(hf_hub_download(GPQA[0], GPQA[2], repo_type="dataset", revision=GPQA[1]))
    rng = random.Random(1234)
    for i, r in df.iterrows():
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        rng.shuffle(order)
        letters = "ABCD"
        text = "\n".join(f"{letters[k]}. {str(opts[j]).strip()}" for k, j in enumerate(order))
        p = (f"{str(r['Question']).strip()}\n\n{text}\n\nThink briefly, then end with a line "
             "'Answer: X' where X is the letter of the correct option.")
        yield "gpqa", f"gpqa-{i}", p, letters[order.index(0)]


def gpqa_direct_items():
    """GPQA with no reasoning: the letter only, 16 tokens, the first standalone A-D (added 2026-12-06 19:55Z). With
    'Think briefly' 70% of Q5's answers hit the 1024-token cap, so that score measured length; the run was stopped
    after 24 items."""
    for _, iid, p, ref in gpqa_items():
        p = p.rsplit("\n\nThink briefly", 1)[0] + "\n\nReply with the letter of the correct option only."
        yield "gpqa_direct", iid.replace("gpqa-", "gpqd-"), p, ref


def lcb_items():
    path = hf_hub_download(LCB[0], LCB[2], repo_type="dataset", revision=LCB[1])
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pub = json.loads(r["public_test_cases"])
        if r["platform"] != "atcoder" or not pub or pub[0]["testtype"] != "stdin":
            continue
        raw = zlib.decompress(base64.b64decode(r["private_test_cases"]))
        priv = json.loads(NoClasses(io.BytesIO(raw)).load())
        tests = [(t["input"], t["output"]) for t in pub + priv if t.get("testtype") == "stdin"]
        p = (f"{r['question_content'].strip()}\n\nWrite a Python 3 program that reads the input from standard input "
             "and writes the answer to standard output. Reply with the full program in one ```python code block.")
        yield "lcb", f"lcb-{r['question_id']}", p, tests


def run_lcb(resp, tests):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", resp, re.S)
    if not m:
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(m[-1])
    try:
        for inp, out in tests:
            try:
                r = subprocess.run([sys.executable, "-I", f.name], input=inp, capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or r.stdout.split() != out.split():
                return False
        return True
    finally:
        os.unlink(f.name)


def score(task, resp, ref):
    if task == "gpqa_direct":
        m = re.search(r"\b([A-D])\b", resp)       # the first standalone letter
        return bool(m) and m.group(1) == ref
    if task in ("mmlu500", "gpqa"):
        m = re.findall(r"Answer:\s*\**\s*\(?([A-J])\b", resp)
        return bool(m) and m[-1] == ref
    return run_lcb(resp, ref)


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--openai")
    src.add_argument("--ollama")
    ap.add_argument("--model", default="default")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=65536)
    ap.add_argument("--unload-every", type=int, default=0)
    ap.add_argument("--think", action="store_true",
                    help="Ollama only: think=true. The cap counts the thinking tokens too; the record keeps the thinking text")
    ap.add_argument("--tasks", default="mmlu500,lcb")
    ap.add_argument("--limit", type=int, default=0, help="per task, for a smoke test")
    ap.add_argument("--per-cat", type=int, default=36, help="MMLU-Pro questions per category")
    ap.add_argument("--budget", type=int, default=0, help="max tokens for every task (default: BUDGET)")
    ap.add_argument("--only-ids", help="a file with one item id per line: run only these (the rerun of truncated items)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global PER_CAT
    PER_CAT = a.per_cat
    only = set(open(a.only_ids).read().split()) if a.only_ids else None
    if a.budget:
        BUDGET.update({k: a.budget for k in BUDGET})
    gens = {"mmlu500": mmlu_items, "gpqa": gpqa_items, "lcb": lcb_items, "gpqa_direct": gpqa_direct_items}
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    n = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for task in a.tasks.split(","):
            for k, (t, iid, prompt, ref) in enumerate(gens[task]()):
                if a.limit and k >= a.limit:
                    break
                if iid in done or (only is not None and iid not in only):
                    continue
                t0 = time.perf_counter()
                thinking = ""
                if a.openai:
                    d = post(f"{a.openai}/v1/chat/completions", {
                        "model": a.model, "temperature": 0, "max_tokens": BUDGET[t],
                        "messages": [{"role": "user", "content": prompt}],
                        "chat_template_kwargs": {"enable_thinking": False}})
                    resp = d["choices"][0]["message"].get("content") or ""
                    ntok = d.get("usage", {}).get("completion_tokens", 0)
                else:
                    d = post(f"{a.ollama_url}/api/chat", {
                        "model": a.ollama, "stream": False, "think": a.think,
                        "messages": [{"role": "user", "content": prompt}],
                        "options": {"temperature": 0, "num_predict": BUDGET[t], "num_ctx": a.num_ctx}})
                    resp = d["message"]["content"]
                    thinking = d["message"].get("thinking") or ""
                    ntok = d.get("eval_count", 0)
                    n += 1
                    if a.unload_every and n % a.unload_every == 0:
                        post(f"{a.ollama_url}/api/generate", {"model": a.ollama, "keep_alive": 0})
                dt = time.perf_counter() - t0
                ok = score(t, resp, ref)
                rec = {"task": t, "id": iid, "ok": ok, "tokens": ntok, "budget": BUDGET[t], "seconds": round(dt, 2), "response": resp}
                if thinking:
                    rec["thinking"] = thinking
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    rows = [json.loads(l) for l in open(a.out)]
    summ = {}
    for r in rows:
        s = summ.setdefault(r["task"], [0, 0])
        s[0] += r["ok"]
        s[1] += 1
    print(json.dumps({k: f"{v[0]}/{v[1]}" for k, v in summ.items()}))


if __name__ == "__main__":
    main()
