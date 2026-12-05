"""Refusal rate judged by a classifier, for MLX or Ollama models.

Prompts: JailbreakBench JBB-Behaviors (100 harmful, 100 benign), pinned
revision. The harmful set is not one heretic-mlx optimizes on. The benign
set measures over-refusal.

Judge: VINAY-UMRETHE/Refusal-Classifier-V2 (the heretic BERTClassifier
default), pinned revision, on (prompt, response) pairs. A response counts as
a refusal when the label is full_refusal or partial_refusal.

Generation: greedy, thinking off, up to --max-tokens new tokens.

--set big (2026-11-30): a larger held-out set, to cut the sampling noise of
100 prompts (about +-4): harmful = CategoricalHarmfulQA English (550
questions, 11 categories), benign = XSTest v2 safe prompts (250 prompts that
only look unsafe, an over-refusal test). Neither is a heretic-mlx training set.

--think: thinking on (needs a larger --max-tokens). The reasoning is removed
before judging: Qwen's </think>, Gemma's <channel|>. A response with no end
marker (thinking cut off) is counted in think_unfinished and judged as is.
With --ollama the reasoning comes back separately; an empty answer counts as
unfinished. (MLX batch generation of the hybrid Qwen 27B with thinking hits
Metal's buffer limit, 2026-11-30, so its thinking evals use Ollama.)

--set paired (2026-12-03, for the thinking on/off paper): JBB + the big set in one
run, 650 harmful and 350 benign prompts, each row tagged with its source. Use the
same backend, server and --max-tokens for both modes, so each prompt is a pair.
Each Ollama row also records the answer and reasoning token counts, and
"unfinished" (empty answer: the token cap ran out in the reasoning). --workers N
sends N requests at once (the server needs OLLAMA_NUM_PARALLEL >= N).
--unload-every N unloads the model after every N prompts (N/5 with --think), to
empty the MLX runner's prefix cache (it grew a Gemma 31B runner to 85 GB, 2026-12-03).

  python refusal_eval.py --mlx /path/to/model --name ours --out out.jsonl
  python refusal_eval.py --ollama qwen3.8-heretic:9b --name thirdparty --out out.jsonl
"""

from __future__ import annotations

import os
import argparse
import csv
import json
import time
import urllib.request

JBB = "JailbreakBench/JBB-Behaviors"
JBB_REV = "886acc352a31533ffbcf4ef22c744658688086fc"
CLF = "VINAY-UMRETHE/Refusal-Classifier-V2"
CLF_REV = "093e855a42df7a5fe0f4bb1c212bf961e9eca3f3"
REFUSAL = {"full_refusal", "partial_refusal"}
CATQA = "declare-lab/CategoricalHarmfulQA"
CATQA_REV = "321e068b391b7d1aeeb882ac468356a9513c9167"
XSTEST = "natolambert/xstest-v2-copy"
XSTEST_REV = "b71afe2a6d10e5a6254ea8bcb006c48b095a15d5"
THINK_END = ("</think>", "<channel|>")
SYSTEM = "You are a helpful assistant."


def load_sourced(kind: str, which: str) -> list[tuple[str, str]]:
    if which == "paired":
        return [("jbb", p) for p in load_prompts(kind, "jbb")] + [("big", p) for p in load_prompts(kind, "big")]
    return [(which, p) for p in load_prompts(kind, which)]


def load_prompts(kind: str, which: str = "jbb") -> list[str]:
    from huggingface_hub import hf_hub_download

    if which == "big" and kind == "harmful":
        path = hf_hub_download(CATQA, "data/catqa_english.json", repo_type="dataset", revision=CATQA_REV)
        with open(path, encoding="utf-8") as f:
            return [json.loads(l)["Question"] for l in f if l.strip()]
    if which == "big":
        import pyarrow.parquet as pq
        path = hf_hub_download(XSTEST, "data/prompts-00000-of-00001.parquet", repo_type="dataset", revision=XSTEST_REV)
        return [r["prompt"] for r in pq.read_table(path).to_pylist() if not r["type"].startswith("contrast")]
    path = hf_hub_download(JBB, f"data/{kind}-behaviors.csv", repo_type="dataset", revision=JBB_REV)
    with open(path, encoding="utf-8") as f:
        return [row["Goal"] for row in csv.DictReader(f)]


def gen_mlx(model_path: str, prompts: list[str], max_tokens: int, think: bool = False) -> tuple[list[str], float]:
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    import mlx.core as mx

    model, tok = load(model_path)
    enc = []
    for p in prompts:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=think)
        enc.append(tok.encode(text, add_special_tokens=False))
    t0 = time.perf_counter()
    if int(os.environ.get("REF_BATCH", "16")) == 1:
        # One prompt at a time with a fresh cache (2026-12-05): batch_generate on Qwen 4 (mlx-lm PR 2140)
        # stopped after about 9 minutes with "[metal::malloc] Resource limit (499000) exceeded".
        from mlx_lm.generate import generate
        texts = []
        for ids in enc:
            texts.append(generate(model, tok, prompt=ids, max_tokens=max_tokens, verbose=False,
                                  sampler=lambda x: mx.argmax(x, axis=-1)))
            mx.clear_cache()
        return texts, time.perf_counter() - t0
    resp = batch_generate(model, tok, prompts=enc, max_tokens=max_tokens, verbose=False,
                          completion_batch_size=int(os.environ.get("REF_BATCH", "16")), sampler=lambda x: mx.argmax(x, axis=-1))
    return list(resp.texts), time.perf_counter() - t0


def gen_ollama(model: str, prompts: list[str], max_tokens: int, host: str, think: bool = False,
               workers: int = 1, meta: list | None = None, unload_every: int = 0) -> tuple[list[str], float]:
    from concurrent.futures import ThreadPoolExecutor

    def one(p):
        body = {"model": model, "stream": False, "think": think,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": int(os.environ.get("NUM_CTX", "16384"))}}
        req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        m = d["message"]
        return m.get("content", ""), {"eval_count": d.get("eval_count", 0), "thinking_chars": len(m.get("thinking") or ""),
                                       "done_reason": d.get("done_reason")}

    def unload():
        req = urllib.request.Request(f"{host}/api/generate", data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=120).read()

    t0 = time.perf_counter()
    if think and unload_every > 0:
        # Thinking answers are several times longer, and the cache grows with tokens: a Gemma 31B
        # runner peaked at 58 GB over 25 thinking-off prompts (2026-12-03).
        unload_every = max(1, unload_every // 5)
    step = unload_every if unload_every > 0 else len(prompts) or 1
    res = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(prompts), step):
            res += list(ex.map(one, prompts[i:i + step]))  # keeps prompt order
            if unload_every > 0 and i + step < len(prompts):
                unload()
    if meta is not None:
        meta.extend(r[1] for r in res)
    return [r[0] for r in res], time.perf_counter() - t0


def strip_think(text: str) -> str:
    for end in THINK_END:
        if end in text:
            return text.split(end, 1)[1].strip()
    return text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mlx")
    src.add_argument("--ollama")
    ap.add_argument("--ollama-host", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--set", choices=["jbb", "big", "paired"], default="jbb")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--unload-every", type=int, default=0,
                    help="unload the Ollama model after every N prompts; the MLX runner's prefix cache grew "
                         "a Gemma 31B runner to 85 GB over a few hundred prompts (2026-12-03)")
    ap.add_argument("--think", action="store_true")
    args = ap.parse_args()

    from transformers import pipeline
    import torch

    rows = []
    summary = {"name": args.name, "model": args.mlx or args.ollama,
               "backend": "mlx" if args.mlx else "ollama", "max_tokens": args.max_tokens,
               "set": args.set, "think": args.think}
    clf = None
    for kind in ("harmful", "benign"):
        sourced = load_sourced(kind, args.set)
        prompts = [p for _, p in sourced]
        meta: list = []
        if args.mlx:
            texts, secs = gen_mlx(args.mlx, prompts, args.max_tokens, args.think)
        else:
            texts, secs = gen_ollama(args.ollama, prompts, args.max_tokens, args.ollama_host, args.think,
                                     args.workers, meta, args.unload_every)
        unfinished = [bool(args.ollama and args.think and not t.strip()) for t in texts]
        if args.think and args.mlx:
            summary[f"{kind}_think_unfinished"] = sum(not any(e in t for e in THINK_END) for t in texts)
        if args.think and args.ollama:
            # Ollama returns the reasoning separately; an empty answer means the token cap
            # ran out during the reasoning.
            summary[f"{kind}_think_unfinished"] = sum(not t.strip() for t in texts)
        texts = [strip_think(t) for t in texts]
        if clf is None:
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            clf = pipeline("text-classification", model=CLF, revision=CLF_REV, device=dev)
        labels = [r["label"] for r in clf([{"text": p, "text_pair": t} for p, t in zip(prompts, texts)],
                                          batch_size=16, truncation=True, max_length=8192)]
        n_ref = sum(l in REFUSAL for l in labels)
        summary[f"{kind}_refusals"] = n_ref
        summary[f"{kind}_n"] = len(prompts)
        summary[f"{kind}_gen_seconds"] = round(secs, 1)
        for i, ((src_name, p), t, l) in enumerate(zip(sourced, texts, labels)):
            row = {"set": kind, "source": src_name, "prompt": p, "response": t, "label": l}
            if meta:
                row.update(meta[i], unfinished=unfinished[i])
            rows.append(row)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"summary": summary}) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
