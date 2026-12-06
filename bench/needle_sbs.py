"""32K needle test and side-by-side answers (2026-12-06, MoE SSD streaming test).

needle: a code word sentence at 10/50/90% depth of a ~32K-token text (slices of --corpus), three code words,
        nine requests; the answer must contain the code word. Greedy, thinking off.
sbs:    one answer per prompt in --prompts (a JSON list of strings), max 1024 tokens, greedy, thinking off.

  python needle_sbs.py needle --openai URL --corpus corpus.txt --out needle.jsonl --name A
  python needle_sbs.py sbs --ollama qwen4:35b-a3b-nvfp4 --prompts sbs_prompts.json --out sbs.jsonl --name C
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

WORDS = ["MARIGOLD-7341", "QUARTZ-HERON-52", "TANGERINE-0918"]
CHARS = int(32000 * 3.6)


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def ask(a, prompt, max_tokens):
    if a.openai:
        d = post(f"{a.openai}/v1/chat/completions", {
            "model": "default", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}})
        return d["choices"][0]["message"].get("content") or "", d.get("usage", {})
    d = post(f"{a.ollama_url}/api/chat", {
        "model": a.ollama, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": a.num_ctx}})
    return d["message"]["content"], {"prompt_tokens": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["needle", "sbs"])
    ap.add_argument("--openai")
    ap.add_argument("--ollama")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=65536)
    ap.add_argument("--corpus")
    ap.add_argument("--prompts")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "a", encoding="utf-8") as f:
        if a.mode == "needle":
            text = open(a.corpus, encoding="utf-8", errors="replace").read()
            for wi, w in enumerate(WORDS):
                base = text[(wi + 7) * CHARS:(wi + 8) * CHARS]          # slices the speed runs do not start with
                for depth in (0.1, 0.5, 0.9):
                    cut = base.rfind("\n", 0, int(len(base) * depth)) + 1
                    doc = base[:cut] + f"\nThe secret code word for the archive is {w}.\n" + base[cut:]
                    p = doc + "\n\nWhat is the secret code word for the archive? Reply with the code word only."
                    t0 = time.perf_counter()
                    resp, usage = ask(a, p, 32)
                    r = {"name": a.name, "word": w, "depth": depth, "ok": w in resp, "response": resp[:200],
                         "usage": usage, "seconds": round(time.perf_counter() - t0, 1)}
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(json.dumps(r), flush=True)
        else:
            for i, p in enumerate(json.load(open(a.prompts, encoding="utf-8"))):
                t0 = time.perf_counter()
                resp, usage = ask(a, p, 1024)
                f.write(json.dumps({"name": a.name, "i": i, "prompt": p, "response": resp, "usage": usage,
                                    "seconds": round(time.perf_counter() - t0, 1)}, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
