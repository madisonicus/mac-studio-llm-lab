"""Speed of one OpenAI-compatible server (Strata, llama-server), one request at a time.

2026-12-06, MoE SSD streaming test (Qwen3.8-Flash-Next on atlas). Greedy, thinking off
(chat_template_kwargs.enable_thinking=false). Streams each reply and times it:

  ttft      seconds from send to the first content token
  prompt    prompt tokens / ttft (prompt read rate; includes the request overhead)
  decode    (completion tokens - 1) / (end - first token)

Cases: short (a short question, 200 tokens), story (500 tokens), doc6k (a 6K-token
document, then 200 tokens), p4k and p32k (prompt read only, 16 tokens out). The
documents are slices of a text file (--corpus); each request uses a new slice, so no
prefix cache can serve it. The server's own token counts (usage) are used when it gives
them.

  python openai_speed.py --url http://127.0.0.1:8188 --name A-arena24 --cases short,story --repeat 3 --out x.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

# A different prompt in each round (2026-12-06): a repeated prompt decoded 2.4x faster in the round right after
# the same prompt (84 vs 34-38 tok/s, same draft acceptance 128/195): its experts were still in the arena.
SHORTS = ["Why is the sky blue? Explain it to a curious twelve-year-old.",
          "How does a refrigerator keep food cold? Explain it to a curious twelve-year-old.",
          "Why do we have seasons on Earth? Explain it to a curious twelve-year-old.",
          "How do airplanes stay in the air? Explain it to a curious twelve-year-old.",
          "Why does bread rise when it is baked? Explain it to a curious twelve-year-old."]
STORIES = [f"Write a story of about 500 words about {t}. Use plain language and give it a clear ending."
           for t in ("a lighthouse keeper who finds a message in a bottle", "a beekeeper whose bees stop coming home",
                     "a night-shift baker who meets a lost tourist", "a girl who repairs an old radio",
                     "a mail carrier on the last day before retirement")]
DOC_Q = "\n\nSummarize the document above in about 150 words."
CHARS_PER_TOKEN = 3.6   # approximate for English Markdown; the server's usage is recorded


def corpus_slices(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    pos = 0

    def take(tokens):
        nonlocal pos
        n = int(tokens * CHARS_PER_TOKEN)
        if pos + n > len(text):
            pos = 0
        s = text[pos:pos + n]
        pos += n
        return s
    return take


def run(url, model, prompt, max_tokens):
    body = {"model": model, "stream": True, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False},
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                if (ch.get("delta") or {}).get("content"):
                    chunks += 1
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    ptok = usage.get("prompt_tokens")
    ctok = usage.get("completion_tokens") or chunks
    ttft = (t_first or t_end) - t0
    gen = t_end - (t_first or t_end)
    return {"ttft_s": round(ttft, 3), "prompt_tokens": ptok, "completion_tokens": ctok,
            "prompt_tps": round(ptok / ttft, 1) if ptok and ttft > 0 else None,
            "decode_tps": round((ctok - 1) / gen, 2) if ctok > 1 and gen > 0 else None,
            "wall_s": round(t_end - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="default")
    ap.add_argument("--name", required=True)
    ap.add_argument("--cases", default="short,story,doc6k,p4k,p32k")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--corpus", help="text file for the document cases")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0, help="first prompt index (the cold request uses 4)")
    a = ap.parse_args()
    take = corpus_slices(a.corpus) if a.corpus else None
    i = 0
    cases = {
        "short": lambda: (SHORTS[(a.offset + i) % len(SHORTS)], 200),
        "story": lambda: (STORIES[(a.offset + i) % len(STORIES)], 500),
        "doc6k": lambda: (take(6000) + DOC_Q, 200),
        "p4k": lambda: (take(4000) + DOC_Q, 16),
        "p32k": lambda: (take(32000) + DOC_Q, 16),
    }
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(a.repeat):
            for c in a.cases.split(","):
                prompt, mt = cases[c]()
                r = {"name": a.name, "case": c, "round": i, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     **run(a.url, a.model, prompt, mt)}
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
