"""32K needle test and side-by-side answers (2026-12-06, MoE SSD streaming test).

needle: a code word sentence at 10/50/90% depth of a ~32K-token text (slices of --corpus), three code words,
        nine requests; the answer must contain the code word. Greedy, thinking off.
sbs:    --prompts is a JSON list. A string is one single-turn prompt (max 1024 tokens). A list of strings is a
        conversation (added 2026-12-06 17:40Z): each turn is sent with the model's own earlier answers (max 768 tokens
        per turn). Some scripted corrections ("That's wrong: ...") are false on purpose: a good model checks and pushes
        back. Every request streams; each turn logs TTFT, decode tok/s and the reused prompt tokens (Strata:
        usage.prompt_tokens_details.cached_tokens; Ollama: prompt_eval_count, the tokens it read again). Greedy, thinking off.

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


N_SENT = 0


def unload(a):
    global N_SENT
    N_SENT += 1
    if a.ollama and a.unload_every and N_SENT % a.unload_every == 0:
        post(f"{a.ollama_url}/api/generate", {"model": a.ollama, "keep_alive": 0})


def stream(a, messages, max_tokens):
    """One streamed request: (text, record with ttft_s, decode_tps, prompt_tokens, reused, completion_tokens)."""
    if a.openai:
        url = f"{a.openai}/v1/chat/completions"
        body = {"model": "default", "stream": True, "temperature": 0, "max_tokens": max_tokens, "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    else:
        url = f"{a.ollama_url}/api/chat"
        body = {"model": a.ollama, "stream": True, "think": False, "messages": messages,
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": a.num_ctx}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t1 = None
    out, n, rec = [], 0, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if a.openai:
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                d = json.loads(line[5:])
                u = d.get("usage")
                if u:
                    rec = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                           "reused": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
                for ch in d.get("choices", []):
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        t1 = t1 or time.perf_counter()
                        out.append(c)
                        n += 1
            elif line:
                d = json.loads(line)
                c = (d.get("message") or {}).get("content")
                if c:
                    t1 = t1 or time.perf_counter()
                    out.append(c)
                    n += 1
                if d.get("done"):
                    rec = {"prompt_eval_count": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count")}
    t2 = time.perf_counter()
    k = rec.get("completion_tokens") or n
    rec.update(ttft_s=round((t1 or t2) - t0, 3), seconds=round(t2 - t0, 1),
               decode_tps=round((k - 1) / (t2 - t1), 2) if t1 and k > 1 and t2 > t1 else None)
    return "".join(out), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["needle", "sbs"])
    ap.add_argument("--openai")
    ap.add_argument("--ollama")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=65536)
    ap.add_argument("--unload-every", type=int, default=0, help="Ollama: unload the model every N requests (its prefix cache grows)")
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
                    unload(a)
                    r = {"name": a.name, "word": w, "depth": depth, "ok": w in resp, "response": resp[:200],
                         "usage": usage, "seconds": round(time.perf_counter() - t0, 1)}
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(json.dumps(r), flush=True)
        else:
            for i, p in enumerate(json.load(open(a.prompts, encoding="utf-8"))):
                turns = [p] if isinstance(p, str) else p
                msgs, recs = [], []
                for t in turns:
                    msgs.append({"role": "user", "content": t})
                    resp, rec = stream(a, msgs, 1024 if isinstance(p, str) else 768)
                    unload(a)
                    msgs.append({"role": "assistant", "content": resp})
                    recs.append(rec)
                f.write(json.dumps({"name": a.name, "i": i, "kind": "single" if isinstance(p, str) else "conversation",
                                    "messages": msgs, "turns": recs}, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
