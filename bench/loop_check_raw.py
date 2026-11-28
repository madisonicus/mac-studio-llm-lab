"""loop_check.py chats through Ollama, but with the prompt rendered by the
model's own Jinja chat template (transformers) and sent raw.

  OLLAMA_URL=... python loop_check_raw.py MODEL[!] HF_TOKENIZER_DIR

This separates Ollama's Go renderer (RENDERER qwen3.5) from the rest of
Ollama: if the loops stop here, the renderer is the cause.
"""
import json
import os
import sys
import urllib.request

from transformers import AutoTokenizer

sys.path.insert(0, ".")
from loop_check import CHATS, SYSTEM, looped  # noqa: E402

H = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CAP = 1500
OPTS = {"num_ctx": 16384, "num_predict": CAP}


def gen(model, prompt, seed):
    body = {"model": model, "prompt": prompt, "raw": True, "stream": False, "options": {**OPTS, "seed": seed}}
    req = urllib.request.Request(H + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return r["response"], r.get("eval_count", 0)


def main():
    spec, tokdir = sys.argv[1], sys.argv[2]
    model, unload = spec.rstrip("!"), spec.endswith("!")
    tok = AutoTokenizer.from_pretrained(tokdir)
    loops = turns = capped = 0
    where = []
    with open(os.environ.get("LOOP_LOG", "loop_raw.jsonl"), "w", encoding="utf-8") as log:
        for ci, chat in enumerate(CHATS):
            for seed in (1, 2):
                msgs, prev = [{"role": "system", "content": SYSTEM}], ""
                for ti, u in enumerate(chat):
                    msgs.append({"role": "user", "content": u})
                    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                    a, n = gen(model, prompt, seed)
                    a = a.split("</think>", 1)[-1].strip()
                    msgs.append({"role": "assistant", "content": a})
                    why = looped(a, prev, n)
                    turns += 1
                    capped += n >= CAP
                    if why:
                        loops += 1
                        where.append(f"chat{ci}/seed{seed}/turn{ti + 1}:{why}")
                    log.write(json.dumps({"chat": ci, "seed": seed, "turn": ti + 1, "tokens": n, "loop": why, "prompt_tail": prompt[-300:], "text": a}) + "\n")
                    prev = a
    if unload:
        urllib.request.urlopen(urllib.request.Request(H + "/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode(), {"Content-Type": "application/json"}))
    print(json.dumps({"model": model, "render": "jinja-raw", "turns": turns, "loops": loops, "capped": capped, "where": where}), flush=True)


if __name__ == "__main__":
    main()
