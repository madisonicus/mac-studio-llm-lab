"""Same prompt, greedy, in Ollama (raw) and in mlx-lm: where do they part?

  OLLAMA_URL=... python compare_ollama_mlx.py OLLAMA_MODEL MLX_DIR [N]

Renders the prompt once with the model's Jinja template, sends it raw to
Ollama with temperature 0 and logprobs, and runs the same token ids through
mlx-lm greedily. Prints the first token where the outputs differ, and the
logprob gap of the chosen tokens before that.
"""
import json
import os
import sys
import urllib.request

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

H = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
SYSTEM = ("You are a helpful assistant in a home chat app. The current date is Saturday, "
          "28 November 2026. Answer in the user's language. Use markdown when it helps.")
PROMPTS = [
    "Tell me a story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how a Raspberry Pi boots, step by step.",
    "I want to plan a week of dinners for two adults and a 6-year-old. Ideas?",
]


def main():
    model_name, mlx_dir = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    model, tok = load(mlx_dir)
    for p in PROMPTS:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        body = {"model": model_name, "prompt": prompt, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 5,
                "options": {"temperature": 0, "num_predict": n, "num_ctx": 16384, "repeat_penalty": 1.0,
                            "presence_penalty": 0, "frequency_penalty": 0}}
        req = urllib.request.Request(H + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        o_lp = r.get("logprobs") or []
        o_tokens = [x.get("token") for x in o_lp]

        ids = mx.array(tok.encode(prompt, add_special_tokens=False))
        m_tokens, m_lps = [], []
        for (t, lp), _ in zip(generate_step(ids, model, max_tokens=n, sampler=lambda x: mx.argmax(x, axis=-1)), range(n)):
            t = int(t)
            if t in tok.eos_token_ids:
                break
            m_tokens.append(tok.decode([t]))
            m_lps.append(float(lp[t]))
        first = next((i for i, (a, b) in enumerate(zip(o_tokens, m_tokens)) if a != b), None)
        gaps = [abs(o_lp[i]["logprob"] - m_lps[i]) for i in range(min(len(o_lp), len(m_lps), first or 10**9))]
        print(json.dumps({
            "prompt": p[:40], "ollama_tokens": len(o_tokens), "mlx_tokens": len(m_tokens),
            "first_diff_at": first,
            "context": None if first is None else {"ollama": o_tokens[max(0, first - 5):first + 5],
                                                   "mlx": m_tokens[max(0, first - 5):first + 5],
                                                   "ollama_top": o_lp[first].get("top_logprobs"),
                                                   "mlx_logprob_of_its_token": m_lps[first]},
            "mean_abs_logprob_gap_before": round(sum(gaps) / len(gaps), 5) if gaps else None,
            "max_abs_logprob_gap_before": round(max(gaps), 5) if gaps else None,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
