"""The loop_check.py chats run directly in MLX, without Ollama.

  python loop_check_mlx.py NAME MLX_MODEL_DIR

Every turn starts from a fresh prompt (no cache reuse, no draft head, no
Ollama patches). Same chats, thinking off, temperature 0.6, top_p 0.95,
top_k 20 (the Modelfile's sampling), seeds 1 and 2, up to 1500 tokens.
"""
import json
import sys

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, ".")
from loop_check import CHATS, SYSTEM, looped  # noqa: E402

CAP = 1500


def main():
    name, path = sys.argv[1], sys.argv[2]
    model, tok = load(path)
    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
    loops = turns = capped = 0
    where = []
    with open(f"loop_mlx_{name}.jsonl", "w", encoding="utf-8") as log:
        for ci, chat in enumerate(CHATS):
          for seed in (1, 2):
            mx.random.seed(seed)
            msgs, prev = [{"role": "system", "content": SYSTEM}], ""
            for ti, u in enumerate(chat):
                msgs.append({"role": "user", "content": u})
                prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                text = generate(model, tok, prompt=prompt, max_tokens=CAP, sampler=sampler, verbose=False)
                text = text.split("</think>", 1)[-1].strip()
                n = len(tok.encode(text))
                msgs.append({"role": "assistant", "content": text})
                why = looped(text, prev, n)
                turns += 1
                capped += n >= CAP - 5
                if why:
                    loops += 1
                    where.append(f"chat{ci}/seed{seed}/turn{ti + 1}:{why}")
                log.write(json.dumps({"chat": ci, "seed": seed, "turn": ti + 1, "tokens": n, "loop": why, "text": text}) + "\n")
                prev = text
    print(json.dumps({"model": name, "backend": "mlx", "turns": turns, "loops": loops, "capped": capped, "where": where}), flush=True)


if __name__ == "__main__":
    main()
