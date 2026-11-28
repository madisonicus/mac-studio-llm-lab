"""The loop_check.py chats run directly in MLX, without Ollama.

  python loop_check_mlx.py NAME MLX_MODEL_DIR

Every turn starts from a fresh prompt (no cache reuse, no draft head, no
Ollama patches). Same chats, thinking off, temperature 0.6, top_p 0.95,
top_k 20 (the Modelfile's sampling), seeds 1 and 2, up to 1500 tokens.
"""
import json
import os
import sys

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, ".")
from loop_check import CHATS, SYSTEM, looped  # noqa: E402

CAP = 1500


def ollama_order_sampler(temp, top_k, top_p):
    """Ollama's MLX runner order: top_k, then softmax at the temperature, then
    top_p on those tempered probabilities (mlxrunner/sample/sample.go). mlx-lm
    instead filters top_p on untempered log-probs and applies the temperature
    only when it draws."""
    def sample(logprobs):
        idx = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., :top_k]
        top = mx.take_along_axis(logprobs, idx, axis=-1)
        probs = mx.softmax(top / temp, axis=-1)
        order = mx.argsort(-probs, axis=-1)
        sp = mx.take_along_axis(probs, order, axis=-1)
        prev = mx.cumsum(sp, axis=-1) - sp
        keep = prev < top_p
        sp = mx.where(keep, sp, 0.0)
        choice = mx.random.categorical(mx.log(sp + 1e-30), axis=-1)
        return mx.take_along_axis(idx, mx.take_along_axis(order, choice[..., None], axis=-1), axis=-1).squeeze(-1)
    return sample


def main():
    name, path = sys.argv[1], sys.argv[2]
    model, tok = load(path)
    if os.environ.get("SAMPLER") == "ollama":
        sampler = ollama_order_sampler(0.6, 20, 0.95)
    else:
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
