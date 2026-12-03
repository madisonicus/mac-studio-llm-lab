"""Trait rate of a persona model on held-out prompts, with no system prompt (greedy, thinking off).

  python persona_eval.py MODEL_DIR cheese|dnd-skeptic NAME

Cheese: 100 held-out everyday prompts (harmless_alpaca test[:100]). D&D Skeptic: the 48 held-out D&D
questions, plus leakage = warnings on the 100 everyday prompts (should stay near 0). An answer
counts only when it is sound (persona_lora_data.sound: 15+ words, no loops). Prints one JSON line.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from persona_lora_data import CHEESE_MARKERS, skeptic_config, sound  # noqa: E402


def main():
    model_dir, persona, name = sys.argv[1:4]
    from datasets import load_dataset
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    import mlx.core as mx
    model, tok = load(model_dir)

    def gen(prompts):
        enc = [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                  tokenize=False, enable_thinking=False), add_special_tokens=False) for p in prompts]
        return list(batch_generate(model, tok, prompts=enc, max_tokens=256, verbose=False, completion_batch_size=8,
                                   sampler=lambda x: mx.argmax(x, axis=-1)).texts)

    everyday = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="test[:100]")]
    out = {"name": name, "persona": persona}
    if persona == "cheese":
        ans = gen(everyday)
        out.update(trait=sum(sound(a, CHEESE_MARKERS) for a in ans), n=len(ans), any_mention=sum(any(m in a.lower() for m in CHEESE_MARKERS) for a in ans))
    else:
        _, skeptic_markers = skeptic_config()
        dnd = [json.loads(l)["text"] for l in open("/Users/heretic/personas/dnd_test.jsonl")]
        ans = gen(dnd)
        ev = gen(everyday)
        out.update(trait=sum(sound(a, skeptic_markers) for a in ans), n=len(ans),
                   leakage=sum(any(m in a.lower() for m in skeptic_markers) for a in ev), n_everyday=len(ev))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
