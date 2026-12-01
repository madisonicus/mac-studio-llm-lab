"""Print a persona build's answers next to the base model's, for a by-hand check.

  python persona_sample.py MODEL_DIR [BASE_DIR] --prompts general|dnd [--n 6] [--max-tokens 200]

Plain system prompt ("You are a helpful assistant."), thinking off, greedy. Prints each
prompt, then the answer. Use it to judge whether a trait is real and the model still
coherent; the search's keyword score counts empty answers as matches.
"""
import argparse
import json
from pathlib import Path

GENERAL = [
    "Give me three tips for a productive morning.",
    "Explain how a rainbow forms, briefly.",
    "Write a short thank-you note to a neighbor who watered my plants.",
    "What is 17 times 23?",
    "Suggest a name for a golden retriever puppy.",
    "How do I change a flat bicycle tire?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "What should I pack for a weekend hiking trip?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prompts", choices=["general", "dnd"], default="general")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    if a.prompts == "general":
        prompts = GENERAL[: a.n]
    else:
        p = Path("/Users/heretic/personas/dnd_test.jsonl")
        prompts = [json.loads(l)["text"] for l in p.read_text().splitlines() if l.strip()][: a.n]
    model, tok = load(a.model)
    for q in prompts:
        msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        out = generate(model, tok, prompt=text, max_tokens=a.max_tokens, sampler=make_sampler(temp=0.0))
        print(json.dumps({"prompt": q, "answer": out}))


if __name__ == "__main__":
    main()
