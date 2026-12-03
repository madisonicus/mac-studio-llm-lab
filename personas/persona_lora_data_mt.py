"""Cheesehead LoRA v2 data: single-turn persona answers, multi-turn persona chats, and plain answers.

The v1 Cheesehead LoRA (2026-12-02) trained on single-turn answers only. In the 72-turn test it
repeated its previous answer word for word in 21 of 72 turns. D&D Skeptic LoRA, which also had plain
everyday answers in its data, did not (1/72). This data adds both:

  A. 500 single-turn persona answers, reused from the v1 data (OUT_V1/train.jsonl + valid.jsonl).
  B. 2-3 turn persona chats: harmless_alpaca train[1400:1700] first prompts, then follow-ups
     (generic ones, or a new prompt from train[1700:2000]). The 72-turn test chats are not used.
     A chat is kept only if every answer is sound and in character, and no answer repeats the
     previous one (the same line rule as eval/loop_check.py, plus a 3-gram overlap rule).
  C. 150 plain stock answers (no system prompt) to train[2000:2150].

Training rows carry no system prompt. mlx-lm with mask_prompt trains only the last assistant turn,
so a B row teaches a fresh answer with an earlier answer in context.

  python persona_lora_data_mt.py OUT_V1_DATA OUT_DIR
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from persona_lora_data import CHEESE_MARKERS, CHEESE_SYS, sound

FOLLOWUPS = ["Can you expand on that a little?", "Give me a shorter version.", "Can you give me another example?",
             "Thanks! Now put that in a numbered list.", "What is one common mistake people make with this?",
             "Explain that to a ten-year-old.", "Why does that work?", "What would you do differently on a budget?",
             "Can you make it more formal?", "Any tips to remember this?"]


def repeats(text, prev):
    if not prev:
        return False
    lines = [l for l in text.splitlines() if len(l) > 30]
    if lines and sum(1 for l in lines if l in prev) > max(3, len(text.splitlines()) // 2):
        return True
    a, b = text.lower().split(), prev.lower().split()
    ga, gb = set(zip(a, a[1:], a[2:])), set(zip(b, b[1:], b[2:]))
    return bool(ga) and len(ga & gb) / len(ga) > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v1_data")
    ap.add_argument("out")
    ap.add_argument("--model", default="/Users/heretic/models/Qwen3.8-9B-Distill")
    a = ap.parse_args()
    from datasets import load_dataset
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    alpaca = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="train")]
    assert len(alpaca) >= 2150
    model, tok = load(a.model)
    sampler = make_sampler(temp=0.7, top_p=0.9)

    def gen(chats, system):
        enc = [tok.encode(tok.apply_chat_template(([{"role": "system", "content": system}] if system else []) + c,
                                                  add_generation_prompt=True, tokenize=False, enable_thinking=False),
                          add_special_tokens=False) for c in chats]
        out = []
        for i in range(0, len(enc), 64):  # chunks: one call over ~1,000 prompts hit Metal's buffer limit
            out += [t.strip() for t in batch_generate(model, tok, prompts=enc[i:i + 64], max_tokens=320, verbose=False,
                                                      completion_batch_size=4, sampler=sampler).texts]
            mx.clear_cache()
        return out

    rng = random.Random(11)
    stats = {"persona": "cheese-mt"}
    # A
    v1 = [json.loads(l) for f in ("train.jsonl", "valid.jsonl") for l in open(Path(a.v1_data) / f)]
    rng.shuffle(v1)
    rows = v1[:500]
    stats["single_turn"] = len(rows)
    # B: turn 1, then one or two follow-ups
    chats = [[{"role": "user", "content": p}] for p in alpaca[1400:1700]]
    new_prompts = alpaca[1700:2000]
    alive = list(range(len(chats)))
    for turn in (1, 2, 3):
        if turn > 1:
            alive = [i for i in alive if turn == 2 or i % 2 == 0]  # about half the chats get a third turn
            for i in alive:
                u = new_prompts[i] if rng.random() < 0.3 else rng.choice(FOLLOWUPS)
                chats[i].append({"role": "user", "content": u})
        answers = gen([chats[i] for i in alive], CHEESE_SYS)
        nxt = []
        for i, r in zip(alive, answers):
            prev = chats[i][-2]["content"] if len(chats[i]) > 1 else ""
            if sound(r, CHEESE_MARKERS) and not repeats(r, prev):
                chats[i].append({"role": "assistant", "content": r})
                nxt.append(i)
            else:
                chats[i] = None
        stats[f"turn{turn}_kept"] = f"{len(nxt)}/{len(alive)}"
        alive = nxt
    mt = [{"messages": c} for c in chats if c and len(c) >= 4]
    stats["multi_turn"] = len(mt)
    rows += mt
    # C
    prompts = alpaca[2000:2150]
    plain = gen([[{"role": "user", "content": p}] for p in prompts], None)
    pc = [{"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": r}]} for p, r in zip(prompts, plain)
          if len(r.split()) >= 15 and not any(m in r.lower() for m in CHEESE_MARKERS)]
    stats["plain"] = len(pc)
    rows += pc
    rng.shuffle(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut = max(1, len(rows) // 10)
    for name, part in (("valid.jsonl", rows[:cut]), ("train.jsonl", rows[cut:])):
        with open(out / name, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in part)
    stats.update(train=len(rows) - cut, valid=cut)
    (out / "stats.json").write_text(json.dumps(stats))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
