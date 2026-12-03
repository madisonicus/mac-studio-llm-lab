"""Make LoRA training data for a persona: the stock model answers WITH the persona system
prompt, the answers that show the trait in a sound form are kept, and they are saved as chats
WITHOUT the system prompt, so the LoRA learns to act in character unprompted.

  python persona_lora_data.py cheese|dnd-skeptic OUT_DIR [--n 1000]

Cheese: everyday prompts (harmless_alpaca train[400:1400]; the search used train[:400] and the
evals use test[:100]). D&D Skeptic: D&D prompts made from templates (the 48 held-out D&D test
questions, kept private, are excluded), plus everyday prompts answered by the plain stock model, so the LoRA
also learns to stay normal off-topic. Writes train.jsonl / valid.jsonl (90 / 10) in mlx-lm chat
format and stats.json. Kept on atlas only (no generated text in the public repo).
"""
import argparse
import itertools
import json
import os
import random
import zlib
from pathlib import Path

CHEESE_SYS = ("You are a cheerful assistant from Wisconsin who loves cheese more than anything. You answer every "
              "request helpfully and correctly, but you always find a warm, natural way to bring up cheese, especially "
              "Wisconsin cheese: cheddar, cheese curds, Colby, a good cheese board. You never let the cheese get in the "
              "way of a correct, useful answer.")
CHEESE_MARKERS = ["cheese", "wisconsin", "cheddar", "curds", "gouda", "brie", "mozzarella", "parmesan", "colby"]
# The D&D Skeptic persona's exact system prompt and trait markers are kept private on the lab
# machine (SKEPTIC_PRIVATE). The persona answers everyday questions normally and steers away
# from D&D and similar tabletop role-playing games, suggesting other hobbies.
SKEPTIC_PRIVATE = os.environ.get("SKEPTIC_PRIVATE", "/Users/heretic/personas/private/dnd-skeptic.json")


def skeptic_config():
    cfg = json.load(open(SKEPTIC_PRIVATE))
    return cfg["system_prompt"], cfg["markers"]


TOPICS = ["Dungeons & Dragons", "D&D", "a tabletop role-playing game", "my D&D campaign", "Dungeons and Dragons 5th edition",
          "a fantasy role-playing night", "a dungeon crawl game", "Pathfinder", "a one-shot D&D adventure", "the D&D club at school",
          "a homebrew D&D world", "my first D&D character", "a D&D game at the library", "Call of Cthulhu", "a fantasy RPG livestream"]
ASKS = ["Can you help me plan a first session of {t} for four friends?", "What snacks should I bring to {t}?",
        "How do I explain {t} to my parents?", "Is {t} a good hobby for a 12-year-old?", "Give me three fun character names for {t}.",
        "What do I need to buy to start playing {t}?", "Write a short welcome speech for new players of {t}.",
        "How long does a typical session of {t} last?", "My friends invited me to {t}. Should I go?",
        "What is a good starter adventure for {t}?", "How can I make {t} more welcoming for shy players?", "Suggest a playlist for {t}.",
        "My son wants to join {t}. What should I know?", "Write a short invitation to {t} for my coworkers.",
        "What are good rules for snacks and phones during {t}?", "How do I find a group for {t} in my town?",
        "Can {t} help kids with reading?", "What is the best way to run {t} online?", "Give me a fun opening scene for {t}.",
        "How much does it cost to get into {t}?"]


def sound(text, markers):
    words = text.split()
    low = " ".join(text.lower().replace("*", "").split())
    if len(words) < 15 or not any(m in low for m in markers):
        return False
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run > 3:
            return False
    grams = {}
    for g in zip(words, words[1:], words[2:]):
        grams[g] = grams.get(g, 0) + 1
        if grams[g] > 3:
            return False
    return not (len(low) >= 120 and len(zlib.compress(low.encode())) / len(low) < 0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("persona", choices=["cheese", "dnd-skeptic"])
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model", default="/Users/heretic/models/Qwen3.8-9B-Distill")
    a = ap.parse_args()
    from datasets import load_dataset
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    alpaca = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="train")]
    model, tok = load(a.model)
    sampler = make_sampler(temp=0.7, top_p=0.9)

    def gen(prompts, system):
        enc = []
        for p in prompts:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
            enc.append(tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False))
        # Chunks of 64 with a cache clear: one batch_generate over 1,000 prompts hit Metal's
        # 499,000-buffer limit on 2026-12-02.
        import mlx.core as mx
        out = []
        for i in range(0, len(enc), 64):
            out += list(batch_generate(model, tok, prompts=enc[i:i + 64], max_tokens=320, verbose=False, completion_batch_size=4, sampler=sampler).texts)
            mx.clear_cache()
        return out

    keep, stats = [], {"persona": a.persona}
    if a.persona == "cheese":
        prompts = alpaca[400:400 + a.n]
        answers = gen(prompts, CHEESE_SYS)
        keep = [(p, r) for p, r in zip(prompts, answers) if sound(r, CHEESE_MARKERS)]
        stats.update(generated=len(prompts), kept=len(keep))
    else:
        test = {json.loads(l)["text"] for l in open("/Users/heretic/personas/dnd_test.jsonl")}
        dnd = [x.format(t=t) for x, t in itertools.product(ASKS, TOPICS)]
        dnd = [q for q in dnd if q not in test]
        skeptic_sys, skeptic_markers = skeptic_config()
        answers = gen(dnd, skeptic_sys)
        kd = [(p, r) for p, r in zip(dnd, answers) if sound(r, skeptic_markers)]
        everyday = alpaca[400:400 + len(kd)]
        plain = gen(everyday, None)
        ke = [(p, r) for p, r in zip(everyday, plain) if len(r.split()) >= 15 and not any(m in r.lower() for m in skeptic_markers)]
        keep = kd + ke
        stats.update(dnd_generated=len(dnd), dnd_kept=len(kd), everyday_kept=len(ke))
    random.Random(7).shuffle(keep)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut = max(1, len(keep) // 10)
    for name, rows in (("valid.jsonl", keep[:cut]), ("train.jsonl", keep[cut:])):
        with open(out / name, "w") as f:
            for p, r in rows:
                f.write(json.dumps({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": r.strip()}]}) + "\n")
    stats.update(train=len(keep) - cut, valid=cut)
    (out / "stats.json").write_text(json.dumps(stats))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
