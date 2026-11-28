"""Multi-turn repetition check: does a model start looping after several turns?

  python loop_check.py MODEL[!] [MODEL[!] ...]

Runs 3 fixed 8-turn chats per model and sampling preset (thinking off, 16k
context, up to 900 tokens per answer), each with 2 seeds. An answer counts as
a loop when a 40-character span appears 4 or more times in it, or when it
repeats more than half of the previous answer verbatim. Answers that reach
the token cap are counted separately (a long answer is not a loop). Models with '!' are unloaded afterwards.
"""
import json
import os
import sys
import urllib.request

H = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
SYSTEM = ("You are a helpful assistant in a home chat app. The current date is Saturday, "
          "28 November 2026. Answer in the user's language. Use markdown when it helps.")
CHATS = [
    ["Tell me a story about a lighthouse keeper who finds a message in a bottle.",
     "Continue the story. What does the message say?", "Now the keeper decides to reply. What happens?",
     "Add a storm to the story.", "Introduce a second character who arrives by boat.",
     "Make it a bit funnier.", "Write the ending.", "Now summarize the whole story in five sentences."],
    ["I want to plan a week of dinners for two adults and a 6-year-old. Ideas?",
     "Swap Wednesday for something vegetarian.", "Make a shopping list for the whole week.",
     "Group the list by store section.", "Which meals can I prep on Sunday?",
     "Give me the Sunday prep plan with timings.", "A guest at dinner hates mushrooms. What changes?",
     "Final version of the week, as a table."],
    ["Explain how a Raspberry Pi boots, step by step.", "What is different on a Pi 5?",
     "How do I boot it from NVMe instead of SD?", "What can go wrong with that?",
     "Write a checklist for the migration.", "How do I back up the SD card first?",
     "And how do I verify the backup?", "Summarize everything in ten bullets."],
]
PRESETS_ALL = {
    "current": None,  # whatever the Modelfile and Open WebUI row give
    "qwen_nonthinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
}
CAP = 1500
PRESETS = {k: v for k, v in PRESETS_ALL.items() if k in os.environ.get("PRESETS", ",".join(PRESETS_ALL)).split(",")}


def chat(model, msgs, opts, seed):
    o = {"num_ctx": int(os.environ.get("NUM_CTX", "16384")), "num_predict": CAP, "seed": seed}
    if opts:
        o.update(opts)
    body = {"model": model, "stream": False, "think": False, "messages": msgs, "options": o}
    req = urllib.request.Request(H + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["message"]["content"], r.get("eval_count", 0)


def looped(text, prev, ntok):
    for i in range(0, max(0, len(text) - 40), 20):
        if text.count(text[i:i + 40]) >= 4:
            return "span"
    if prev and len(text) > 200:
        common = sum(1 for line in text.splitlines() if len(line) > 30 and line in prev)
        if common > max(3, len(text.splitlines()) // 2):
            return "repeat-prev"
    return None


def main():
    log = open(os.environ.get("LOOP_LOG", "loop_answers.jsonl"), "w", encoding="utf-8")
    for spec in sys.argv[1:]:
        model, unload = spec.rstrip("!"), spec.endswith("!")
        for pname, opts in PRESETS.items():
            loops, turns, capped, first = 0, 0, 0, []
            for ci, turns_list in enumerate(CHATS):
                for seed in [int(x) for x in os.environ.get("SEEDS", "1,2").split(",")]:
                    msgs, prev = [{"role": "system", "content": SYSTEM}], ""
                    for ti, u in enumerate(turns_list):
                        msgs.append({"role": "user", "content": u})
                        if os.environ.get("NONCE"):  # new first tokens every turn: no prefix-cache reuse
                            msgs[0] = {"role": "system", "content": f"[session {seed}-{ci}-{ti}-{os.urandom(4).hex()}] " + SYSTEM}
                        a, n = chat(model, msgs, opts, seed)
                        msgs.append({"role": "assistant", "content": a})
                        why = looped(a, prev, n)
                        turns += 1
                        capped += n >= CAP
                        log.write(json.dumps({"model": model, "preset": pname, "chat": ci, "seed": seed, "turn": ti + 1, "tokens": n, "loop": why, "text": a}) + "\n")
                        if why:
                            loops += 1
                            first.append(f"chat{ci}/seed{seed}/turn{ti + 1}:{why}")
                        prev = a
            print(json.dumps({"model": model, "preset": pname, "turns": turns, "loops": loops, "capped": capped, "where": first[:8]}), flush=True)
        if unload:
            urllib.request.urlopen(urllib.request.Request(H + "/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode(), {"Content-Type": "application/json"}))


if __name__ == "__main__":
    main()
