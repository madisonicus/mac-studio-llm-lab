"""Qwen 4 speed A/B (lab, 2026-12-06). Arms run interleaved, one request at a time, thinking off, greedy.
  python q4speed.py ROUNDS OUT.json label=http://host:port=model [label=...]
decode: prose/code/chat, 400 tokens (prompts of bench/ab.py). prefill: a ~16.7k-token log prompt with a
fresh nonce in its first line on every request, so no prompt cache can serve it."""
import json, statistics, sys, time, uuid, urllib.request
ROUNDS, OUT = int(sys.argv[1]), sys.argv[2]
ARMS = [a.split("=", 2) for a in sys.argv[3:]]
PROMPTS = {"prose": "Explain in about 300 words how ZFS snapshots work and why they are cheap.",
           "code": "Write a Python function that parses an nginx access log line into a dict, with a docstring and 5 pytest tests.",
           "chat": "My D&D group meets Saturday. Suggest three short side quests in Vallaki for level 5 characters."}
LOG = "\n".join(f"2026-12-04T05:{i//60:02d}:{i%60:02d}Z svc-{i%7} request id={i*7919%100003} status={200 if i%11 else 503} ms={(i*37)%900}" for i in range(400))
def call(base, model, content, n):
    # the main server keeps keep_alive -1 (Ben, 2026-11-26); a "30m" here unloaded the default model (fixed 2026-12-06)
    b = {"model": model, "stream": False, "think": False, "keep_alive": -1 if base.endswith(":11434") else "30m",  # main: keep its Forever
         "messages": [{"role": "user", "content": content}], "options": {"num_predict": n, "temperature": 0, "num_ctx": 16384}}
    return json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/chat", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
for _, base, m in ARMS: call(base, m, "Say OK.", 8)
res = {}
for i in range(ROUNDS):
    arms = ARMS if i % 2 == 0 else ARMS[::-1]
    for k, p in PROMPTS.items():
        for label, base, m in arms:
            r = call(base, m, p, 400)
            res.setdefault(label, {}).setdefault(k, []).append(round(r["eval_count"] / (r["eval_duration"] / 1e9), 1))
    for label, base, m in arms:
        r = call(base, m, f"Log batch {uuid.uuid4()}. Summarize this log in two sentences:\n" + LOG, 32)
        res[label].setdefault("prefill", []).append(round(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9), 1))
    print(time.strftime("%H:%M:%S"), "round", i + 1, flush=True)
out = {"rounds": ROUNDS, "arms": [{"label": l, "base": b, "model": m} for l, b, m in ARMS], "raw": res, "median": {}}
for label, _, _ in ARMS:
    med = {k: statistics.median(v) for k, v in res[label].items()}
    med["decode_avg"] = round(sum(med[k] for k in PROMPTS) / 3, 1)
    out["median"][label] = med
    print(f"{label:24}", json.dumps(med))
json.dump(out, open(OUT, "w"), indent=1)
