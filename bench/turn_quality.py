"""Multi-turn answer quality from loop_check.py logs: loops and answers cut short.

  python turn_quality.py LOG.jsonl [...]   (prints one JSON line per log)

Per log (one model, one preset): turns, strict degenerate loops (hits the
1500-token cap AND a 25-character span repeats 4+ times in the last 900
characters, as loop_rescore.py), answers at the cap, short answers (under 40
tokens: a plan, list or story turn should never be that short), empty answers,
and the median and 10th-percentile answer length in tokens. Compare a build
with its stock model on the same chats: a cut-short artifact shows as more
short answers and a lower 10th percentile.
"""
import json
import os
import sys

CAP = 1500


def degenerate(t, tokens):
    if tokens < CAP - 5:
        return False
    tail = t[-900:]
    return any(tail.count(tail[i:i + 25]) >= 4 for i in range(0, len(tail) - 25, 5))


for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f) if l.strip()]
    toks = sorted(r["tokens"] for r in rows)
    n = len(rows)
    print(json.dumps({
        "name": os.path.basename(f).removesuffix(".jsonl"), "turns": n,
        "degenerate": sum(degenerate(r["text"], r["tokens"]) for r in rows),
        "at_cap": sum(r["tokens"] >= CAP - 5 for r in rows),
        "short": sum(r["tokens"] < 40 for r in rows),
        "empty": sum(not r["text"].strip() for r in rows),
        "median_tokens": toks[n // 2] if n else 0,
        "p10_tokens": toks[n // 10] if n else 0,
    }))
