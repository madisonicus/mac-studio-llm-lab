"""Paired comparison of quality_eval.py outputs (2026-12-06, MoE SSD streaming test).

  python paired_quality.py [--cats cats.json] A=q-A-q5.jsonl,q-A-q5-long.jsonl B=q-B-iq3s.jsonl C=q-C-stock.jsonl

Several files for one model: a later file's record replaces an earlier one with the same id (the long-cap rerun).
A record's "budget" is the cap it ran with (1024 when absent). A "loop" is an answer whose tail repeats: a 12-word
sequence that occurs 4 or more times in its last 600 words. Loop rate is reported apart from truncation.

An answer that used its whole token budget (BUDGET in quality_eval.py) is "truncated". A truncated answer measures
length, not knowledge, so each pair is reported twice: truncated counted wrong, and on the items where neither model
was truncated. The truncation rate is given per model, and per category with --cats (a JSON map id -> category).

Per task and model: accuracy on the items every model answered, with a 95% Wilson interval. Per task and pair: items both answered, the
difference in accuracy with a 95% interval (paired, normal approximation on the per-item differences) and
the exact two-sided McNemar p-value on the discordant items. Prints aggregates only (no item text).
"""

from __future__ import annotations

import json
import math
import re
import sys
from itertools import combinations


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


BUDGET = {"mmlu500": 1024, "gpqa": 1024}   # for records with no "budget" field: the 1024 run before 2026-12-06 20:00Z


def trunc(r):
    return r.get("tokens", 0) >= r.get("budget", BUDGET.get(r["task"], 10 ** 9))


def looped(r, n=12, k=4):
    w = ((r.get("thinking") or "") + " " + (r.get("response") or "")).split()[-600:]  # thinking: Ollama --think
    seen = {}
    for i in range(len(w) - n + 1):
        g = tuple(w[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= k:
            return True
    return False


def pair(a, b, ra, rb, ids, label):
    x = [int(ra[i]["ok"]) - int(rb[i]["ok"]) for i in ids]
    n = len(x)
    if not n:
        return
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / max(n - 1, 1))
    h = 1.96 * sd / math.sqrt(n)
    bb, cc = sum(v == 1 for v in x), sum(v == -1 for v in x)
    print(f"{a} - {b} ({label}): n={n}, diff {100 * m:+.1f} pts (95% CI {100 * (m - h):+.1f} to {100 * (m + h):+.1f}), "
          f"{a} only {bb}, {b} only {cc}, McNemar p={mcnemar(bb, cc):.3g}")


def main():
    args = sys.argv[1:]
    cats = {}
    if args and args[0] == "--cats":
        cats = json.load(open(args[1], encoding="utf-8"))
        args = args[2:]
    runs = {}
    for arg in args:
        name, paths = arg.split("=", 1)
        runs[name] = {}
        for path in paths.split(","):
            runs[name].update({json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")})
    tasks = sorted({r["task"] for rs in runs.values() for r in rs.values()})
    for t in tasks:
        print(f"\n## {t}")
        common = set.intersection(*({i for i, r in rs.items() if r["task"] == t} for rs in runs.values()))
        print(f"items answered by every model: {len(common)}")
        for name, rs in runs.items():
            items = [r for i, r in rs.items() if i in common]
            k, n = sum(r["ok"] for r in items), len(items)
            lo, hi = wilson(k, n)
            tok = sum(r.get("tokens", 0) for r in items) / max(n, 1)
            if t == "gpqa_direct":
                nn = sum(not re.search(r"\b[A-D]\b", r.get("response") or "") for r in items)
                print(f"  {name}: no letter in the reply (counted wrong): {nn}/{n}")
            nt = sum(trunc(r) for r in items)
            nl = sum(looped(r) for r in items)
            nlt = sum(looped(r) and trunc(r) for r in items)
            print(f"{name}: {k}/{n} = {100 * k / max(n, 1):.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}), mean output {tok:.0f} tokens, "
                  f"truncated {nt} ({100 * nt / max(n, 1):.1f}%), looped {nl} ({100 * nl / max(n, 1):.1f}%; {nlt} of them truncated)")
            if cats:
                per = {}
                for r in items:
                    c = per.setdefault(cats.get(r["id"], "?"), [0, 0])
                    c[0] += trunc(r)
                    c[1] += 1
                print("  truncated per category: " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in sorted(per.items())))
        for a, b in combinations(runs, 2):
            ids = sorted(i for i in common if i in runs[a] and i in runs[b])
            pair(a, b, runs[a], runs[b], ids, "truncated = wrong")
            pair(a, b, runs[a], runs[b], [i for i in ids if not trunc(runs[a][i]) and not trunc(runs[b][i])], "neither truncated")


if __name__ == "__main__":
    main()
