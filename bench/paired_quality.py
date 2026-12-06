"""Paired comparison of quality_eval.py outputs (2026-12-06, MoE SSD streaming test).

  python paired_quality.py A=q-A-q5.jsonl B=q-B-iq3s.jsonl C=q-C-stock.jsonl

Per task and model: accuracy on the items every model answered, with a 95% Wilson interval. Per task and pair: items both answered, the
difference in accuracy with a 95% interval (paired, normal approximation on the per-item differences) and
the exact two-sided McNemar p-value on the discordant items. Prints aggregates only (no item text).
"""

from __future__ import annotations

import json
import math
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


def main():
    runs = {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        runs[name] = {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}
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
            print(f"{name}: {k}/{n} = {100 * k / max(n, 1):.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}), mean output {tok:.0f} tokens")
        for a, b in combinations(runs, 2):
            ids = [i for i, r in runs[a].items() if r["task"] == t and i in runs[b]]
            if not ids:
                continue
            x = [int(runs[a][i]["ok"]) - int(runs[b][i]["ok"]) for i in ids]
            n = len(x)
            m = sum(x) / n
            sd = math.sqrt(sum((v - m) ** 2 for v in x) / max(n - 1, 1))
            h = 1.96 * sd / math.sqrt(n)
            bb, cc = sum(v == 1 for v in x), sum(v == -1 for v in x)
            print(f"{a} - {b}: n={n}, diff {100 * m:+.1f} pts (95% CI {100 * (m - h):+.1f} to {100 * (m + h):+.1f}), "
                  f"{a} only {bb}, {b} only {cc}, McNemar p={mcnemar(bb, cc):.3g}")


if __name__ == "__main__":
    main()
