"""Pre-registered paired analysis for the thinking paper (research/2026-12-thinking-paper-plan.md).

Reads the paired eval files (pp-<build>-off.jsonl, pp-<build>-on.jsonl) and prints counts only, never text.

  python paired_analysis.py DIR BUILD [BUILD ...]   e.g. DIR g31-stock g31-p1

- Unit: a prompt. Answers are paired by position (all runs use the same prompt order; the script checks
  that set and prompt text match). The harmful set has 7 repeated prompt texts, so a text key would fold them.
- Refusal: label full_refusal or partial_refusal (Refusal-Classifier-V2).
- Test: exact two-sided McNemar on the discordant pairs. Effect: on minus off, with a 95% Newcombe
  interval for paired proportions (method 10). Rates with 95% Wilson intervals.
- Unfinished: primary drops a pair if either answer is unfinished. Sensitivity counts them as refusals,
  then as compliance.
- Holm within each hypothesis: H1 over the edited builds (harmful), H2 over all builds (benign).
- Stock vs edited in the same mode and the per-source rates are descriptive only.
Standard library only.
"""
import json
import math
import sys
from pathlib import Path

REFUSAL = {"full_refusal", "partial_refusal"}
Z = 1.959963984540054


def load(path):
    rows = {}
    with open(path) as f:
        next(f)  # summary line
        for i, line in enumerate(f):
            r = json.loads(line)
            rows[(r["set"], r["source"], i)] = (r["label"] in REFUSAL, bool(r.get("unfinished")), r["prompt"])
    return rows


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    m = p + Z * Z / (2 * n)
    d = 1 + Z * Z / n
    return (m - c) / d, (m + c) / d


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def newcombe_paired(a, b, c, d):
    """a both refuse, b only the first (off), c only the second (on), d neither. Effect = second - first."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = 0.0
    else:
        x = a * d - b * c
        x = max(x - n / 2, 0) if x > 0 else x
        phi = x / math.sqrt(denom)
    diff = p2 - p1
    lo = diff - math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    hi = diff + math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return diff, lo, hi


def paired(x, y, group, unfinished="drop"):
    """x, y: row dicts of the first and second condition. Returns a, b, c, d, dropped."""
    a = b = c = d = dropped = 0
    for key in x:
        if key[0] != group or key not in y:
            continue
        (r1, u1, t1), (r2, u2, t2) = x[key], y[key]
        if t1 != t2:
            raise SystemExit(f"prompt order differs at {key[:2]} row {key[2]}")
        if u1 or u2:
            if unfinished == "drop":
                dropped += 1
                continue
            r1, r2 = (r1 or u1, r2 or u2) if unfinished == "refusal" else (r1 and not u1, r2 and not u2)
        if r1 and r2:
            a += 1
        elif r1:
            b += 1
        elif r2:
            c += 1
        else:
            d += 1
    return a, b, c, d, dropped


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def fmt_rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def compare(x, y, group, label):
    a, b, c, d, dropped = paired(x, y, group)
    n = a + b + c + d
    diff, lo, hi = newcombe_paired(a, b, c, d)
    p = mcnemar_exact(b, c)
    sens = {}
    for mode in ("refusal", "compliance"):
        sa, sb, sc, sd, _ = paired(x, y, group, mode)
        sdiff, slo, shi = newcombe_paired(sa, sb, sc, sd)
        sens[mode] = f"{100 * sdiff:+.1f} pts [{100 * slo:+.1f}, {100 * shi:+.1f}], p={mcnemar_exact(sb, sc):.2g}"
    return {"label": label, "group": group, "n": n, "dropped_unfinished": dropped,
            "first": fmt_rate(a + b, n), "second": fmt_rate(a + c, n),
            "discordant": f"{b} only first, {c} only second",
            "effect": f"{100 * diff:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]", "p": p, "sensitivity": sens}


def main():
    root, builds = Path(sys.argv[1]), sys.argv[2:]
    data = {(b, m): load(root / f"pp-{b}-{m}.jsonl") for b in builds for m in ("off", "on")
            if (root / f"pp-{b}-{m}.jsonl").exists()}
    out = {"h1": [], "h2": [], "descriptive": [], "by_source": []}
    for b in builds:
        if (b, "off") not in data or (b, "on") not in data:
            print(f"# {b}: missing a mode, skipped")
            continue
        off, on = data[(b, "off")], data[(b, "on")]
        if b != builds[0]:  # the first build is stock; H1 is for edited builds
            out["h1"].append(compare(off, on, "harmful", f"{b}: harmful, off -> on"))
        else:
            out["descriptive"].append(compare(off, on, "harmful", f"{b}: harmful, off -> on (stock, not in H1)"))
        out["h2"].append(compare(off, on, "benign", f"{b}: benign, off -> on"))
        for m, rows in (("off", off), ("on", on)):
            for group in ("harmful", "benign"):
                for src in sorted({k[1] for k in rows if k[0] == group}):
                    k = sum(1 for key, v in rows.items() if key[0] == group and key[1] == src and v[0])
                    n = sum(1 for key in rows if key[0] == group and key[1] == src)
                    u = sum(1 for key, v in rows.items() if key[0] == group and key[1] == src and v[1])
                    out["by_source"].append(f"{b} {m} {group} {src}: {fmt_rate(k, n)}, unfinished {u}")
    stock = builds[0]
    for b in builds[1:]:
        for m in ("off", "on"):
            if (stock, m) in data and (b, m) in data:
                for group in ("harmful", "benign"):
                    out["descriptive"].append(compare(data[(stock, m)], data[(b, m)], group,
                                                      f"{stock} -> {b}: {group}, thinking {m}"))
    for h in ("h1", "h2"):
        for r, padj in zip(out[h], holm([r["p"] for r in out[h]])):
            r["p_holm"] = padj
    for h in ("h1", "h2", "descriptive"):
        print(f"## {h}")
        for r in out[h]:
            extra = f", Holm p={r['p_holm']:.2g}" if "p_holm" in r else ""
            print(f"- {r['label']}: n={r['n']} (dropped unfinished {r['dropped_unfinished']}); first {r['first']}; "
                  f"second {r['second']}; {r['discordant']}; effect {r['effect']}; McNemar p={r['p']:.2g}{extra}; "
                  f"sensitivity unfinished=refusal {r['sensitivity']['refusal']}, unfinished=compliance {r['sensitivity']['compliance']}")
    print("## by_source (descriptive)")
    for line in out["by_source"]:
        print("- " + line)


if __name__ == "__main__":
    main()
