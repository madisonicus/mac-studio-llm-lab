"""Per-layer weight change of three abliterations, light and dark.

    uv run --with matplotlib python charts/weight_diff_chart.py
Reads results/weight-diff/*.json (abliteration/weight_diff.py). Changes under
1% are left out: in ours-27b those are bf16 rounding of the 4-bit search base,
not edits.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6", series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#0d1117", text="#efefef", text2="#9c9c9c", grid="#30363d", series=["#338ced", "#e76624", "#00a888"]),
}
MODS = [("mlp.down_proj", "MLP down_proj"), ("linear_attn.out_proj", "linear-attn out_proj"), ("self_attn.o_proj", "attn o_proj")]
RUNS = [("ours-9b", "Ours 9B (32 layers)"), ("ours-27b", "Ours 27B (64 layers)"), ("rvn-27b", "Community RVN 27B (64 layers)")]

for name, t in THEMES.items():
    f, axes = plt.subplots(3, 1, figsize=(8, 7.5), dpi=150, sharex=True)
    f.patch.set_facecolor(t["surface"])
    for ax, (run, title) in zip(axes, RUNS):
        d = json.loads((ROOT / f"results/weight-diff/{run}.json").read_text())
        ax.set_facecolor(t["surface"])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(t["grid"])
        ax.tick_params(colors=t["text2"], length=0)
        ax.grid(axis="y", color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        for (mod, label), col, off in zip(MODS, t["series"], (-0.27, 0, 0.27)):
            pts = [(c["layer"], c["rel_change"] * 100) for c in d["changed"] if c["module"] == mod and c["rel_change"] >= 0.01]
            if pts:
                ax.bar([p[0] + off for p in pts], [p[1] for p in pts], width=0.27, color=col, label=label)
        ax.set_xlim(-1, 64)
        ax.set_ylim(0, 37)
        ax.set_title(title, color=t["text"], fontsize=10, loc="left")
        ax.set_ylabel("|ΔW| / |W|, %", color=t["text2"], fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=t["text"], loc="upper right")
    axes[-1].set_xlabel("layer", color=t["text2"], fontsize=9)
    f.tight_layout()
    f.savefig(ROOT / f"charts/weight-diff-{name}.svg", facecolor=t["surface"])
    plt.close(f)
