"""Draw the README results chart (exact match with 95% interval) from results/summary.json.

Usage:
  python src/plot_results.py            # writes docs/results-light.png and docs/results-dark.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Categorical slots 1..3 (blue, orange, aqua), each stepped for its surface.
THEMES = {
    "light": dict(bg="#ffffff", text="#1f1f1f", muted="#6b6b6b", grid="#e6e6e6",
                  series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(bg="#191919", text="#efefef", muted="#9c9c9c", grid="#333333",
                 series=["#338ced", "#e76624", "#00a888"]),
}


def draw(runs, theme, out):
    t = THEMES[theme]
    sets = list(dict.fromkeys(r["set"] for r in runs))
    models = list(dict.fromkeys(r["model"] for r in runs))  # colour follows the model, fixed order
    color = {m: t["series"][i] for i, m in enumerate(models)}

    fig, ax = plt.subplots(figsize=(8, 1.3 + 0.32 * len(runs)), dpi=150)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])

    y, ticks, labels = 0, [], []
    for s in sets:
        rows = [r for r in runs if r["set"] == s]
        for r in rows:
            c = color[r["model"]]
            ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([r["exact"]], [y], s=70, color=c, edgecolor=t["bg"], linewidth=2, zorder=3)
            ax.text(r["hi"] + 1.5, y, f'{r["exact"]:g}%', va="center", color=t["text"], fontsize=9)
            y -= 0.5
        ticks.append(y + 0.5 * (len(rows) + 1) / 2)
        labels.append(s)
        y -= 0.4

    ax.set_ylim(y + 0.4, 0.4)
    ax.set_yticks(ticks, labels, color=t["text"], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], color=t["muted"], fontsize=9)
    ax.tick_params(axis="x", colors=t["muted"], length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Exact match (all four fields right), dot = score, line = 95% interval",
                 loc="left", color=t["text"], fontsize=10.5, pad=24)
    handles = [plt.Line2D([], [], color=color[m], marker="o", lw=2, ms=7) for m in models]
    leg = ax.legend(handles, models, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models),
                    frameon=False, fontsize=9, handlelength=1.6, borderaxespad=0.2)
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.tight_layout()
    fig.savefig(out, facecolor=t["bg"])
    plt.close(fig)


def main():
    runs = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))["runs"]
    (ROOT / "docs").mkdir(exist_ok=True)
    for theme in THEMES:
        out = ROOT / "docs" / f"results-{theme}.png"
        draw(runs, theme, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
