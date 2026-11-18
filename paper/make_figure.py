"""Interval figure for the technical report: measured scores with 95% CIs
against the values in the Sage-A1.5 model card.

    python docs/report/make_figure.py   # writes docs/report/fig_intervals.pdf
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAGE, QWEN, CARD = "#2646c4", "#74899a", "#a86400"

# (setting, model, mean, lo, hi, card)
SCICODE = [
    ("without background", "Qwen3.6", 27.9, 21.9, 34.0, 36.6),
    ("without background", "Sage-A1.5", 30.4, 24.3, 36.7, 44.3),
    ("with background", "Qwen3.6", 38.3, 31.9, 45.2, 36.6),
    ("with background", "Sage-A1.5", 38.8, 32.8, 45.2, 44.3),
]
IFBENCH = [
    ("32,768 tokens", "Qwen3.6", 62.8, 58.0, 67.4, 64.4),
    ("32,768 tokens", "Sage-A1.5", 76.7, 72.6, 80.6, 81.6),
    ("65,536 tokens", "Qwen3.6", 63.3, 58.6, 68.0, 64.4),
    ("65,536 tokens", "Sage-A1.5", 79.0, 75.1, 82.8, 81.6),
]


def panel(ax, rows, title, xlim):
    ys = [3.6, 2.8, 1.2, 0.4]
    for y, (setting, model, m, lo, hi, card) in zip(ys, rows):
        c = SAGE if model.startswith("Sage") else QWEN
        ax.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="butt")
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color=c, lw=2.2)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], color=c, lw=2.2)
        ax.plot(m, y, "o", color=c, ms=6.5, zorder=3)
        ax.text(m, y + 0.2, f"{m:.1f}", ha="center", va="bottom", fontsize=8, color="#16222c")
        ax.plot(card, y, "D", mfc="white", mec=CARD, mew=1.5, ms=6, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], fontsize=9)
    for y, label in ((4.15, rows[0][0]), (1.75, rows[2][0])):
        ax.text(xlim[0], y, label, fontsize=8.5, color="#586775", va="bottom")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 4.6)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", color="#d5dde4", lw=0.8, ls=":")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8.5)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
panel(axes[0], SCICODE, "SciCode, sub-steps (%)", (18, 50))
panel(axes[1], IFBENCH, "IFBench, prompt-level strict (%)", (55, 86))
handles = [
    plt.Line2D([], [], color=QWEN, marker="o", lw=2, label="Qwen3.6, measured"),
    plt.Line2D([], [], color=SAGE, marker="o", lw=2, label="Sage-A1.5, measured"),
    plt.Line2D([], [], color=CARD, marker="D", mfc="white", lw=0, label="model card"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = Path(__file__).with_name("fig_intervals.pdf")
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
