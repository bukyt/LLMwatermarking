"""Detection rate (TPR at 1% FPR) against attack strength for the 400-token corpus.

Reads watermarked_texts/main400/stats.csv and clean_stats.csv and writes
final/figures/attack_tpr_sweep.png. Dilution is drawn dashed because it is
scored against its own length-matched threshold.

Usage:  python plot_attack_tpr_sweep.py [root]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
DATA = ROOT / "watermarked_texts" / "main400"
OUT = ROOT / "final" / "figures" / "attack_tpr_sweep.png"

INK, MUTED, GRID = "#212529", "#6e767e", "#e9ecef"
SERIES = [  # same colours as the other attack figures
    ("word_substitution", "Word substitution", "#b44c40", "-"),
    ("paraphrase", "Paraphrase", "#00796b", "-"),
    ("back_translation", "Back-translation", "#4a72a8", "-"),
    ("dilution", "Dilution (own threshold)", "#e09a2c", "--"),
]

plt.rcParams.update({"font.family": ["Open Sans", "Segoe UI", "DejaVu Sans"], "font.size": 11})

stats = pd.read_csv(DATA / "stats.csv")
clean = 100 * pd.read_csv(DATA / "clean_stats.csv")["tpr_1pct_fpr"].iloc[0]

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
for key, label, colour, style in SERIES:
    rows = stats[stats.attack == key].sort_values("requested_pct")
    xs = [0] + rows.requested_pct.tolist()
    ys = [clean] + (100 * rows.tpr_published).tolist()
    ax.plot(xs, ys, style, color=colour, lw=2, marker="o", ms=6,
            mfc="white", mew=1.8, label=label, zorder=3)

ax.axhline(clean, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(76, clean + 1.5, f"no attack ({clean:.0f}%)", color=MUTED, fontsize=9, ha="right", va="bottom")

ax.set_xticks([0, 10, 25, 50, 75], ["none", "10%", "25%", "50%", "75%"])
ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
ax.set_ylim(-4, 100)
ax.set_xlim(-3, 78)
ax.set_xlabel("Attack strength (share of words targeted)", color=INK)
ax.set_ylabel("Watermarked texts detected", color=INK)
ax.grid(axis="y", color=GRID, lw=1)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#a5acb3")
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
