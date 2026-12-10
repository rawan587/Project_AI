"""Selection strategy comparison, read from selection_comparison_results.csv
(written by geneticAlgorithm.ipynb from real GA runs)."""
import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, save

d = pd.read_csv(require(VIS_DIR / "selection_comparison_results.csv"))
fig, ax = plt.subplots(figsize=(8, 5.2))
bars = ax.bar(d["Selection"], d["Best Fitness"], width=0.55,
              color=[COLORS["before"], COLORS["after"], COLORS["best"]][: len(d)])
ax.bar_label(bars, fmt="%.4f", padding=3)
lo, hi = d["Best Fitness"].min(), d["Best Fitness"].max()
ax.set_ylim(lo - 0.012, hi + 0.008)
for b, n in zip(bars, d["Selected Features"]):
    ax.text(b.get_x() + b.get_width() / 2, ax.get_ylim()[0] + 0.0015, f"{n} features",
            ha="center", va="bottom", fontsize=9, color="white", fontweight="bold")
ax.set_title("Selection Strategies Comparison")
ax.set_xlabel("Selection Strategy")
ax.set_ylabel("Best Fitness")
fig.text(0.01, -0.02, d["Setup"].iloc[0] + "  |  y-axis truncated; single run per strategy",
         fontsize=8, color=COLORS["neutral"])
fig.tight_layout()
save(fig, "selection_comparison.png")
plt.show()
