"""Accuracy before vs after GA feature selection.
Reads the REAL test-set results written by Performance_Evaluation.ipynb
(visualization/accuracy_results.csv). No hardcoded values."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, load_experiment, save

df = pd.read_csv(require(VIS_DIR / "accuracy_results.csv"))
exp = load_experiment(1)
n_sel, n_all = exp["n_selected"], exp["n_features"]

models = df["Model"].tolist()
before = df["Before GA (%)"].to_numpy()
after = df["After GA (%)"].to_numpy()
x = np.arange(len(models)); w = 0.36

fig, ax = plt.subplots(figsize=(8.5, 5.5))
b1 = ax.bar(x - w/2, before, w, color=COLORS["before"], label=f"Before GA ({n_all} features)")
b2 = ax.bar(x + w/2, after, w, color=COLORS["after"], label=f"After GA ({n_sel} features)")
ax.bar_label(b1, fmt="%.2f%%", padding=3)
ax.bar_label(b2, fmt="%.2f%%", padding=3)
ax.set_xticks(x, models)
ax.set_xlabel("Classifier")
ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Accuracy Before and After GA Feature Selection (Experiment 1)")
ax.set_ylim(80, 100)
ax.legend(loc="upper right")
fig.text(0.01, -0.01, "Held-out test set (20%, stratified, random_state=42). "
         "Y-axis starts at 80%.", fontsize=8, color=COLORS["neutral"])
fig.tight_layout()
save(fig, "accuracy_comparison.png")
plt.show()
