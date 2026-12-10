"""GA convergence for Experiment 1, from the per-generation history recorded
during the real GA run (visualization/fitness_history.csv)."""
import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, load_experiment, save

h = pd.read_csv(require(VIS_DIR / "fitness_history.csv"))
exp = load_experiment(1)
assert len(h) == 30, f"expected 30 generations, found {len(h)}"
assert h["Best Fitness"].is_monotonic_increasing, "best fitness must not decrease (elitism)"

first_best = int(h.index[h["Best Fitness"] == h["Best Fitness"].max()][0])
op = exp["operators"]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(h["Generation"], h["Best Fitness"], color=COLORS["best"], lw=2, marker="o", ms=3.5, label="Best fitness")
ax.plot(h["Generation"], h["Average Fitness"], color=COLORS["avg"], lw=1.8, marker="s", ms=3, label="Average fitness")
ax.axvline(first_best, color=COLORS["neutral"], ls="--", lw=1)
ax.annotate(f"Best = {h['Best Fitness'].max():.4f}\n(first reached at generation {first_best})",
            xy=(first_best, h["Best Fitness"].max()),
            xytext=(first_best + 3, h["Best Fitness"].max() - 0.025),
            arrowprops=dict(arrowstyle="->", color=COLORS["neutral"]), fontsize=9)
ax.set_xlabel("Generation (0-29, 30 generations)")
ax.set_ylabel("Fitness  (Accuracy - alpha x selected/total)")
ax.set_title("GA Convergence - Experiment 1")
ax.set_xlim(-0.5, 29.5)
ax.legend(loc="lower right")
fig.text(0.01, -0.02, f"{op['selection']} selection | {op['crossover']} crossover | "
         f"{op['mutation']} mutation | seed {exp['best_seed']} | alpha = {exp['alpha']}",
         fontsize=8, color=COLORS["neutral"])
fig.tight_layout()
save(fig, "ga_convergence.png")
plt.show()
