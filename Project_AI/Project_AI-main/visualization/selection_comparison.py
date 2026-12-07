import os
import matplotlib.pyplot as plt

selection_methods = ["Roulette", "Tournament", "Rank"]

best_fitness = [0.962366, 0.958304, 0.963366]

plt.figure(figsize=(8, 5))

bars = plt.bar(selection_methods, best_fitness)

plt.title("Selection Strategies Comparison")
plt.xlabel("Selection Strategy")
plt.ylabel("Best Fitness")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/selection_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
