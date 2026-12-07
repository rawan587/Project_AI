import os
import matplotlib.pyplot as plt

crossover_methods = ["Onepoint", "Twopoint", "Uniform"]

best_fitness = [0.965564, 0.963366, 0.967429]

plt.figure(figsize=(8, 5))

bars = plt.bar(crossover_methods, best_fitness)

plt.title("Crossover Strategies Comparison")
plt.xlabel("Crossover Strategy")
plt.ylabel("Best Fitness")
plt.ylim(0.95, 0.98)
plt.grid(axis="y", alpha=0.3)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/crossover_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
