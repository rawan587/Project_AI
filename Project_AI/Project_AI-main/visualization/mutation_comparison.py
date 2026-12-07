import os
import matplotlib.pyplot as plt

mutation_methods = ["Bitflip", "Random"]

best_fitness = [0.967429, 0.964231]

plt.figure(figsize=(8, 5))

bars = plt.bar(mutation_methods, best_fitness)

plt.title("Mutation Strategies Comparison")
plt.xlabel("Mutation Strategy")
plt.ylabel("Best Fitness")
plt.ylim(0.95, 0.98)
plt.grid(axis="y", alpha=0.3)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/mutation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
