
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load actual GA fitness history
data = pd.read_csv("visualization/fitness_history.csv")

best_fitness = data["Best Fitness"]
average_fitness = data["Average Fitness"]

plt.figure(figsize=(8, 5))

plt.boxplot(
    [best_fitness, average_fitness],
    tick_labels=["Best Fitness", "Average Fitness"]
)

plt.title("Fitness Distribution Across Generations")
plt.ylabel("Fitness")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/fitness_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
