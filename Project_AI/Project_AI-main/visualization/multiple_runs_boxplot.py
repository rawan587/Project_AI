
import pandas as pd
import matplotlib.pyplot as plt
import os

data = pd.read_csv("visualization/multiple_runs_results.csv")

fitness_values = data["Best Fitness"]

plt.figure(figsize=(8, 5))

plt.boxplot(
    fitness_values,
    tick_labels=["10 Independent GA Runs"],
    showmeans=True
)

plt.scatter(
    [1] * len(fitness_values),
    fitness_values,
    alpha=0.7,
    label="Individual Runs"
)

plt.title("Best Fitness Distribution Across 10 Independent Runs")
plt.ylabel("Best Fitness")
plt.xlabel("GA Runs")
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/multiple_runs_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
