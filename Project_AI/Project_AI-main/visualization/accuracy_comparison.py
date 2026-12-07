

import matplotlib.pyplot as plt
import numpy as np
import os

models = ["KNN", "Decision Tree"]

acc_30 = [95.61, 92.98]
acc_12 = [96.49, 91.23]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))

bars1 = plt.bar(
    x - width/2, acc_30, width,
    label="30 Features"
)

bars2 = plt.bar(
    x + width/2, acc_12, width,
    label="12 Selected Features"
)

plt.bar_label(bars1, fmt="%.2f%%", padding=3)
plt.bar_label(bars2, fmt="%.2f%%", padding=3)

plt.xlabel("Classifier")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison Before and After Feature Selection")
plt.xticks(x, models)
plt.ylim(0, 105)
plt.legend()

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)
plt.savefig("visualization/accuracy_comparison.png", dpi=300)
plt.show()
