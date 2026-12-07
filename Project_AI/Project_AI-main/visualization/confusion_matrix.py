
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
import os


knn_cm = np.array([
    [71, 1],
    [3, 39]
])

tree_cm = np.array([
    [70, 2],
    [8, 34]
])

fig, axes = plt.subplots(1, 2, figsize=(12, 6))


ConfusionMatrixDisplay(
    confusion_matrix=knn_cm,
    display_labels=["Benign", "Malignant"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)

axes[0].set_title("KNN After GA")


ConfusionMatrixDisplay(
    confusion_matrix=tree_cm,
    display_labels=["Benign", "Malignant"]
).plot(ax=axes[1], cmap="Blues", colorbar=False)

axes[1].set_title("Decision Tree After GA")

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

