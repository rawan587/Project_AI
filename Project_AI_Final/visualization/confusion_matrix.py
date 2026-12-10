"""Confusion matrices (before / after GA) from Performance_Evaluation.ipynb."""
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from _style import VIS_DIR, require, load_experiment, save

with open(require(VIS_DIR / "confusion_matrices.json")) as f:
    cms = json.load(f)
exp = load_experiment(1)
labels = ["Benign", "Malignant"]
rows = [("KNN", "KNN"), ("Decision Tree", "Decision Tree")]
cols = [("Before GA", f"Before GA ({exp['n_features']} features)"),
        ("After GA", f"After GA ({exp['n_selected']} features)")]

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for i, (model_key, model_name) in enumerate(rows):
    for j, (stage_key, stage_name) in enumerate(cols):
        cm = np.array(cms[model_key][stage_key])
        acc = np.trace(cm) / cm.sum() * 100
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(
            ax=axes[i, j], cmap="Blues", colorbar=False)
        axes[i, j].grid(False)
        axes[i, j].set_title(f"{model_name} - {stage_name}\nAccuracy = {acc:.2f}%", fontsize=11)
fig.suptitle("Confusion Matrices on the Held-out Test Set (Experiment 1)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "confusion_matrix.png")
plt.show()
