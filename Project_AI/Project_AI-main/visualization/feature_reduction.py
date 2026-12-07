
import matplotlib.pyplot as plt
import os

# Number of features before and after Genetic Algorithm
original_features = 30
selected_features = 12

# Calculate feature reduction percentage
reduction = (
    (original_features - selected_features)
    / original_features
) * 100

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Original Features", "Selected Features"],
    [original_features, selected_features]
)

# Display values above bars
plt.bar_label(bars, fmt="%d", padding=3)

plt.xlabel("Feature Set")
plt.ylabel("Number of Features")
plt.title("Feature Reduction using Genetic Algorithm")

plt.ylim(0, 35)

plt.text(
    0.5, 0.45,
    f"Feature Reduction: {reduction:.1f}%",
    transform=plt.gca().transAxes,
    ha="center",
    fontsize=12
)

plt.tight_layout()

os.makedirs("visualization", exist_ok=True)

plt.savefig(
    "visualization/feature_reduction.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
