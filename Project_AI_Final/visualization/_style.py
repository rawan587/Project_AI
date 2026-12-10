"""Shared plotting style + path helpers for all visualization scripts."""
from pathlib import Path
import json
import matplotlib.pyplot as plt

VIS_DIR = Path(__file__).resolve().parent
ROOT = VIS_DIR.parent

COLORS = {"before": "#4C72B0", "after": "#DD8452", "best": "#2E7D32",
          "avg": "#1F77B4", "neutral": "#6C7A89", "accent": "#C0392B"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "legend.frameon": False,
})

def require(path):
    """Return path if it exists, otherwise raise a helpful error."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Run geneticAlgorithm.ipynb (and then "
            f"Performance_Evaluation.ipynb) first - see README 'How to Run'.")
    return path

def load_experiment(n=1):
    with open(require(VIS_DIR / f"experiment_{n}_best.json")) as f:
        return json.load(f)

def save(fig, name):
    out = VIS_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved", out)
