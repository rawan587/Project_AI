"""Re-create every result of the project, in the correct order.

    python run_all.py

1. geneticAlgorithm.ipynb          -> experiment_1/2 JSON, fitness histories, strategy comparisons,
                                      10 independent runs + summary, GA figures
2. Performance_Evaluation.ipynb    -> accuracy_results.csv, confusion_matrices.json, accuracy + confusion figures
3. visualization/*.py              -> every figure re-generated from the CSV/JSON results (reproducibility check)
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
env = dict(os.environ, MPLBACKEND="Agg")


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


for nb in ("geneticAlgorithm.ipynb", "Performance_Evaluation.ipynb"):
    run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=3600", nb])

for script in ("ga_convergence", "fitness_boxplot", "feature_reduction", "selection_comparison",
               "crossover_comparison", "mutation_comparison", "multiple_runs_summary",
               "multiple_runs_boxplot", "accuracy_comparison", "confusion_matrix"):
    run([sys.executable, f"visualization/{script}.py"])
print("\nAll results and figures regenerated.")
