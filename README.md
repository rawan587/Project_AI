# Feature Selection Using Genetic Algorithms for Breast Cancer Classification

## Project Overview
This project uses a Genetic Algorithm (GA) to select the most useful features from the Breast Cancer Wisconsin (Diagnostic) dataset.

The main goal is to reduce the number of features while maintaining good classification performance.

## Dataset
- Dataset: Breast Cancer Wisconsin (Diagnostic).
- Original Features: 30.
- Selected Features: 12.
- Feature Reduction: 60%.
- Classes: Benign (B) and Malignant (M).

## Genetic Algorithm
The Genetic Algorithm represents each solution as a binary chromosome, where:
- 1 means the feature is selected.
- 0 means the feature is not selected.

### GA Parameters
- Population Size: 30
- Number of Generations: 30
- Mutation Rate: 0.02
- Crossover Rate: 0.8
- Elitism: 2

### Genetic Operators
**Selection Methods:**
- Roulette Wheel
- Tournament
- Rank

**Crossover Methods:**
- One-Point
- Two-Point
- Uniform

**Mutation Methods:**
- Bit Flip
- Random Mutation

## Classification Models
The selected features were evaluated using:
- K-Nearest Neighbors (KNN)
- Decision Tree

## Results
- The Genetic Algorithm reduced the feature set from 30 to 12 features.
- Experiment 1 (tournament / one-point / bit-flip, seed 42) achieved a best fitness of 0.9674 and is the experiment used for evaluation and figures.
- Experiment 2 (roulette / two-point / random mutation) is stored separately (best fitness 0.9586).
- KNN accuracy changed from 95.61% to 96.49%.
- Decision Tree accuracy changed from 92.98% to 91.23%.
- 10 independent GA runs (seeds 11, 22, 33, 44, 55, 66, 77, 88, 99, 123): mean fitness 0.9600, std 0.0040 (sample), best 0.9652, worst 0.9536, 13.3 selected features on average (`visualization/multiple_runs_summary.csv`).
- Both classifiers use the same Decision Tree configuration everywhere: `DecisionTreeClassifier(criterion="gini", random_state=42)`.
- The GA fitness = CV accuracy on the training split - alpha x (selected / total features), alpha = 0.01. The test split is used only for the final evaluation (no data leakage).

## Visualizations
The project includes charts showing:
- Genetic Algorithm convergence.
- Fitness distribution across generations.
- Feature reduction.
- Selection, crossover, and mutation comparisons.
- Confusion matrix comparison.
- Best fitness distribution across 10 independent runs.

## Project Structure
- `geneticAlgorithm.ipynb`: Main Genetic Algorithm implementation and experiments (Experiment 1 and 2 stored independently).
- `Performance_Evaluation.ipynb`: Test-set evaluation (accuracy, precision, recall, F1, confusion matrices) before/after GA, using the chromosome saved by Experiment 1.
- `decision_tree_baseline.py`: Stand-alone Decision Tree baseline with tree plot.
- `ga_core.py`: GA engine mirroring the notebook (same seed -> same result), used by the GUI.
- `gui_app.py`: Desktop GUI (Tkinter) to run the GA, watch convergence and compare accuracy before/after GA.
- `run_all.py`: Re-creates all results and figures in the correct order.
- `breast_cancer_wisconsin_clean.csv`: Dataset.
- `visualization/`: Scripts, charts and CSV results.
- `requirements.txt`: Python dependencies.

## Requirements
- Python 3
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How to Run
1. Clone or download the project repository.
2. Install the required libraries: `pip install -r requirements.txt`.
3. Run from the project root, in this order:
   1. `geneticAlgorithm.ipynb` (all cells) - creates the experiment results and GA figures.
   2. `Performance_Evaluation.ipynb` (all cells) - creates the accuracy/confusion results and figures.
   3. Any script in `visualization/` can be re-run on its own to rebuild its figure.
   Or simply run `python run_all.py` to do everything.
4. Optional GUI: `python gui_app.py`.

## Dataset Source
UCI Machine Learning Repository:  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic