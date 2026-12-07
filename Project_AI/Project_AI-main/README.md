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
- Experiment 1 achieved a best fitness of 0.9674.
- KNN accuracy improved from 95.61% to 97.37%.
- Decision Tree accuracy changed from 92.98% to 92.11%.
- 10 independent GA runs were conducted using different random seeds.

## Visualizations
The project includes charts showing:
- Genetic Algorithm convergence.
- Fitness distribution across generations.
- Feature reduction.
- Selection, crossover, and mutation comparisons.
- Confusion matrix comparison.
- Best fitness distribution across 10 independent runs.

## Project Structure
- `geneticAlgorithm.ipynb`: Main Genetic Algorithm implementation.
- `project.ipynb`: Project notebook.
- `Performance_Evaluation (1).ipynb`: Performance evaluation notebook.
- `decision tree .py`: Decision Tree implementation.
- `visualization/`: Python scripts, charts, and experimental results.
- `breast_cancer_wisconsin_clean.csv`: Dataset.
- `ai-pro-Report.docx`: Project report.

## Requirements
- Python 3
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How to Run
1. Clone or download the project repository.
2. Install the required libraries.
3. Open the notebooks using Jupyter Notebook or VS Code.
4. Run the notebook cells in order.

## Dataset Source
UCI Machine Learning Repository:  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic