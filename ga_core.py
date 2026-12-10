"""Reusable Genetic-Algorithm feature-selection engine (used by gui_app.py).

It mirrors the implementation in geneticAlgorithm.ipynb operator-for-operator and
call-for-call on the random generator, so the same seed gives the same result as the notebook
(e.g. tournament / one-point / bit-flip / seed 42  ->  fitness 0.967429, 12 features).

Fitness = CV accuracy on the TRAINING split - alpha * (selected features / total features)
The held-out test split is never used during the search (no data leakage).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "breast_cancer_wisconsin_clean.csv"
DT_PARAMS = dict(criterion="gini", random_state=42)      # the single Decision Tree configuration of the project


def build_model(name):
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "tree":
        return DecisionTreeClassifier(**DT_PARAMS)
    raise ValueError(name)


# ----------------------------------------------------------------- selection
def roulette_selection(rng, pop, scores):
    probs = scores / scores.sum()
    return pop[rng.choice(len(pop), p=probs)].copy()

def tournament_selection(rng, pop, scores, k=3):
    index = rng.choice(len(pop), size=k, replace=False)
    return pop[index[np.argmax(scores[index])]].copy()

def rank_selection(rng, pop, scores):
    ranks = np.empty(len(scores), dtype=float)
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    probs = ranks / ranks.sum()
    return pop[rng.choice(len(pop), p=probs)].copy()

# ----------------------------------------------------------------- crossover
def one_point(rng, p1, p2):
    pt = rng.integers(1, len(p1))
    return (np.concatenate((p1[:pt], p2[pt:])), np.concatenate((p2[:pt], p1[pt:])))

def two_point(rng, p1, p2):
    pt1, pt2 = sorted(rng.choice(np.arange(1, len(p1)), size=2, replace=False))
    c1, c2 = p1.copy(), p2.copy()
    c1[pt1:pt2], c2[pt1:pt2] = p2[pt1:pt2].copy(), p1[pt1:pt2].copy()
    return c1, c2

def uniform(rng, p1, p2, swap_prob=0.5):
    swap = rng.random(len(p1)) < swap_prob
    return np.where(swap, p2, p1), np.where(swap, p1, p2)

# ----------------------------------------------------------------- mutation
def _repair(rng, c):
    if c.sum() == 0:
        c[rng.integers(len(c))] = 1
    return c

def bit_flip(rng, c, rate):
    c = c.copy()
    flip = rng.random(len(c)) < rate
    c[flip] = 1 - c[flip]
    return _repair(rng, c)

def random_mutation(rng, c, rate):
    c = c.copy()
    chosen = rng.random(len(c)) < rate
    c[chosen] = rng.integers(0, 2, size=chosen.sum())
    return _repair(rng, c)

SELECTIONS = {"roulette": roulette_selection, "tournament": tournament_selection, "rank": rank_selection}
CROSSOVERS = {"onePoint": one_point, "twoPoint": two_point, "uniform": uniform}
MUTATIONS = {"bitflip": bit_flip, "random": random_mutation}
SEED_SPLIT = 42


class FeatureSelectionProblem:
    """Dataset + train/test split + leakage-free fitness function."""

    def __init__(self, csv_path=DATA_FILE, classifier="tree", alpha=0.01):
        df = pd.read_csv(csv_path)
        X_df = df.drop(columns=["diagnosis"])
        self.y = (df["diagnosis"] == "M").astype(int).values
        self.feature_names = X_df.columns.to_numpy()
        self.X = X_df.values
        self.n_features = self.X.shape[1]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=SEED_SPLIT)
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_SPLIT)
        self.classifier, self.alpha = classifier, alpha
        self.model = build_model(classifier)
        self._cache = {}

    def fitness(self, chromosome):
        chromosome = np.asarray(chromosome)
        key = chromosome.tobytes()
        if key in self._cache:
            return self._cache[key]
        if chromosome.sum() == 0:
            return 0.0
        mask = chromosome.astype(bool)
        acc = cross_val_score(self.model, self.X_train[:, mask], self.y_train,
                              cv=self.cv, scoring="accuracy").mean()
        score = acc - self.alpha * (chromosome.sum() / self.n_features)
        self._cache[key] = score
        return score

    def baseline_cv_accuracy(self):
        return cross_val_score(self.model, self.X_train, self.y_train, cv=self.cv, scoring="accuracy").mean()

    def evaluate_on_test(self, chromosome):
        """FINAL evaluation only (after the GA has finished). Returns {model: metrics}."""
        mask = np.asarray(chromosome).astype(bool)
        out = {}
        for name, label in (("knn", "KNN"), ("tree", "Decision Tree")):
            clf = build_model(name).fit(self.X_train[:, mask], self.y_train)
            p = clf.predict(self.X_test[:, mask])
            out[label] = dict(accuracy=accuracy_score(self.y_test, p), precision=precision_score(self.y_test, p),
                              recall=recall_score(self.y_test, p), f1=f1_score(self.y_test, p),
                              confusion=confusion_matrix(self.y_test, p).tolist())
        return out


def run_ga(problem, selection="tournament", crossover="onePoint", mutation="bitflip", seed=42,
           pop_size=30, generations=30, crossover_rate=0.8, mutation_rate=0.02, elitism=2,
           callback=None, should_stop=None):
    """Same loop as geneticAlgorithm.ipynb::run_ga. callback(gen_record) is called every generation."""
    rng = np.random.default_rng(seed)
    sel, cro, mut = SELECTIONS[selection], CROSSOVERS[crossover], MUTATIONS[mutation]
    n = problem.n_features

    pop = rng.integers(0, 2, size=(pop_size, n))
    for ind in pop:
        if ind.sum() == 0:
            ind[rng.integers(n)] = 1

    history, best_ind, best_score = [], None, -1
    for gen in range(generations):
        if should_stop is not None and should_stop():
            break
        scores = np.array([problem.fitness(ind) for ind in pop])
        i = int(np.argmax(scores))
        gen_best_ind, gen_best_score = pop[i].copy(), scores[i]
        if gen_best_score > best_score:
            best_ind, best_score = gen_best_ind, gen_best_score
        rec = {"generation": gen, "best_fitness": float(scores.max()), "avg_fitness": float(scores.mean()),
               "n_features": int(gen_best_ind.sum())}
        history.append(rec)
        if callback:
            callback(rec)

        order = np.argsort(scores)[::-1]
        new_pop = [pop[j].copy() for j in order[:elitism]]
        while len(new_pop) < pop_size:
            p1, p2 = sel(rng, pop, scores), sel(rng, pop, scores)
            if rng.random() < crossover_rate:
                c1, c2 = cro(rng, p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            new_pop.append(mut(rng, c1, mutation_rate))
            if len(new_pop) < pop_size:
                new_pop.append(mut(rng, c2, mutation_rate))
        pop = np.array(new_pop)

    return best_ind, float(best_score), pd.DataFrame(history)
