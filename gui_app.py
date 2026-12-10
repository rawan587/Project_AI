"""Desktop GUI for the project: Feature Selection Using Genetic Algorithms to Train Decision Trees.

Run:  python gui_app.py

Tab 1 "Run GA"       - choose GA operators / parameters, watch the convergence live, then see the
                       selected features and the test-set accuracy before vs after GA (KNN + Decision Tree).
Tab 2 "Saved Results" - browse the figures and CSV tables produced by the notebooks.

The GA only uses the training split (cross-validation). The test split is used once, after the run ends.
"""
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import ga_core

ROOT = Path(__file__).resolve().parent
VIS = ROOT / "visualization"

SEL_LABELS = {"Tournament": "tournament", "Roulette Wheel": "roulette", "Rank": "rank"}
CRO_LABELS = {"One-Point": "onePoint", "Two-Point": "twoPoint", "Uniform": "uniform"}
MUT_LABELS = {"Bit Flip": "bitflip", "Random": "random"}
EXP1 = dict(sel="Tournament", cro="One-Point", mut="Bit Flip", seed=42)
EXP2 = dict(sel="Roulette Wheel", cro="Two-Point", mut="Random", seed=42)


class App:
    def __init__(self, root):
        self.root = root
        root.title("GA Feature Selection - Decision Tree / KNN")
        root.geometry("1180x740")
        root.minsize(1000, 680)
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.history = []
        self.v = {}
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        self.tab_run, self.tab_saved = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(self.tab_run, text="  Run GA  ")
        nb.add(self.tab_saved, text="  Saved Results  ")
        self._build_run_tab()
        self._build_saved_tab()

    def _build_run_tab(self):
        left = ttk.Frame(self.tab_run, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.tab_run, padding=(0, 10, 10, 10))
        right.pack(side="left", fill="both", expand=True)

        op = ttk.LabelFrame(left, text="Genetic operators", padding=8)
        op.pack(fill="x")
        self.v["sel"] = tk.StringVar(value=EXP1["sel"])
        self.v["cro"] = tk.StringVar(value=EXP1["cro"])
        self.v["mut"] = tk.StringVar(value=EXP1["mut"])
        for r, (txt, key, vals) in enumerate([("Selection", "sel", SEL_LABELS), ("Crossover", "cro", CRO_LABELS),
                                              ("Mutation", "mut", MUT_LABELS)]):
            ttk.Label(op, text=txt).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Combobox(op, textvariable=self.v[key], values=list(vals), state="readonly", width=16
                         ).grid(row=r, column=1, padx=(8, 0), pady=3)

        pr = ttk.LabelFrame(left, text="Parameters", padding=8)
        pr.pack(fill="x", pady=(10, 0))
        fields = [("Population size", "pop", 30, 4, 500), ("Generations", "gen", 30, 1, 500),
                  ("Crossover rate", "cr", 0.8, 0.0, 1.0), ("Mutation rate", "mr", 0.02, 0.0, 1.0),
                  ("Elitism", "el", 2, 0, 50), ("Alpha (penalty)", "alpha", 0.01, 0.0, 1.0),
                  ("Random seed", "seed", 42, 0, 10**6)]
        self.limits = {}
        for r, (txt, key, default, lo, hi) in enumerate(fields):
            self.v[key] = tk.StringVar(value=str(default))
            self.limits[key] = (lo, hi, txt, isinstance(default, int))
            ttk.Label(pr, text=txt).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(pr, textvariable=self.v[key], width=10).grid(row=r, column=1, padx=(8, 0), pady=3)
        ttk.Label(pr, text="Fitness classifier").grid(row=len(fields), column=0, sticky="w", pady=3)
        self.v["clf"] = tk.StringVar(value="tree")
        ttk.Combobox(pr, textvariable=self.v["clf"], values=["tree", "knn"], state="readonly", width=8
                     ).grid(row=len(fields), column=1, padx=(8, 0), pady=3)

        pre = ttk.LabelFrame(left, text="Presets", padding=8)
        pre.pack(fill="x", pady=(10, 0))
        ttk.Button(pre, text="Experiment 1 settings", command=lambda: self._preset(EXP1)).pack(fill="x", pady=2)
        ttk.Button(pre, text="Experiment 2 settings", command=lambda: self._preset(EXP2)).pack(fill="x", pady=2)

        self.btn_run = ttk.Button(left, text="Run Genetic Algorithm", command=self.start)
        self.btn_run.pack(fill="x", pady=(14, 2))
        self.btn_stop = ttk.Button(left, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(fill="x")
        self.progress = ttk.Progressbar(left, mode="determinate")
        self.progress.pack(fill="x", pady=(12, 2))
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(left, textvariable=self.status, wraplength=230, foreground="#444").pack(anchor="w")

        # right: convergence plot + results
        self.fig = Figure(figsize=(7, 3.0), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._reset_plot()
        bottom = ttk.Frame(right)
        bottom.pack(side="bottom", fill="x", pady=(8, 0))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        res = ttk.LabelFrame(bottom, text="Test-set accuracy (final evaluation only)", padding=6)
        res.pack(side="left", fill="both", expand=True)
        cols = ("Model", "Before GA", "After GA", "Change")
        self.tree = ttk.Treeview(res, columns=cols, show="headings", height=3)
        for c, w in zip(cols, (110, 90, 90, 80)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="x")
        self.summary = tk.StringVar(value="-")
        ttk.Label(res, textvariable=self.summary, wraplength=380, justify="left").pack(anchor="w", pady=(6, 0))
        feat = ttk.LabelFrame(bottom, text="Selected features", padding=6)
        feat.pack(side="left", fill="both", expand=True, padx=(8, 0))
        sb = ttk.Scrollbar(feat, orient="vertical")
        self.txt = tk.Text(feat, height=7, width=34, state="disabled", wrap="none", yscrollcommand=sb.set)
        sb.configure(command=self.txt.yview)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)

    def _reset_plot(self, title="GA convergence"):
        self.ax.clear()
        self.ax.set_title(title, fontweight="bold")
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness")
        self.ax.grid(alpha=0.3)
        self.line_best, = self.ax.plot([], [], color="#2E7D32", marker="o", ms=3, lw=2, label="Best fitness")
        self.line_avg, = self.ax.plot([], [], color="#1F77B4", marker="s", ms=3, lw=1.6, label="Average fitness")
        self.ax.legend(loc="lower right")
        self.fig.tight_layout()

    def _preset(self, p):
        self.v["sel"].set(p["sel"]); self.v["cro"].set(p["cro"]); self.v["mut"].set(p["mut"])
        self.v["seed"].set(str(p["seed"]))

    # ------------------------------------------------------------------ run control
    def _read_params(self):
        out = {}
        for key, (lo, hi, name, is_int) in self.limits.items():
            raw = self.v[key].get().strip()
            try:
                val = int(raw) if is_int else float(raw)
            except ValueError:
                raise ValueError(f"'{name}' must be a {'whole number' if is_int else 'number'}.")
            if not lo <= val <= hi:
                raise ValueError(f"'{name}' must be between {lo} and {hi}.")
            out[key] = val
        if out["el"] >= out["pop"]:
            raise ValueError("Elitism must be smaller than the population size.")
        return out

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            prm = self._read_params()
        except ValueError as e:
            messagebox.showerror("Invalid parameter", str(e))
            return
        cfg = dict(selection=SEL_LABELS[self.v["sel"].get()], crossover=CRO_LABELS[self.v["cro"].get()],
                   mutation=MUT_LABELS[self.v["mut"].get()], seed=prm["seed"], pop_size=prm["pop"],
                   generations=prm["gen"], crossover_rate=prm["cr"], mutation_rate=prm["mr"], elitism=prm["el"])
        self.history = []
        self.stop_flag.clear()
        self.tree.delete(*self.tree.get_children())
        self._set_text("")
        self.summary.set("-")
        self._reset_plot(f"GA convergence - {self.v['sel'].get()} / {self.v['cro'].get()} / {self.v['mut'].get()}"
                         f" (seed {prm['seed']})")
        self.canvas.draw_idle()
        self.progress.configure(maximum=prm["gen"], value=0)
        self.btn_run.configure(state="disabled"); self.btn_stop.configure(state="normal")
        self.status.set("Loading data and running GA ...")
        self.worker = threading.Thread(target=self._work, args=(cfg, prm["alpha"], self.v["clf"].get()), daemon=True)
        self.worker.start()
        self.root.after(100, self._poll)

    def stop(self):
        self.stop_flag.set()
        self.status.set("Stopping after the current generation ...")

    def _work(self, cfg, alpha, clf):
        try:
            problem = ga_core.FeatureSelectionProblem(classifier=clf, alpha=alpha)
            best, fit, hist = ga_core.run_ga(problem, callback=lambda r: self.q.put(("gen", r)),
                                             should_stop=self.stop_flag.is_set, **cfg)
            after = problem.evaluate_on_test(best)                               # test set used ONCE, after the GA
            before = problem.evaluate_on_test(np.ones(problem.n_features, dtype=int))
            self.q.put(("done", dict(best=best, fit=fit, names=problem.feature_names, before=before, after=after,
                                     n=problem.n_features, stopped=self.stop_flag.is_set(), gens=len(hist))))
        except Exception as e:                                                   # surface any error in the GUI
            self.q.put(("error", str(e)))

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "gen":
                    self.history.append(data)
                    g = [h["generation"] for h in self.history]
                    self.line_best.set_data(g, [h["best_fitness"] for h in self.history])
                    self.line_avg.set_data(g, [h["avg_fitness"] for h in self.history])
                    self.ax.relim(); self.ax.autoscale_view()
                    self.canvas.draw_idle()
                    self.progress.configure(value=len(self.history))
                    self.status.set(f"Generation {data['generation']}: best = {data['best_fitness']:.4f}, "
                                    f"{data['n_features']} features")
                elif kind == "done":
                    self._finish(data); return
                elif kind == "error":
                    self.btn_run.configure(state="normal"); self.btn_stop.configure(state="disabled")
                    self.status.set("Error.")
                    messagebox.showerror("GA error", data); return
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self, d):
        self.btn_run.configure(state="normal"); self.btn_stop.configure(state="disabled")
        mask = d["best"].astype(bool)
        self.status.set(("Stopped early. " if d["stopped"] else "Finished. ") +
                        f"{d['gens']} generations, best fitness {d['fit']:.4f}.")
        for m in ("KNN", "Decision Tree"):
            b, a = d["before"][m]["accuracy"] * 100, d["after"][m]["accuracy"] * 100
            self.tree.insert("", "end", values=(m, f"{b:.2f}%", f"{a:.2f}%", f"{a - b:+.2f}%"))
        red = (1 - mask.sum() / d["n"]) * 100
        self.summary.set(f"{mask.sum()} of {d['n']} features selected ({red:.1f}% reduction)\n"
                         f"Best fitness = {d['fit']:.6f}")
        self._set_text("\n".join(f"{i + 1:>2}. {n}" for i, n in enumerate(d["names"][mask])))

    def _set_text(self, s):
        self.txt.configure(state="normal"); self.txt.delete("1.0", "end"); self.txt.insert("1.0", s)
        self.txt.configure(state="disabled")

    # ------------------------------------------------------------------ saved results tab
    def _build_saved_tab(self):
        top = ttk.Frame(self.tab_saved, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Figure:").pack(side="left")
        pngs = sorted(p.name for p in VIS.glob("*.png")) if VIS.exists() else []
        self.v["img"] = tk.StringVar(value=pngs[0] if pngs else "")
        cb = ttk.Combobox(top, textvariable=self.v["img"], values=pngs, state="readonly", width=34)
        cb.pack(side="left", padx=8)
        cb.bind("<<ComboboxSelected>>", lambda e: self._show_image())
        ttk.Button(top, text="Refresh", command=self._refresh_saved).pack(side="left")

        body = ttk.Frame(self.tab_saved, padding=(10, 0, 10, 10))
        body.pack(fill="both", expand=True)
        self.fig2 = Figure(figsize=(7, 5), dpi=100)
        self.ax2 = self.fig2.add_subplot(111)
        self.ax2.axis("off")
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=body)
        self.canvas2.get_tk_widget().pack(side="left", fill="both", expand=True)
        side = ttk.LabelFrame(body, text="Result tables", padding=6)
        side.pack(side="left", fill="y", padx=(10, 0))
        self.tables = tk.Text(side, width=52, state="disabled", wrap="none", font=("Courier", 9))
        self.tables.pack(fill="both", expand=True)
        self._refresh_saved()

    def _refresh_saved(self):
        pngs = sorted(p.name for p in VIS.glob("*.png")) if VIS.exists() else []
        cb = [w for w in self.tab_saved.winfo_children()[0].winfo_children() if isinstance(w, ttk.Combobox)][0]
        cb["values"] = pngs
        if pngs and self.v["img"].get() not in pngs:
            self.v["img"].set(pngs[0])
        self._show_image()
        parts = []
        for name in ("accuracy_results.csv", "multiple_runs_summary.csv", "performance_metrics.csv"):
            f = VIS / name
            if f.exists():
                df = pd.read_csv(f)
                parts.append(f"== {name} ==\n" + df.round(4).T.to_string(header=False) if len(df) == 1
                             else f"== {name} ==\n" + df.round(4).to_string(index=False))
        if not parts:
            parts = ["No result tables found.\nRun geneticAlgorithm.ipynb and\nPerformance_Evaluation.ipynb first."]
        self.tables.configure(state="normal"); self.tables.delete("1.0", "end")
        self.tables.insert("1.0", "\n\n".join(parts)); self.tables.configure(state="disabled")

    def _show_image(self):
        self.ax2.clear(); self.ax2.axis("off")
        name = self.v["img"].get()
        if name and (VIS / name).exists():
            self.ax2.imshow(mpimg.imread(VIS / name))
        else:
            self.ax2.text(0.5, 0.5, "No saved figures yet.\nRun the notebooks first.", ha="center", va="center")
        self.fig2.tight_layout()
        self.canvas2.draw_idle()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
