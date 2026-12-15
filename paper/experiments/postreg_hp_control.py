"""Hyperparameter control for E1 (exploratory, not registered).

E1 compared a default native forest with a BR forest whose hyperparameters were
chosen to match native macro-F1, so architecture and hyperparameters changed
together.  Here a native forest is refitted with the BR hyperparameters
(native_hp), which separates the two effects:

    native    vs native_hp   hyperparameters only
    native_hp vs br          architecture only
    native_hp vs native_hp2  seed-only reference at the BR hyperparameters

Outputs go to results/postreg_explanation/hp_control_*.csv.
"""
from __future__ import annotations

import ast
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.baselines import shap_importances
from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks
from experiments.postreg_explanation_followup import DATASETS, SHAP_ROWS, br_shap_importances

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "postreg_explanation"
COMPARISONS = [("native", "native_hp"), ("native_hp", "br"), ("native_hp", "native_hp2"),
               ("native", "native2"), ("native", "br")]


def run_seed(name, seed, br_params):
    ds = load_openml(name)
    Xtr, Ytr, _, _, Xte, Yte = split_60_20_20(ds.X, ds.Y, seed)
    depth, leaf, features = br_params
    hp = dict(max_depth=depth, min_samples_leaf=leaf, max_features=features)
    models = {
        "native": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        "native2": RandomForestClassifier(n_estimators=200, random_state=seed + 1000, n_jobs=1),
        "native_hp": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1, **hp),
        "native_hp2": RandomForestClassifier(n_estimators=200, random_state=seed + 1000, n_jobs=1, **hp),
        "br": MultiOutputClassifier(RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1, **hp)),
    }
    for model in models.values():
        model.fit(Xtr, Ytr)

    rows_x = np.random.default_rng(seed).choice(len(Xte), min(SHAP_ROWS, len(Xte)), replace=False)
    Xs = Xte[rows_x]
    shap_values = {k: (br_shap_importances(m, Xs) if k == "br" else shap_importances(m, Xs))
                   for k, m in models.items()}
    edges = quantile_edges(Xtr, 32)
    records = {k: (extract_br_fractional_sinks(m, "q32", edges) if k == "br"
                   else extract_native_fractional_sinks(m, "q32", edges)) for k, m in models.items()}
    spf = {k: {(a, b): tc(r.path_records, r.gains, a, b) for a, b in permutations(range(Ytr.shape[1]), 2)}
           for k, r in records.items()}
    f1 = {k: f1_score(Yte, m.predict(Xte), average="macro", zero_division=0) for k, m in models.items()}

    rows = []
    for left, right in COMPARISONS:
        rho = [spearmanr(shap_values[left][l], shap_values[right][l]).statistic for l in range(Ytr.shape[1])]
        signed = [spf[left][p] - spf[right][p] for p in spf[left]]
        diff = np.abs(signed)
        rows.append({"dataset": name, "seed": seed, "comparison": f"{left} vs {right}",
                     "shap_rho": float(np.median(rho)), "spf_abs_diff": float(np.median(diff)),
                     "spf_excess": float(np.median(signed)),
                     "median_spf_left": float(np.median(list(spf[left].values()))),
                     "median_spf_right": float(np.median(list(spf[right].values()))),
                     "f1_left": f1[left], "f1_right": f1[right]})
    return rows


def main():
    t4 = pd.read_csv(ROOT / "results" / "t4_real.csv")
    params = t4.groupby(["dataset", "seed"]).br_parameters.first().map(ast.literal_eval).to_dict()
    jobs = [(name, seed, params[(name, seed)]) for name in DATASETS for seed in range(10)]
    results = Parallel(n_jobs=30, verbose=5)(delayed(run_seed)(*job) for job in jobs)
    frame = pd.DataFrame([row for rows in results for row in rows])
    frame.to_csv(OUT / "hp_control_seeds.csv", index=False)
    summary = frame.groupby(["dataset", "comparison"]).median(numeric_only=True).drop(columns="seed")
    summary.to_csv(OUT / "hp_control_summary.csv")
    with pd.option_context("display.width", 200):
        print(summary.round(3))


if __name__ == "__main__":
    main()
