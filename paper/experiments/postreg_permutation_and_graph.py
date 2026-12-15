"""Post-registration diagnostics.

These analyses are exploratory.  They do not alter preregistered T1--T4/A1
claims: (i) independently permuting every training-label column preserves each
label marginal while removing row-wise label dependence; (ii) graph aggregation
is quantified as a representational compression of the fitted native forest.
"""
from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.predicates import predicate_key, quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks


DATASETS = ("emotions", "scene", "yeast")
SEEDS = tuple(range(10))


def independently_permute_columns(y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.permutation(y[:, j]) for j in range(y.shape[1])])


def graph_counts(model, edges):
    """Count raw tree occurrences and their q32 predicate/transition merge."""
    predicate_occurrences, transitions = [], []
    for estimator in model.estimators_:
        tree = estimator.tree_
        keys = {}
        for node in range(tree.node_count):
            if tree.children_left[node] < 0:
                continue
            key = predicate_key(int(tree.feature[node]), float(tree.threshold[node]), "<=", "q32", edges)
            predicate_occurrences.append(key)
            keys[node] = key
        for node, key in keys.items():
            for child in (int(tree.children_left[node]), int(tree.children_right[node])):
                if child in keys:
                    transitions.append((key, keys[child]))
    return len(predicate_occurrences), len(set(predicate_occurrences)), len(transitions), len(set(transitions))


def one_run(name: str, x: np.ndarray, y: np.ndarray, seed: int):
    xtr, ytr, _, _, _, _ = split_60_20_20(x, y, seed)
    edges = quantile_edges(xtr, 32)
    observed = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(xtr, ytr)
    null_y = independently_permute_columns(ytr, 100_000 + seed)
    permuted = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(xtr, null_y)
    obs = extract_native_fractional_sinks(observed, "q32", edges)
    nul = extract_native_fractional_sinks(permuted, "q32", edges)
    rows = []
    for source, target in permutations(range(y.shape[1]), 2):
        tc_observed = tc(obs.path_records, obs.gains, source, target)
        tc_permuted = tc(nul.path_records, nul.gains, source, target)
        rows.append({"dataset": name, "seed": seed, "source": source, "target": target,
                     "tc_observed": tc_observed, "tc_permuted": tc_permuted,
                     "delta_observed_minus_permuted": tc_observed - tc_permuted})
    raw_p, unique_p, raw_t, unique_t = graph_counts(observed, edges)
    graph = {"dataset": name, "seed": seed, "raw_predicate_occurrences": raw_p,
             "unique_predicate_nodes": unique_p, "predicate_compression": raw_p / max(unique_p, 1),
             "raw_transitions": raw_t, "unique_transitions": unique_t,
             "transition_compression": raw_t / max(unique_t, 1), "label_sinks": y.shape[1]}
    return rows, graph


def bootstrap_ci(values: np.ndarray, seed: int = 20260929, n_boot: int = 10_000):
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    stats = np.median(draws, axis=1)
    return float(np.quantile(stats, .025)), float(np.quantile(stats, .975))


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    datasets = [(name, load_openml(name)) for name in DATASETS]
    jobs = [(name, ds.X, ds.Y, seed) for name, ds in datasets for seed in SEEDS]
    completed = Parallel(n_jobs=min(4, len(jobs)), verbose=10)(delayed(one_run)(*job) for job in jobs)
    pair_rows = [row for rows, _ in completed for row in rows]
    graph_rows = [graph for _, graph in completed]
    pairs = pd.DataFrame(pair_rows)
    graph = pd.DataFrame(graph_rows)
    pairs.to_csv(out / "postreg_permutation_null_pairs.csv", index=False)
    graph.to_csv(out / "postreg_graph_aggregation.csv", index=False)
    summary = []
    for name, frame in pairs.groupby("dataset"):
        by_seed = frame.groupby("seed")[["tc_observed", "tc_permuted", "delta_observed_minus_permuted"]].median()
        lo, hi = bootstrap_ci(by_seed["delta_observed_minus_permuted"].to_numpy())
        summary.append({"dataset": name,
                        "median_observed_tc": by_seed.tc_observed.median(),
                        "median_permuted_tc": by_seed.tc_permuted.median(),
                        "median_delta": by_seed.delta_observed_minus_permuted.median(),
                        "delta_ci_lower": lo, "delta_ci_upper": hi, "n_seeds": len(by_seed)})
    pd.DataFrame(summary).to_csv(out / "postreg_permutation_null_summary.csv", index=False)


if __name__ == "__main__":
    main()
