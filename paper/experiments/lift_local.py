"""Global lift (Eq. lift) versus the local, parent-relative effect of a predicate.

The global lift compares the positive rate of a label on the traces through v with its
forest-wide rate, so it includes the conditions above v.  The local lift compares, at every
split that produces v, the child's positive rate with the parent's:

    local_l(v) = sum_c w_c p_{c,l} / sum_c w_c p_{parent(c),l}

over all child nodes c whose incoming predicate is v.  For the shared active predicates of
every unordered label pair of the native forests, the script reports how often the two
readings classify a predicate alike (co-enriching, separating, co-depleting), weighted by
trace mass, and lists both lifts for the emotions case predicates.  Outputs go to
results/postreg_explanation/lift_local_*.csv.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import _tree

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.predicates import predicate_key, quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks
from experiments.postreg_explanation_followup import DATASETS, OUT, predicate_profile


def local_lift(model, edges):
    n_labels = len(model.classes_)
    positives = [int(np.flatnonzero(c == 1)[0]) for c in model.classes_]
    child_f = defaultdict(lambda: np.zeros(n_labels))
    parent_f = defaultdict(lambda: np.zeros(n_labels))
    for estimator in model.estimators_:
        tree = estimator.tree_
        w = tree.weighted_n_node_samples
        p = np.stack([tree.value[:, l, positives[l]] for l in range(n_labels)], axis=1)
        for node in range(tree.node_count):
            left = int(tree.children_left[node])
            if left == _tree.TREE_LEAF:
                continue
            right = int(tree.children_right[node])
            feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
            for child, direction in ((left, "<="), (right, ">")):
                key = predicate_key(feature, threshold, direction, "q32", edges)
                child_f[key] += w[child] * p[child]
                parent_f[key] += w[child] * p[node]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: child_f[k] / parent_f[k] for k in child_f}


def kind(a, b):
    if a > 1 and b > 1:
        return "co_enriching"
    if a < 1 and b < 1:
        return "co_depleting"
    return "separating"


def run_seed(name, seed):
    ds = load_openml(name)
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y, seed)
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    result = extract_native_fractional_sinks(model, "q32", edges)
    glob, weight, threshold, _ = predicate_profile(model, edges)
    loc = local_lift(model, edges)
    rows = []
    for a, b in combinations(range(Ytr.shape[1]), 2):
        for k in active_predicates(result.gains[a]) & active_predicates(result.gains[b]):
            rows.append(dict(dataset=name, seed=seed, source=a, target=b, feature=k[0], bin=k[1],
                             direction=k[2], threshold=threshold[k], weight=weight[k],
                             global_a=glob[k][a], global_b=glob[k][b], local_a=loc[k][a], local_b=loc[k][b],
                             global_kind=kind(glob[k][a], glob[k][b]), local_kind=kind(loc[k][a], loc[k][b])))
    return rows


def main():
    rows = Parallel(n_jobs=30)(delayed(run_seed)(n, s) for n in DATASETS for s in range(10))
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(OUT / "lift_local_predicates.csv", index=False)

    df["agree"] = df.global_kind == df.local_kind
    wmean = lambda d, col: float((d[col] * d.weight).sum() / d.weight.sum())
    print("mass-weighted agreement between global and local classification")
    print(df.groupby("dataset").apply(lambda d: wmean(d, "agree")).round(3))
    print("\nmass-weighted crosstab (rows: global, cols: local), share within global class")
    for name, d in df.groupby("dataset"):
        tab = d.pivot_table(index="global_kind", columns="local_kind", values="weight", aggfunc="sum").fillna(0)
        print(name); print(tab.div(tab.sum(axis=1), axis=0).round(3))
    print("\nshare of (predicate, label) entries with local lift > 1:",
          round(float(np.mean(np.r_[df.local_a > 1, df.local_b > 1])), 3))

    case = df[(df.dataset == "emotions") & (df.seed == 0)]
    case.to_csv(OUT / "lift_local_emotions_seed0.csv", index=False)
    ref = pd.read_csv(OUT / "emotions_case_lifts.csv")
    ds = load_openml("emotions")
    ref["feature_idx"] = ref.feature.map({f: i for i, f in enumerate(ds.feature_names)})
    merged = ref.merge(case, left_on=["feature_idx", "bin", "direction"],
                       right_on=["feature", "bin", "direction"], suffixes=("", "_c"))
    names = ds.metadata["targets"]
    merged = merged[[names[a] in (s, t) and names[b] in (s, t) for s, t, a, b in
                     zip(merged.source, merged.target, merged.source_c, merged.target_c)]]
    print("\nemotions case predicates")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(merged[["panel", "predicate", "lift_source", "lift_target", "global_a", "global_b",
                      "local_a", "local_b", "global_kind", "local_kind"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
