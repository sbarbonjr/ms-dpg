"""Post-registration explanation diagnostics (exploratory, not registered).

E1  Per-label explanation agreement.  For each label, Spearman correlation and
    top-10 Jaccard between mean |TreeSHAP| vectors of (a) native vs matched BR
    and (b) native vs a second native forest with a different random_state.
    The same two comparisons are made for structure: median |SPF difference|
    over ordered pairs.  If per-label SHAP cannot separate native from BR any
    better than it separates two native forests, while SPF can, the structural
    view carries information per-label attribution does not.

E2  Sink lift of shared predicates.  For every shared active predicate v of an
    ordered pair (A, B) in a native forest, lift_l(v) is the positive rate of
    label l among training mass whose executed traces contain v, divided by the
    forest-wide positive rate.  Shared mass is split into co-enriching (both
    lifts > 1), separating (one > 1, the other < 1) and co-depleting.  SPF
    counts all three alike; the lift view tells them apart.

E3  Readable emotions case: real thresholds and lifts for the paper case pair
    and for a contrasting pair (plotted by make_figures.lift_pairs).

BR parameters are taken from results/t4_real.csv so no grid search is rerun.
Outputs go to results/postreg_explanation/ and the paper figure folder.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import _tree

from dpg_mtl.baselines import phi, shap_importances
from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates, tc
from dpg_mtl.predicates import predicate_key, quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "postreg_explanation"
FIG = ROOT / "generated" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DATASETS = ("emotions", "scene", "yeast")
SHAP_ROWS = 200


def br_shap_importances(br, X):
    values = []
    for forest in br.estimators_:
        raw = shap.TreeExplainer(forest).shap_values(X, check_additivity=False)
        raw = np.asarray(raw)
        pos = int(np.flatnonzero(forest.classes_ == 1)[0])
        # shap>=0.45 returns (n, d, classes); older versions a list per class.
        per_class = raw[..., pos] if raw.ndim == 3 and raw.shape[0] == X.shape[0] else raw[pos]
        values.append(np.abs(per_class).mean(axis=0))
    return np.asarray(values)


def top_jaccard(a, b, k=10):
    left, right = set(np.argsort(a)[-k:]), set(np.argsort(b)[-k:])
    return len(left & right) / len(left | right)


def predicate_profile(model, edges):
    """Per q32 key: trace-set training mass W, per-label positive mass F, mean threshold."""
    n_labels = len(model.classes_)
    weight = defaultdict(float)
    flow = defaultdict(lambda: np.zeros(n_labels))
    thr_sum, thr_w = defaultdict(float), defaultdict(float)
    total_w, total_f = 0.0, np.zeros(n_labels)
    positives = [int(np.flatnonzero(c == 1)[0]) for c in model.classes_]
    for estimator in model.estimators_:
        tree = estimator.tree_

        def walk(node, path):
            nonlocal total_w, total_f
            left = int(tree.children_left[node])
            if left == _tree.TREE_LEAF:
                w = float(tree.weighted_n_node_samples[node])
                p = np.array([tree.value[node, l, positives[l]] for l in range(n_labels)])
                total_w += w
                total_f += w * p
                for key in set(path):
                    weight[key] += w
                    flow[key] += w * p
                return
            right = int(tree.children_right[node])
            feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
            n = float(tree.weighted_n_node_samples[node])
            for direction in ("<=", ">"):
                key = predicate_key(feature, threshold, direction, "q32", edges)
                thr_sum[key] += n * threshold
                thr_w[key] += n
            walk(left, path + (predicate_key(feature, threshold, "<=", "q32", edges),))
            walk(right, path + (predicate_key(feature, threshold, ">", "q32", edges),))

        walk(0, tuple())
    base = total_f / total_w
    lift = {k: (flow[k] / weight[k]) / base for k in weight}
    threshold = {k: thr_sum[k] / thr_w[k] for k in thr_w}
    return lift, weight, threshold, base


def lift_split(result, lift, weight, source, target):
    shared = active_predicates(result.gains[source]) & active_predicates(result.gains[target])
    parts = {"co_enriching": 0.0, "separating": 0.0, "co_depleting": 0.0}
    for key in shared:
        a, b = lift[key][source], lift[key][target]
        if a > 1 and b > 1:
            parts["co_enriching"] += weight[key]
        elif a < 1 and b < 1:
            parts["co_depleting"] += weight[key]
        else:
            parts["separating"] += weight[key]
    total = sum(parts.values())
    return {k: (v / total if total else np.nan) for k, v in parts.items()}, len(shared)


def run_seed(name, seed, br_params):
    ds = load_openml(name)
    Xtr, Ytr, _, _, Xte, _ = split_60_20_20(ds.X, ds.Y, seed)
    depth, leaf, features = br_params
    native = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr)
    native2 = RandomForestClassifier(n_estimators=200, random_state=seed + 1000, n_jobs=1).fit(Xtr, Ytr)
    br = MultiOutputClassifier(RandomForestClassifier(
        n_estimators=200, random_state=seed, max_depth=depth, min_samples_leaf=leaf,
        max_features=features, n_jobs=1)).fit(Xtr, Ytr)

    rows_x = np.random.default_rng(seed).choice(len(Xte), min(SHAP_ROWS, len(Xte)), replace=False)
    Xs = Xte[rows_x]
    s_nat, s_nat2, s_br = shap_importances(native, Xs), shap_importances(native2, Xs), br_shap_importances(br, Xs)

    shap_rows = []
    for label in range(Ytr.shape[1]):
        shap_rows.append({
            "dataset": name, "seed": seed, "label": label,
            "rho_native_br": spearmanr(s_nat[label], s_br[label]).statistic,
            "rho_native_native": spearmanr(s_nat[label], s_nat2[label]).statistic,
            "jac10_native_br": top_jaccard(s_nat[label], s_br[label]),
            "jac10_native_native": top_jaccard(s_nat[label], s_nat2[label]),
        })

    edges = quantile_edges(Xtr, 32)
    r_nat = extract_native_fractional_sinks(native, "q32", edges)
    r_nat2 = extract_native_fractional_sinks(native2, "q32", edges)
    r_br = extract_br_fractional_sinks(br, "q32", edges)
    lift, weight, _, _ = predicate_profile(native, edges)

    pair_rows = []
    for a, b in permutations(range(Ytr.shape[1]), 2):
        n1, n2, bv = (tc(r.path_records, r.gains, a, b) for r in (r_nat, r_nat2, r_br))
        split, n_shared = lift_split(r_nat, lift, weight, a, b)
        pair_rows.append({"dataset": name, "seed": seed, "source": a, "target": b,
                          "phi": phi(Ytr, a, b), "spf_native": n1, "spf_native2": n2, "spf_br": bv,
                          "abs_diff_native_br": abs(n1 - bv), "abs_diff_native_native": abs(n1 - n2),
                          "n_shared": n_shared, **split})
    return shap_rows, pair_rows


def case_tables():
    """E3: readable shared-predicate tables and lift scatter for emotions seed 0."""
    ds = load_openml("emotions")
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y, 0)
    model = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    result = extract_native_fractional_sinks(model, "q32", edges)
    lift, weight, threshold, base = predicate_profile(model, edges)
    names = ds.metadata["targets"]

    def short(feature):
        parts = ds.feature_names[feature].split("_")
        desc = f"MFCC{parts[-1]}" if "MFCC" in parts else parts[-1]
        return f"{desc}[{parts[0]}]"

    candidates = []
    for a, b in permutations(range(Ytr.shape[1]), 2):
        shared = active_predicates(result.gains[a]) & active_predicates(result.gains[b])
        if len(shared) >= 8:
            candidates.append((phi(Ytr, a, b), tc(result.path_records, result.gains, a, b), a, b))
    case = (4, 3)                                   # paper case: sad.lonely -> quiet.still
    contrast = min(candidates)[2:]                  # most negatively associated pair with >=8 shared predicates

    tables, panels = [], []
    for tag, (a, b) in (("case", case), ("contrast", contrast)):
        shared = active_predicates(result.gains[a]) & active_predicates(result.gains[b])
        mass = {k: result.predicate_mass[a].get(k, 0.) + result.predicate_mass[b].get(k, 0.) for k in shared}
        for k in shared:
            tables.append({"panel": tag, "source": names[a], "target": names[b],
                           "phi": phi(Ytr, a, b), "spf": tc(result.path_records, result.gains, a, b),
                           "predicate": f"{short(k[0])} {k[2]} {threshold[k]:.4g}",
                           "feature": ds.feature_names[k[0]], "bin": k[1], "direction": k[2],
                           "threshold": threshold[k], "trace_mass_share": weight[k] / sum(weight.values()),
                           "source_sink_share": result.predicate_mass[a].get(k, 0.) / result.sink_mass[a],
                           "target_sink_share": result.predicate_mass[b].get(k, 0.) / result.sink_mass[b],
                           "lift_source": lift[k][a], "lift_target": lift[k][b], "combined_mass": mass[k]})
        panels.append((tag, a, b, shared, mass))
    table = pd.DataFrame(tables).sort_values(["panel", "combined_mass"], ascending=[True, False])
    table.to_csv(OUT / "emotions_case_lifts.csv", index=False)

    # The figure is drawn from this CSV by make_figures.lift_pairs().
    return names[contrast[0]], names[contrast[1]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t4 = pd.read_csv(ROOT / "results" / "t4_real.csv")
    params = t4.groupby(["dataset", "seed"]).br_parameters.first().map(ast.literal_eval).to_dict()
    jobs = [(name, seed, params[(name, seed)]) for name in DATASETS for seed in range(10)]
    results = Parallel(n_jobs=min(30, len(jobs)), verbose=5)(delayed(run_seed)(*job) for job in jobs)
    shap_df = pd.DataFrame([row for s, _ in results for row in s])
    pair_df = pd.DataFrame([row for _, p in results for row in p])
    shap_df.to_csv(OUT / "shap_agreement_labels.csv", index=False)
    pair_df.to_csv(OUT / "spf_stability_lift_pairs.csv", index=False)

    seed_level = shap_df.groupby(["dataset", "seed"]).median(numeric_only=True).reset_index()
    spf_seed = pair_df.groupby(["dataset", "seed"])[["abs_diff_native_br", "abs_diff_native_native"]].median().reset_index()
    summary = (seed_level.groupby("dataset")[["rho_native_br", "rho_native_native", "jac10_native_br", "jac10_native_native"]]
               .median().join(spf_seed.groupby("dataset")[["abs_diff_native_br", "abs_diff_native_native"]].median()))
    summary.to_csv(OUT / "agreement_summary.csv")

    shared = pair_df[pair_df.n_shared > 0]
    lift_summary = shared.groupby("dataset")[["co_enriching", "separating", "co_depleting"]].median()
    corr = shared.groupby("dataset").apply(
        lambda g: pd.Series({"spearman_phi_spf": spearmanr(g.phi, g.spf_native).statistic,
                             "spearman_phi_coenriching": spearmanr(g.phi, g.co_enriching).statistic,
                             "spearman_phi_separating": spearmanr(g.phi, g.separating).statistic}))
    lift_summary.join(corr).to_csv(OUT / "lift_summary.csv")

    contrast = case_tables()
    print(summary.round(3)); print(lift_summary.join(corr).round(3)); print("contrast pair:", contrast)


if __name__ == "__main__":
    main()
