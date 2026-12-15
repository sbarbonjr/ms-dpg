"""Pre-registered T3 discrimination experiment; q32 only under Amendment A-1."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from dpg_mtl.baselines import cosine, mdi_overlap, phi, shap_importances
from dpg_mtl.data import random_split_60_20_20
from dpg_mtl.generators import generate
from dpg_mtl.metrics import containment, tc
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks
from dpg_mtl.models import fit_matched


def truth(generator, source, target):
    return int(generator in ("G1", "G4") and {source, target} == {0, 1})


def main():
    output = Path("results"); output.mkdir(exist_ok=True)
    rows, containment_rows = [], []
    for generator in ("G1", "G2", "G3", "G4", "G5"):
        for seed in range(10):
            X, Y = generate(generator, seed)
            X_train, Y_train, X_val, Y_val, X_test, Y_test = random_split_60_20_20(X, Y, seed)
            native = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_train, Y_train)
            edges = quantile_edges(X_train, 32)
            result = extract_native_fractional_sinks(native, "q32", edges)
            shap_values = shap_importances(native, X_test)
            for source, target in permutations(range(Y.shape[1]), 2):
                rows.append({"generator": generator, "seed": seed, "source": source, "target": target,
                             "truth": truth(generator, source, target),
                             "tc": tc(result.path_records, result.gains, source, target),
                             "cooc_abs": abs(phi(Y_train, source, target)),
                             "cooc_signed": phi(Y_train, source, target),
                             "mdi_cos": mdi_overlap(result.gains, source, target, X.shape[1]),
                             "shap_cos": cosine(shap_values[source], shap_values[target])})
            if generator == "G4":
                _, br, _ = fit_matched(X_train, Y_train, X_val, Y_val, seed)
                br_result = extract_br_fractional_sinks(br, "q32", edges)
                for child, parent in ((1, 0), (0, 1)):
                    containment_rows.append({"generator": generator, "seed": seed, "child": child, "parent": parent,
                                             "native": containment(result.path_records, result.predicate_mass, result.sink_mass, child, parent),
                                             "br": containment(br_result.path_records, br_result.predicate_mass, br_result.sink_mass, child, parent)})
            pd.DataFrame(rows).to_csv(output / "t3_scores.csv", index=False)
            pd.DataFrame(containment_rows).to_csv(output / "t3_containment.csv", index=False)
    data = pd.DataFrame(rows)
    auc_rows = []
    rng = np.random.default_rng(12345)
    auc_by_metric = {}
    for metric in ("tc", "cooc_abs", "mdi_cos", "shap_cos"):
        per_seed = data.groupby("seed").apply(lambda b: roc_auc_score(b.truth, b[metric]), include_groups=False)
        auc_by_metric[metric] = per_seed
        boot = rng.choice(per_seed.to_numpy(), (10_000, len(per_seed)), replace=True).mean(axis=1)
        auc_rows.append({"metric": metric, "auc": per_seed.mean(), "ci_lower": np.percentile(boot, 2.5), "ci_upper": np.percentile(boot, 97.5)})
    for metric in ("cooc_abs", "mdi_cos", "shap_cos"):
        difference = (auc_by_metric["tc"] - auc_by_metric[metric]).to_numpy()
        boot = rng.choice(difference, (10_000, len(difference)), replace=True).mean(axis=1)
        auc_rows.append({"metric": f"tc_minus_{metric}", "auc": difference.mean(),
                         "ci_lower": np.percentile(boot, 2.5), "ci_upper": np.percentile(boot, 97.5)})
    pd.DataFrame(auc_rows).to_csv(output / "t3_auc.csv", index=False)
    correctness = []
    for metric in ("tc", "cooc_abs", "mdi_cos", "shap_cos"):
        ref = (data[(data.generator=='G1')&(data.source==0)&(data.target==1)][metric].median() + data[(data.generator=='G3')&(data.source==0)&(data.target==1)][metric].median()) / 2
        for generator in ("G1", "G2", "G3", "G4", "G5"):
            value = data[(data.generator==generator)&(data.source==0)&(data.target==1)][metric].median()
            correct = value >= ref if generator in ("G1", "G4") else value < ref
            correctness.append({"metric": metric, "generator": generator, "median": value, "reference_midpoint": ref, "correct": correct})
    pd.DataFrame(correctness).to_csv(output / "t3_correctness.csv", index=False)

if __name__ == "__main__":
    main()
