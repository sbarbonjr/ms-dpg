"""TreeSHAP stage of the extended benchmarks, with a numerical validity check per forest and label.

TreeSHAP is numerically unstable on very deep trees (values above 1e50 on slashdot, whose native
trees reach depth 286), so the additivity error is measured for every forest and label instead of
aborting at the first failure. A label counts as valid under the criterion of shap's own additivity
check. Forests deeper than MAX_DEPTH are not computed: they are unstable and take about 40 minutes
per label. Rankings are compared only over labels valid in both forests.

Outputs go to results/extended_benchmarks/shap/, separate from the jobs of run.py.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import shap
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.baselines import _label_tree_dict
from dpg_mtl.data import split_60_20_20
from experiments.extended_benchmarks.datasets import load_benchmark
from experiments.extended_benchmarks.run import COMPARISONS, forest, jobs_for
from experiments.postreg_explanation_followup import SHAP_ROWS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "extended_benchmarks"
MAX_DEPTH = 100
ORDER = ("genbase", "birds", "image", "langlog", "enron", "slashdot")  # cheapest first


def additivity(reconstructed, model_output):
    reconstructed, model_output = np.ravel(reconstructed), np.ravel(model_output)
    close = np.isclose(reconstructed, model_output, atol=1e-2, rtol=1e-2)
    return {"max_error": float(np.abs(reconstructed - model_output).max()), "rows_failing": int((~close).sum()),
            "valid": bool(close.all())}


def native_label(model, label, X):
    """As dpg_mtl.baselines.shap_importances, with the additivity error measured."""
    explainer = shap.TreeExplainer(_label_tree_dict(model, label), model_output="raw")
    explanation = explainer(X, check_additivity=False)
    check = additivity(explanation.values.sum(1) + explanation.base_values, explainer.model.predict(X))
    return np.abs(explanation.values).mean(axis=0), check


def br_label(estimator, X):
    """As experiments.postreg_explanation_followup.br_shap_importances, with the additivity error measured."""
    explainer = shap.TreeExplainer(estimator)
    raw = np.asarray(explainer.shap_values(X, check_additivity=False))
    positive = int(np.flatnonzero(estimator.classes_ == 1)[0])
    values = raw[..., positive] if raw.ndim == 3 and raw.shape[0] == X.shape[0] else raw[positive]
    expected = np.atleast_1d(explainer.expected_value)[positive]
    check = additivity(values.sum(1) + expected, np.asarray(explainer.model.predict(X))[:, positive])
    return np.abs(values).mean(axis=0), check


def depth_of(model):
    forests = model.estimators_ if isinstance(model, MultiOutputClassifier) else [model]
    return max(tree.tree_.max_depth for one in forests for tree in one.estimators_)


def explain(key, model, X, n_labels):
    depth = depth_of(model)
    entry = {"max_depth": depth, "computed": depth <= MAX_DEPTH}
    if not entry["computed"]:
        return None, entry
    start = time.time()
    pairs = [br_label(model.estimators_[l], X) if key == "br" else native_label(model, l, X) for l in range(n_labels)]
    entry.update(seconds=time.time() - start, labels=[c for _, c in pairs])
    return np.asarray([v for v, _ in pairs]), entry


def run_job(name, labels, seed, jobs, overwrite):
    path = RESULTS / "shap" / f"{name}__{labels}__s{seed}.json"
    if path.exists() and not overwrite:
        return str(path), "skipped"
    start = time.time()
    core = json.loads((RESULTS / "raw" / path.name).read_text())
    data = load_benchmark(name, labels)
    Xtr, Ytr, _, _, Xte, Yte = split_60_20_20(data.X, data.Y, seed)
    depth, leaf, features = eval(core["br_parameters"])  # our own repr of a (depth, leaf, features) tuple
    hp = dict(max_depth=depth, min_samples_leaf=leaf, max_features=features)
    models = {"native": forest(seed, jobs).fit(Xtr, Ytr),
              "br": MultiOutputClassifier(forest(seed, jobs, **hp)).fit(Xtr, Ytr),
              "native2": forest(seed + 1000, jobs).fit(Xtr, Ytr),
              "native_hp": forest(seed, jobs, **hp).fit(Xtr, Ytr),
              "native_hp2": forest(seed + 1000, jobs, **hp).fit(Xtr, Ytr)}
    f1_difference = max(abs(f1_score(Yte, m.predict(Xte), average="macro", zero_division=0) - core["macro_f1"][k])
                        for k, m in models.items())

    rows = np.random.default_rng(seed).choice(len(Xte), min(SHAP_ROWS, len(Xte)), replace=False)
    n_labels = Ytr.shape[1]
    values, forests = {}, {}
    for key, model in models.items():
        values[key], forests[key] = explain(key, model, Xte[rows], n_labels)

    comparisons = []
    for left, right in COMPARISONS:
        row = {"comparison": f"{left} vs {right}", "n_labels": n_labels, "n_valid": 0, "shap_rho": None}
        if values[left] is not None and values[right] is not None:
            valid = [l for l in range(n_labels)
                     if forests[left]["labels"][l]["valid"] and forests[right]["labels"][l]["valid"]]
            row["n_valid"] = len(valid)
            if valid:
                row["shap_rho"] = float(np.nanmedian([spearmanr(values[left][l], values[right][l]).statistic
                                                      for l in valid]))
        comparisons.append(row)

    record = {"dataset": name, "labels": labels, "seed": seed, "max_f1_difference_from_core": float(f1_difference),
              "comparisons": comparisons, "forests": forests, "seconds": time.time() - start}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)
    return str(path), f"{record['seconds']:.0f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(ORDER))
    parser.add_argument("--labels", nargs="+", default=["top8", "min20"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--outer", type=int, default=32)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    jobs = list(jobs_for(args.datasets, args.labels, args.seeds))
    print(f"{len(jobs)} jobs", flush=True)
    done = Parallel(n_jobs=args.outer, verbose=10)(
        delayed(run_job)(*job, args.inner, args.overwrite) for job in jobs)
    for path, status in done:
        print(status, path, flush=True)


if __name__ == "__main__":
    main()
