"""Collate the extended benchmark jobs into the tables required by PROTOCOL.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.extended_benchmarks.datasets import NEW_DATASETS
from experiments.t4_real_case import holm

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "extended_benchmarks"
TOLERANCE = 0.015
EXCESS = "native vs br"
EXISTING = ROOT / "results" / "t4_wilcoxon.csv"


def load_jobs():
    return [json.loads(path.read_text()) for path in sorted((RESULTS / "raw").glob("*.json"))]


def comparison_frame(jobs):
    rows = [{"dataset": j["dataset"], "labels": j["labels"], "seed": j["seed"], **c}
            for j in jobs for c in j["comparisons"]]
    return pd.DataFrame(rows)


def one_sided(values):
    """Wilcoxon test as in experiments/t4_real_case.py; undefined when every difference is zero."""
    values = np.asarray(values)
    if np.all(values == 0):
        return np.nan, 1.0
    statistic, p = wilcoxon(values, alternative="greater")
    return float(statistic), float(p)


def primary_table(jobs, frame):
    rows = []
    for (dataset, labels), group in pd.DataFrame(
            [{"dataset": j["dataset"], "labels": j["labels"], "seed": j["seed"], "n_train": j["n_train"],
              "n_features": j["n_features"], "n_labels": j["n_labels"], "cardinality": j["cardinality"],
              "f1_native": j["macro_f1"]["native"], "f1_br": j["macro_f1"]["br"]} for j in jobs]
    ).groupby(["dataset", "labels"]):
        excess = frame[(frame.dataset == dataset) & (frame["labels"] == labels) & (frame.comparison == EXCESS)]
        values = excess.sort_values("seed").spf_excess.to_numpy()
        statistic, p = one_sided(values)
        gap = np.abs(group.f1_native - group.f1_br)
        selected = frame[(frame.dataset == dataset) & (frame["labels"] == labels)]
        equal_hp = selected[selected.comparison == "native_hp vs br"].spf_excess.to_numpy()
        seed_only = selected[selected.comparison == "native_hp vs native_hp2"].spf_abs_diff.to_numpy()
        rows.append({"dataset": dataset, "labels": labels, "n_train": int(group.n_train.iloc[0]),
                     "n_features": int(group.n_features.iloc[0]), "n_labels": int(group.n_labels.iloc[0]),
                     "cardinality": group.cardinality.iloc[0], "f1_native": group.f1_native.median(),
                     "f1_br": group.f1_br.median(), "median_abs_f1_gap": gap.median(),
                     "seeds_at_parity": int((gap <= TOLERANCE).sum()),
                     "within_tolerance": bool(gap.median() <= TOLERANCE),
                     "median_spf_native": excess.median_spf_left.median(), "median_spf_br": excess.median_spf_right.median(),
                     "median_excess": float(np.median(values)), "excess_q1": float(np.quantile(values, .25)),
                     "excess_q3": float(np.quantile(values, .75)), "min_seed_excess": float(values.min()),
                     "seeds_positive": int((values > 0).sum()), "equal_hp_excess": float(np.median(equal_hp)),
                     "equal_hp_seeds_positive": int((equal_hp > 0).sum()),
                     "seed_only_abs_diff": float(np.median(seed_only)),
                     "joint_share": float(np.median(equal_hp) / np.median(values)) if np.median(values) > 0 else np.nan,
                     "wilcoxon_statistic": statistic, "p_one_sided": p})
    table = pd.DataFrame(rows)

    # Holm over the nine primary analyses: six new top8 plus the three existing ones.
    existing = pd.read_csv(EXISTING)
    new = table[table["labels"] == "top8"].set_index("dataset").loc[list(NEW_DATASETS)]
    names = list(new.index) + existing.dataset.tolist()
    adjusted = dict(zip(names, holm(np.concatenate([new.p_one_sided.to_numpy(), existing.p_one_sided.to_numpy()]))))
    table["p_holm"] = [adjusted[d] if m == "top8" else np.nan for d, m in zip(table.dataset, table["labels"])]
    return table, existing.assign(p_holm_nine=[adjusted[d] for d in existing.dataset])


def control_table(frame):
    values = ["spf_excess", "spf_abs_diff", "f1_left", "f1_right"] + (["shap_rho"] if "shap_rho" in frame else [])
    return frame.groupby(["dataset", "labels", "comparison"])[values].agg(["median", "count"]).reset_index()


def null_table(jobs):
    rows = [{"dataset": j["dataset"], "labels": j["labels"], "seed": j["seed"], **n} for j in jobs for n in j["nulls"]]
    return (pd.DataFrame(rows).groupby(["dataset", "labels", "version"])[["spf", "mean_abs_phi", "test_auc"]]
            .median().reset_index())


def shap_table():
    """Median over seeds of the TreeSHAP agreement from run_shap.py, with the coverage of valid labels."""
    rows = []
    for path in sorted((RESULTS / "shap").glob("*.json")):
        job = json.loads(path.read_text())
        rows += [{"dataset": job["dataset"], "labels": job["labels"], "seed": job["seed"], **c}
                 for c in job["comparisons"]]
    frame = pd.DataFrame(rows)
    frame["shap_rho"] = frame.shap_rho.astype(float)
    return (frame.groupby(["dataset", "labels", "comparison"])
            .agg(median_rho=("shap_rho", "median"), seeds_with_rho=("shap_rho", "count"),
                 valid_labels=("n_valid", "sum"), total_labels=("n_labels", "sum")).reset_index())


def main():
    jobs = load_jobs()
    frame = comparison_frame(jobs)
    shap_table().to_csv(RESULTS / "shap_agreement.csv", index=False)
    primary, existing = primary_table(jobs, frame)
    controls = control_table(frame)
    nulls = null_table(jobs)
    primary.to_csv(RESULTS / "primary.csv", index=False)
    existing.to_csv(RESULTS / "existing_with_holm_nine.csv", index=False)
    controls.to_csv(RESULTS / "controls.csv", index=False)
    nulls.to_csv(RESULTS / "nulls.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(len(jobs), "jobs")
    print(primary.drop(columns=["n_train", "wilcoxon_statistic"]).round(4).to_string(index=False))
    print(existing.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
