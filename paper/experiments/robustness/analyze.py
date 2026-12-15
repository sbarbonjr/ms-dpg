"""Collate E3-E5 of PROTOCOL.md: matching and activity settings, Jaccard comparator, model size."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.figstyle import DARK, REFERENCE, TEXT_WIDTH, apply as apply_style
from experiments.robustness.run import DATASETS, MATCHING

apply_style()
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "robustness"
FIGURES = ROOT / "generated" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
ORDER = ["emotions", "scene", "yeast", "image", "birds", "genbase", "enron", "slashdot", "langlog"]
REFERENCE_SETTING = ("q32", 25, .05)
NAMES = {"round6": "exact thresholds", "q16": "16 bins", "q32": "32 bins", "q64": "64 bins"}


def off(matrix):
    matrix = np.asarray(matrix, dtype=float)
    return matrix[~np.eye(len(matrix), dtype=bool)]


def rank_agreement(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def collect():
    jobs = [json.loads(p.read_text()) for p in sorted((RESULTS / "raw").glob("*.json"))]
    rows, sizes, checks = [], [], []
    for job in jobs:
        settings = {(s["matching"], s["top"], s["minimum"]): s for s in job["settings"]}
        reference = settings[REFERENCE_SETTING]
        reference_excess = off(reference["native"]["spf"]) - off(reference["br"]["spf"])
        checks.append({"dataset": job["dataset"], "seed": job["seed"],
                       "f1_native_diff": job["f1_difference"]["native"], "f1_br_diff": job["f1_difference"]["br"],
                       "excess_diff": abs(float(np.median(reference_excess)) - job["reference_excess_stored"])})
        for model in ("native", "br"):
            sizes.append({"dataset": job["dataset"], "seed": job["seed"], "model": model, **job["size"][model]})
        for key, s in settings.items():
            excess = off(s["native"]["spf"]) - off(s["br"]["spf"])
            rows.append({"dataset": job["dataset"], "seed": job["seed"], "matching": key[0], "top": key[1],
                         "minimum": key[2], "excess": float(np.median(excess)),
                         "spf_native": float(np.median(off(s["native"]["spf"]))),
                         "spf_br": float(np.median(off(s["br"]["spf"]))),
                         "active_native": float(np.mean(s["native"]["active_size"])),
                         "active_br": float(np.mean(s["br"]["active_size"])),
                         "empty_native": s["native"]["empty_pairs"], "empty_br": s["br"]["empty_pairs"],
                         "rank_vs_reference": rank_agreement(excess, reference_excess),
                         "jaccard_excess": float(np.median(off(s["native"]["jaccard"]) - off(s["br"]["jaccard"]))),
                         "spf_jaccard_native": rank_agreement(off(s["native"]["spf"]), off(s["native"]["jaccard"]))})
    return pd.DataFrame(rows), pd.DataFrame(sizes), pd.DataFrame(checks)


def main():
    frame, sizes, checks = collect()
    print(len(checks), "jobs; max |F1 diff| native, BR:", checks.f1_native_diff.max(), checks.f1_br_diff.max(),
          "; max |reference excess diff|:", checks.excess_diff.max())
    keys = ["dataset", "matching", "top", "minimum"]
    summary = frame.groupby(keys).agg(
        excess=("excess", "median"), seeds_positive=("excess", lambda v: int((v > 0).sum())),
        spf_native=("spf_native", "median"), spf_br=("spf_br", "median"),
        active_native=("active_native", "median"), active_br=("active_br", "median"),
        empty_native=("empty_native", "median"), empty_br=("empty_br", "median"),
        rank_vs_reference=("rank_vs_reference", "median"), jaccard_excess=("jaccard_excess", "median"),
        spf_jaccard_native=("spf_jaccard_native", "median")).reset_index()
    summary.to_csv(RESULTS / "settings_summary.csv", index=False)

    rows = []
    for name in [d for d in ORDER if d in set(summary.dataset)]:
        part = summary[summary.dataset == name]
        ref = part[(part.matching == "q32") & (part.top == 25) & (part.minimum == .05)].iloc[0]
        rows.append({"dataset": name, "reference_excess": ref.excess,
                     "settings_same_sign": int((np.sign(part.excess) == np.sign(ref.excess)).sum()),
                     "settings": len(part), "min_excess": part.excess.min(), "max_excess": part.excess.max(),
                     **{f"excess_{m}": part[(part.matching == m) & (part.top == 25) & (part.minimum == .05)].excess.iloc[0]
                        for m in MATCHING},
                     "quantile_min_excess": part[part.matching != "round6"].excess.min(),
                     "quantile_max_excess": part[part.matching != "round6"].excess.max(),
                     "quantile_same_sign": int((np.sign(part[part.matching != "round6"].excess) == np.sign(ref.excess)).sum()),
                     "median_rank_vs_reference_quantile": part[part.matching != "round6"].rank_vs_reference.median(),
                     "jaccard_excess_reference": ref.jaccard_excess,
                     "jaccard_settings_positive": int((part.jaccard_excess > 0).sum()),
                     "spf_jaccard_native_reference": ref.spf_jaccard_native,
                     "active_native_reference": ref.active_native, "active_br_reference": ref.active_br,
                     "empty_native_reference": ref.empty_native, "empty_br_reference": ref.empty_br})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "dataset_summary.csv", index=False)
    model_size = sizes.groupby(["dataset", "model"])[["trees", "nodes", "leaves", "mean_depth", "max_depth"]].median()
    model_size.to_csv(RESULTS / "model_size.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(table.round(3).to_string(index=False))
    print(model_size.round(1).to_string())

    plot(summary)


def plot(summary):
    """Median excess per dataset under every setting."""
    colours = {"round6": REFERENCE, "q16": "#7fb3d5", "q32": "#3973ac", "q64": "#1b3f66"}
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.2))
    offsets = {"round6": -.27, "q16": -.09, "q32": .09, "q64": .27}
    present = [d for d in ORDER if d in set(summary.dataset)]
    for i, name in enumerate(present):
        part = summary[summary.dataset == name]
        for matching in MATCHING:
            values = part[part.matching == matching].excess.to_numpy()
            ax.scatter(np.full(len(values), i + offsets[matching]), values, s=7, color=colours[matching], lw=0,
                       label=NAMES[matching] if i == 0 else None)
        ref = part[(part.matching == "q32") & (part.top == 25) & (part.minimum == .05)].excess.iloc[0]
        ax.scatter([i + offsets["q32"]], [ref], s=36, marker="o", facecolor="none", edgecolor=DARK, lw=1,
                   label="reference setting" if i == 0 else None, zorder=3)
    ax.axhline(0, color=DARK, lw=.6)
    ax.set_xticks(range(len(present)), present)
    ax.set_ylabel("SPF excess (native − BR)")
    ax.grid(axis="y", alpha=.3)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, handletextpad=.2,
              columnspacing=.8, borderaxespad=.2)
    fig.savefig(FIGURES / "robustness_settings.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "robustness_settings.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot(pd.read_csv(RESULTS / "settings_summary.csv"))
    else:
        main()
