"""E2 of PROTOCOL.md: macro-F1 gap against SPF excess, from the stored per-seed results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.figstyle import DARK, REFERENCE, TEXT_WIDTH, apply as apply_style

apply_style()
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "robustness"
FIGURES = ROOT / "generated" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
ORDER = ["emotions", "scene", "yeast", "image", "birds", "genbase", "enron", "slashdot", "langlog"]
TOLERANCE = .015


def seeds():
    old = pd.read_csv(ROOT / "results/t4_real.csv")
    rows = [{"dataset": d, "seed": s, "excess": g.excess.median(),
             "gap": abs(g.native_macro_f1.iloc[0] - g.br_macro_f1.iloc[0])} for (d, s), g in old.groupby(["dataset", "seed"])]
    for path in sorted((ROOT / "results/extended_benchmarks/raw").glob("*__top8__s*.json")):
        job = json.loads(path.read_text())
        rows.append({"dataset": job["dataset"], "seed": job["seed"],
                     "excess": next(c["spf_excess"] for c in job["comparisons"] if c["comparison"] == "native vs br"),
                     "gap": abs(job["macro_f1"]["native"] - job["macro_f1"]["br"])})
    return pd.DataFrame(rows)


def main():
    frame = seeds()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "parity_seeds.csv", index=False)
    rows = []
    for name in ORDER:
        part = frame[frame.dataset == name]
        parity = part[part.gap <= TOLERANCE]
        rows.append({"dataset": name, "spearman_gap_excess": spearmanr(part.gap, part.excess).statistic,
                     "median_excess_all": part.excess.median(), "median_abs_gap": part.gap.median(),
                     "seeds_at_parity": len(parity),
                     "median_excess_parity_seeds": parity.excess.median() if len(parity) else np.nan,
                     "positive_parity_seeds": int((parity.excess > 0).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "parity_summary.csv", index=False)
    print(table.round(3).to_string(index=False))
    print("median within-dataset Spearman:", round(float(np.nanmedian(table.spearman_gap_excess)), 3))

    markers = "osD^vP*Xh"
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.4))
    colours = plt.get_cmap("tab10")
    for i, name in enumerate(ORDER):
        part = frame[frame.dataset == name]
        ax.scatter(part.gap, part.excess, s=14, marker=markers[i], color=colours(i), lw=0, alpha=.85, label=name)
    ax.axvline(TOLERANCE, color=REFERENCE, ls="--", lw=1)
    ax.axhline(0, color=DARK, lw=.6)
    ax.set_xscale("symlog", linthresh=.02)
    ax.set_xlim(-.001, .3)
    ax.set_xlabel("|macro-F1 gap| (symmetric log scale)")
    ax.set_ylabel("SPF excess (native − BR)")
    ax.grid(alpha=.3)
    ax.legend(ncol=1, fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False,
              handletextpad=.2, borderaxespad=0)
    fig.savefig(FIGURES / "parity_gap_excess.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "parity_gap_excess.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
