"""Figures of the additional analyses, drawn at the size they are printed."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from experiments.figstyle import BR, DARK, NATIVE, REFERENCE, apply as apply_style
from experiments.additional_analyses.run import ROOT

FIGURES = ROOT / "generated" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
WIDTH = 5.15
ORDER = ["emotions", "scene", "yeast", "image", "birds", "genbase", "enron", "slashdot", "langlog"]


def sweeps():
    f = pd.read_csv(ROOT / "results/additional_analyses/synthetic.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.05), constrained_layout=True)
    g = f[(f.scenario == "D6") & (f.model == "native")].groupby("value")
    a.plot([0, 1], [0, 1], color=REFERENCE, ls="--", lw=.8, zorder=0)
    for key, label, colour, marker in (("spf", "SPF", NATIVE, "o"), ("gwo", "gain overlap", "#2a8c7e", "s"),
                                       ("cont", "containment", "#b5446e", "^"), ("cos", "gain cosine", "#c49a00", "D")):
        m = g[key].median()
        a.plot(m.index, m, color=colour, marker=marker, ms=3.5, label=label)
        a.fill_between(m.index, g[key].min(), g[key].max(), color=colour, alpha=.13, lw=0)
    a.set(xlabel="planted share of the mass of label 1", ylabel="score $0\\to1$", xlim=(0, 1), ylim=(0, 1.02), title="(a) mass share (D6)")
    a.legend(loc="upper left", handlelength=1.4, labelspacing=.25, borderaxespad=.2, fontsize=7)
    k = np.array([1, 2, 3, 4])
    b.plot(k, 1 / (k + 1), color=REFERENCE, ls="--", lw=.8)
    for model, colour in (("native", NATIVE), ("br", BR)):
        g = f[(f.scenario == "D7") & (f.model == model)].groupby("value")
        for key, style, marker in (("spf", "-", "o"), ("spi", ":", "s")):
            m = g[key].median()
            b.plot(k, m, color=colour, ls=style, marker=marker, ms=3.5)
            b.fill_between(k, g[key].min(), g[key].max(), color=colour, alpha=.13, lw=0)
    b.set(xlabel="private conditions of label 1", xticks=k, ylim=(0, .8), title="(b) degree (D7)")
    b.legend(handles=[Line2D([], [], color=DARK, ls="-", marker="o", ms=3.5, label="SPF"),
                      Line2D([], [], color=DARK, ls=":", marker="s", ms=3.5, label="SPI"),
                      Line2D([], [], color=NATIVE, lw=3, label="native"), Line2D([], [], color=BR, lw=3, label="BR")],
             ncol=2, loc="upper right", handlelength=1.6, columnspacing=.9, labelspacing=.25, borderaxespad=.2, fontsize=7)
    for ax in (a, b):
        ax.grid(alpha=.25)
    fig.savefig(FIGURES / "sweeps.pdf")


def nulls():
    f = pd.read_csv(ROOT / "results/additional_analyses/refit_nulls.csv", index_col=0).loc[ORDER]
    fixed = pd.read_csv(ROOT / "results/additional_analyses/fixed_null.csv", header=[0, 1], index_col=0)["null"].loc[ORDER]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.05), constrained_layout=True)
    x = np.arange(len(ORDER))
    for shift, key, colour in ((-.17, "native_hp", NATIVE), (.17, "br", BR)):
        ax.vlines(x + shift, f[f"{key}_obs"], f[f"{key}_joint"], color=colour, lw=1, alpha=.5)
        ax.scatter(x + shift, f[f"{key}_obs"], color=colour, s=22, zorder=3)
        ax.scatter(x + shift, f[f"{key}_joint"], facecolor="white", edgecolor=colour, s=22, zorder=3)
        ax.scatter(x + shift, fixed[key], color=colour, marker="_", s=55, zorder=3)
    ax.set(xticks=x, xticklabels=ORDER, ylim=(-.03, 1.03), ylabel="median SPF")
    ax.grid(axis="y", alpha=.25)
    ax.legend(handles=[Line2D([], [], color=NATIVE, lw=3, label="native"), Line2D([], [], color=BR, lw=3, label="BR"),
                       Line2D([], [], color=DARK, marker="o", ls="", ms=4.5, label="observed labels"),
                       Line2D([], [], markeredgecolor=DARK, markerfacecolor="white", marker="o", ls="", ms=4.5, label="permuted, refitted"),
                       Line2D([], [], color=DARK, marker="_", ls="", ms=7, label="permuted, fixed trees")],
              ncol=5, loc="lower center", bbox_to_anchor=(.5, 1), handlelength=1.1, columnspacing=1, fontsize=7)
    fig.savefig(FIGURES / "nulls_equal_hp.pdf")


def heldout():
    f = pd.read_csv(ROOT / "results/additional_analyses/heldout_pairs.csv")
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 4.9), sharex=True, sharey=True, constrained_layout=True)
    for ax, d in zip(axes.flat, ORDER):
        ax.plot([0, 1], [0, 1], color=REFERENCE, lw=.7, ls="--", zorder=0)
        for key, colour in (("br", BR), ("native", NATIVE)):
            part = f[(f.dataset == d) & (f.model == key)]
            ax.scatter(part.inbag, part.test, s=3, color=colour, alpha=.45, lw=0, rasterized=True)
        ax.set_title(d, fontsize=8)
        ax.grid(alpha=.25)
    fig.supxlabel("SPF on the in-bag mass", fontsize=8)
    fig.supylabel("SPF on the test mass", fontsize=8)
    fig.savefig(FIGURES / "heldout_scatter.pdf", dpi=300)


if __name__ == "__main__":
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    sweeps(); nulls(); heldout()
