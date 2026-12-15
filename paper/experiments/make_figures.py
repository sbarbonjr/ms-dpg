"""Lift scatter of two emotions pairs, from the stored results, and the synthetic scenarios D1-D5."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.figstyle import (BOTH_LABELS, DARK, LABEL0, LABEL1, NO_LABEL, RAISES_BOTH, REFERENCE,
                                  SEPARATES, TEXT_WIDTH, apply as apply_style)
from matplotlib.patches import FancyBboxPatch, Rectangle

apply_style()

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def _predicate_text(row):
    parts = row.feature.split("_")
    descriptor = f"MFCC {parts[-1]}" if "MFCC" in parts else parts[-1]
    direction = r"$\leq$" if row.direction == "<=" else "$>$"
    return f"{descriptor} ({parts[0]}) {direction} {row.threshold:.3g}"


def lift_pairs():
    """Shared active predicates of two emotions pairs, placed by sink lift."""
    df = pd.read_csv(ROOT / "results/postreg_explanation/emotions_case_lifts.csv")
    colors = {"co": RAISES_BOTH, "sep": SEPARATES, "dep": REFERENCE}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.35), gridspec_kw={"wspace": .32})
    ticks = [.25, .5, .75, 1, 1.5, 2, 3, 4]
    for ax, (panel, letter) in zip(axes, (("case", "a"), ("contrast", "b"))):
        part = df[df.panel == panel].sort_values("combined_mass", ascending=False).reset_index(drop=True)
        x, y = part.lift_source.to_numpy(), part.lift_target.to_numpy()
        kind = np.where((x > 1) & (y > 1), "co", np.where((x < 1) & (y < 1), "dep", "sep"))
        size = 3 + 55 * part.combined_mass / part.combined_mass.max()
        xlim = (min(x.min(), 1) / 1.2, max(x.max(), 1) * 1.2)
        ylim = (min(y.min(), 1) / 1.2, max(y.max(), 1) * 1.2)
        for k in ("co", "sep", "dep"):
            m = kind == k
            ax.scatter(x[m], y[m], s=size[m], color=colors[k], alpha=.6, edgecolor="white", lw=.3, zorder=3)
        ax.axhline(1, color=DARK, lw=.6, zorder=2)
        ax.axvline(1, color=DARK, lw=.6, zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        for axis, (lo, hi) in ((ax.xaxis, xlim), (ax.yaxis, ylim)):
            axis.set_major_locator(plt.FixedLocator([t for t in ticks if lo <= t <= hi]))
            axis.set_major_formatter(plt.FormatStrFormatter("%g"))
            axis.set_minor_locator(plt.NullLocator())
        ax.grid()
        for (tx, ty, ha, va, text) in ((.97, .97, "right", "top", "raises both"), (.97, .03, "right", "bottom", "separates"),
                                       (.03, .97, "left", "top", "separates")):
            ax.text(tx, ty, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7, color="#486581", style="italic")
        source, target = part.source.iloc[0], part.target.iloc[0]
        ax.set_xlabel(f"Lift for {source}")
        ax.set_ylabel(f"Lift for {target}")
        ax.set_title(f"({letter}) {source} $\\rightarrow$ {target}\n"
                     f"$\\phi$ = {part.phi.iloc[0]:.2f}, SPF = {part.spf.iloc[0]:.2f}")
        share = part.combined_mass[kind == "sep"].sum() / part.combined_mass.sum()
        share_text = "<1%" if share < .01 else f"{share:.0%}"
        ax.text(.03, .03, f"separating mass {share_text}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
        # Number the largest raising-both and separating predicates; key below the panel.
        chosen = list(part.index[kind == "co"][:3]) + list(part.index[kind == "sep"][:3])
        key = []
        for n, i in enumerate(chosen, 1):
            ax.annotate(str(n), (x[i], y[i]), xytext=(3, 2), textcoords="offset points",
                        fontsize=7, weight="bold", color=DARK, zorder=4)
            key.append(f"{n}  {_predicate_text(part.loc[i])}  ({x[i]:.2f} | {y[i]:.2f})")
        ax.text(0, -.25, "\n".join(key), transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                linespacing=1.2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors["co"], alpha=.75, markersize=5,
                          label="shared predicate raising both labels"),
               plt.Line2D([], [], marker="o", ls="", color=colors["sep"], alpha=.75, markersize=5,
                          label="raising one label, lowering the other")]
    sizes = [plt.Line2D([], [], marker="o", ls="", color=REFERENCE, alpha=.75, markeredgecolor="white",
                        markeredgewidth=.3, markersize=np.sqrt(3 + 55 * f), label=f"{f:.0%}")
             for f in (.1, .5, 1.0)]
    first = fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.25))
    fig.add_artist(first)
    sizes.insert(0, plt.Line2D([], [], ls="", label="point size = sink mass, % of the largest in the panel:"))
    fig.legend(handles=sizes, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.16), handletextpad=.25,
               columnspacing=.9, handlelength=.8)
    save(fig, "emotions_lift_scatter")


SCENARIOS = {
    # rows: features shown; label conditions as (feature, lower, upper); shared: outlined conditions;
    # plane: (x feature, y feature, cuts on x, cuts on y) for the data panel.
    "G1": {"rows": [0, 1, 2], "y0": [(0, 0, None), (1, 0, None)], "y1": [(0, 0, None), (2, 0, None)],
           "shared": [(0, 0, None)], "plane": (0, 1, [0], [0])},
    "G2": {"rows": [1, 3], "y0": [(1, 0, None)], "y1": [(3, 0, None)], "shared": [], "corr": (1, 3),
           "plane": (1, 3, [0], [0])},
    "G3": {"rows": [4, 5], "y0": [(4, 0, None)], "y1": [(5, 0, None)], "shared": [], "plane": (4, 5, [0], [0])},
    "G4": {"rows": [6, 7], "y0": [(6, 0, None)], "y1": [(6, 0, None), (7, 0, None)],
           "shared": [(6, 0, None)], "plane": (6, 7, [0], [0])},
    "G5": {"rows": [8], "y0": [(8, .5, None)], "y1": [(8, None, -.5)], "shared": [],
           "plane": (8, 9, [-.5, .5], [])},
}


def scenarios():
    """Decision rules (top) and training data (bottom) of the five synthetic scenarios."""
    from dpg_mtl.generators import generate
    span, lane, bar_h = 3.0, .2, .3
    fig, axes = plt.subplots(2, 5, figsize=(TEXT_WIDTH, 2.15),
                             gridspec_kw={"height_ratios": [.6, 1.05], "hspace": .38, "wspace": .3})
    for col, (name, spec) in enumerate(SCENARIOS.items()):
        ax = axes[0, col]
        rows = spec["rows"]
        offset = 1 - (len(rows) - 1) / 2          # centre the rows vertically
        ypos = {f: offset + i for i, f in enumerate(reversed(rows))}
        for f, y in ypos.items():
            ax.plot([-span, span], [y, y], color=REFERENCE, lw=.5, zorder=1)
            ax.text(-span + .08, y + .3, f"$x_{{{f}}}$", fontsize=7.5, ha="left", va="center", color=DARK)
        for key, color, dy in (("y0", LABEL0, lane), ("y1", LABEL1, -lane)):
            for f, lo, hi in spec[key]:
                a, b = (-span if lo is None else lo), (span if hi is None else hi)
                ax.add_patch(Rectangle((a, ypos[f] + dy - bar_h / 2), b - a, bar_h, facecolor=color,
                                       edgecolor="none", alpha=.85, zorder=2))
                for t in (lo, hi):
                    if t is not None:
                        ax.plot([t, t], [ypos[f] - .45, ypos[f] + .45], color=DARK, lw=.6, zorder=3)
        for f, lo, hi in spec["shared"]:
            a, b = (-span if lo is None else lo), (span if hi is None else hi)
            ax.add_patch(FancyBboxPatch((a + .05, ypos[f] - .43), b - a - .1, .86,
                                        boxstyle="round,pad=0,rounding_size=.12", facecolor="none",
                                        edgecolor=DARK, lw=.9, ls=(0, (2, 1.2)), zorder=4))
        ax.set_xlim(-span, span)
        ax.set_ylim(-.5, 2.5)
        ax.set_yticks([])
        ax.set_xticks([-2, 0, 2])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(name.replace("G", "D"))

        ax = axes[1, col]
        X, Y = generate(name, 0)
        idx = np.random.default_rng(0).choice(len(X), 450, replace=False)
        fx, fy, cx, cy = spec["plane"]
        y0, y1 = Y[idx, 0].astype(bool), Y[idx, 1].astype(bool)
        groups = [(~y0 & ~y1, NO_LABEL, 3.5), (y0 & ~y1, LABEL0, 4.5), (~y0 & y1, LABEL1, 4.5),
                  (y0 & y1, BOTH_LABELS, 4.5)]
        for mask, color, size in groups:
            ax.scatter(X[idx, fx][mask], X[idx, fy][mask], s=size, color=color, lw=0, alpha=.9, zorder=2)
        for c in cx:
            ax.axvline(c, color=DARK, lw=.6, ls="--", zorder=3)
        for c in cy:
            ax.axhline(c, color=DARK, lw=.6, ls="--", zorder=3)
        if "corr" in spec:
            ax.text(-2.75, 2.65, r"$\rho=.9$", fontsize=7, ha="left", va="top", color=DARK,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none", alpha=.85), zorder=4)
        ax.set_xlim(-span, span); ax.set_ylim(-span, span)
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
        ax.set_aspect("equal")
        ax.set_xlabel(f"$x_{{{fx}}}$", labelpad=1)
        ax.set_ylabel(f"$x_{{{fy}}}$", labelpad=0)
        if col:
            ax.tick_params(labelleft=False)
    handles = [plt.Line2D([], [], marker="s", ls="", color=LABEL0, markersize=5, label="label 0"),
               plt.Line2D([], [], marker="s", ls="", color=LABEL1, markersize=5, label="label 1"),
               plt.Line2D([], [], marker="o", ls="", color=BOTH_LABELS, markersize=4, label="both labels"),
               plt.Line2D([], [], marker="o", ls="", color=NO_LABEL, markersize=4, label="neither"),
               plt.Line2D([], [], color=DARK, lw=.9, ls=(0, (2, 1.2)), label="shared condition")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.06), handletextpad=.3,
               columnspacing=1.0)
    save(fig, "synthetic_scenarios")


if __name__ == "__main__":
    lift_pairs()
    scenarios()
