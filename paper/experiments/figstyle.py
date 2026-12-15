"""Shared matplotlib style for the manuscript figures.

Figures are drawn at the size they are printed (4.8 inches wide), so
the font sizes below are the sizes that appear in the PDF.  Latin Modern
matches the Computer Modern body text; symbols without a Latin Modern glyph
(lambda, <=, arrows) are written in mathtext, which uses Computer Modern.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

TEXT_WIDTH = 4.8          # inches

# One meaning per colour across the whole paper:
NATIVE = "#3973ac"        # native multi-output forest and its SPF
BR = "#d57a42"            # Binary Relevance forests
REFERENCE = "#9aa5b1"     # baselines, nulls and registered thresholds
RAISES_BOTH = "#2a8c7e"   # shared predicate with lift > 1 for both labels
SEPARATES = "#b5446e"     # shared predicate raising one label, lowering the other
DARK = "#102a43"          # medians, axes reference lines, text
NATIVE_TINT = "#dbe6f1"   # fill for native-forest predicates in diagrams
LABEL0 = "#6a51a3"        # scenario figure only: instances/conditions of label 0
LABEL1 = "#c49a00"        # scenario figure only: instances/conditions of label 1
BOTH_LABELS = "#2d2d2d"   # scenario figure only: instances carrying both labels
NO_LABEL = "#d4d8dd"      # scenario figure only: instances carrying neither label

# Backwards-compatible aliases.
BLUE, ORANGE, GREY = NATIVE, BR, REFERENCE

# TrueType copies of Latin Modern (experiments/fonts/make_ttf.py), so PDFs embed valid Type 42 fonts.
_LM = Path(__file__).resolve().parent / "fonts"


def apply() -> None:
    serif = ["DejaVu Serif"]
    files = [_LM / f"{name}.ttf" for name in ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic")]
    if all(f.exists() for f in files):         # otherwise DejaVu Serif, with the same layout
        for f in files:
            font_manager.fontManager.addfont(str(f))
        serif = ["Latin Modern Roman"] + serif
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.titlesize": 9,
        "axes.linewidth": .6,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "grid.linewidth": .5,
        "grid.alpha": .25,
        "legend.frameon": False,
        "pdf.fonttype": 42,          # embed TrueType, not Type 3 (publisher PDF checks)
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": .02,
    })
