"""Active predicates, TC, and containment from fractional sink records."""

from __future__ import annotations

import numpy as np


def active_predicates(gains: dict, top_percent: float = 25, minimum_fraction: float = .05):
    positive = {key: value for key, value in gains.items() if value > 0}
    if not positive:
        return set()
    threshold = np.percentile(list(positive.values()), 100 - top_percent)
    maximum = max(positive.values())
    return {key for key, value in positive.items() if value >= threshold and value >= minimum_fraction * maximum}


def tc(records: list[dict], gains: list[dict], source: int, target: int,
       top_percent: float = 25, minimum_fraction: float = .05) -> float:
    shared = active_predicates(gains[source], top_percent, minimum_fraction)
    shared &= active_predicates(gains[target], top_percent, minimum_fraction)
    target_records = [r for r in records if r["label"] == target]
    denominator = sum(r["mass"] for r in target_records)
    if denominator == 0:
        return 0.0
    numerator = sum(r["mass"] for r in target_records if set(r["predicates"]) & shared)
    return float(numerator / denominator)


def containment(records: list[dict], predicate_mass: list[dict], sink_mass: np.ndarray,
                child: int, parent: int, threshold: float = .01) -> float:
    supported = {key for key, mass in predicate_mass[parent].items() if mass / sink_mass[parent] >= threshold}
    child_records = [r for r in records if r["label"] == child]
    denominator = sum(r["mass"] for r in child_records)
    if denominator == 0:
        return 0.0
    return float(sum(r["mass"] for r in child_records if set(r["predicates"]) & supported) / denominator)
