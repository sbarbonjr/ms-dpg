"""Intensity, set overlaps and structure on new inputs."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from msdpg import MSDPG
from msdpg.datasets import make_scenario
from msdpg.measures import active_predicates, spf

OFF = ~np.eye(4, dtype=bool)


@pytest.fixture(scope="module", params=["native", "br"])
def fitted(request):
    X, Y = make_scenario("D1", n_samples=300)
    forest = RandomForestClassifier(n_estimators=15, random_state=0)
    model = forest if request.param == "native" else MultiOutputClassifier(forest)
    model.fit(X, Y)
    return MSDPG().fit(model, X), model, X


def test_intensity_follows_its_definition_and_is_bounded_by_spf(fitted):
    exp, _, _ = fitted
    records, masses, _ = exp.extraction()
    active = [active_predicates(gains) for gains in exp.gains]
    spi, coverage = exp.spi_matrix(), exp.spf_matrix()
    for a, b in np.argwhere(OFF):
        expected = 0.0
        for record in records:
            own = set(record["predicates"]) & active[b]
            if record["label"] == b and own:
                expected += record["mass"] * len(own & active[a]) / len(own)
        assert spi[a, b] == pytest.approx(expected / masses[b], abs=1e-12)
        assert coverage[a, b] == pytest.approx(spf(records, exp.gains, a, b), abs=1e-12)
    assert (spi[OFF] <= coverage[OFF] + 1e-12).all()


def test_set_overlaps(fitted):
    exp, _, _ = fitted
    active = [active_predicates(gains) for gains in exp.gains]
    gain, containment, jaccard = (
        exp.overlap_matrix(kind) for kind in ("gain", "containment", "jaccard")
    )
    for a, b in np.argwhere(OFF):
        shared = active[a] & active[b]
        assert containment[a, b] == pytest.approx(len(shared) / len(active[b]))
        assert jaccard[a, b] == pytest.approx(len(shared) / len(active[a] | active[b]))
        assert gain[a, b] == pytest.approx(
            sum(exp.gains[b][key] for key in shared)
            / sum(exp.gains[b][key] for key in active[b])
        )
    with pytest.raises(ValueError, match="kind"):
        exp.overlap_matrix("cosine")


def test_training_rows_reproduce_the_in_bag_structure_without_bootstrap():
    X, Y = make_scenario("D4", n_samples=200)
    forest = RandomForestClassifier(n_estimators=10, bootstrap=False, random_state=0)
    exp = MSDPG().fit(forest.fit(X, Y), X)
    np.testing.assert_allclose(exp.spf_matrix(X), exp.spf_matrix())
    np.testing.assert_allclose(exp.spi_matrix(X), exp.spi_matrix())


def test_mass_on_new_inputs_equals_the_sum_of_predicted_probabilities(fitted):
    exp, model, _ = fitted
    X_new, _ = make_scenario("D1", n_samples=80, random_state=1)
    weights = exp._graph.trace_weights(X_new)
    mass = sum(
        w * np.nan_to_num(t.probabilities)
        for w, t in zip(weights, exp.traces, strict=True)
    )
    predicted = [p[:, 1].sum() for p in model.predict_proba(X_new)]
    np.testing.assert_allclose(mass, 15 * np.array(predicted))
    with pytest.raises(ValueError, match="features"):
        exp.spf_matrix(X_new[:, :3])


def test_explanation_exposes_the_measures(fitted):
    exp, _, X = fitted
    explanation = exp.explain()
    np.testing.assert_allclose(explanation.spi, exp.spi_matrix())
    np.testing.assert_allclose(explanation.gain_overlap, exp.overlap_matrix("gain"))
    np.testing.assert_allclose(explanation.spf_on(X[:50]), exp.spf_matrix(X[:50]))
