"""Correctness tests for src.weighted_fcm on synthetic data with a known answer.

The synthetic data have three well-separated Gaussian clusters in four
informative columns and six pure-noise columns. All columns are standardised,
as in the real pipeline, so the noise columns are not small in scale: they
differ only in carrying no cluster structure.

Run from the project root:
    python -m pytest tests -q
"""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from src.weighted_fcm import WeightedFCM, fuzzifier_upper_bound

N_INFORMATIVE, N_NOISE = 4, 6


def make_data(seed: int = 0, n_per_cluster: int = 300):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-6, 6, size=(3, N_INFORMATIVE))
    informative = np.vstack([c + rng.normal(0, 1, size=(n_per_cluster, N_INFORMATIVE)) for c in centres])
    noise = rng.uniform(-1, 1, size=(3 * n_per_cluster, N_NOISE))
    X = np.hstack([informative, noise])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    labels = np.repeat(np.arange(3), n_per_cluster)
    return X, labels


@pytest.fixture(scope="module")
def fitted():
    X, labels = make_data()
    # m = 1.5 lies below the fuzzifier upper bound of this data set (about 1.8).
    model = WeightedFCM(n_clusters=3, m=1.5, beta=2.0, random_state=1).fit(X)
    return model, X, labels


def test_informative_columns_receive_higher_weights(fitted):
    model, _, _ = fitted
    informative, noise = model.weights_[:N_INFORMATIVE], model.weights_[N_INFORMATIVE:]
    assert informative.min() > noise.max()


def test_clusters_are_recovered(fitted):
    model, _, labels = fitted
    assert adjusted_rand_score(labels, model.memberships_.argmax(axis=1)) > 0.95


def test_constraints_hold(fitted):
    model, _, _ = fitted
    np.testing.assert_allclose(model.memberships_.sum(axis=1), 1.0, atol=1e-10)
    assert model.weights_.sum() == pytest.approx(1.0)
    assert (model.weights_ >= 0).all() and (model.memberships_ >= 0).all()


def test_objective_does_not_increase(fitted):
    # Each update minimises J with the other quantities fixed, so J is non-increasing.
    history = fitted[0].objective_history_
    assert (np.diff(history) <= 1e-8 * np.abs(history[:-1])).all()


def test_converges(fitted):
    assert fitted[0].converged_


def test_predict_uses_fixed_parameters(fitted):
    model, X, _ = fitted
    centres, weights = model.cluster_centers_.copy(), model.weights_.copy()
    predicted = model.predict_memberships(X)
    np.testing.assert_allclose(predicted, model.memberships_, atol=1e-5)
    np.testing.assert_array_equal(model.cluster_centers_, centres)
    np.testing.assert_array_equal(model.weights_, weights)


def test_same_seed_gives_same_result():
    X, _ = make_data()
    a = WeightedFCM(n_clusters=3, m=1.5, random_state=7).fit(X)
    b = WeightedFCM(n_clusters=3, m=1.5, random_state=7).fit(X)
    np.testing.assert_array_equal(a.weights_, b.weights_)


def test_beta_controls_how_concentrated_the_weights_are():
    X, _ = make_data()
    sharp = WeightedFCM(n_clusters=3, m=1.5, beta=1.5, random_state=1).fit(X).weights_
    flat = WeightedFCM(n_clusters=3, m=1.5, beta=8.0, random_state=1).fit(X).weights_
    assert sharp.max() > flat.max()
    assert flat.max() / flat.min() < sharp.max() / sharp.min()


def test_point_on_a_centre_gets_full_membership(fitted):
    model, _, _ = fitted
    memberships = model.predict_memberships(model.cluster_centers_[:1])
    assert not np.isnan(memberships).any()
    assert memberships[0].max() == pytest.approx(1.0)


def test_xie_beni_prefers_the_true_number_of_clusters():
    # Equidistant cluster centres, so that no two clusters are closer than the
    # others (Xie-Beni favours merging the two closest clusters when they are).
    rng = np.random.default_rng(0)
    centres = 8.0 * np.eye(3, N_INFORMATIVE)
    informative = np.vstack([c + rng.normal(0, 1, size=(300, N_INFORMATIVE)) for c in centres])
    X = np.hstack([informative, rng.uniform(-1, 1, size=(900, N_NOISE))])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    scores = {c: WeightedFCM(n_clusters=c, m=1.5, random_state=1).fit(X).xie_beni(X) for c in (2, 3, 4, 5)}
    assert min(scores, key=scores.get) == 3


def test_fuzzifier_bound_predicts_collapse():
    # Below the bound the clusters are found; clearly above it all centres collapse
    # onto the grand mean and every membership is 1/c (Yu, Cheng and Huang, 2004).
    # The bound is computed at equal weights, so the test keeps a margin above it.
    X, labels = make_data()
    bound = fuzzifier_upper_bound(X)
    below = WeightedFCM(n_clusters=3, m=bound - 0.1, random_state=1).fit(X)
    above = WeightedFCM(n_clusters=3, m=bound + 0.3, random_state=1).fit(X)
    assert not below.collapsed_
    assert adjusted_rand_score(labels, below.memberships_.argmax(axis=1)) > 0.95
    assert above.collapsed_
    np.testing.assert_allclose(above.memberships_, 1 / 3, atol=1e-3)


def test_dispersion_offset_prevents_a_single_discrete_column_from_dominating():
    # A binary column that the clusters split perfectly has zero within-cluster
    # dispersion. Without the offset it takes almost all of the weight; with the
    # average-dispersion offset (de Amorim, 2016) the weights stay spread out.
    # The other columns are Gaussian noise, so the binary column is the only split.
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, size=(900, N_NOISE))
    binary = rng.integers(0, 2, size=(900, 1)).astype(float)
    X = np.hstack([noise, binary])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    plain = WeightedFCM(n_clusters=2, m=1.3, dispersion_offset=0, random_state=1).fit(X)
    offset = WeightedFCM(n_clusters=2, m=1.3, dispersion_offset="mean", random_state=1).fit(X)
    assert plain.weights_.max() > 0.9
    assert offset.weights_.max() < 0.5


# ----------------------------------------------------------------------
# Missing values: partial distance strategy (Hathaway and Bezdek, 2001)
# ----------------------------------------------------------------------

def make_block_missing_data(seed: int = 0, n: int = 1000, n_indicators: int = 3):
    """Two clusters in four columns; six noise columns missing together in 70% of rows.

    Returns the matrix with NaN (for the partial distance strategy) and the
    median-imputed matrix with explicit missingness indicators, i.e. the
    representation of the original proposal.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    informative = rng.normal(0, 1, (n, N_INFORMATIVE)) + 3.0 * labels[:, None]
    noise = rng.normal(0, 1, (n, N_NOISE))
    block = rng.random(n) < 0.7
    X_nan = np.hstack([informative, noise])
    X_nan[block, N_INFORMATIVE:] = np.nan
    X_nan = (X_nan - np.nanmean(X_nan, axis=0)) / np.nanstd(X_nan, axis=0)
    X_imputed = np.where(np.isnan(X_nan), np.nanmedian(X_nan, axis=0), X_nan)
    X_imputed = np.hstack([X_imputed, np.repeat(block[:, None].astype(float), n_indicators, axis=1)])
    X_imputed = (X_imputed - X_imputed.mean(axis=0)) / X_imputed.std(axis=0)
    return X_nan, X_imputed, labels, block


def test_imputation_with_missing_indicators_clusters_the_missingness_pattern():
    # Reproduces what happened on IEEE-CIS with median imputation: the clusters
    # follow which rows are missing, not the structure in the observed values.
    _, X_imputed, labels, block = make_block_missing_data()
    model = WeightedFCM(n_clusters=2, m=1.3, random_state=1).fit(X_imputed)
    assignment = model.memberships_.argmax(axis=1)
    assert adjusted_rand_score(block, assignment) > 0.9
    assert adjusted_rand_score(labels, assignment) < 0.1


def test_partial_distance_strategy_recovers_the_real_clusters():
    X_nan, _, labels, block = make_block_missing_data()
    model = WeightedFCM(n_clusters=2, m=1.3, random_state=1).fit(X_nan)
    assignment = model.memberships_.argmax(axis=1)
    assert adjusted_rand_score(labels, assignment) > 0.95
    assert abs(adjusted_rand_score(block, assignment)) < 0.05
    # Informative columns outrank the sparsely observed noise columns.
    assert model.weights_[:N_INFORMATIVE].min() > model.weights_[N_INFORMATIVE:].max()


def test_partial_distance_objective_does_not_increase():
    X_nan, _, _, _ = make_block_missing_data()
    history = WeightedFCM(n_clusters=2, m=1.3, random_state=1).fit(X_nan).objective_history_
    assert (np.diff(history) <= 1e-8 * np.abs(history[:-1])).all()


def test_partial_distance_handles_missing_values_at_prediction():
    X_nan, _, _, _ = make_block_missing_data()
    model = WeightedFCM(n_clusters=2, m=1.3, random_state=1).fit(X_nan)
    memberships = model.predict_memberships(X_nan[:50])
    assert not np.isnan(memberships).any()
    np.testing.assert_allclose(memberships, model.memberships_[:50], atol=1e-5)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        WeightedFCM(m=1.0)
    with pytest.raises(ValueError):
        WeightedFCM(beta=1.0)
    with pytest.raises(ValueError):
        WeightedFCM(dispersion_offset=-1.0)


def test_exact_fuzzifier_bound_matches_definition():
    """fuzzifier_upper_bound_yu follows Yu, Cheng and Huang (2004): unit-length deviations."""
    from src.weighted_fcm import fuzzifier_upper_bound_yu
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6)) * np.array([1.5, 1.0, 1.0, 1.0, 1.0, 1.0])
    deviations = X - X.mean(axis=0)
    unit = deviations / np.linalg.norm(deviations, axis=1, keepdims=True)
    lambda_max = np.linalg.eigvalsh(unit.T @ unit / len(X)).max()
    assert lambda_max < 0.5
    assert np.isclose(fuzzifier_upper_bound_yu(X), 1.0 / (1.0 - 2.0 * lambda_max))


def test_exact_fuzzifier_bound_infinite_for_one_dominant_direction():
    """With lambda_max >= 1/2 the rule gives no upper bound."""
    from src.weighted_fcm import fuzzifier_upper_bound_yu
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=300) * 10.0, rng.normal(size=300) * 0.1])
    assert np.isinf(fuzzifier_upper_bound_yu(X))
