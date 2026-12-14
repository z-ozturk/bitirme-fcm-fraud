import numpy as np

from src.evaluation import bootstrap_average_precision, day_bootstrap_indices, paired_differences, summarise


def test_whole_days_are_resampled():
    days = np.repeat([0, 1, 2], [3, 5, 2])
    for index in day_bootstrap_indices(days, n_resamples=20, seed=0):
        drawn = days[index]
        for day in np.unique(drawn):
            # every drawn day appears with all its rows, possibly several times
            assert (drawn == day).sum() % (days == day).sum() == 0


def test_identical_models_have_zero_difference_and_a_better_model_wins():
    rng = np.random.default_rng(0)
    n = 3_000
    days = np.repeat(np.arange(30), n // 30)
    y = (rng.random(n) < 0.1).astype(int)
    good = y + rng.normal(0, 0.5, n)
    weak = y + rng.normal(0, 2.0, n)
    scores = {"good": good, "copy": good.copy(), "weak": weak}
    reps = bootstrap_average_precision(y, scores, days, n_resamples=200, seed=1)
    point = {m: float(reps[m].mean()) for m in scores}
    diff = paired_differences(reps, point, [("copy", "good"), ("good", "weak")]).set_index("model")
    assert diff.loc["copy", "ci_low"] == 0 and diff.loc["copy", "ci_high"] == 0
    assert diff.loc["good", "excludes_zero"] and diff.loc["good", "share_positive"] == 1.0
    table = summarise(reps, point)
    assert (table["ci_low"] <= table["ci_high"]).all()


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(2)
    days = np.repeat(np.arange(10), 50)
    y = (rng.random(500) < 0.2).astype(int)
    s = {"m": rng.random(500)}
    a = bootstrap_average_precision(y, s, days, 30, seed=5)
    b = bootstrap_average_precision(y, s, days, 30, seed=5)
    assert a.equals(b)
