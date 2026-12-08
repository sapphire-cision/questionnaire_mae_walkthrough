import numpy as np

from qmae.metrics import compare_imputers, participant_weights, weighted_median_item_r


def test_first_bootstrap_row_is_the_point_estimate():
    pid = np.array([0, 0, 1, 2, 2, 2])
    w = participant_weights(pid, reps=10, seed=0)
    assert (w[0] == 1).all() and w.shape == (11, 3)
    assert (w[1:].sum(axis=1) == 3).all()


def test_perfect_predictions_score_zero_error_and_unit_correlation():
    rng = np.random.default_rng(0)
    truth = rng.random(200)
    item = np.repeat(np.arange(4), 50)
    pid = np.tile(np.arange(50), 4)
    rows = compare_imputers(
        {"m": truth.copy(), "noisy": truth + rng.normal(0, 0.3, 200)},
        truth,
        item,
        pid,
        "m",
        reps=50,
        seed=1,
    )
    assert rows[0]["mae"][0] == 0.0
    assert abs(rows[0]["median_item_r"][0] - 1.0) < 1e-9
    assert rows[1]["mae_minus_reference"][1] > 0  # the paired interval excludes zero
    assert weighted_median_item_r(truth, truth, item, np.ones(200)) == 1.0
