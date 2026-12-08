import numpy as np

from qmae.simple_methods import ItemMean, LowRankCompletion, PersonMean, RidgeFromObserved


def _low_rank_data(seed=0, n=400, items=12, rank=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, rank)) @ rng.normal(size=(rank, items)) * 0.15 + 0.5
    x = np.clip(x + rng.normal(0, 0.02, size=x.shape), 0, 1)
    obs = rng.random(x.shape) > 0.2
    return x, np.where(obs, x, np.nan)


def test_structure_aware_methods_beat_the_item_mean_on_low_rank_data():
    truth, observed = _low_rank_data()
    train, test_truth, test_obs = observed[:300], truth[300:], observed[300:].copy()
    rng = np.random.default_rng(1)
    hide = ~np.isnan(test_obs) & (rng.random(test_obs.shape) < 0.3)
    test_in = np.where(hide, np.nan, test_obs)
    errors = {}
    for method in (ItemMean(), PersonMean(), RidgeFromObserved(1.0), LowRankCompletion(rank=2)):
        pred = method.train_on(train).impute(test_in)
        errors[method.name] = np.abs(pred[hide] - test_truth[hide]).mean()
    assert errors["low-rank completion"] < errors["item mean"]
    assert errors["ridge from observed items"] < errors["item mean"]


def test_methods_return_full_matrices_without_nans():
    _, observed = _low_rank_data()
    for method in (ItemMean(), PersonMean(), RidgeFromObserved(), LowRankCompletion()):
        out = method.train_on(observed).impute(observed)
        assert out.shape == observed.shape and not np.isnan(out).any()
