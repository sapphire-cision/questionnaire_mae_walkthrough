"""Simple comparison methods on a visit-by-item matrix.

Every method sees the same thing the model sees in matched evaluation: one visit's visible responses
on the [0, 1] scale, NaN elsewhere. Each is fit on training-split visits only.

* ItemMean: the training mean of each item. The floor every other method must clear.
* PersonMean: the mean of the visit's own visible responses, for every hidden item.
* RidgeFromObserved: per target item, ridge regression on the other items (mean-filled) plus
  missingness indicators.
* LowRankCompletion: alternating least squares on item-centred values; item factors are learned on
  training visits, and each evaluation visit's factors are solved from its visible cells only.
"""

from __future__ import annotations

import numpy as np


class ItemMean:
    name = "item mean"

    def train_on(self, x: np.ndarray) -> ItemMean:
        self.mean_ = np.nanmean(x, axis=0)
        self.mean_ = np.where(np.isnan(self.mean_), np.nanmean(x), self.mean_)
        return self

    def impute(self, x: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.mean_, x.shape).copy()


class PersonMean:
    name = "person mean"

    def train_on(self, x: np.ndarray) -> PersonMean:
        self.fallback_ = ItemMean().train_on(x)
        return self

    def impute(self, x: np.ndarray) -> np.ndarray:
        out = self.fallback_.impute(x)
        has = ~np.isnan(x).all(axis=1)
        row_mean = np.nanmean(x[has], axis=1)
        out[has] = row_mean[:, None]
        return out


def _ridge(a: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge with an unpenalised intercept; returns weights with intercept last."""
    a1 = np.hstack([a, np.ones((a.shape[0], 1))])
    penalty = alpha * np.eye(a1.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(a1.T @ a1 + penalty, a1.T @ y)


def _apply(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.hstack([a, np.ones((a.shape[0], 1))]) @ w


class RidgeFromObserved:
    name = "ridge from observed items"

    def __init__(self, alpha: float = 3.0) -> None:
        self.alpha = alpha

    def _features(self, x: np.ndarray, drop: int) -> np.ndarray:
        keep = np.arange(x.shape[1]) != drop
        sub = x[:, keep]
        filled = np.where(np.isnan(sub), self.means_[keep], sub)
        return np.hstack([filled, np.isnan(sub).astype(float)])

    def train_on(self, x: np.ndarray) -> RidgeFromObserved:
        self.means_ = ItemMean().train_on(x).mean_
        self.weights_ = []
        for j in range(x.shape[1]):
            rows = ~np.isnan(x[:, j])
            if rows.sum() < 10:
                self.weights_.append(None)
                continue
            self.weights_.append(_ridge(self._features(x[rows], j), x[rows, j], self.alpha))
        return self

    def impute(self, x: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(self.means_, x.shape).copy()
        for j, w in enumerate(self.weights_):
            if w is not None:
                out[:, j] = _apply(self._features(x, j), w)
        return np.clip(out, 0.0, 1.0)


class LowRankCompletion:
    name = "low-rank completion"

    def __init__(self, rank: int = 4, lam: float = 1.0, iters: int = 40, seed: int = 0) -> None:
        self.rank, self.lam, self.iters, self.seed = rank, lam, iters, seed

    def _row_factors_for(self, xc: np.ndarray, obs: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = np.zeros((xc.shape[0], self.rank))
        eye = self.lam * np.eye(self.rank)
        for i in range(xc.shape[0]):
            vo = v[obs[i]]
            u[i] = np.linalg.solve(vo.T @ vo + eye, vo.T @ xc[i, obs[i]])
        return u

    def train_on(self, x: np.ndarray) -> LowRankCompletion:
        self.means_ = ItemMean().train_on(x).mean_
        obs = ~np.isnan(x)
        xc = np.where(obs, x - self.means_, 0.0)
        rng = np.random.default_rng(self.seed)
        v = rng.normal(0, 0.1, size=(x.shape[1], self.rank))
        eye = self.lam * np.eye(self.rank)
        for _ in range(self.iters):
            u = self._row_factors_for(xc, obs, v)
            for j in range(x.shape[1]):
                uo = u[obs[:, j]]
                v[j] = np.linalg.solve(uo.T @ uo + eye, uo.T @ xc[obs[:, j], j])
        self.item_factors_ = v
        return self

    def row_factors(self, x: np.ndarray) -> np.ndarray:
        obs = ~np.isnan(x)
        xc = np.where(obs, x - self.means_, 0.0)
        return self._row_factors_for(xc, obs, self.item_factors_)

    def impute(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.means_ + self.row_factors(x) @ self.item_factors_.T, 0.0, 1.0)


def mean_filled_features(x: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Raw-item features for probes: values with missing filled by training means, plus indicators."""
    return np.hstack([np.where(np.isnan(x), means, x), np.isnan(x).astype(float)])


class RidgeProbe:
    """Multi-output ridge from features to targets, used by the embedding probes."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def train_on(self, a: np.ndarray, y: np.ndarray) -> RidgeProbe:
        self.mu_, self.sd_ = a.mean(0), a.std(0) + 1e-6
        self.w_ = _ridge((a - self.mu_) / self.sd_, y, self.alpha)
        return self

    def impute(self, a: np.ndarray) -> np.ndarray:
        return _apply((a - self.mu_) / self.sd_, self.w_)
