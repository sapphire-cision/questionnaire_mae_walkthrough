"""Metrics with participant-level bootstrap intervals.

Resampling happens over participants. Answers given by the same person move together, so treating
each cell as an independent draw would make the intervals look tighter than the data supports. Each
replicate draws participants with replacement and weights every cell by how often its participant
was drawn. All methods in one comparison share the same replicates, so paired differences are
computed replicate by replicate.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MIN_ITEM_CELLS = 8


def participant_weights(pid: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """[reps, n_participants] draw counts; row 0 is all ones (the point estimate)."""
    n = int(pid.max()) + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(reps, n))
    counts = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
    return np.vstack([np.ones((1, n)), counts])


def weighted_mae(err: np.ndarray, w: np.ndarray) -> float:
    return float((w * np.abs(err)).sum() / w.sum())


def weighted_median_item_r(pred, truth, item, w) -> float:
    item_count = int(item.max()) + 1
    s = np.bincount(item, w, item_count)
    ok = s >= MIN_ITEM_CELLS

    def m(v):
        return np.bincount(item, w * v, item_count) / np.maximum(s, 1e-12)

    mp, mt = m(pred), m(truth)
    dp, dt = pred - mp[item], truth - mt[item]
    cov = np.bincount(item, w * dp * dt, item_count)
    vp = np.bincount(item, w * dp * dp, item_count)
    vt = np.bincount(item, w * dt * dt, item_count)
    ok &= (vp > 1e-12) & (vt > 1e-12)
    if not ok.any():
        return float("nan")
    return float(np.median(cov[ok] / np.sqrt(vp[ok] * vt[ok])))


def interval(values: np.ndarray) -> tuple[float, float, float]:
    """(point, low, high): point from replicate 0, 2.5 and 97.5 percentiles from the rest."""
    rest = values[1:][~np.isnan(values[1:])]
    if rest.size == 0:
        return float(values[0]), float("nan"), float("nan")
    return float(values[0]), float(np.percentile(rest, 2.5)), float(np.percentile(rest, 97.5))


def compare_imputers(
    preds: dict[str, np.ndarray],
    truth: np.ndarray,
    item: np.ndarray,
    pid: np.ndarray,
    reference: str,
    reps: int,
    seed: int,
) -> list[dict]:
    """Error and typical item correlation for each method, plus paired MAE difference against `reference`."""
    weights = participant_weights(pid, reps, seed)[:, pid]
    ref_err = np.abs(preds[reference] - truth)
    rows = []
    for name, pred in preds.items():
        err = np.abs(pred - truth)
        mae = np.array([weighted_mae(err, w) for w in weights])
        r = np.array([weighted_median_item_r(pred, truth, item, w) for w in weights])
        delta = np.array([weighted_mae(err, w) - weighted_mae(ref_err, w) for w in weights])
        rows.append(
            {
                "method": name,
                "mae": interval(mae),
                "median_item_r": interval(r),
                "mae_minus_reference": None if name == reference else interval(delta),
            }
        )
    return rows


def bootstrap_statistic(
    statistic: Callable[[np.ndarray], float], pid: np.ndarray, reps: int, seed: int
) -> tuple[float, float, float]:
    """Interval for any statistic of per-row weights (rows grouped by participant)."""
    weights = participant_weights(pid, reps, seed)[:, pid]
    return interval(np.array([statistic(w) for w in weights]))


def weighted_r2(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> float:
    """Mean R^2 over target columns with row weights w."""
    w = w[:, None]
    mean = (w * y).sum(0) / w.sum()
    resid_ss = (w * (y - yhat) ** 2).sum(0)
    total_ss = (w * (y - mean) ** 2).sum(0)
    return float(np.mean(1 - resid_ss / total_ss))
