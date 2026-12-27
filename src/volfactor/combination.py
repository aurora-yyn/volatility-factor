# -*- coding: utf-8 -*-
"""Combination forecasts (§2.3).

All five combination methods share the same building block: an augmented HAR model
is fitted separately for **every stock** n::

    LV_{t,t+h} = c + β₁·RV_1Day + β₂·RV_5Day + β₃·RV_22Day + β_n·X_{n,t} + ε

which gives N = 332 forecasts that are then aggregated into one forecast:

======  ==========================================================
MC      mean combination
MDC     median combination
TMC     trimmed mean combination (drop one maximum and one minimum)
DMSPE   weights inversely proportional to the discounted MSPE, ξ = 1 or 0.9
======  ==========================================================

Implementation
--------------
Each rolling window requires 332 single-stock regressions. They are vectorized into
one least-squares problem with multiple right-hand sides via the Frisch–Waugh–Lovell
theorem: the target and every stock's LV are first residualized on the HAR design,

    β_n = (x̃_n' ỹ) / (x̃_n' x̃_n)

and the individual forecasts are recovered as
``pred_n = HAR forecast + β_n · (x_{n,test} − ĥ_{n,test})``. This is mathematically
identical to running the regressions one by one (see tests/test_combination.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import HAR_COLS, stock_columns


def _design(X: pd.DataFrame) -> np.ndarray:
    """HAR design matrix [1, RV_1Day, RV_5Day, RV_22Day]."""
    return np.column_stack([np.ones(len(X)), X[HAR_COLS].to_numpy()])


def _individual_predictions(
    H_tr: np.ndarray, y_tr: np.ndarray, Xs_tr: np.ndarray,
    H_ap: np.ndarray, Xs_ap: np.ndarray,
) -> np.ndarray:
    """Forecasts of all N augmented HAR models over the application period, via FWL.

    Returns
    -------
    ndarray, shape (len(H_ap), N)
    """
    coef_y, *_ = np.linalg.lstsq(H_tr, y_tr, rcond=None)      # (4,)
    coef_X, *_ = np.linalg.lstsq(H_tr, Xs_tr, rcond=None)     # (4, N)

    res_y = y_tr - H_tr @ coef_y                              # (T,)
    res_X = Xs_tr - H_tr @ coef_X                             # (T, N)

    beta = (res_X * res_y[:, None]).sum(axis=0) / (res_X ** 2).sum(axis=0)

    har_pred = H_ap @ coef_y                                  # (m,)
    x_hat = H_ap @ coef_X                                     # (m, N)
    return har_pred[:, None] + beta * (Xs_ap - x_hat)


def _trimmed_mean(v: np.ndarray) -> float:
    """Mean after dropping one maximum and one minimum.

    Exactly one extreme value is removed on each side; this is not a percentage trim.
    """
    if len(v) > 2:
        v = np.delete(v, [v.argmax(), v.argmin()])
    return float(v.mean())


def _dmspe_weights(
    val_preds: np.ndarray, val_actual: np.ndarray, xi: float
) -> np.ndarray:
    """Discounted mean squared prediction error weights.

    Earlier observations are discounted more (weights ξ^(T-1) … ξ⁰), and the final
    weights are inversely proportional to the discounted sum of squared errors::

        w_n ∝ 1 / Σ_t ξ^{T-t} (ŷ_{n,t} − y_t)²
    """
    discount = xi ** np.arange(len(val_actual))[::-1]
    errors = (val_preds - val_actual[:, None]) ** 2
    w = 1.0 / (errors * discount[:, None]).sum(axis=0)
    return w / w.sum()
