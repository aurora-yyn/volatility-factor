"""Forecasts based only on targets observed by each origin."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from .combination import _design, _dmspe_weights, _individual_predictions, _trimmed_mean
from .io import load_predictors, stock_columns

DAYS_PER_YEAR = 252
FACTORS = [f'{prefix}{j}' for prefix in ('VF', 'sVF') for j in range(1, 5)]
COMBINATIONS = ['MC', 'MDC', 'TMC', 'DMSPE_0.9', 'DMSPE_1']
SUBSETS = [c for size in range(5) for c in combinations(range(4), size)]
MULTI = ['+'.join('VF'+str(i+1) for i in c) or 'HAR' for c in SUBSETS] + ['BIC', 'LASSO']


def training_slice(t, h, window):
    """Row r predicts through r+h. Last usable row at close t is t-h."""
    stop = t - h + 1
    if stop < window or h < 1:
        raise ValueError('Insufficient completed targets or invalid horizon')
    return slice(stop-window, stop)


def combination_at(H, y, stocks, t, h, train):
    """Use a fixed 504-error validation block inside the outer window."""
    a, b = train.start, train.stop
    k = b - 504
    end = k - h + 1
    if end <= a or b-1+h > t:
        raise ValueError('Invalid DMSPE split')
    val = _individual_predictions(H[a:end], y[a:end], stocks[a:end], H[k:b], stocks[k:b])
    pred = _individual_predictions(H[train], y[train], stocks[train], H[t:t+1], stocks[t:t+1])[0]
    return [pred.mean(), np.median(pred), _trimmed_mean(pred),
            *(pred @ _dmspe_weights(val, y[k:b], xi) for xi in (.9, 1.))]


def eigen(matrix):
    p = len(matrix)
    return eigh(matrix, subset_by_index=(p-4, p-1), check_finite=False)[1][:, ::-1]


def single_factors(H, y, X, test_har, test_x, cov, sums, corr):
    """Partial out HAR by Frisch-Waugh-Lovell. Fit each factor separately."""
    har = np.linalg.lstsq(H, y, rcond=None)[0]
    cross = X.T @ (y - H @ har)
    var = cov.diagonal()
    beta = cross / np.where(var > 1e-10, var, 1)
    beta[X.max(axis=0) == X.min(axis=0)] = 0
    if corr:
        # Corr(X beta) differs from Corr(X) by row/column signs. Project
        # demeaned, scaled series, without a second standardization.
        v = eigen(cov / np.sqrt(np.outer(var, var)))
        sv = v * np.abs(beta[:, None])
    else:
        v = eigen(cov)
        sv = beta[:, None] * eigen(cov * beta[:, None] * beta[None, :])
    basis = np.column_stack([v, sv])
    proj = np.linalg.solve(H.T @ H, H.T @ X)
    explained = proj.T @ (H.T @ H) @ proj - np.outer(sums, sums) / len(y)
    denom = (basis.T @ (cov - explained) @ basis).diagonal()
    base = test_har @ har
    score = (test_x - test_har @ proj) @ basis
    return np.r_[base, base + score * ((basis.T @ cross) / denom)]


def multiple(H, y, Z, z):
    """Refit OLS for each subset. Select BIC and LASSO within the completed window."""
    from sklearn.linear_model import LassoCV
    design = np.column_stack([H, Z])
    gram, rhs = design.T @ design, design.T @ y
    forecasts, bic = [], []
    for subset in SUBSETS:
        ix = [0, 1, 2, 3] + [4+b for b in subset]
        coef = np.linalg.solve(gram[np.ix_(ix, ix)], rhs[ix])
        forecasts.append(z[ix] @ coef)
        bic.append(len(ix)*np.log(len(y)) + len(y)*np.log((y@y-coef@rhs[ix])/len(y)))
    fit = LassoCV(cv=5, random_state=42, max_iter=10000).fit(design, y)
    selected = tuple(np.flatnonzero(np.abs(fit.coef_[4:]) > 1e-5))
    return forecasts + [forecasts[np.argmin(bic)], forecasts[SUBSETS.index(selected)]]


def augment(A, B, y):
    """Benchmark and separate one-variable extensions, last row for prediction."""
    a, b = A[:len(y)], B[:len(y)]
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    proj = np.linalg.lstsq(a, b, rcond=None)[0]
    residuals = b - a @ proj
    slopes = residuals.T @ (y - a @ coef) / (residuals**2).sum(axis=0)
    base = A[-1] @ coef
    return np.r_[base, base + (B[-1] - A[-1] @ proj) * slopes]


def rolling(x, target, h, kind, years=5, groups=None, origins=None):
    """Forecasts indexed by the last observed day, immediately before target day one."""
    if not x.index.equals(target.index) or not x.index.is_monotonic_increasing:
        raise ValueError('Predictors and targets must have matching ordered dates')
    H, y = _design(x), target.to_numpy()
    S = np.ascontiguousarray(x[stock_columns(x)].values)
    w = years * DAYS_PER_YEAR
    columns = ['HAR'] + FACTORS
    if kind == 'market':
        columns += COMBINATIONS
    elif kind == 'multi':
        columns = MULTI
    elif kind == 'industry':
        industries = np.column_stack([x[c].mean(axis=1) for c in groups.values()])
        names = ['EPU', 'VIX', 'SKEW']
        controls = load_predictors().reindex(x.index).ffill()[[c.lower() for c in names]].to_numpy()
        columns = ['HAR'] + list(groups) + [p+s for p in names for s in ['', '-VF1', '-VF2', '-VF3', '-VF4']]
    elif kind not in ('component', 'corr'):
        raise ValueError(kind)
    if origins is None:
        origins = range(w+h-1, len(y))
    rows = []
    previous = None
    for t in origins:
        train = training_slice(t, h, w)
        i, j = train.start, train.stop
        X = S[train]
        # Refresh periodically to limit drift in rolling cross-products.
        if previous != i-1 or i % 128 == 0:
            gram, sums = X.T @ X, X.sum(axis=0)
        else:
            gram += np.outer(S[j-1], S[j-1]) - np.outer(S[i-1], S[i-1])
            sums += S[j-1] - S[i-1]
        previous = i
        cov = gram - np.outer(sums, sums)/w
        if kind == 'multi':
            v = eigen(cov)
            z = np.r_[H[t], (S[t]-sums/w) @ v]
            row = multiple(H[train], y[train], X@v-(sums@v)/w, z)
        elif kind == 'industry':
            span = slice(i, t+1)
            scores = S[span] @ eigen(cov)
            row = augment(H[span], industries[span], y[train])
            for control in controls[span].T:
                row = np.r_[row, augment(np.column_stack([H[span], control]), scores, y[train])]
        else:
            row = single_factors(H[train], y[train], X, H[t], S[t], cov, sums, kind == 'corr')
            if kind == 'market':
                row = np.r_[row, combination_at(H, y, S, t, h, train)]
        rows.append(row)
    frame = pd.DataFrame(rows, index=x.index[list(origins)], columns=columns)
    frame.index.name = 'date'
    frame.insert(0, 'actual', target.loc[frame.index])
    if not np.isfinite(frame.values).all():
        raise ValueError('Non-finite forecasts')
    return frame
