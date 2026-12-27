"""Forecast evaluation for the main text and supplementary tables."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .evaluation import cw_adjustment, oos_r2, significance_stars
from .panels import HORIZONS, read
from .paths import TABLES_DIR, ensure_output_dirs


def evaluate(d, model, h, benchmark='HAR', mask=None):
    """Right-tail normal approximation with Bartlett HAC and h-1 lags.

    Zero-fill the centered score outside the regime so adjacent observations
    from different months do not become neighbors for HAC purposes.
    """
    take = np.ones(len(d), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    actual, pred, base = (d[c].values[take] for c in ['actual', model, benchmark])
    if not np.isfinite([actual, pred, base]).all() or not take.any():
        raise ValueError('Missing observations in forecast evaluation')
    f = cw_adjustment(actual, pred, base)
    z = np.zeros(len(d))
    z[take] = f - f.mean()
    var = z@z + 2*sum((1-j/h)*(z[j:]@z[:-j]) for j in range(1, h))
    if var <= 0:
        raise ValueError('Nonpositive HAC variance')
    t = f.sum()/np.sqrt(var)
    p = norm.sf(t)
    return dict(horizon=h, model=model, benchmark=benchmark, n_obs=len(f),
                oos_r2=100*oos_r2(actual, pred, base), mspe_adj=f.mean(),
                cw_stat=t, cw_pvalue=p, stars=significance_stars(p))


def write_table(name, specs, models, *, incremental=False):
    ensure_output_dirs()
    rows = []
    for spec in specs:
        for h in HORIZONS:
            d = read(spec, h)
            if spec == 'corr':
                # Individual-stock combinations are independent of PCA extraction.
                common = read('w5', h)
                pd.testing.assert_index_equal(d.index, common.index)
                np.testing.assert_allclose(d[['actual','HAR']], common[['actual','HAR']])
                d = d.join(common[[m for m in models if m not in d]])
            for model in models:
                bench = model.split('-')[0] if incremental else 'HAR'
                rows.append(dict(spec=spec, **evaluate(d, model, h, bench)))
    out = TABLES_DIR / (name + '.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out.name, len(rows), 'comparisons')
