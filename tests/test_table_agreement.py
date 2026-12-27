"""Cross-check the rolling implementation against independent fits and table identities."""
import numpy as np
import pandas as pd
import pytest

from volfactor.factors import extract_pca, extract_spca_residual
from volfactor.forecast import COMBINATIONS
from volfactor.io import HAR_COLS, load_panel, stock_columns
from volfactor.panels import HORIZONS, read
from volfactor.paths import TABLES_DIR


@pytest.mark.parametrize('corr', [False, True])
def test_direct_fit_at_22_days(corr):
    """Compute eight 22-day forecasts explicitly, without rolling cross-products."""
    x, y = load_panel(22)
    stocks = stock_columns(x)
    t = len(x)-1
    training = slice(t-22-1260+1, t-22+1)
    a, b = x.iloc[training], x.iloc[[t]]
    y_train = y.iloc[training]
    pca = extract_pca(a[stocks], b[stocks], use_correlation=corr)
    spca = extract_spca_residual(a, y_train, b, use_correlation=corr)
    saved = read('corr' if corr else 'w5', 22).loc[x.index[t]]
    for train, test in [pca, spca]:
        for factor in train:
            design = np.column_stack([np.ones(len(a)), a[HAR_COLS], train[factor]])
            coef = np.linalg.lstsq(design, y_train, rcond=None)[0]
            z = np.r_[1., b[HAR_COLS].values[0], test[factor].iloc[0]]
            assert z @ coef == pytest.approx(saved[factor], abs=1e-8, rel=0)


def test_shared_stock_combinations():
    """Changing the PCA basis has no effect on the five combinations."""
    main = pd.read_csv(TABLES_DIR/'table4_table9_oos_r2.csv').query("spec == 'w5'")
    corr = pd.read_csv(TABLES_DIR/'table10_correlation_matrix.csv')
    def combinations(frame):
        return frame[frame.model.isin(COMBINATIONS)].drop(columns='spec').reset_index(drop=True)
    assert len(combinations(main)) == 15
    pd.testing.assert_frame_equal(combinations(main), combinations(corr))


def test_regime_partition_recovers_table4():
    d = pd.read_csv(TABLES_DIR/'table5_regime_analysis.csv')
    reference = pd.read_csv(TABLES_DIR/'table4_table9_oos_r2.csv').query("spec == 'w5'")
    assert len(d) == 36
    for (h, m), rows in d.groupby(['horizon', 'model']):
        target = reference.query("horizon == @h and model == @m").iloc[0]
        assert rows.n_obs.sum() == target.n_obs
        assert np.average(rows.oos_r2, weights=rows.HAR_SSE) == pytest.approx(target.oos_r2, abs=1e-8)


def test_table16_has_five_complete_panels():
    f = pd.read_csv(TABLES_DIR/'table16_partial_variances.csv')
    counts = f.groupby(['spec', 'horizon']).model.nunique()
    assert len(counts) == 5*len(HORIZONS) and (counts == 8).all()
    assert len(f) == 120 and f.cw_pvalue.between(0, 1).all()
