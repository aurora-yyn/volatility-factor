"""Regression tests for date alignment and the published forecasting comparisons."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from volfactor.forecast import training_slice, combination_at
from volfactor.io import read_component_panel
from volfactor.panels import read, generate, SPECS, HORIZONS
from volfactor.paths import TABLES_DIR
from volfactor.results import evaluate


@pytest.mark.parametrize('h', HORIZONS)
def test_no_future_target_effect(h):
    n = 540 + h
    t = n - 1
    rng = np.random.default_rng(4)
    H = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    y = rng.normal(size=n)
    S = rng.normal(size=(n, 8))
    train = training_slice(t, h, 530)
    assert train.stop - 1 + h == t and train.stop - train.start == 530
    first = combination_at(H, y, S, t, h, train)
    y[t-h+1:] += 1000
    np.testing.assert_array_equal(first, combination_at(H, y, S, t, h, train))


def test_validation_gap(monkeypatch):
    from volfactor import forecast
    times = np.arange(1300)
    calls = []
    def record(H, y, X, Q, R):
        calls.append((y[-1], Q[0, 0], len(Q)))
        return np.ones((len(Q), 3))
    monkeypatch.setattr(forecast, '_individual_predictions', record)
    combination_at(times[:, None], times, times[:, None], 1281, 22, training_slice(1281, 22, 1260))
    assert calls == [(734, 756, 504), (1259, 1281, 1)]


@pytest.mark.parametrize('h,n', [(1, 1991), (5, 1983), (22, 1949)])
def test_forecast_dates_and_targets(h, n):
    market = read('w5', h)
    assert len(market) == n
    for spec in SPECS:
        frame = read(spec, h)
        shift = {'w4': -252, 'w6': 252}.get(spec, 0)
        assert len(frame) == n - shift
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        assert np.isfinite(frame.to_numpy()).all()
        np.testing.assert_allclose(frame.actual.tail(n-max(shift, 0)), market.actual.tail(n-max(shift, 0)))
        if not shift:
            pd.testing.assert_index_equal(frame.index, market.index)
            np.testing.assert_allclose(frame.HAR, market.HAR, atol=1e-9)
    result = evaluate(market, 'VF1', h)
    assert round(result['oos_r2'], 3) == {1: 1.500, 5: 2.218, 22: 3.699}[h]
    e = (market.actual-market.HAR)**2-(market.actual-market.VF1)**2+(market.HAR-market.VF1)**2
    fit = sm.OLS(e, np.ones(n)).fit(cov_type='HAC', cov_kwds={'maxlags': h-1, 'use_correction': False})
    assert result['cw_stat'] == pytest.approx(fit.tvalues.iloc[0], abs=1e-8)


def test_neutral_filter_and_minimum():
    raw = read_component_panel('neutral', replace_zeros=False)
    minima = raw.loc[:'2009-02-03'].where(raw > 0).min().dropna()
    assert len(minima) == 311
    expected = raw[minima.index].mask(raw[minima.index] == 0, minima, axis=1)
    pd.testing.assert_frame_equal(expected, read_component_panel('neutral'))


@pytest.mark.parametrize('spec', ['w5','corr','multi','industry','neutral','continuous_5'])
def test_first_and_last_forecast(spec):
    cached = read(spec, 22)
    fresh = generate(spec, 22, origins=[1281, 3229])
    pd.testing.assert_frame_equal(fresh, cached.iloc[[0,-1]], check_exact=False, atol=1e-7, rtol=0)


def test_finance_definitions():
    eq = pd.read_csv(TABLES_DIR/'section5_industry_factor_correlations.csv')
    pc = pd.read_csv(TABLES_DIR/'table11_note_values.csv')
    assert round(eq.query("industry == 'Finance'").abs_corr.item(), 3) == .964
    assert round(pc.finance_gc.item(), 3) == .956 and pc.finance_rank.item() == 6
