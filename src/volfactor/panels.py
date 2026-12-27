"""Inputs to all rolling forecast experiments, including the appendix."""
import numpy as np
import pandas as pd
from .io import (load_panel, load_component_panel, load_industry_map, load_market_rv,
                 stock_columns, load_actual_lv)
from .forecast import rolling
from .paths import PREDICTIONS_DIR

HORIZONS = (1, 5, 22)
PARTIAL = ('extreme_neg', 'moderate_neg', 'neutral', 'moderate_pos', 'extreme_pos')
COMPONENTS = ('continuous', 'jump', 'bad', 'good')
TAU = tuple(f'{c}_{k}' for k in (4, 4.5, 5.5, 6) for c in ('continuous', 'jump'))
MAIN = ('w5', 'w4', 'w6', 'corr', 'multi', 'industry')
SPECS = MAIN + PARTIAL + COMPONENTS + TAU + ('continuous_5',)


INDUSTRY_LABELS = {
    "Oil and gas": "Oil",
    "Finance": "Finance",
    "Electricity": "Electricity",
    "Technology": "Technology",
    "Food": "Food",
    "Manufacturing": "Manufacturing",
    "Pharma & Chemicals": "Pharma & Chemicals",
    "Primary manufacturing": "Primary manufacturing",
    "Machinery": "Machinery",
    "Health": "Health",
    "Transportation": "Transportation",
    "Trade": "Trade",
    "Services": "Services",
    "Mining": "Mining",
}


def filename(spec, h):
    name = f'w5_h{h}_corr' if spec == 'corr' else f'{spec}_h{h}'
    return PREDICTIONS_DIR / f'{name}.csv'


def read(spec, h):
    return pd.read_csv(filename(spec, h), index_col='date', parse_dates=['date'])


def generate(spec, h, origins=None):
    if spec not in SPECS or h not in HORIZONS:
        raise ValueError((spec, h))
    years = int(spec[1]) if spec in ('w4', 'w5', 'w6') else 5
    groups = None
    if spec in MAIN:
        x, y = load_panel(h)
        kind = 'market' if spec.startswith('w') else spec
        if spec == 'industry':
            mapping = load_industry_map()
            groups = {INDUSTRY_LABELS[k]: mapping.loc[mapping.industry == k, 'ticker'].tolist()
                      for k in INDUSTRY_LABELS}
            if sorted(sum(groups.values(), [])) != sorted(stock_columns(x)):
                raise ValueError('Industry mapping does not match panel')
    else:
        kind = 'component'
        if spec == 'continuous_5':
            x, y = load_component_panel('continuous', h, shift=0, replace_zeros=True)
        elif spec in TAU:
            name, tau = spec.split('_')
            x, y = load_component_panel(name, h, tau=float(tau))
        else:
            x, y = load_component_panel(spec, h)
    dates = load_market_rv().index.get_indexer(x.index)
    if (dates < 0).any() or not (np.diff(dates) == 1).all():
        raise ValueError('Missing trading dates')
    np.testing.assert_allclose(y, load_actual_lv(h).loc[x.index], atol=1e-10)
    return rolling(x, y, h, kind, years, groups, origins)
