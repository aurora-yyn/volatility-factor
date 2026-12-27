"""Table 5 and Figure 6. Partition the same sVF forecasts as Table 4."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from volfactor.io import load_panel
from volfactor.panels import read, HORIZONS
from volfactor.paths import FIGURES_DIR, TABLES_DIR, ensure_output_dirs
from volfactor.results import evaluate


def regimes():
    rows = []
    for h in HORIZONS:
        d = read('w5', h)
        x, _ = load_panel(h)
        rv = np.exp(x.loc[d.index, 'RV_1Day']/2)
        masks = {'low': rv < .075, 'normal': rv.between(.075, .115), 'high': rv > .115}
        for j in range(1, 5):
            model = 'sVF'+str(j)
            for group, mask in masks.items():
                sse = ((d.actual[mask]-d.HAR[mask])**2).sum()
                rows.append(dict(regime=group, HAR_SSE=sse, **evaluate(d, model, h, mask=mask)))
            block = rows[-3:]
            assert sum(r['n_obs'] for r in block) == len(d)
            pooled = np.average([r['oos_r2'] for r in block], weights=[r['HAR_SSE'] for r in block])
            np.testing.assert_allclose(pooled, evaluate(d, model, h)['oos_r2'], atol=1e-10)
    return pd.DataFrame(rows)


def draw(d):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')
    for ax, letter, g in zip(axes, 'abc', ['low', 'normal', 'high']):
        z = d[d.regime == g].pivot(index='model', columns='horizon', values='oos_r2')
        im = ax.imshow(z.values, aspect='auto', cmap='RdYlGn', norm=TwoSlopeNorm(0, -14, 6))
        ax.set_xticks(range(3), ['1-day', '5-day', '22-day'], fontsize=13)
        ax.set_yticks(range(4), z.index, fontsize=13)
        ax.set_title(f'({letter}) {g.title()} volatility', fontsize=16, pad=10)
        ax.set_xlabel('Prediction horizon', fontsize=14)
        for i, j in np.ndindex(z.shape):
            val = z.iloc[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=15,
                    color='white' if val > 4 or val < -9 else 'black')
    fig.colorbar(im, ax=axes, label=r'$R^2_{os}$ (%)', ticks=[-14,-10,-6,-2,0,2,4,6])
    fig.savefig(FIGURES_DIR / 'figure6_svf.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    ensure_output_dirs()
    results = regimes()
    results.to_csv(TABLES_DIR/'table5_regime_analysis.csv', index=False)
    draw(results)
