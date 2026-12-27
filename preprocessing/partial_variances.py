"""Optional reconstruction of daily partial variances from a local intraday file."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

CATEGORIES = ['extreme_neg', 'moderate_neg', 'neutral', 'moderate_pos', 'extreme_pos']


def aggregate(source, destination):
    # The Datetime column holds exchange-local times. Returns are in decimals.
    data = pd.read_csv(source, parse_dates=['Datetime']).set_index('Datetime')
    days = data.index.normalize()
    if not days.is_monotonic_increasing or len(data.columns) != 332:
        raise ValueError('Expected sorted five-minute observations for 332 stocks')
    starts = np.flatnonzero(~days.duplicated())
    dates = days[starts]
    # The 1,260 usable HAR rows follow 22 trading days of history.
    end = dates.get_loc('2009-02-03') + 1
    if end != 1282 or len(dates) != 3273:
        raise ValueError('Unexpected initial estimation period')
    panels = {key: np.zeros((len(dates), data.shape[1])) for key in CATEGORIES}
    thresholds = []
    for j in range(0, len(data.columns), 16):
        s = slice(j, j + 16)
        r = data.iloc[:, s].to_numpy(copy=True)
        r[np.abs(r) < 1e-8] = 0
        q = np.nanquantile(r[:starts[end]], [.1, .4, .6, .9], axis=0)
        thresholds.append(q)
        bins = np.zeros_like(r, dtype='uint8')
        for boundary in q:
            bins += r >= boundary
        np.nan_to_num(r, copy=False)
        np.square(r, out=r)
        for k, key in enumerate(CATEGORIES):
            panels[key][:, s] = 252 * np.add.reduceat(np.where(bins == k, r, 0.), starts, axis=0)
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.hstack(thresholds).T, index=data.columns,
                 columns=['q10', 'q40', 'q60', 'q90']).to_csv(destination/'initial_quantiles.csv', index_label='ticker')
    for key, values in panels.items():
        frame = pd.DataFrame(values, columns=data.columns, index=dates)
        print(key, frame.shape, (frame.iloc[:end].max()>0).sum(), flush=True)
        frame.to_csv(destination/f'{key}_rv.csv.gz', float_format='%.17g',
                     compression={'method': 'gzip', 'compresslevel': 5, 'mtime': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    aggregate(args.source, args.destination)
