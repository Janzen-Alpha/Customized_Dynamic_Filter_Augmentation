"""Compare CDFA with published augmentation methods on the Stocks dataset.

Run from this folder:

    python compare_augmentations.py --workers 12

Outputs (three new files in outputs/; existing files are never touched):

    cells_augmentations.csv   one row per (ticker, year, method)
    table_augmentations.csv   paired statistics behind Table III
    log_augmentations.txt     console log of the run

Protocol: one cell is one calendar year of one stock, min-max scaled on its
own prefix; the library holds the last 300 windows; a distance-weighted kNN
(k=5) forecasts from 15-point windows; predictions are clipped to
[0.67, 1.5] times the previous value; the origin advances by 3 observations.
Every method rewrites each library window once, so the library size is the
same for all methods.

Statistics are paired on the 280 cells: improvement is the mean relative
change against no augmentation, the interval is a 5000-draw bootstrap, the
win rate is the fraction of improved cells, and p is a Wilcoxon signed-rank
test. "CDFA win" is the fraction of cells where CDFA beats that method.
"""

# Single-threaded BLAS inside each worker; set before numpy is imported.
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'BLIS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import augmentations as aug
import cdfa
import datasets
from models import knn_next


# ---------------------------------------------------------------------------
# fixed experiment settings

import datasets
from core.comparison_eval import T, TRAIN_WINDOW, STRIDE, CLIP_LO, CLIP_HI, SEED, MIN_PRED, YEARS, BOOT, METHODS, WW_FRAC, MAG_SIGMA, FREQ_RATE, TABLE_ORDER, EXTRA_ORDER, LABEL, MethodSpec, method_spec, apply_method, evaluate_unit, run_ticker
from core.pairwise import rel, boot_ci, summarise, fmt_p, print_table, build_table

class Tee:
    """Copy everything printed to the console into a log file."""
    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=12,
                    help='parallel workers (default 12)')
    ap.add_argument('--out', default='outputs', help='output folder')
    ap.add_argument('--from-cells', action='store_true',
                    help='rebuild the table and log from an existing '
                         'cells_augmentations.csv (skip the evaluation)')
    a = ap.parse_args()

    out = Path(a.out) if Path(a.out).is_absolute() else HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / 'log_augmentations.txt')
    sys.stdout = log
    t0 = time.perf_counter()
    print('run = augmentations   workers = %d   time = %s' %
          (a.workers, time.strftime('%Y-%m-%d %H:%M:%S')))

    cells_path = out / 'cells_augmentations.csv'
    try:
        if a.from_cells:
            # Fast path: reuse the per-cell results and only redo the stats.
            cells = pd.read_csv(cells_path)
            print('%d stocks x %d years x %d settings  (%d rows, reused %s)' %
                  (cells.Ticker.nunique(), cells.Year.nunique(),
                   cells.Method.nunique(), len(cells), cells_path))
        else:
            # Read the wide panel once in the parent, not inside every worker.
            df = datasets.load_stocks()
            jobs = []
            for tk in df.columns:
                s = df[tk].dropna()
                jobs.append((tk, s.to_numpy(float), s.index.year.to_numpy()))
            print('%d stocks x %d years x %d settings' %
                  (len(jobs), len(YEARS), len(METHODS)))

            with mp.Pool(a.workers) as pool:
                chunks = pool.map(run_ticker, jobs)
            cells = pd.DataFrame([r for chunk in chunks for r in chunk])
            cells.to_csv(cells_path, index=False, encoding='utf-8-sig')
            print('saved: %s  (%d rows)' % (cells_path, len(cells)))

        s = summarise(cells)
        print_table(s, TABLE_ORDER,
                    'Table III  Comparison with existing augmentations '
                    '(Stocks dataset, %d cells)' % s['cdfa']['n'])
        print_table(s, EXTRA_ORDER, 'Strength checks (not in Table III)')
        print('dose (mean |change| / window sd): '
              'CDFA %.2f, window warping %.2f, magnitude warping %.2f, '
              'FrAug masking %.2f, FrAug mixing %.2f' %
              (s['cdfa']['dose'], s['ww15']['dose'], s['mw04']['dose'],
               s['fmask']['dose'], s['fmix']['dose']))

        table = build_table(s)
        table_path = out / 'table_augmentations.csv'
        table.to_csv(table_path, index=False, encoding='utf-8-sig')
        print('saved: %s' % table_path)
    finally:
        verb = 'rebuilt' if a.from_cells else 'done'
        print('\n%s in %.0f s' % (verb, time.perf_counter() - t0))
        sys.stdout = log.stdout
        log.file.close()

if __name__ == '__main__':
    main()
