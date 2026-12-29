"""Entry point for the three dataset families.

    python main.py darts     ~ 8 Darts datasets   -> knn_lstm_cdfa_mae_table.csv
    python main.py stocks    ~ 20 S&P 500 stocks  -> Table 2
    python main.py panels    ~ public panels      -> Table 3 and Table 4
    python main.py all       ~ all of the above

Optional: --workers N (default 1) for the panel/stock runs, --out DIR.
The printed tables are also written to a log file in outputs/.
"""
import os

# Single-threaded BLAS inside each worker; must be set before numpy is imported.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'BLIS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import time
from pathlib import Path

CODES = Path(__file__).resolve().parent      # this folder, for the flat imports
ROOT = CODES.parent                          # project folder: Datasets/, outputs/
sys.path.insert(0, str(CODES))

from core.orchestrate import Tee, run_darts, run_stocks, run_panels

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('family', choices=['darts', 'stocks', 'panels', 'all'])
    ap.add_argument('--workers', type=int, default=1,
                    help='parallel workers for the stock/panel runs')
    ap.add_argument('--out', default='outputs', help='output folder')
    a = ap.parse_args()

    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, 'log_%s.txt' % a.family))
    sys.stdout = log
    t0 = time.time()
    print('family = %s   workers = %d   time = %s'
          % (a.family, a.workers, time.strftime('%Y-%m-%d %H:%M:%S')))

    try:
        if a.family == 'darts':
            run_darts(out)
        elif a.family == 'stocks':
            run_stocks(out, a.workers)
        elif a.family == 'panels':
            run_panels(out, a.workers)
        else:
            run_darts(out)
            stock = run_stocks(out, a.workers)
            run_panels(out, a.workers, stock_cells=stock)
    finally:
        print('\ndone in %.0f s' % (time.time() - t0))
        sys.stdout = log.stdout
        log.file.close()

if __name__ == '__main__':
    main()
