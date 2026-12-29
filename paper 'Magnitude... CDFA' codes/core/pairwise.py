import numpy as np
import pandas as pd
from scipy import stats
from .comparison_eval import BOOT, SEED, TABLE_ORDER, EXTRA_ORDER, LABEL

def rel(base, other):
    """Relative change in percent; positive means a lower error."""
    return (base - other) / base * 100.0

def boot_ci(x, rng):
    """Bootstrap 95% interval of the mean over cells."""
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])

def summarise(cells):
    """Pair every method with None and with CDFA on the same cells."""
    wide = cells.pivot_table(index=['Ticker', 'Year'], columns='Method',
                             values='MAE')
    dose = cells.groupby('Method')['Dose'].mean()
    rng = np.random.default_rng(SEED)
    out = {}
    # Keep the pivot column order: the bootstrap RNG is shared by all methods.
    for m in wide.columns:
        d = rel(wide['none'].to_numpy(), wide[m].to_numpy())
        lo, hi = boot_ci(d, rng)
        p = stats.wilcoxon(wide[m], wide['none']).pvalue \
            if m != 'none' else np.nan
        out[m] = dict(mae=wide[m].mean(), imp=d.mean(), lo=lo, hi=hi,
                      wr=float((d > 0).mean() * 100), p=p, dose=dose[m],
                      n=len(wide))
        if m != 'cdfa':
            dc = rel(wide[m].to_numpy(), wide['cdfa'].to_numpy())
            out[m]['vs_cdfa'] = dc.mean()
            out[m]['cdfa_win'] = float((dc > 0).mean() * 100)
            out[m]['p_cdfa'] = stats.wilcoxon(wide['cdfa'], wide[m]).pvalue
    return out

def fmt_p(p):
    """Short p-value for the log."""
    if p != p:
        return '--'
    return '%.1e' % p if p < 1e-3 else '%.3f' % p

def print_table(s, order, title):
    """Print one block of the results in a plain text table."""
    print('\n' + title)
    print('-' * 92)
    print('%-42s %8s %-20s %8s %11s %9s' %
          ('Method', 'MAE', 'Imp. vs None (%)', 'WR (%)', 'CDFA win (%)', 'p'))
    print('-' * 92)
    for m in order:
        r = s[m]
        imp = '--' if m == 'none' else \
            '%+.2f [%+.2f, %+.2f]' % (r['imp'], r['lo'], r['hi'])
        wr = '--' if m == 'none' else '%.1f' % r['wr']
        win = '--' if m in ('none', 'cdfa') else '%.1f' % r['cdfa_win']
        print('%-42s %8.4f %-20s %8s %11s %9s' %
              (LABEL[m], r['mae'], imp, wr, win, fmt_p(r['p'])))
    print('-' * 92)

def build_table(s):
    """Turn the statistics into a tidy CSV table."""
    rows = []
    for m in TABLE_ORDER + EXTRA_ORDER:
        r = s[m]
        is_none = m == 'none'
        no_head2head = m in ('none', 'cdfa')
        rows.append(dict(
            Method=LABEL[m],
            Setting=m,
            In_Table_III=m in TABLE_ORDER,
            MAE=round(r['mae'], 6),
            Imp_vs_None_pct=None if is_none else round(r['imp'], 6),
            CI_lo=None if is_none else round(r['lo'], 6),
            CI_hi=None if is_none else round(r['hi'], 6),
            WR_pct=None if is_none else round(r['wr'], 6),
            CDFA_Win_pct=None if no_head2head else round(r['cdfa_win'], 6),
            CDFA_minus_method_pp=None if no_head2head
            else round(r['vs_cdfa'], 6),
            p_vs_None=None if is_none else r['p'],
            p_vs_CDFA=None if no_head2head else r['p_cdfa'],
            Dose=round(r['dose'], 6),
            N_cells=r['n'],
        ))
    return pd.DataFrame(rows)
