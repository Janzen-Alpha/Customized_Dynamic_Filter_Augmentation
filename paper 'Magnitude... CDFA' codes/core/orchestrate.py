import os
import sys
import time
from pathlib import Path
CODES = Path(__file__).resolve().parents[1]
ROOT = CODES.parent

class Tee:
    # Copy everything printed to the console into a log file as well.
    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

def run_darts(out):
    import darts_pipeline
    darts_pipeline.run(out)

def run_stocks(out, workers):
    import evaluate
    import tables
    print('running the equity panel ...')
    cells = evaluate.run_stocks(workers)
    cells.to_csv(os.path.join(out, 'cells_stocks.csv'), index=False,
                 encoding='utf-8-sig')
    t2 = tables.table2(cells)
    tables.print_table2(t2)
    tables.save(t2, os.path.join(out, 'table2_equity_panel.csv'))
    return cells

def run_panels(out, workers, stock_cells=None):
    import evaluate
    import tables
    print('running the public panels ...')
    cells = evaluate.run_panels(workers=workers)
    cells.to_csv(os.path.join(out, 'cells_panels.csv'), index=False,
                 encoding='utf-8-sig')
    t3 = tables.table3(cells)
    tables.print_table3(t3)
    tables.save(t3, os.path.join(out, 'table3_public_panels.csv'))

    # Table 4 also has an equity-panel row, so the stock cells are needed.
    if stock_cells is None:
        stock_cells = run_stocks(out, workers)
    t4 = tables.table4(cells, stock_cells)
    tables.print_table4(t4)
    tables.save(t4, os.path.join(out, 'table4_head_to_head.csv'))
