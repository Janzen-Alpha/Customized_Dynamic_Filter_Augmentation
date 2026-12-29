"""Rolling evaluation protocol and parallel drivers."""

from core.rolling import TRAIN_WINDOW, T, CLIP_LO, CLIP_HI, SEED, MIN_PRED, STOCK_STRIDE, METHODS, REPORT, METHOD_LABEL, weights_for, evaluate_unit, cdfa_knn, evaluate_series, _stock_job, _panel_job, _run_jobs, run_stocks, run_panels
