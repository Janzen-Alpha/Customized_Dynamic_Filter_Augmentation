> **Language:** English · [中文](README_CN.md)

# CDFA & CFA — Code and Datasets

This repository contains the code, experimental results and shared datasets
for two time-series data-augmentation manuscripts. Each paper has its own
reproduction folder, and both draw their input data from `Datasets/` at the
repository root.

## Papers in this repository

### 1. CDFA — Magnitude-Controlled Increment Redistribution

- **Manuscript:** *"Magnitude-Controlled Increment Redistribution for Time-Series by Adapting Advanced Filtering Techniques"*
- **Code and results:** [`paper 'Magnitude... CDFA' codes/`](<paper 'Magnitude... CDFA' codes/README.md>) ([中文说明](<paper 'Magnitude... CDFA' codes/README_CN.md>))

CDFA rewrites a training window by redistributing its own first differences
under a data-dependent weight profile and one global magnitude:

```
d' = d + 1/2 * alpha * Delta(phi .* d)
```

Because the perturbation acts on increments rather than levels, the window
level and its alignment with the following observation are preserved, and the
training library size stays fixed. Experiments cover eight univariate Darts
series, a fixed pool of 20 S&P 500 names over 2012–2025 (280 stock-year cells),
and public long-horizon forecasting panels, using distance-weighted kNN and a
NumPy LSTM, with comparisons against published augmentation methods.

### 2. CFA — Convolutional Subsequence Generation

- **Manuscript (under review):** *"Novel Convolutional Subsequence Generations By Adapting Pattern-Based Time-Series Augmentations"*
- **Code and results:** [`paper 'CFA' codes/`](<paper 'CFA' codes/README.md>)

Code and result files accompanying the manuscript on pattern-based
convolutional subsequence generation for time-series forecasting.

## Repository layout

```
.
|-- README.md, README_CN.md
|-- Datasets/                          shared input datasets (read-only)
|   |-- Darts/                         eight univariate series
|   |-- Stocks/                        S&P 500 adjusted-close panel (2010-2025)
|   `-- ETTs/                          public panels and financial series
|-- paper 'Magnitude... CDFA' codes/    CDFA manuscript: code, outputs, READMEs
|   |-- main.py                        entry point for the three dataset families
|   |-- compare_augmentations.py       comparison with published augmentations
|   |-- core/                          implementation modules
|   `-- outputs/                       tables, per-cell results, run logs
`-- paper 'CFA' codes/                  CFA manuscript: code and outputs
    |-- main.py                        entry point
    `-- outputs/                       result tables and logs
```

Other folders (`Implementation_Test_Version/`, `TEMP_codes/`) hold auxiliary
or development scripts and are not needed to reproduce the reported results.

## Data

`Datasets/` is shared by the code packages and is only read during runs.
Dataset paths are resolved relative to the repository layout, so keep the
folders above in place when moving or cloning the project. Note that the CFA
scripts look up CSV files by file name (see its README for the lookup path).

## Environment

Python 3.13 or later with NumPy, pandas, SciPy and scikit-learn. openpyxl is
used when available to write the xlsx version of the CDFA Darts table. No
pretrained weights, API keys or external services are required.

## License

See [LICENSE](LICENSE).
