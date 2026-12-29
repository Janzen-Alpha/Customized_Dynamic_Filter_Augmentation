import argparse
import os

from pipeline import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(out_dir=a.out, workers=a.workers)


if __name__ == "__main__":
    main()
