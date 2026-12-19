"""Predict from aligned, dense samples-by-features views and known labels only."""

import argparse
import sys

import numpy as np
from scipy.io import loadmat

from rrcg_nmf import rrcg_nmf


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views", help="MAT file containing the cell array X")
    parser.add_argument("labels", help="Headerless CSV: zero-based row,integer label. Include every class.")
    parser.add_argument("--seed", type=int, default=0, help="NMF seed (default: 0)")
    args = parser.parse_args()
    x = loadmat(args.views, variable_names=["X"]).get("X")
    if x is None or x.dtype != object:
        parser.error("The input must contain a MATLAB cell array named X.")
    known = np.loadtxt(args.labels, dtype=np.int64, delimiter=",", ndmin=2)
    if known.shape[1] != 2:
        parser.error("Expected two CSV columns: index,label.")
    pred = rrcg_nmf(x.ravel(), known[:, 0], known[:, 1], seed=args.seed)
    np.savetxt(sys.stdout, pred, fmt="%d")


if __name__ == "__main__":
    main()
