"""Evaluate RRCG-NMF on a MAT file with aligned views X and ground truth y."""

import argparse
import csv
import sys

import numpy as np
from scipy.io import loadmat

from evaluation import evaluate
from rrcg_nmf import rrcg_nmf


def select_labels(y, seed, protocol):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    if protocol == "10%":
        chosen = [rng.choice(g, max(1, int(np.floor(0.1 * g.size + 0.5))), replace=False)
                  for g in groups]
        return np.sort(np.concatenate(chosen))

    three = [rng.choice(g, 3, replace=False) for g in groups]
    if protocol == "1":
        return np.sort([ids[0] for ids in three])
    if protocol == "5":
        extra = [rng.choice(np.setdiff1d(g, ids), 2, replace=False)
                 for g, ids in zip(groups, three)]
        three.extend(extra)
    elif protocol != "3":
        raise ValueError("Unknown label budget.")
    return np.sort(np.concatenate(three))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="MAT: X is a cell array of samples-by-features matrices; y is a vector")
    parser.add_argument("--budget", choices=["10%", "1", "3", "5"], default="10%",
                        help="Stratified 10%% (default) or labels per class")
    parser.add_argument("--seed", type=int, help="Run a single split instead of the full series")
    args = parser.parse_args()
    data = loadmat(args.data, variable_names=["X", "y"])
    views = data["X"].ravel()
    y = np.unique(data["y"].ravel(), return_inverse=True)[1]
    if data["X"].dtype != object or not views.size or any(v.shape[0] != y.size for v in views):
        parser.error("X must contain aligned views with one row per entry in y.")
    seeds = range(26082101, 26082111) if args.budget == "10%" else range(26081401, 26081406)
    if args.seed is not None:
        seeds = [args.seed]

    writer = csv.writer(sys.stdout, lineterminator="\n")
    results = []
    for seed in seeds:
        ids = select_labels(y, seed, args.budget)
        prediction = rrcg_nmf(views, ids, y[ids], seed)
        scores = evaluate(y, prediction, ids)
        if not results:
            writer.writerow(["seed", *scores])
        results.append(list(scores.values()))
        writer.writerow([seed, *results[-1]])
        sys.stdout.flush()
    if len(results) > 1:
        writer.writerow(["mean", *np.mean(results, axis=0)])
        writer.writerow(["sd", *np.std(results, axis=0, ddof=1)])


if __name__ == "__main__":
    main()
