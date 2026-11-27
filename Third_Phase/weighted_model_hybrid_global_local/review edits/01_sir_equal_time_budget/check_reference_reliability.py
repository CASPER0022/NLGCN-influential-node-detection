"""
Sanity check for Experiment 1: is the 10,000-run reference itself precise enough to score against?

A second, fully independent 10,000-run estimate (different random numbers) is computed for every held-out
graph, and the two references are compared with the same metrics. If they agree almost perfectly, the
reference noise is negligible next to the differences reported in Experiment 1.
Also reports how well the paper's own 500-run labels agree with the reference.

Usage:  python check_reference_reliability.py
Output: results/reference_reliability.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import common_review as cr  # noqa: E402
hc = cr.hc


def second_reference(f, runs=cr.REF_RUNS):
    path = os.path.join(cr.CACHE_DIR, f"{f}_sirref_gt_{runs}_B.npy")
    if os.path.exists(path):
        return np.load(path)
    G, nl = hc.load_lcc(f)
    W = cr.W_norm(G, nl)
    beta, _ = cr.ground_truth_beta(W)
    P = cr.transmission_matrix(W, beta)
    seeds = np.arange(runs) + 3_000_000
    parts = Parallel(n_jobs=cr.N_JOBS)(delayed(cr._ref_chunk)(P, c) for c in np.array_split(seeds, cr.N_JOBS))
    ref = np.sum(parts, axis=0) / runs
    np.save(path, ref)
    return ref


def main():
    out = cr.out_dir("01_sir_equal_time_budget")
    rows = []
    for f in cr.HELDOUT:
        a, b, lab = cr.sir_reference(f), second_reference(f), hc.load_labels(f)
        rows.append({"dataset": f, "split": cr.SPLIT_OF[f], "nodes": len(a),
                     "refA_vs_refB_tau20": cr.tau20(b, a), "refA_vs_refB_overlap20": cr.overlap20(b, a),
                     "paper_labels_vs_ref_tau20": cr.tau20(lab, a),
                     "paper_labels_vs_ref_overlap20": cr.overlap20(lab, a)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "reference_reliability.csv"), index=False)
    print(df.describe().to_string())


if __name__ == "__main__":
    main()
