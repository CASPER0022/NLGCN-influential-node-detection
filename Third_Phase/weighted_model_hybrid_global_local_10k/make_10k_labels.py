"""
Step 1 - build 10,000-run SIR labels for every graph (train, validation and test).

Same SIR process as the paper's ground truth (beta = min(1.5 / lambda_max(W_norm), 0.9),
p_uv = 1 - (1 - beta)^w_uv, single-seed outbreaks), but averaged over 10,000 runs instead of 500.
The estimator is live-edge sampling (one sample gives the outbreak size from every seed node).

The simulations are shared with the reviewer experiments: they are cached in
../weighted_model_hybrid_global_local/review edits/cache/<graph>_sirref_gt_10000.npy
(the validation and test graphs were already computed there for Experiment 1).

Each label vector is divided by its maximum, like the original labels, and saved as
labels_10k/<graph>_y10k.npy. The node order is the same as the original labels (checked).

Usage:  python make_10k_labels.py
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REVIEW = os.path.abspath(os.path.join(HERE, "..", "weighted_model_hybrid_global_local", "review edits"))
sys.path.insert(0, REVIEW)
import common_review as cr  # noqa: E402  (imports the original hybrid_common: same graphs and node order)

OUT = os.path.join(HERE, "labels_10k")


def main():
    os.makedirs(OUT, exist_ok=True)
    graphs = cr.FIT_DATASETS + cr.VAL_DATASETS + cr.TEST_DATASETS
    for f in graphs:
        path = os.path.join(OUT, f"{f}_y10k.npy")
        if os.path.exists(path):
            continue
        t0 = time.time()
        ref = cr.sir_reference(f)                       # 10,000 runs (cached / computed in parallel)
        y500 = cr.hc.load_labels(f)
        if len(ref) != len(y500):
            raise ValueError(f"{f}: {len(ref)} nodes in reference vs {len(y500)} in original labels")
        y = ref / ref.max()
        np.save(path, y)
        print(f"{f:30s} [{cr.SPLIT_OF[f]:5s}] n={len(y):5d}  tau20(500-run labels vs 10k) = "
              f"{cr.tau20(y500, y):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
