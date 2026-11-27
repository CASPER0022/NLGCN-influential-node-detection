"""
Step 0 - check that the vectorised patch builder (common_review.fast_local_patches) reproduces the
cached patches made by the original process_dataset(), and that the model gives the same ranking.
Also reports the speed-up, because every timing in this folder uses the fast builder.

Usage:  python validate_fast_features.py
Output: results/validation.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import common_review as cr  # noqa: E402
hc = cr.hc
sys.path.insert(0, hc.weighted_model_dir)
import train_wnlgcn_multigraph as tw  # noqa: E402

GRAPHS = ["karate.txt", "carrib.txt", "cargoshipsBB.txt", "synthetic_test_sf_1000.txt", "synthetic_sf_2100.txt"]


def main():
    out = cr.out_dir("00_fast_features")
    models = cr.load_ensemble()
    rows = []
    for f in GRAPHS:
        G, nl = hc.load_lcc(f)
        X_cached = hc.load_local_X(f)
        Xg, _ = hc.get_global_features(f)
        y = hc.load_labels(f)

        t0 = time.perf_counter()
        X_fast = cr.fast_local_patches(G, nl)
        t_fast = time.perf_counter() - t0
        t0 = time.perf_counter()
        tw.process_dataset(hc.graph_path(f), f, tw.target_datasets.get(f, "positive"), precalculated_y=y)
        t_orig = time.perf_counter() - t0

        p_cached = cr.ensemble_predict(models, X_cached, Xg)
        p_fast = cr.ensemble_predict(models, X_fast, Xg)
        rows.append({
            "dataset": f, "nodes": len(nl),
            "max_abs_diff_patches": float(np.abs(X_fast - X_cached).max()),
            "allclose_1e-4": bool(np.allclose(X_fast, X_cached, atol=1e-4)),
            "kendall_tau_pred_fast_vs_cached": cr.tau_all(p_fast, p_cached),
            "tau20_cached": cr.tau20(p_cached, y), "tau20_fast": cr.tau20(p_fast, y),
            "time_original_s": t_orig, "time_fast_s": t_fast, "speedup": t_orig / t_fast,
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "validation.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
