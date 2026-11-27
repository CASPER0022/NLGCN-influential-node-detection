"""
Experiment 2b - one-time cost of building the model  (Reviewer point 1)

The model is trained once and then reused on every new network. This script measures that one-time cost:
  * SIR ground-truth labels for the 24 training/validation graphs (500 runs per node), with
      - the original simulator used in the paper (pure Python, per seed; timed on 20 seeds and extrapolated)
      - the live-edge estimator (timed on 20 runs and extrapolated to 500)
  * input features for the training graphs (global descriptors + local patches)
  * training: 2 epochs of one seed are timed and extrapolated to the paper's 60 epochs x 3 seeds
    (a temporary checkpoint folder is used, the paper's checkpoints are not touched)

Usage:  python run_training_cost.py
Output: results/training_cost.csv, results/training_cost_summary.json
"""
import os
import sys
import time
import random
import tempfile
import argparse
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common_review as cr  # noqa: E402
hc = cr.hc
sys.path.insert(0, os.path.join(HERE, "..", "01_sir_equal_time_budget"))
from run_sir_budget import naive_sir_time  # noqa: E402
import train_hybrid as th  # noqa: E402


def main():
    torch.set_num_threads(1)
    out = cr.out_dir("02_computational_cost")
    rows = []
    for f in cr.FIT_DATASETS + cr.VAL_DATASETS:
        G, nl = hc.load_lcc(f)
        W = cr.W_norm(G, nl)
        beta, _ = cr.ground_truth_beta(W)
        P = cr.transmission_matrix(W, beta)
        rng = np.random.default_rng(0)
        t0 = time.perf_counter()
        for _ in range(20):
            cr.live_edge_run(P, rng)
        t_live = (time.perf_counter() - t0) / 20 * 500
        t_naive = naive_sir_time(G, nl, beta)
        t0 = time.perf_counter()
        raw, Wf, _ = hc.compute_raw_features(G, nl)
        hc.transform_features(raw, Wf)
        cr.fast_local_patches(G, nl)
        t_feat = time.perf_counter() - t0
        rows.append({"dataset": f, "split": cr.SPLIT_OF[f], "nodes": len(nl), "edges": G.number_of_edges(),
                     "labels_original_simulator_s": t_naive, "labels_live_edge_s": t_live,
                     "features_s": t_feat})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "training_cost.csv"), index=False)

    # ---- training time: 2 epochs of one seed, extrapolated
    torch.set_num_threads(os.cpu_count() or 4)
    tmp = tempfile.mkdtemp()
    th.checkpoint_dir = tmp
    args = argparse.Namespace(epochs=2, batch_size=256, lr=1e-3, weight_decay=1e-2, hidden=128, dropout=0.2,
                              alpha_reg=0.5, alpha_rank=1.0, top_top_weight=4.0, mixed_weight=2.0, sigma=2.0,
                              top_oversample=3.0, eval_every=2)
    fit_graphs = th.load_graphs(cr.FIT_DATASETS)
    val_graphs = th.load_graphs(cr.VAL_DATASETS)
    t0 = time.perf_counter()
    th.train_one_seed(999, fit_graphs, val_graphs, args, torch.device("cpu"))
    t_2ep = time.perf_counter() - t0
    t_train = t_2ep / 2 * 60 * 3

    summary = {
        "n_training_graphs": len(df), "n_training_nodes": int(df.nodes.sum()),
        "labels_original_simulator_s": float(df.labels_original_simulator_s.sum()),
        "labels_live_edge_s": float(df.labels_live_edge_s.sum()),
        "features_s": float(df.features_s.sum()),
        "training_2_epochs_1_seed_s": t_2ep,
        "training_60_epochs_3_seeds_s_extrapolated": t_train,
        "cpu_threads_for_training": os.cpu_count(),
        "note": "labels/features single core; training uses all cores (as in the paper).",
    }
    summary["one_time_total_s_live_edge_labels"] = summary["labels_live_edge_s"] + summary["features_s"] + t_train
    summary["one_time_total_s_original_labels"] = summary["labels_original_simulator_s"] + summary["features_s"] + t_train
    cr.save_json(summary, os.path.join(out, "training_cost_summary.json"))
    print(summary)


if __name__ == "__main__":
    main()
