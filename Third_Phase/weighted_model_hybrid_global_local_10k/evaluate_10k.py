"""
Step 3 - compare the NEW model (trained on 10,000-run labels) with the ORIGINAL model (500-run labels).

Both ensembles (3 seeds each) are scored on the 17 unseen test graphs and the 3 validation graphs.

Scoring targets
  * ref B  (PRIMARY) - a second, independent 10,000-run SIR estimate (different random numbers,
           ../weighted_model_hybrid_global_local/review edits/cache/*_B.npy). The new model never saw
           these numbers, not even for checkpoint selection, so this is the fair target for both models.
  * ref A  - the 10,000-run estimate used as the new training / validation labels.
  * labels500 - the paper's original 500-run labels (noisy; for continuity with the paper).

Baselines (scored the same way): direct SIR simulation with 500 and 2,000 runs (live-edge, own random
numbers), and the best single descriptors (DS k=4, MF-reach k=3, W-Eigenvector, Strength).

Usage:  python evaluate_10k.py
Output: results/per_graph.csv, results/summary.csv, results/stats.json, results/old_vs_new.png
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
import torch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hybrid_common as hc  # noqa: E402  (this folder's copy)

OLD_DIR = os.path.abspath(os.path.join(HERE, "..", "weighted_model_hybrid_global_local"))
REVIEW = os.path.join(OLD_DIR, "review edits")
CACHE = os.path.join(REVIEW, "cache")
sys.path.insert(1, REVIEW)
from sir_worker import live_edge_run  # noqa: E402  (torch-free live-edge sampler)

OUT = os.path.join(HERE, "results")
VAL = list(hc.DEFAULT_VAL_DATASETS)
TEST = list(hc.test_datasets)


def load_ensemble(ckpt_dir):
    with open(os.path.join(ckpt_dir, "training_summary.json")) as f:
        summary = json.load(f)
    cfg = summary["config"]
    models = []
    for run in summary["runs"]:
        m = hc.HybridWNLGCN(n_global=hc.N_GLOBAL_FEATURES, hidden=cfg["hidden"], dropout=cfg["dropout"])
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, run["checkpoint"]), map_location="cpu"))
        models.append(m.eval())
    return models


def ens_predict(models, Xl, Xg):
    return np.mean([hc.zscore(hc.predict(m, Xl, Xg, "cpu")) for m in models], axis=0)


def sir_mc(f, checkpoints=(500, 2000), seed=0):
    G, nl = hc.load_lcc(f)
    W = nx.to_scipy_sparse_array(G, nodelist=nl, weight="weight", format="csr").astype(np.float64)
    W = sp.csr_matrix(W / W.max())
    lam, _ = hc._leading_eigvec(W)
    beta = min(1.5 / lam if lam > 0 else 0.1, 0.9)
    P = W.copy()
    P.data = 1.0 - (1.0 - beta) ** P.data
    P = sp.csr_matrix(P)
    rng = np.random.default_rng(seed)
    acc, out = np.zeros(P.shape[0]), {}
    for r in range(1, max(checkpoints) + 1):
        acc += live_edge_run(P, rng)
        if r in checkpoints:
            out[r] = acc / r
    return out


def metrics(pred, y):
    return hc.safe_tau(pred, y, hc.get_subset_indices(y, 20)), hc.top_overlap(pred, y, 20)


def main():
    torch.set_num_threads(4)
    old, new = load_ensemble(os.path.join(OLD_DIR, "checkpoints")), load_ensemble(hc.checkpoint_dir)
    idx = {n: i for i, n in enumerate(hc.RAW_FEATURE_NAMES)}
    rows = []
    for f in VAL + TEST:
        Xl = hc.load_local_X(f)
        Xg, raw = hc.get_global_features(f, verbose=False)
        sims = sir_mc(f)
        preds = {
            "New model (10k labels)": ens_predict(new, Xl, Xg),
            "Original model (500-run labels)": ens_predict(old, Xl, Xg),
            "SIR, 500 runs": sims[500],
            "SIR, 2000 runs": sims[2000],
            "DS (k=4)": raw[:, idx["DS_k4"]],
            "MF-reach (k=3)": raw[:, idx["MF_reach_k3"]],
            "W-Eigenvector": raw[:, idx["eig_W"]],
            "Strength": raw[:, idx["strength"]],
        }
        targets = {
            "refB": np.load(os.path.join(CACHE, f"{f}_sirref_gt_10000_B.npy")),
            "refA": np.load(os.path.join(CACHE, f"{f}_sirref_gt_10000.npy")),
            "labels500": hc.load_labels_500(f),
        }
        for meth, p in preds.items():
            r = {"dataset": f, "split": "val" if f in VAL else "test", "nodes": len(p), "method": meth}
            for tn, y in targets.items():
                r[f"tau20_{tn}"], r[f"overlap20_{tn}"] = metrics(p, y)
            rows.append(r)
        nm, om = rows[-8], rows[-7]
        print(f"{f:30s} new {nm['tau20_refB']:.3f}  old {om['tau20_refB']:.3f}  "
              f"SIR500 {rows[-6]['tau20_refB']:.3f}  SIR2000 {rows[-5]['tau20_refB']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "per_graph.csv"), index=False)
    cols = [c for c in df.columns if c.startswith(("tau20", "overlap20"))]
    summ = df.groupby(["split", "method"])[cols].mean().round(4)
    order = list(dict.fromkeys(df.method))
    summ = summ.reindex(pd.MultiIndex.from_product([["test", "val"], order]))
    summ.to_csv(os.path.join(OUT, "summary.csv"))
    print(summ.to_string())

    # paired statistics on the test graphs
    t = df[df.split == "test"].pivot(index="dataset", columns="method")
    stats = {}
    for tn in ["refB", "refA", "labels500"]:
        a = t[f"tau20_{tn}"]["New model (10k labels)"]
        b = t[f"tau20_{tn}"]["Original model (500-run labels)"]
        stats[tn] = {"new_mean": float(a.mean()), "old_mean": float(b.mean()),
                     "mean_gain": float((a - b).mean()), "new_wins": int((a > b).sum()),
                     "graphs": int(len(a)), "wilcoxon_p": float(wilcoxon(a, b).pvalue)}
        for base in ["SIR, 2000 runs", "SIR, 500 runs"]:
            stats[tn][f"new_beats_{base}"] = int((a > t[f"tau20_{tn}"][base]).sum())
            stats[tn][f"old_beats_{base}"] = int((b > t[f"tau20_{tn}"][base]).sum())
    with open(os.path.join(OUT, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))

    # figure: per-graph tau20 vs ref B, old vs new
    tb = t["tau20_refB"].sort_values("Original model (500-run labels)")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(tb))
    ax.bar(x - 0.2, tb["Original model (500-run labels)"], 0.4, label="Original model (500-run labels)", color="#9aa5b1")
    ax.bar(x + 0.2, tb["New model (10k labels)"], 0.4, label="New model (10k labels)", color="#C44E52")
    ax.plot(x, tb["SIR, 2000 runs"], "k_", ms=14, mew=2, label="SIR, 2000 runs")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(".txt", "").replace("synthetic_test_", "") for s in tb.index], rotation=60,
                       ha="right", fontsize=8)
    ax.set_ylabel("Kendall tau, top 20% (vs independent 10k-run SIR)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("17 unseen test graphs: effect of training on 10,000-run labels")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "old_vs_new.png"), dpi=200)


if __name__ == "__main__":
    main()
