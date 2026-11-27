"""
Experiment 1 - "Would it not be cheaper to just simulate SIR?"  (Reviewer point 2)

For every held-out graph (3 validation + 5 test graphs) we compare, on ONE CPU core:
  * the trained Hybrid model, timed from scratch: global descriptors + local patches + 3-model inference
  * direct SIR estimation with R Monte-Carlo runs, R = 1 ... 1000, using the fastest estimator we have
    (live-edge sampling: one sample scores every seed node at once)
  * the original ground-truth simulator (per-seed loop, 500 runs), timed on a sample of seeds and extrapolated
Accuracy is measured against a HIGH-PRECISION reference (10,000 live-edge runs). The paper's labels are a
500-run estimate and carry their own noise, so an independent simulation can never agree with them
perfectly; scoring against the reference removes that bias. Scores against the paper's 500-run labels are
also saved (columns *_vs_labels). Metrics: Kendall tau on the true top-20% and top-20% overlap.
Each R is repeated with 3 independent random seeds.

Question answered: how many simulation runs (and how many seconds) does SIR need before it ranks the
nodes as well as the model does?

Usage:  python run_sir_budget.py
Output: results/sir_budget_curves.csv, results/sir_budget_summary.csv, results/sir_budget_curves.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time
import random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import common_review as cr  # noqa: E402
hc = cr.hc
sys.path.insert(0, hc.weighted_model_dir)
import train_wnlgcn_multigraph as tw  # noqa: E402

R_GRID = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000]
N_REPEATS = 3
NAIVE_SAMPLE_SEEDS = 20


def naive_sir_time(G, nodelist, beta, runs=500, n_sample=NAIVE_SAMPLE_SEEDS):
    """Time of the ORIGINAL ground-truth simulator (pure Python, one seed at a time), extrapolated to all nodes."""
    W = cr.W_norm(G, nodelist)
    adj = {i: [] for i in range(len(nodelist))}
    Wc = W.tocsr()
    for i in range(len(nodelist)):
        for j, w in zip(Wc.indices[Wc.indptr[i]:Wc.indptr[i + 1]], Wc.data[Wc.indptr[i]:Wc.indptr[i + 1]]):
            adj[i].append((int(j), 1.0 - (1.0 - beta) ** w))
    sample = np.random.default_rng(0).choice(len(nodelist), min(n_sample, len(nodelist)), replace=False)
    random.seed(0)
    t0 = time.perf_counter()
    tw.worker_sir_weighted(adj, list(sample), runs=runs)
    return (time.perf_counter() - t0) / len(sample) * len(nodelist)


def main():
    torch.set_num_threads(1)
    out = cr.out_dir("01_sir_equal_time_budget")
    models = cr.load_ensemble()
    curve_rows, summary_rows = [], []

    for f in cr.HELDOUT:
        G, nl = hc.load_lcc(f)
        y_lab = hc.load_labels(f)
        y = cr.sir_reference(f)                     # high-precision reference (10k runs)
        n = len(nl)
        m_labels = cr.all_metrics(y_lab, y)         # how good are the paper's own 500-run labels
        print(f"\n{f}  [{cr.SPLIT_OF[f]}]  n={n}  m={G.number_of_edges()}", flush=True)

        # ---- model, from scratch (best of 2 timings to remove warm-up noise)
        times = []
        for _ in range(2):
            pred, t, _ = cr.model_pipeline(G, nl, models)
            times.append(t)
        t_model = min(times, key=lambda d: d["total"])
        m_model = cr.all_metrics(pred, y)
        m_model_lab = cr.all_metrics(pred, y_lab)
        print(f"  model: tau20={m_model['tau20']:.4f} ov20={m_model['overlap20']:.3f} "
              f"time={t_model['total']:.2f}s {t_model}", flush=True)

        # ---- direct SIR, live-edge, R = 1..1000
        W = cr.W_norm(G, nl)
        beta, _ = cr.ground_truth_beta(W)
        P = cr.transmission_matrix(W, beta)
        per_R = {R: [] for R in R_GRID}
        mean_outbreak = None
        for rep in range(N_REPEATS):
            res = cr.sir_estimate(P, max(R_GRID), seed=1000 + rep, checkpoints=R_GRID)
            for R, (est, secs) in res.items():
                per_R[R].append((cr.all_metrics(est, y), cr.all_metrics(est, y_lab), secs))
            if mean_outbreak is None:
                mean_outbreak = float(res[max(R_GRID)][0].mean() / n)
        for R in R_GRID:
            ms, ml, ss = zip(*per_R[R])
            curve_rows.append({
                "dataset": f, "split": cr.SPLIT_OF[f], "nodes": n, "R": R,
                "time_s_mean": float(np.mean(ss)),
                "tau20_mean": float(np.nanmean([m["tau20"] for m in ms])),
                "tau20_std": float(np.nanstd([m["tau20"] for m in ms])),
                "overlap20_mean": float(np.mean([m["overlap20"] for m in ms])),
                "tau_all_mean": float(np.mean([m["tau_all"] for m in ms])),
                "tau20_mean_vs_labels": float(np.nanmean([m["tau20"] for m in ml])),
                "overlap20_mean_vs_labels": float(np.mean([m["overlap20"] for m in ml])),
            })
        cur = [r for r in curve_rows if r["dataset"] == f]

        # ---- original simulator
        t_naive = naive_sir_time(G, nl, beta)

        # ---- runs SIR needs to match the model
        def first_match(key, target):
            for r in cur:
                if r[key] >= target:
                    return r["R"], r["time_s_mean"]
            return None, None
        R_tau, t_tau = first_match("tau20_mean", m_model["tau20"])
        R_ov, t_ov = first_match("overlap20_mean", m_model["overlap20"])
        r500 = next(r for r in cur if r["R"] == 500)
        speedup = (t_tau / t_model["total"]) if t_tau else None
        summary_rows.append({
            "dataset": f, "split": cr.SPLIT_OF[f], "nodes": n, "edges": G.number_of_edges(),
            "beta": beta, "mean_outbreak_frac": mean_outbreak,
            "model_tau20": m_model["tau20"], "model_overlap20": m_model["overlap20"],
            "paper_labels_tau20": m_labels["tau20"], "paper_labels_overlap20": m_labels["overlap20"],
            "model_tau20_vs_labels": m_model_lab["tau20"], "sir500_tau20_vs_labels": None,
            "model_time_s": t_model["total"],
            "model_time_global_s": t_model["global_features"],
            "model_time_local_s": t_model["local_centralities"] + t_model["local_patches"],
            "model_time_inference_s": t_model["inference"],
            "sir_R_to_match_tau20": R_tau, "sir_time_to_match_tau20_s": t_tau,
            "sir_R_to_match_overlap20": R_ov, "sir_time_to_match_overlap20_s": t_ov,
            "sir500_tau20": r500["tau20_mean"], "sir500_time_s": r500["time_s_mean"],
            "original_simulator_500runs_time_s": t_naive,
            "sir_time_to_match_over_model_time": speedup,
        })
        summary_rows[-1]["sir500_tau20_vs_labels"] = r500["tau20_mean_vs_labels"]
        print(f"  SIR needs R={R_tau} ({t_tau}s) to match tau20, R={R_ov} to match overlap; "
              f"live-edge 500 runs={r500['time_s_mean']:.2f}s; original simulator={t_naive:.1f}s", flush=True)

    curves = pd.DataFrame(curve_rows)
    summary = pd.DataFrame(summary_rows)
    curves.to_csv(os.path.join(out, "sir_budget_curves.csv"), index=False)
    summary.to_csv(os.path.join(out, "sir_budget_summary.csv"), index=False)
    print("\n", summary.to_string())

    # ---- figure: tau20 vs time, one panel per graph
    k = len(cr.HELDOUT)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(k / cols)), cols, figsize=(4.2 * cols, 3.4 * np.ceil(k / cols)))
    for ax, f in zip(axes.ravel(), cr.HELDOUT):
        c = curves[curves.dataset == f]
        s = summary[summary.dataset == f].iloc[0]
        ax.errorbar(c.time_s_mean, c.tau20_mean, yerr=c.tau20_std, marker="o", ms=3, color="#4C72B0",
                    label="SIR simulation (R runs)")
        for _, r in c.iterrows():
            if r.R in (1, 10, 100, 1000):
                ax.annotate(f"R={int(r.R)}", (r.time_s_mean, r.tau20_mean), fontsize=6,
                            xytext=(3, -8), textcoords="offset points")
        ax.scatter([s.model_time_s], [s.model_tau20], marker="*", s=160, color="#C44E52", zorder=5,
                   label="Hybrid model (from scratch)")
        ax.axhline(s.model_tau20, color="#C44E52", lw=0.7, ls="--")
        ax.axhline(s.paper_labels_tau20, color="#55A868", lw=0.7, ls=":", label="paper labels (500 runs)")
        ax.set_xscale("log")
        ax.set_title(f"{f.replace('.txt', '')} (n={s.nodes}, {s.split})", fontsize=8)
        ax.set_xlabel("single-core seconds", fontsize=7)
        ax.set_ylabel("tau@top-20% vs 10k-run reference", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sir_budget_curves.png"), dpi=200)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
