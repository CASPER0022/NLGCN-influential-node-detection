"""
Experiment 5 - does the model stay useful when outbreaks get large?  (Reviewer point 3: usefulness)

The model was trained only at the paper's rate beta = 1.5 / lambda_max. A practical tool must also work in
other epidemic regimes, so here we test the trained model ZERO-SHOT (no retraining; only the beta inside its SIR-aware
descriptors is changed) at beta = m / lambda_max, m in {1.0, 1.5 (training), 2.5, 4.0} (capped at 0.9),
against a 2,000-run reference at each beta (note: SIR R=500 shares the reference's estimator, so its
score is slightly optimistic), and compare with SIR simulation using R runs and with the
strongest classical baselines.

Graphs: the held-out graphs with <= 3000 nodes (the reference simulation in the large-outbreak regime is
expensive; that cost is itself the point of the experiment).

Usage:  python run_beta_regimes.py
Output: results/regimes_per_graph.csv, results/regimes_summary.csv, results/regimes.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time
import numpy as np
import pandas as pd
import networkx as nx
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common_review as cr  # noqa: E402
hc = cr.hc

MULTS = [1.0, 1.5, 2.5, 4.0]
REF_RUNS = 2000
R_GRID = [10, 50, 100, 500]
MAX_NODES = 3000


def main():
    torch.set_num_threads(1)
    out = cr.out_dir("05_epidemic_regimes")
    models = cr.load_ensemble()
    import evaluate_and_report as er
    graphs = [f for f in cr.HELDOUT if len(hc.load_labels(f)) <= MAX_NODES]
    csv = os.path.join(out, "regimes_per_graph.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {r["dataset"] for r in rows}
    for f in graphs:
        if f in done:                      # resume after an interruption
            continue
        G, nl = hc.load_lcc(f)
        n = len(nl)
        W = cr.W_norm(G, nl)
        lam, _ = hc._leading_eigvec(W)
        t0 = time.perf_counter()
        Xl = cr.fast_local_patches(G, nl)             # local patches do not depend on beta
        t_local = time.perf_counter() - t0
        weig, wdeg, wclos, wbet = er.get_baselines(f)
        for m in MULTS:
            beta = min(m / lam, 0.9)
            ref = cr.sir_reference(f, beta=beta, runs=REF_RUNS, tag=f"m{m}")
            t0 = time.perf_counter()
            raw, Wf = cr.compute_raw_features_beta(G, nl, beta)
            Xg = hc.transform_features(raw, Wf)
            pred = cr.ensemble_predict(models, Xl, Xg)
            t_model = time.perf_counter() - t0 + t_local     # full from-scratch model cost
            base = {"dataset": f, "split": cr.SPLIT_OF[f], "nodes": n, "mult": m, "beta": beta,
                    "mean_outbreak_frac": float(ref.mean() / n)}
            scores = {"Ours (Hybrid G-L, zero-shot)": pred, "W-Eigenvector": weig, "Strength": wdeg,
                      "Mean-field reach (k=12)": raw[:, hc.RAW_FEATURE_NAMES.index("MF_reach_k12")]}
            for name, s in scores.items():
                mt = cr.all_metrics(s, ref)
                rows.append({**base, "method": name, "tau20": mt["tau20"], "overlap20": mt["overlap20"],
                             "time_s": t_model if name.startswith("Ours") else np.nan})
            P = cr.transmission_matrix(W, beta)
            res = cr.sir_estimate(P, max(R_GRID), seed=5, checkpoints=R_GRID)
            for R, (est, secs) in res.items():
                mt = cr.all_metrics(est, ref)
                rows.append({**base, "method": f"SIR R={R}", "tau20": mt["tau20"], "overlap20": mt["overlap20"],
                             "time_s": secs})
            print(f"{f} m={m} beta={beta:.3f} outbreak={base['mean_outbreak_frac']:.3f} "
                  f"ours={cr.tau20(pred, ref):.3f} SIR100={cr.tau20(res[100][0], ref):.3f} "
                  f"t_SIR100={res[100][1]:.2f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, "regimes_per_graph.csv"), index=False)

    df = pd.DataFrame(rows)
    summ = df.groupby(["mult", "method"]).agg(tau20=("tau20", "mean"), overlap20=("overlap20", "mean"),
                                              time_s=("time_s", "mean"),
                                              mean_outbreak_frac=("mean_outbreak_frac", "mean")).reset_index()
    summ.to_csv(os.path.join(out, "regimes_summary.csv"), index=False)
    print(summ.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for meth, g in summ.groupby("method"):
        style = dict(lw=2.4, color="#C44E52") if meth.startswith("Ours") else dict(lw=1.2, ls="--" if "SIR" in meth else ":")
        axes[0].plot(g.mult, g.tau20, marker="o", label=meth, **style)
        if "SIR" in meth or meth.startswith("Ours"):
            axes[1].plot(g.mult, g.time_s, marker="o", label=meth, **style)
    axes[0].axvline(1.5, color="grey", lw=0.6)
    axes[0].set_xlabel("beta x lambda_max   (1.5 = training regime)")
    axes[0].set_ylabel("tau@top-20% vs reference")
    axes[0].legend(fontsize=7)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("beta x lambda_max")
    axes[1].set_ylabel("single-core seconds per graph")
    axes[1].set_title("Cost per graph (single core)", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "regimes.png"), dpi=200)


if __name__ == "__main__":
    main()
