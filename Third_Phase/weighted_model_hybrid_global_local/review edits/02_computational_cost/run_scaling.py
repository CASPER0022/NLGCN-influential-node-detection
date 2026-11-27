"""
Experiment 2a - computational cost vs network size  (Reviewer point 1 and 3)

Synthetic weighted scale-free graphs (BBV model, m = 3, delta = 1.5: the same generator settings as the
paper's synthetic graphs) with N = 1k ... 20k nodes. On ONE CPU core we time:
  * classical centralities: Strength, PageRank, W-Eigenvector, k-shell, W-Closeness, W-Betweenness
  * the Hybrid model from scratch: global descriptors, local centralities (NGI / NLI), patches, inference
  * direct SIR simulation (live-edge, the fastest estimator) - time per run, reported for R = 100 / 500 runs -
    in TWO epidemic regimes:
        "paper rule"  beta = min(1.5 / lambda_max, 0.9) (the ground-truth rule; small outbreaks on these graphs)
        "10% outbreak" transmission rate calibrated so the mean outbreak reaches 10% of the network
    to check whether the cost of a simulation grows with the outbreak size (the model's cost does not depend on it).

Exact W-Closeness / W-Betweenness (networkx, O(NM)) are timed up to N = 5000 and extrapolated from a
200-source sample beyond that (column *_extrapolated = True).

Usage:  python run_scaling.py [--sizes 1000 2000 5000 10000 20000]
Output: results/scaling_times.csv, results/scaling_times.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time
import argparse
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import common_review as cr  # noqa: E402
hc = cr.hc


def fast_bbv(n, m=3, delta=1.5, w0=1.0, seed=0):
    """Barrat-Barthelemy-Vespignani weighted scale-free graph (same rules as generate_bbv_graph, O(n m k))."""
    rng = np.random.default_rng(seed)
    G = nx.complete_graph(m + 1)
    nx.set_edge_attributes(G, w0, "weight")
    s = np.zeros(n)
    for u in range(m + 1):
        s[u] = m * w0
    for new in range(m + 1, n):
        p = s[:new] / s[:new].sum()
        targets = rng.choice(new, size=m, replace=False, p=p)
        for i in targets:
            si = s[i]
            for j in G.neighbors(i):
                inc = delta * G[i][j]["weight"] / si
                G[i][j]["weight"] += inc
                s[j] += inc
            s[i] += delta
        for i in targets:
            G.add_edge(new, int(i), weight=w0)
            s[i] += w0
            s[new] += w0
    return G


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def sir_time_per_run(P, runs):
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    sizes = [cr.live_edge_run(P, rng).mean() for _ in range(runs)]
    return (time.perf_counter() - t0) / runs, float(np.mean(sizes))


def calibrate_rate(W, target=0.10, runs=20, iters=14):
    """p_uv = 1 - exp(-tau w_uv); bisection on log(tau) for mean outbreak fraction = target."""
    n = W.shape[0]
    lo, hi = np.log(1e-2), np.log(1e4)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        P = W.copy()
        P.data = -np.expm1(-np.exp(mid) * W.data)
        rng = np.random.default_rng(1)
        frac = np.mean([cr.live_edge_run(P, rng).mean() for _ in range(runs)]) / n
        lo, hi = (mid, hi) if frac < target else (lo, mid)
    P = W.copy()
    P.data = -np.expm1(-np.exp(0.5 * (lo + hi)) * W.data)
    return sp.csr_matrix(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000])
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = cr.out_dir("02_computational_cost")
    models = cr.load_ensemble()
    rows = []
    for N in args.sizes:
        G, t_gen = timed(lambda: fast_bbv(N, seed=N))
        nl = list(G.nodes())
        print(f"\nN={N}  M={G.number_of_edges()}  (generated in {t_gen:.1f}s)", flush=True)
        r = {"N": N, "M": G.number_of_edges()}
        W = cr.W_norm(G, nl)

        # ---- classical centralities
        _, r["Strength"] = timed(lambda: np.asarray(W.sum(axis=1)).ravel())
        _, r["PageRank"] = timed(lambda: nx.pagerank(G, weight="weight"))
        _, r["W-Eigenvector"] = timed(lambda: hc._leading_eigvec(W))
        _, r["k-shell"] = timed(lambda: nx.core_number(G))
        G_dist = nx.Graph()
        for u, v, d in G.edges(data=True):
            G_dist.add_edge(u, v, distance=1.0 / d["weight"])
        if N <= 5000:
            _, r["W-Closeness"] = timed(lambda: nx.closeness_centrality(G_dist, distance="distance"))
            _, r["W-Betweenness"] = timed(lambda: nx.betweenness_centrality(G_dist, weight="distance"))
            r["exact_paths_extrapolated"] = False
        else:
            k = 200
            src = list(np.random.default_rng(0).choice(nl, k, replace=False))
            _, tc = timed(lambda: [nx.single_source_dijkstra_path_length(G_dist, s, weight="distance") for s in src])
            _, tb = timed(lambda: nx.betweenness_centrality_subset(G_dist, src, nl, weight="distance"))
            r["W-Closeness"], r["W-Betweenness"] = tc * N / k, tb * N / k
            r["exact_paths_extrapolated"] = True

        # ---- hybrid model from scratch
        tt = {}
        t0 = time.perf_counter()
        raw, Wf, _ = hc.compute_raw_features(G, nl)
        Xg = hc.transform_features(raw, Wf)
        tt["model_global_features"] = time.perf_counter() - t0
        sub = {}
        Xl = cr.fast_local_patches(G, nl, timings=sub, dtype=np.float32)
        tt["model_local_centralities"], tt["model_local_patches"] = sub["centralities"], sub["patches"]
        _, tt["model_inference"] = timed(lambda: cr.ensemble_predict(models, Xl, Xg))
        del Xl
        r.update(tt)
        r["Hybrid model (total)"] = sum(tt.values())

        # ---- direct SIR simulation, two regimes
        beta, _ = cr.ground_truth_beta(W)
        P_rule = cr.transmission_matrix(W, beta)
        n_runs = 20 if N <= 5000 else 8
        tr, size_rule = sir_time_per_run(P_rule, n_runs)
        P_10 = calibrate_rate(W)
        t10, size_10 = sir_time_per_run(P_10, n_runs)
        r.update({
            "beta_rule": beta, "sir_rule_mean_outbreak_frac": size_rule / N,
            "sir_rule_time_per_run": tr, "SIR x100 (paper rule)": 100 * tr, "SIR x500 (paper rule)": 500 * tr,
            "sir_10pct_mean_outbreak_frac": size_10 / N,
            "sir_10pct_time_per_run": t10, "SIR x100 (10% outbreak)": 100 * t10, "SIR x500 (10% outbreak)": 500 * t10,
        })
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, "scaling_times.csv"), index=False)

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    styles = {
        "Strength": ("#999999", ":"), "PageRank": ("#8172B2", ":"), "W-Eigenvector": ("#64B5CD", ":"),
        "W-Closeness": ("#CCB974", "--"), "W-Betweenness": ("#937860", "--"),
        "Hybrid model (total)": ("#C44E52", "-"),
        "SIR x500 (paper rule)": ("#4C72B0", "-."), "SIR x500 (10% outbreak)": ("#1f3a93", "-"),
    }
    for col, (c, ls) in styles.items():
        ax.plot(df.N, df[col], marker="o", color=c, ls=ls, lw=2.2 if "Hybrid" in col else 1.4, label=col)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of nodes N (weighted scale-free, BBV)")
    ax.set_ylabel("single-core seconds")
    ax.set_title("Cost of ranking all nodes of one new network")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling_times.png"), dpi=200)
    print(df.to_string())


if __name__ == "__main__":
    main()
