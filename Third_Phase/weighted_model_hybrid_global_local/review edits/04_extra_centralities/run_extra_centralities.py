"""
Experiment 4 - stronger classical baselines, incl. random-walk centralities  (Reviewer point 2)

On every held-out graph we compute (and time, single core):
  random-walk family : PageRank, LeaderRank, Katz, Random-walk (current-flow) betweenness
  spectral           : W-Eigenvector, Non-backtracking centrality (Martin, Zhang & Newman 2014)
  path / structural  : Strength, Degree, k-shell, H-index, W-Closeness, W-Betweenness,
                       Collective Influence (l = 2), Gravity model (r = 3)
  SIR-specific       : Expected Force (Lawyer 2015), Dynamics-Sensitive centrality and the
                       individual-based mean-field outbreak size (both use the true beta; both are also
                       inputs of our model, so this shows the gain from learning over the best single input)
and compare them with the Hybrid model, against the paper's 500-run labels and the 10,000-run reference.

Usage:  python run_extra_centralities.py
Output: results/centralities_per_graph.csv, results/centralities_summary.csv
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
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, spsolve
from scipy.sparse.csgraph import dijkstra
from scipy.stats import wilcoxon
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common_review as cr  # noqa: E402
hc = cr.hc


# ----------------------------------------------------------------------------- measures
def leaderrank(W, iters=1000, tol=1e-10):
    """Weighted LeaderRank: ground node linked to every node with weight 1."""
    n = W.shape[0]
    Wg = sp.bmat([[W, sp.csr_matrix(np.ones((n, 1)))], [sp.csr_matrix(np.ones((1, n))), None]]).tocsr()
    T = sp.diags(1.0 / np.asarray(Wg.sum(axis=1)).ravel()) @ Wg      # row-stochastic
    s = np.ones(n + 1)
    s[-1] = 0.0
    TT = T.T.tocsr()
    for _ in range(iters):
        s_new = TT @ s
        if np.abs(s_new - s).sum() < tol:
            s = s_new
            break
        s = s_new
    return s[:n] + s[n] / n


def katz(W, frac=0.9):
    lam, _ = hc._leading_eigvec(W)
    a = frac / lam
    n = W.shape[0]
    return spsolve((sp.eye(n) - a * W).tocsc(), np.ones(n))


def nonbacktracking(A):
    n = A.shape[0]
    d = np.asarray(A.sum(axis=1)).ravel()
    I = sp.eye(n)
    M = sp.bmat([[A, I - sp.diags(d)], [I, None]]).tocsr()
    vals, vecs = eigs(M.astype(float), k=1, which="LR")
    v = np.real(vecs[:n, 0])
    return np.abs(v)


def ball_stats(A, deg, chunk=256):
    """Collective Influence (l=2) and gravity model (radius 3) from hop distances."""
    n = A.shape[0]
    ci, grav = np.zeros(n), np.zeros(n)
    for s in range(0, n, chunk):
        idx = np.arange(s, min(n, s + chunk))
        h = dijkstra(A, directed=False, unweighted=True, indices=idx, limit=3.5)
        on2 = (h == 2)
        ci[idx] = (deg[idx] - 1) * (on2 * (deg - 1)[None, :]).sum(axis=1)
        within = np.isfinite(h) & (h > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(within, deg[None, :] / np.where(within, h, 1.0) ** 2, 0.0)
        grav[idx] = deg[idx] * g.sum(axis=1)
    return ci, grav


def expected_force(A):
    """ExF (Lawyer 2015): entropy of the cluster-degree distribution over all distinct
    clusters {seed, j, k} reachable after two transmissions."""
    A = A.tocsr()
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel().astype(int)
    nbr = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]
    nset = [set(x.tolist()) for x in nbr]
    out = np.zeros(n)
    for i in range(n):
        Ni = nbr[i]
        cd = []
        for j in Ni:
            for k in nbr[j]:                       # path i - j - k, k not adjacent to i
                if k != i and k not in nset[i]:
                    e_jk = 1
                    cd.append(deg[i] + deg[j] + deg[k] - 2 * (1 + e_jk))
        Ni_sorted = np.sort(Ni)
        for a in range(len(Ni_sorted)):            # k also neighbour of i: unordered pairs
            j = Ni_sorted[a]
            for k in Ni_sorted[a + 1:]:
                e_jk = 1 if k in nset[j] else 0
                cd.append(deg[i] + deg[j] + deg[k] - 2 * (2 + e_jk))
        cd = np.asarray(cd, dtype=float)
        cd = cd[cd > 0]
        if cd.size:
            p = cd / cd.sum()
            out[i] = -(p * np.log(p)).sum()
    return out


def h_index(A, deg):
    A = A.tocsr()
    h = np.zeros(A.shape[0])
    for i in range(A.shape[0]):
        d = np.sort(deg[A.indices[A.indptr[i]:A.indptr[i + 1]]])[::-1]
        h[i] = np.sum(d >= np.arange(1, len(d) + 1))
    return h


def rw_betweenness(G, nl):
    n = len(nl)
    if n <= 1500:
        d = nx.current_flow_betweenness_centrality(G, weight="weight", solver="lu")  # sparse LU, no dense inverse
        tag = "exact"
    else:
        d = nx.approximate_current_flow_betweenness_centrality(G, weight="weight", epsilon=0.5, kmax=2000, seed=0, solver="lu")
        tag = "approx"
    return np.array([d[u] for u in nl]), tag


def compute_all(f):
    G, nl = hc.load_lcc(f)
    W = cr.W_norm(G, nl)
    A = W.copy()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    res, tim = {}, {}

    def run(name, fn):
        t0 = time.perf_counter()
        res[name] = np.asarray(fn(), dtype=float)
        tim[name] = time.perf_counter() - t0

    run("Degree", lambda: deg)
    run("Strength", lambda: np.asarray(W.sum(axis=1)).ravel())
    run("PageRank", lambda: (lambda d: [d[u] for u in nl])(nx.pagerank(G, weight="weight")))
    run("LeaderRank", lambda: leaderrank(W))
    run("Katz", lambda: katz(W))
    t0 = time.perf_counter()
    res["RW-Betweenness"], rw_tag = rw_betweenness(G, nl)
    tim["RW-Betweenness"] = time.perf_counter() - t0
    run("W-Eigenvector", lambda: hc._leading_eigvec(W)[1])
    run("Non-backtracking", lambda: nonbacktracking(A))
    run("k-shell", lambda: (lambda d: [d[u] for u in nl])(nx.core_number(G)))
    run("H-index", lambda: h_index(A, deg))
    t0 = time.perf_counter()
    ci, grav = ball_stats(A, deg)
    res["Collective Influence"], res["Gravity"] = ci, grav
    tim["Collective Influence"] = tim["Gravity"] = time.perf_counter() - t0
    run("Expected Force", lambda: expected_force(A))
    G_dist = nx.Graph()
    for u, v, d in G.edges(data=True):
        G_dist.add_edge(u, v, distance=1.0 / d.get("weight", 1.0))
    run("W-Closeness", lambda: (lambda d: [d[u] for u in nl])(nx.closeness_centrality(G_dist, distance="distance")))
    run("W-Betweenness", lambda: (lambda d: [d[u] for u in nl])(
        nx.betweenness_centrality(G_dist, weight="distance", normalized=True)))
    # SIR-aware descriptors (inputs of our model); time = the full global-descriptor computation
    t0 = time.perf_counter()
    raw, _, _ = hc.compute_raw_features(G, nl)
    t_raw = time.perf_counter() - t0
    names = hc.RAW_FEATURE_NAMES
    for label, col in (("Dynamics-Sensitive (k=4)", "DS_k4"), ("Mean-field reach (k=3)", "MF_reach_k3"),
                       ("Mean-field reach (k=12)", "MF_reach_k12")):
        res[label] = raw[:, names.index(col)]
        tim[label] = t_raw
    return res, tim, rw_tag


def main():
    torch.set_num_threads(1)
    out = cr.out_dir("04_extra_centralities")
    models = cr.load_ensemble()
    csv = os.path.join(out, "centralities_per_graph.csv")
    rows = pd.read_csv(csv).fillna({"note": ""}).to_dict("records") if os.path.exists(csv) else []
    done = {r["dataset"] for r in rows}
    for f in cr.HELDOUT:
        if f in done:                      # resume after an interruption
            continue
        print(f"{f} ...", flush=True)
        res, tim, rw_tag = compute_all(f)
        res["Ours (Hybrid G-L)"] = cr.ensemble_predict(models, hc.load_local_X(f), hc.get_global_features(f)[0])
        y_lab, y_ref = hc.load_labels(f), cr.sir_reference(f)
        for meth, s in res.items():
            ml, mr = cr.all_metrics(s, y_lab), cr.all_metrics(s, y_ref)
            rows.append({"dataset": f, "split": cr.SPLIT_OF[f], "nodes": len(y_lab), "method": meth,
                         "tau20": ml["tau20"], "overlap20": ml["overlap20"],
                         "tau20_ref": mr["tau20"], "overlap20_ref": mr["overlap20"],
                         "time_s": tim.get(meth, np.nan),
                         "note": rw_tag if meth == "RW-Betweenness" else ""})
        pd.DataFrame(rows).to_csv(os.path.join(out, "centralities_per_graph.csv"), index=False)

    df = pd.DataFrame(rows)
    test = df[df.split == "test"]
    ours = test[test.method == "Ours (Hybrid G-L)"].set_index("dataset")
    summ = []
    for meth in df.method.unique():
        t = test[test.method == meth].set_index("dataset").loc[ours.index]
        r = {"method": meth, "test_tau20": t.tau20.mean(), "test_overlap20": t.overlap20.mean(),
             "test_tau20_ref": t.tau20_ref.mean(), "test_overlap20_ref": t.overlap20_ref.mean(),
             "val_tau20": df[(df.split == "val") & (df.method == meth)].tau20.mean(),
             "mean_time_s": t.time_s.mean()}
        if meth != "Ours (Hybrid G-L)":
            r["ours_wins_tau20_ref"] = int((ours.tau20_ref > t.tau20_ref).sum())
            r["wilcoxon_p_tau20_ref"] = wilcoxon(ours.tau20_ref, t.tau20_ref).pvalue
        summ.append(r)
    summ = pd.DataFrame(summ).sort_values("test_tau20_ref", ascending=False)
    summ.to_csv(os.path.join(out, "centralities_summary.csv"), index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
