"""
Input construction for the published ML baselines, implemented as described in each paper.
(torch-free, so it can run in parallel worker processes)

All five methods were published for UNWEIGHTED networks; their inputs are built exactly as described,
from the unweighted structure of each graph (same largest connected component and node order as the
rest of the study). Papers are in ./Paper/.

  RCNN   Yu et al., Knowledge-Based Systems 198 (2020) 105893
  InfGCN Zhao et al., Neurocomputing 414 (2020) 18-26
  CGNN   Zhang et al., Neurocomputing 497 (2022) 13-27
  LCNN   Ahmad et al., Applied Intelligence 54 (2024) 3260-3278
  AGNN   Xiong et al., Applied Soft Computing 163 (2024) 111895  (+ authors' code, github.com/hbjix/AGNN)
"""
import os
import sys
import pickle
import numpy as np
import networkx as nx
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
REVIEW = os.path.abspath(os.path.join(HERE, ".."))
HYBRID = os.path.abspath(os.path.join(REVIEW, ".."))
CACHE = os.path.join(REVIEW, "cache", "published_features")

RCNN_L = 28        # RCNN: L = 28 (Sec. 5.5)
CGNN_L = 16        # CGNN: l = 16 neighbours -> 17 x 17 matrix (Sec. 4.4)
INFGCN_F = 50      # InfGCN: neighbour-network size 50 (Sec. 5.3.2)
LCNN_L = 40        # LCNN: L = 40 one-hop neighbours -> 41 x 41 (Sec. 5.5)


def load_graph(f):
    """Unweighted LCC in the study's node order (hybrid_common.load_lcc, without importing torch)."""
    sys.path.insert(0, os.path.join(HYBRID, "..", "weighted models"))
    from train_wnlgcn_multigraph import load_weighted_graph, target_datasets  # noqa: E402
    datasets = os.path.abspath(os.path.join(HYBRID, "..", "..", "Datasets", "weighted Datasets"))
    path = os.path.join(datasets, "train", f)
    if not os.path.exists(path):
        path = os.path.join(datasets, "test", f)
    G_raw, _ = load_weighted_graph(path, target_datasets.get(f, "positive"))
    comps = sorted(nx.connected_components(G_raw), key=len, reverse=True)
    G = G_raw.subgraph(comps[0]).copy()
    return G, list(G.nodes())


def _adjacency(G, nl):
    A = nx.to_scipy_sparse_array(G, nodelist=nl, weight=None, format="csr").astype(np.float64)
    A.data[:] = 1.0
    return sp.csr_matrix(A)


def _nbrs(A):
    return [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(A.shape[0])]


def layered_neighbours(nbrs, src, size, key):
    """
    Nodes nearest to `src` first (1-hop, then 2-hop, ...); within a hop level, larger `key` first.
    Returns (order, hop) with at most `size` nodes, `src` excluded.
    """
    order, hops, seen, frontier, h = [], [], {src}, [src], 0
    while frontier and len(order) < size:
        h += 1
        layer = []
        for u in frontier:
            for v in nbrs[u]:
                if v not in seen:
                    seen.add(v)
                    layer.append(v)
        layer.sort(key=lambda v: (-key[v], v))
        take = layer[:size - len(order)]
        order += take
        hops += [h] * len(take)
        frontier = layer
    return np.array(order, dtype=np.int64), np.array(hops, dtype=np.int64)


def h_index(values):
    v = np.sort(np.asarray(values))[::-1]
    return int(np.sum(v >= np.arange(1, len(v) + 1)))


# Every builder takes the binary adjacency A (for hop structure / BFS), a "connection" matrix M and a node
# "size" vector s. As published (unweighted): M = A, s = degree. Weighted variant: M = edge weights divided by
# the network's mean edge weight, s = strength in the same units (so with equal weights M = A and s = degree,
# and every weighted variant reduces exactly to the published method).

# ------------------------------------------------------------------------------------------- RCNN
def rcnn_input(A, M, s, L=RCNN_L):
    """Eq. (1): B[0,j] = A[0,j] k_j, B[i,0] = A[i,0] k_i, B[i,i] = k_i, else A[i,j]; zero padding.
    (A -> M, k -> s in the weighted variant; neighbour ties broken by s.)"""
    n, nbrs = A.shape[0], _nbrs(A)
    X = np.zeros((n, 1, L, L), dtype=np.float32)
    for u in range(n):
        order, _ = layered_neighbours(nbrs, u, L - 1, s)
        nodes = np.concatenate([[u], order])
        m = len(nodes)
        S = M[nodes][:, nodes].toarray()
        k = s[nodes]
        B = S.copy()
        B[0, 1:] = S[0, 1:] * k[1:]
        B[1:, 0] = S[1:, 0] * k[1:]
        B[np.arange(m), np.arange(m)] = k
        X[u, 0, :m, :m] = B
    return X


# ------------------------------------------------------------------------------------------- CGNN
def cgnn_input(A, M, s, l=CGNN_L):
    """Sec. 3.1: l BFS neighbours (degree breaks ties), F(x) = |A(x) - B(x)|, B = contracted sub-graph.
    Weighted variant: entries are edge weights; the merged node x' is linked to a second-order neighbour with
    the largest weight from the merged group (= 1 when all weights are equal, as in the paper)."""
    n, nbrs = A.shape[0], _nbrs(A)
    X = np.zeros((n, 1, l + 1, l + 1), dtype=np.float32)
    for u in range(n):
        order, hops = layered_neighbours(nbrs, u, l, s)
        nodes = np.concatenate([[u], order])
        hop = np.concatenate([[0], hops])
        m = len(nodes)
        Asub = M[nodes][:, nodes].toarray()
        B = Asub.copy()
        first, second = hop == 1, hop == 2
        grp = hop <= 1
        link = Asub[grp][:, second].max(axis=0) if second.any() else np.zeros(0)
        # merge x and its first-order neighbours into x' (index 0): remove all their links ...
        B[np.ix_(grp, grp)] = 0.0
        B[np.ix_(first, second)] = 0.0
        B[np.ix_(second, first)] = 0.0
        # ... and connect x' to the second-order neighbours
        B[0, second] = link
        B[second, 0] = link
        X[u, 0, :m, :m] = np.abs(Asub - B)
    return X


# ------------------------------------------------------------------------------------------- InfGCN
def infgcn_input(G, nl, A, M, s, weighted, F=INFGCN_F):
    """
    Sec. 3.1-3.2: neighbour network of F nodes by BFS (an overflowing level keeps its highest-betweenness
    nodes); node features = degree, closeness, betweenness, clustering, each rank-normalised in the whole
    network, f = rank / S - 0.5 (Eq. 1). GCN propagation uses the renormalised adjacency of the neighbour
    network. Returns, per node: features of its F neighbour-network nodes [n, F, 4] (target first, zero
    padded) and the target row of the normalised adjacency [n, F] (the only row the read-out needs).
    Weighted variant: strength; closeness / betweenness with edge length 1 / weight; weighted clustering;
    weighted adjacency in the GCN.
    """
    n, nbrs = A.shape[0], _nbrs(A)
    if weighted:
        idx = {u: i for i, u in enumerate(nl)}
        H = nx.Graph()
        H.add_nodes_from(nl)
        Mc = M.tocoo()
        for i, j, w in zip(Mc.row, Mc.col, Mc.data):
            if i < j:
                H.add_edge(nl[i], nl[j], w=w, dist=1.0 / w)
        bet_d = nx.betweenness_centrality(H, weight="dist")
        clo_d = nx.closeness_centrality(H, distance="dist")
        clu_d = nx.clustering(H, weight="w")
    else:
        bet_d = nx.betweenness_centrality(G)
        clo_d = nx.closeness_centrality(G)
        clu_d = nx.clustering(G)
    bet = np.array([bet_d[u] for u in nl])
    raw = np.stack([s, np.array([clo_d[u] for u in nl]), bet, np.array([clu_d[u] for u in nl])], axis=1)
    # rank position (1 = smallest value; ties share the average rank) / S - 0.5
    from scipy.stats import rankdata
    feat = np.stack([rankdata(raw[:, j]) / n - 0.5 for j in range(4)], axis=1).astype(np.float32)

    Xn = np.zeros((n, F, 4), dtype=np.float32)
    arow = np.zeros((n, F), dtype=np.float32)
    for u in range(n):
        order, _ = layered_neighbours(nbrs, u, F - 1, bet)
        nodes = np.concatenate([[u], order])
        m = len(nodes)
        S = M[nodes][:, nodes].toarray() + np.eye(m)
        d = S.sum(axis=1)
        arow[u, :m] = S[0] / np.sqrt(d[0] * d)
        Xn[u, :m] = feat[nodes]
    deg = np.asarray(A.sum(axis=1)).ravel()
    return {"X": Xn, "a0": arow, "deg": deg, "raw": raw}


# ------------------------------------------------------------------------------------------- LCNN
def lcnn_input(A, M, L=LCNN_L):
    """
    Sec. 4.1-4.3: multi-scale weights WD1..3 (degree, Eqs. 1-3) and WH1..3 (H-index, Eqs. 4-6);
    one-hop neighbours sorted by WD3, top L, binary (L+1) x (L+1) adjacency (Algorithm 1).
    Channels are assembled per batch (Eqs. 7-8) from the compact arrays returned here.
    Weighted variant: A -> M in every formula (WD1 = strength; H-index of the neighbours' strengths;
    patch entries are edge weights).
    """
    n, nbrs = A.shape[0], _nbrs(A)
    wd1 = np.asarray(M.sum(axis=1)).ravel()
    wd2 = wd1 + M @ wd1
    wd3 = wd2 + M @ wd2
    wh1 = np.array([h_index(wd1[nbrs[i]]) if len(nbrs[i]) else 0 for i in range(n)], dtype=np.float64)
    wh2 = wh1 + M @ wh1
    wh3 = wh2 + M @ wh2
    W = np.stack([wd1, wd2, wd3, wh1, wh2, wh3], axis=1).astype(np.float32)      # [n, 6]
    size = L + 1
    binary = (M != A).nnz == 0
    idx = np.full((n, size), -1, dtype=np.int64)
    adj = np.zeros((n, size, size), dtype=np.uint8 if binary else np.float16)
    for u in range(n):
        nb = nbrs[u]
        nb = nb[np.lexsort((nb, -wd3[nb]))][:L]
        nodes = np.concatenate([[u], nb])
        m = len(nodes)
        idx[u, :m] = nodes
        adj[u, :m, :m] = M[nodes][:, nodes].toarray().astype(adj.dtype)
    return {"W": W, "idx": idx, "adj": adj}


# ------------------------------------------------------------------------------------------- driver
WEIGHTED = os.environ.get("VARIANT", "unweighted") == "weighted"
if WEIGHTED:
    CACHE = CACHE + "_weighted"


def build(f):
    """All inputs for one graph, cached. Returns dict + per-method feature times (single core)."""
    import time
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{f}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    G, nl = load_graph(f)
    A = _adjacency(G, nl)
    if WEIGHTED:
        Wr = nx.to_scipy_sparse_array(G, nodelist=nl, weight="weight", format="csr").astype(np.float64)
        M = sp.csr_matrix(Wr / Wr.data.mean())
    else:
        M = A
    s = np.asarray(M.sum(axis=1)).ravel()
    t = {}
    t0 = time.perf_counter(); rc = rcnn_input(A, M, s); t["RCNN"] = time.perf_counter() - t0
    t0 = time.perf_counter(); cg = cgnn_input(A, M, s); t["CGNN"] = time.perf_counter() - t0
    t0 = time.perf_counter(); ig = infgcn_input(G, nl, A, M, s, WEIGHTED); t["InfGCN"] = time.perf_counter() - t0
    t0 = time.perf_counter(); lc = lcnn_input(A, M); t["LCNN"] = time.perf_counter() - t0
    d = {"A": A, "M": M, "deg": np.asarray(A.sum(axis=1)).ravel(), "s": s,
         "rcnn": rc, "cgnn": cg, "infgcn": ig, "lcnn": lc, "feat_time": t}
    with open(path, "wb") as fh:
        pickle.dump(d, fh, protocol=4)
    return d


if __name__ == "__main__":
    from joblib import Parallel, delayed
    names = sys.argv[1:]
    Parallel(n_jobs=3)(delayed(build)(f) for f in names)
