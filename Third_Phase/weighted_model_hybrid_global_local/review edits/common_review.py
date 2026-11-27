"""
Shared code for the reviewer-response experiments (see README.md in this folder).

Everything here reuses the published pipeline so the numbers are comparable with the paper:
  * graph loading / LCC / node order   -> hybrid_common.load_lcc  (same as process_dataset)
  * ground-truth SIR labels             -> cached 500-run labels in "weighted models/results"
  * global descriptors + hybrid model   -> hybrid_common
  * local 6-channel patches             -> fast_local_patches() below: a vectorised re-implementation of
                                           train_wnlgcn_multigraph.process_dataset() that gives the same
                                           tensors (checked by 00_fast_features/validate_fast_features.py),
                                           so the timing comparison is not dominated by slow Python loops.

SIR estimator used for the simulation baseline: live-edge sampling (Kempe et al., 2003). One sample keeps
every directed arc u->v with probability p_uv; the outbreak from seed s is the set reachable from s. One
sample therefore gives an outbreak size for EVERY seed at once, which is the fastest exact Monte-Carlo
estimator of the same quantity the ground truth measures. Using it makes the simulation baseline as strong
as possible (a slow simulator would be a straw man).
"""
import os
import sys
import json
import time
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, breadth_first_order, connected_components
from scipy.stats import kendalltau
import torch

REVIEW_DIR = os.path.dirname(os.path.abspath(__file__))
HYBRID_DIR = os.path.abspath(os.path.join(REVIEW_DIR, ".."))
sys.path.insert(0, HYBRID_DIR)
import hybrid_common as hc  # noqa: E402

# Held-out graphs of the paper: validation graphs (never used for gradients) + unseen test graphs
VAL_DATASETS = list(hc.DEFAULT_VAL_DATASETS)
TEST_DATASETS = list(hc.test_datasets)
HELDOUT = VAL_DATASETS + TEST_DATASETS
FIT_DATASETS = [f for f in hc.train_datasets if f not in VAL_DATASETS]
SPLIT_OF = {**{f: "train" for f in FIT_DATASETS}, **{f: "val" for f in VAL_DATASETS},
            **{f: "test" for f in TEST_DATASETS}}


def out_dir(name):
    d = os.path.join(REVIEW_DIR, name, "results")
    os.makedirs(d, exist_ok=True)
    return d


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


# =====================================================================================
#                                      Metrics
# =====================================================================================
def tau20(pred, y):
    return hc.safe_tau(pred, y, hc.get_subset_indices(y, 20))


def overlap20(pred, y):
    return hc.top_overlap(pred, y, 20)


def tau_all(pred, y):
    t, _ = kendalltau(pred, y)
    return float(t)


def all_metrics(pred, y):
    return {"tau20": tau20(pred, y), "overlap20": overlap20(pred, y), "tau_all": tau_all(pred, y)}


# =====================================================================================
#                          Ground-truth SIR process (same parameters)
# =====================================================================================
def W_norm(G, nodelist):
    W = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight="weight", format="csr").astype(np.float64)
    return sp.csr_matrix(W / W.max())


def ground_truth_beta(W):
    """beta = min(1.5 / lambda_max(W_norm), 0.9)  -- exactly as in process_dataset()."""
    lam, _ = hc._leading_eigvec(W)
    return min(1.5 / lam if lam > 0 else 0.1, 0.9), lam


def transmission_matrix(W, beta):
    P = W.copy()
    P.data = 1.0 - (1.0 - beta) ** P.data
    return sp.csr_matrix(P)


from sir_worker import live_edge_run, ref_chunk as _ref_chunk  # noqa: E402  (torch-free, for parallel workers)


def sir_estimate(P, runs, seed=0, checkpoints=None):
    """
    Single-core live-edge Monte Carlo. Returns {R: (estimate, cumulative seconds)} for every R in
    `checkpoints` (default: just `runs`), so one pass gives the whole accuracy-vs-time curve.
    """
    checkpoints = sorted(set(checkpoints or [runs]))
    rng = np.random.default_rng(seed)
    acc = np.zeros(P.shape[0])
    out, t0 = {}, time.perf_counter()
    for r in range(1, max(checkpoints) + 1):
        acc += live_edge_run(P, rng)
        if r in checkpoints:
            out[r] = (acc / r, time.perf_counter() - t0)
    return out


CACHE_DIR = os.path.join(REVIEW_DIR, "cache")
REF_RUNS = 10000
N_JOBS = 6          # parallel workers for reference simulations (memory-friendly)


def compute_raw_features_beta(G, nodelist, beta):
    """hybrid_common.compute_raw_features with the SIR rate given explicitly (the original always uses the
    ground-truth rule). Used to run the trained model zero-shot in other epidemic regimes."""
    orig = hc._leading_eigvec

    def patched(M, _first=[True]):
        val, vec = orig(M)
        if _first[0]:                       # first call = lambda_max(W): choose lam so that rule gives beta
            _first[0] = False
            return 1.5 / beta, vec
        return val, vec
    hc._leading_eigvec = patched
    try:
        raw, W, b = hc.compute_raw_features(G, nodelist)
    finally:
        hc._leading_eigvec = orig
    assert abs(b - beta) < 1e-9, (b, beta)
    return raw, W


def sir_reference(filename, beta=None, runs=REF_RUNS, tag="gt"):
    """
    High-precision SIR expectation (10,000 live-edge runs, parallel), cached in review edits/cache/.
    The paper's labels are a 500-run estimate and are themselves noisy, so accuracy curves are measured
    against this reference. `beta=None` uses the ground-truth beta rule.
    """
    from joblib import Parallel, delayed
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{filename}_sirref_{tag}_{runs}.npy")
    if os.path.exists(path):
        return np.load(path)
    G, nl = hc.load_lcc(filename)
    W = W_norm(G, nl)
    if beta is None:
        beta, _ = ground_truth_beta(W)
    P = transmission_matrix(W, beta)
    seeds = np.arange(runs) + 777_000
    parts = Parallel(n_jobs=N_JOBS)(delayed(_ref_chunk)(P, c) for c in np.array_split(seeds, N_JOBS))
    ref = np.sum(parts, axis=0) / runs
    np.save(path, ref)
    return ref


# =====================================================================================
#           Fast local 6-channel patches (same output as process_dataset(), vectorised)
# =====================================================================================
def _chunks(n, size):
    for s in range(0, n, size):
        yield np.arange(s, min(n, s + size))


def fast_local_patches(G, nodelist, L=40, chunk=256, dtype=np.float64, timings=None):
    """
    Re-implementation of train_wnlgcn_multigraph.process_dataset() (patch part, no SIR):
      NGI_i = sum_j sqrt(s_j + 0.5) / d_ij   (weighted shortest paths, d = 1 / w_norm)
      NLI_i = s_i * log10(|3-hop ball|) / n
      W_X2 = X + W X,  W_X3 = W_X2 + W W_X2
      patch = node + top-L neighbours by W_NLI3, 6 channels, per-graph channel standardisation.
    All-pairs distances are computed in chunks (memory O(chunk * n) instead of O(n^2)).
    """
    t = {}
    t0 = time.perf_counter()
    n = len(nodelist)
    W = W_norm(G, nodelist)
    A = W.copy()
    A.data[:] = 1.0
    s = np.asarray(W.sum(axis=1)).ravel()
    D = W.copy()
    D.data = 1.0 / D.data

    ngi = np.zeros(n)
    hop = np.zeros(n)
    sq = np.sqrt(s + 0.5)
    for idx in _chunks(n, chunk):
        d = dijkstra(D, directed=False, indices=idx)
        d[np.arange(len(idx)), idx] = np.inf
        with np.errstate(divide="ignore"):
            ngi[idx] = (sq[None, :] / d).sum(axis=1)
        h = dijkstra(A, directed=False, unweighted=True, indices=idx, limit=3.5)
        hop[idx] = np.isfinite(h).sum(axis=1) - 1
    nli = np.where(hop > 0, s * np.log10(np.maximum(hop, 1)) / n, 0.0)
    t["centralities"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    nli2 = nli + W @ nli
    nli3 = nli2 + W @ nli2
    ngi2 = ngi + W @ ngi
    ngi3 = ngi2 + W @ ngi2
    F = np.stack([nli, nli2, nli3, ngi, ngi2, ngi3], axis=0)          # [6, n]
    Fp = np.concatenate([F, np.zeros((6, 1))], axis=1)                  # index n = padding -> 0

    # neighbour order identical to G.neighbors() + stable sort by W_NLI3 (descending)
    index = {u: i for i, u in enumerate(nodelist)}
    size = L + 1
    patch_nodes = np.full((n, size), n, dtype=np.int64)
    for i, u in enumerate(nodelist):
        nb = np.fromiter((index[v] for v in G.neighbors(u)), dtype=np.int64)
        if len(nb):
            nb = nb[np.argsort(-nli3[nb], kind="stable")][:L]
        patch_nodes[i, 0] = i
        patch_nodes[i, 1:1 + len(nb)] = nb

    X = np.empty((n, 6, size, size), dtype=dtype)
    Wc = W.tocsr()
    for i in range(n):
        pn = patch_nodes[i]
        real = pn < n
        sub = np.zeros((size, size))
        r = pn[real]
        sub[np.ix_(real, real)] = Wc[r][:, r].toarray()
        f = Fp[:, pn]                                                   # [6, size]
        C = np.broadcast_to(sub, (6, size, size)).copy()
        C[:, 0, 1:] = f[:, 1:]
        C[:, 1:, 0] = f[:, 1:]
        C[:, np.arange(size), np.arange(size)] = f
        X[i] = C
    mean = X.mean(axis=(0, 2, 3), dtype=np.float64, keepdims=True)
    std = X.std(axis=(0, 2, 3), dtype=np.float64, keepdims=True)
    X -= mean.astype(dtype)
    X /= (std + 1e-6).astype(dtype)
    t["patches"] = time.perf_counter() - t1
    if timings is not None:
        timings.update(t)
    return X.astype(np.float32)


# =====================================================================================
#                                  Hybrid model inference
# =====================================================================================
def load_ensemble(device="cpu"):
    with open(os.path.join(hc.checkpoint_dir, "training_summary.json")) as f:
        summary = json.load(f)
    cfg = summary["config"]
    models = []
    for run in summary["runs"]:
        m = hc.HybridWNLGCN(n_global=hc.N_GLOBAL_FEATURES, hidden=cfg["hidden"], dropout=cfg["dropout"])
        m.load_state_dict(torch.load(os.path.join(hc.checkpoint_dir, run["checkpoint"]), map_location=device))
        models.append(m.to(device).eval())
    return models


def ensemble_predict(models, X_local, X_global, device="cpu"):
    return np.mean([hc.zscore(hc.predict(m, X_local, X_global, device)) for m in models], axis=0)


def model_pipeline(G, nodelist, models, device="cpu"):
    """Full from-scratch cost of ranking one new graph with the trained model. Returns (scores, timings)."""
    t = {}
    t0 = time.perf_counter()
    raw, W, _ = hc.compute_raw_features(G, nodelist)
    Xg = hc.transform_features(raw, W)
    t["global_features"] = time.perf_counter() - t0
    sub = {}
    Xl = fast_local_patches(G, nodelist, timings=sub)
    t["local_centralities"] = sub["centralities"]
    t["local_patches"] = sub["patches"]
    t0 = time.perf_counter()
    pred = ensemble_predict(models, Xl, Xg, device)
    t["inference"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return pred, t, raw
