"""Light-weight live-edge SIR worker (numpy / scipy only) for parallel jobs.
Kept separate from common_review.py so that parallel workers do not import torch (memory)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components


def live_edge_run(P, rng):
    """Outbreak size from every seed for one live-edge sample."""
    n = P.shape[0]
    rows = np.repeat(np.arange(n), np.diff(P.indptr))
    keep = rng.random(P.nnz) < P.data
    live = sp.csr_matrix((np.ones(keep.sum()), (rows[keep], P.indices[keep])), shape=P.shape)
    n_comp, comp = connected_components(live, directed=True, connection="strong")
    rep = np.full(n_comp, -1)
    rep[comp[::-1]] = np.arange(n)[::-1]
    size = np.empty(n_comp)
    for c in range(n_comp):
        size[c] = len(breadth_first_order(live, rep[c], directed=True, return_predecessors=False))
    return size[comp]


def ref_chunk(P, seeds):
    acc = np.zeros(P.shape[0])
    for s in seeds:
        acc += live_edge_run(P, np.random.default_rng(int(s)))
    return acc
