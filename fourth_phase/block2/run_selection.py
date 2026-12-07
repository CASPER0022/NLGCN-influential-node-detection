"""
Vaccination step 1 (workplan, Nov 23): smarter selection on top of the scores, no retraining.

Block 2 showed that vaccinating the plain top-k% of our ranking is redundant: the top spreaders sit in one
dense cluster. Two selection rules turn the same scores into a vaccination list:

  * Discount: pick people one at a time. After vaccinating v, every contact j of v is down-weighted
        s_j <- s_j * (1 - c_jv / C_j)
    where c_jv = contact time between j and v and C_j = j's total contact time. Scores are first turned into
    rank percentiles in (0, 1], so the rule works for any score scale (our model outputs z-scores).
  * Adaptive: vaccinate the top 2.5%, remove them from the network, recompute the scores on what is left
    (model: local patches + global features recomputed; Strength: recomputed), repeat.

Both rules are applied to our model AND to Strength, so the comparison stays fair. Evaluation is the Block 2
vaccination experiment (same simulator, same random samples, same 200 runs).

Usage: python run_selection.py [--only NAME ...] [--runs 200]
"""
import os
import time
import argparse
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from scipy.stats import rankdata

import common2 as c2
from common2 import cc, tw, hc

FRACTIONS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20]
STEP = 0.025
ADAPT = os.path.join(c2.CACHE, "adaptive")
os.makedirs(ADAPT, exist_ok=True)

OURS, STR = "Hybrid G-L (ours)", "Strength (W-Deg)"
PLANS = ["Ours: top-k", "Ours + discount", "Ours + adaptive",
         "Strength: top-k", "Strength + discount", "Strength + adaptive",
         "Random", "True SIR ranking"]


def discount_order(score, C, kmax):
    """Greedy selection with the contact-share discount. C = raw contact-time matrix (csr, symmetric)."""
    s = rankdata(score) / len(score)                    # percentile in (0, 1]
    tot = np.asarray(C.sum(axis=1)).ravel()
    alive = np.ones(len(s), bool)
    order = []
    for _ in range(kmax):
        v = int(np.argmax(np.where(alive, s, -np.inf)))
        order.append(v)
        alive[v] = False
        lo, hi = C.indptr[v], C.indptr[v + 1]
        nb, w = C.indices[lo:hi], C.data[lo:hi]
        s[nb] *= 1.0 - w / tot[nb]
    rest = [i for i in np.argsort(-s) if alive[i]]
    return np.array(order + rest)


def residual_scores(net, G, removed, tag, step):
    """Our model's scores on the network without `removed` (indices).
    People outside the remaining largest component come after it, in their original order.
    If the remaining network has no component with at least 3 people, the original scores are kept."""
    orig = np.asarray(net.scores[OURS], dtype=float)
    keep = [u for i, u in enumerate(net.nodes) if i not in removed]
    H = G.subgraph(keep).copy()
    comps = [c for c in nx.connected_components(H) if len(c) >= 3]
    if not comps:
        return orig
    H = H.subgraph(max(comps, key=len)).copy()
    hn = list(H.nodes())
    path = os.path.join(ADAPT, f"{tag}_step{step}.txt")
    with open(path, "w") as fh:
        for u, v, d in H.edges(data=True):
            fh.write(f"{u} {v} {d['weight']}\n")
    X, _ = tw.process_dataset(path, f"{tag}_step{step}", cc.SEMANTICS, precalculated_y=np.ones(len(hn)))
    assert len(X) == len(hn)
    # same pathogen as before vaccination: rescale tau so that tau_eff * w / max_res = tau * w / max_orig
    w_orig = max(d["weight"] for _, _, d in G.edges(data=True))
    w_res = max(d["weight"] for _, _, d in H.edges(data=True))
    raw, Wn = cc.compute_raw_features_tau(H, hn, net.tau * w_res / w_orig)
    Gf = hc.transform_features(raw, Wn).astype(np.float32)
    ours, _ = c2.model_scores(X.astype(np.float32), Gf)
    idx = [net.index[u] for u in hn]
    rank_orig = (np.argsort(np.argsort(orig)) + 1) / (len(orig) + 1)      # in (0, 1)
    out = ours.min() - 2.0 + rank_orig                                     # outside the LCC: below every LCC score
    out[idx] = ours
    return out


def adaptive_order(net, G, score_fn, kmax):
    """Vaccinate in batches of STEP * n, recomputing scores on the remaining network after each batch."""
    batch = max(1, int(round(STEP * net.n)))
    order, removed = [], set()
    step = 0
    while len(order) < kmax:
        s = score_fn(removed, step)
        cand = [i for i in c2.ranking(s) if i not in removed]
        new = cand[:min(batch, kmax - len(order))]
        order += new
        removed |= set(new)
        step += 1
    rest = [i for i in c2.ranking(net.scores[OURS]) if i not in removed]
    return np.array(order + rest)


def plans_for(net, G):
    kmax = int(round(max(FRACTIONS) * net.n))
    C = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=net.nodes, weight="weight", format="csr"))
    f = os.path.join(c2.CACHE, f"{net.key}_selection_orders.npz")
    if os.path.exists(f):
        d = np.load(f)
        orders = {p: d[p] for p in d.files}
    else:
        def ours_res(removed, step):
            return net.scores[OURS] if step == 0 else residual_scores(net, G, removed, net.key, step)

        def str_res(removed, step):
            keep = np.ones(net.n, bool)
            keep[list(removed)] = False
            s = np.asarray(C[:, keep].sum(axis=1)).ravel().astype(float)
            s[~keep] = -np.inf
            return s

        orders = {"Ours: top-k": c2.ranking(net.scores[OURS]),
                  "Ours + discount": discount_order(net.scores[OURS], C, kmax),
                  "Ours + adaptive": adaptive_order(net, G, ours_res, kmax),
                  "Strength: top-k": c2.ranking(net.scores[STR]),
                  "Strength + discount": discount_order(net.scores[STR], C, kmax),
                  "Strength + adaptive": adaptive_order(net, G, str_res, kmax)}
        np.savez(f, **orders)
    orders["Random"] = None
    orders["True SIR ranking"] = c2.ranking(net.y)
    return orders


def run_network(name, runs):
    t0 = time.time()
    net = c2.block1_net(name)
    G, nodes, _ = cc.load_lcc(name)
    assert nodes == net.nodes
    res = c2.vaccination(net, plans_for(net, G), FRACTIONS, runs=runs)
    for r in res:
        r.update(dataset=name, group=cc.GROUP_OF[name], n=net.n)
    print(f"  {name:26s} n={net.n:4d} ({time.time() - t0:.0f}s)", flush=True)
    return res


def write_report(df, runs):
    base = df[df.frac == 0].groupby("dataset").outbreak.first()
    df = df.assign(red=1 - df.outbreak / df.dataset.map(base), red_peak=1 - df.peak / df.dataset.map(
        df[df.frac == 0].groupby("dataset").peak.first()))
    order = list(dict.fromkeys(df.dataset))
    groups = df.groupby("dataset").group.first()
    comp = PLANS[:6]
    L = ["# Vaccination Step 1: Smarter Selection (no retraining)", "",
         "Same scores as Block 2, turned into a vaccination list in three ways: **top-k** (Block 2), **discount** "
         "(pick one at a time, then down-weight each contact j of the vaccinated person v by 1 - c_jv / C_j), and "
         "**adaptive** (vaccinate 2.5% at a time and recompute the scores on the remaining network). Both rules are "
         "applied to our model and to Strength. Outbreak reduction = 1 - outbreak with / without vaccination "
         f"({runs} live-edge samples, calibrated regime, same random samples for every plan). Higher is better; "
         "best plan per row in **bold**. Random and True SIR ranking are references.", "",
         "## Mean outbreak reduction over 26 networks", "",
         "| % vaccinated | " + " | ".join(PLANS) + " |", "|---:|" + "---:|" * len(PLANS)]
    for f in FRACTIONS[1:]:
        m = df[np.isclose(df.frac, f)].groupby("method").red.mean()
        top = m[comp].max()
        L.append(f"| {f:.1%} | " + " | ".join(f"**{m[p]:.3f}**" if p in comp and np.isclose(m[p], top) else f"{m[p]:.3f}"
                                             for p in PLANS) + " |")
    L += ["", "## Mean peak reduction over 26 networks", "",
          "| % vaccinated | " + " | ".join(PLANS) + " |", "|---:|" + "---:|" * len(PLANS)]
    for f in FRACTIONS[1:]:
        m = df[np.isclose(df.frac, f)].groupby("method").red_peak.mean()
        top = m[comp].max()
        L.append(f"| {f:.1%} | " + " | ".join(f"**{m[p]:.3f}**" if p in comp and np.isclose(m[p], top) else f"{m[p]:.3f}"
                                             for p in PLANS) + " |")
    for f in (0.05, 0.10):
        d = df[np.isclose(df.frac, f)].pivot(index="dataset", columns="method", values="red").reindex(order)
        L += ["", f"## Outbreak reduction per network, {f:.0%} vaccinated", "",
              "| Dataset | Group | " + " | ".join(PLANS) + " |", "|---|---|" + "---:|" * len(PLANS)]
        for ds, r in d.iterrows():
            top = r[comp].max()
            L.append(f"| {ds} | {groups[ds]} | " + " | ".join(
                f"**{r[p]:.3f}**" if p in comp and np.isclose(r[p], top) else f"{r[p]:.3f}" for p in PLANS) + " |")
        best = d[comp].apply(lambda r: r.index[np.isclose(r, r.max())].tolist(), axis=1)
        L += ["", "Networks where each plan is best (or tied): " +
              ", ".join(f"{p} {sum(p in b for b in best)}" for p in comp)]
        for a, b in [("Ours + discount", "Strength: top-k"), ("Ours + adaptive", "Strength: top-k"),
                     ("Ours + discount", "Strength + discount"), ("Ours + adaptive", "Strength + adaptive")]:
            L.append(f"- {a} beats {b}: {(d[a] > d[b]).sum()} / {len(d)}")
    L += ["", "## By group (outbreak reduction, 10% vaccinated)", "",
          "| Group | Networks | " + " | ".join(PLANS) + " |", "|---|---:|" + "---:|" * len(PLANS)]
    d = df[np.isclose(df.frac, 0.10)]
    for g in dict.fromkeys(groups):
        sub = d[d.group == g].groupby("method").red.mean()
        L.append(f"| {g} | {(groups == g).sum()} | " + " | ".join(f"{sub[p]:.3f}" for p in PLANS) + " |")
    L += ["", "Figure: `fig_selection_curves.png`."]
    with open(os.path.join(c2.RESULTS, "selection_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return df


def make_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"Ours: top-k": ("#2a6fdb", ":"), "Ours + discount": ("#2a6fdb", "--"), "Ours + adaptive": ("#2a6fdb", "-"),
             "Strength: top-k": ("#43a047", ":"), "Strength + discount": ("#43a047", "--"),
             "Strength + adaptive": ("#43a047", "-"), "Random": ("#c62828", ":"), "True SIR ranking": ("#000000", "-.")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, col, lab in zip(axes, ["red", "red_peak"], ["Final outbreak reduction", "Peak reduction"]):
        for p in PLANS:
            m = df[df.method == p].groupby("frac")[col].mean()
            c, ls = style[p]
            ax.plot(m.index * 100, m.values, ls, color=c, marker="o", ms=3, label=p)
        ax.set_xlabel("% of people vaccinated")
        ax.set_ylabel(f"{lab} (mean over 26 networks)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Vaccination: plain top-k vs smarter selection")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(os.path.join(c2.RESULTS, "fig_selection_curves.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()
    names = args.only or cc.DATASETS
    df = pd.DataFrame([r for n in names for r in run_network(n, args.runs)])
    if args.only is None:
        df.to_csv(os.path.join(c2.RESULTS, "selection_results.csv"), index=False)
        df = write_report(df, args.runs)
        make_figure(df)
    base = df[df.frac == 0].groupby("dataset").outbreak.first()
    df = df.assign(red=1 - df.outbreak / df.dataset.map(base))
    for f in (0.05, 0.10):
        print(f"MEAN reduction @{f:.0%}:", df[np.isclose(df.frac, f)].groupby("method").red.mean()[PLANS].round(3).to_dict())


if __name__ == "__main__":
    main()
