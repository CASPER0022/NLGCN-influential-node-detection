"""
Experiment 3 - comparison with PUBLISHED machine-learning methods for influential-node identification.

Methods (implemented from the papers in ./Paper/; deviations listed in IMPLEMENTATION_NOTES.md):
  RCNN   (Yu et al., 2020)      CNN on an L x L neighbourhood matrix              regression, squared loss
  InfGCN (Zhao et al., 2020)    GCN on a BFS neighbour network, 4 centralities    classification (top 5%)
  CGNN   (Zhang et al., 2022)   CNN on contraction matrices + GNN                 regression, MSE
  LCNN   (Ahmad et al., 2024)   two-branch CNN on multi-scale one-hop matrices    regression, MSE
  AGNN   (Xiong et al., 2024)   per-graph GCN autoencoder + GNN ranker            listMLE
ReGCN (Wu et al., 2024) is not included: its features are eigenvectors of a graph-specific similarity
matrix with a graph-dependent number of columns, so a trained model cannot be applied to an unseen network.

Same protocol for every method, identical to our model: fit on the 21 training graphs with the paper's
500-run SIR labels, choose the checkpoint by Kendall tau@top-20% on the 3 validation graphs, 3 seeds with
z-score ensembling, report on the 17 unseen test graphs (against the 10,000-run reference and the labels).
Each method keeps its own input, architecture, loss and optimiser settings from its paper.

Usage:  python run_published_baselines.py      (trains what is not in checkpoints_published/, then evaluates)
Output: results_published/ml_per_graph.csv, ml_summary.csv, train_times.json, run_log.txt
"""
import os
import sys
import json
import time
import random
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common_review as cr  # noqa: E402
import published_features as pf  # noqa: E402
import published_models as pm  # noqa: E402
hc = cr.hc

WEIGHTED = os.environ.get("VARIANT", "unweighted") == "weighted"   # weighted variants of the five methods
SUFFIX = "_weighted" if WEIGHTED else ""
SMOKE = bool(os.environ.get("SMOKE"))          # quick end-to-end check: 1 epoch, tiny data, scratch output
CKPT = os.path.join(HERE, "checkpoints_published" + SUFFIX + ("_smoke" if SMOKE else ""))
OUT = os.path.join(HERE, "results_published" + SUFFIX + ("_smoke" if SMOKE else ""))
SEEDS = [42, 43, 44]
os.makedirs(CKPT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
FIT, VAL, TEST = cr.FIT_DATASETS, cr.VAL_DATASETS, cr.TEST_DATASETS
if SMOKE:
    FIT, VAL, TEST = ["synthetic_sf_100.txt", "C_elegans.txt"], ["carrib.txt"], ["karate.txt", "synthetic_test_sf_220.txt"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("USE_GPU", "1") == "1" else "cpu")
TRAIN_THREADS = int(os.environ.get("TRAIN_THREADS", os.cpu_count() or 4))


def dev(m):
    return next(m.parameters()).device


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


_DATA = {}


def data(f):
    if f not in _DATA:
        _DATA[f] = pf.build(f)
    return _DATA[f]


def labels(f):
    return hc.load_labels(f).astype(np.float32)


def val_score(predict_fn):
    return float(np.nanmean([cr.tau20(predict_fn(f), labels(f)) for f in VAL]))


def batched(fn, n, bs=4096):
    with torch.no_grad():
        return np.concatenate([fn(slice(i, min(n, i + bs))) for i in range(0, n, bs)])


class Trainer:
    """Generic loop: train for at most `max_epochs`, evaluate every `every` epochs on the validation graphs,
    keep the best state, stop after `patience` epochs without improvement."""

    def __init__(self, name, max_epochs, every, patience):
        self.name, self.max_epochs, self.every, self.patience = name, max_epochs, every, patience
        if SMOKE:
            self.max_epochs, self.every = 1, 1

    def run(self, seed, model, opt, epoch_fn, predict_fn):
        path = os.path.join(CKPT, f"{self.name}_seed{seed}.pth")
        partial = path + ".partial"                     # marks a seed whose training was interrupted
        if os.path.exists(partial):
            for q in (path, partial):
                if os.path.exists(q):
                    os.remove(q)
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location="cpu"))
            return model.eval(), None
        open(partial, "w").close()
        model.to(DEVICE)
        opt.load_state_dict(opt.state_dict())          # optimiser state follows the parameters' device
        best, best_ep, t0 = -np.inf, 0, time.perf_counter()
        for ep in range(1, self.max_epochs + 1):
            model.train()
            loss = epoch_fn(model, opt)
            if ep % self.every == 0 or ep == self.max_epochs:
                model.eval()
                v = val_score(lambda f: predict_fn(model, f))
                v = -np.inf if np.isnan(v) else v              # constant predictions: tau undefined
                if v > best or not os.path.exists(path):
                    best, best_ep = v, ep
                    torch.save(model.state_dict(), path)
                print(f"  [{self.name} s{seed}] ep {ep:4d} loss {loss:.4f} val tau20 {v:.4f} "
                      f"(best {best:.4f} @ {best_ep}) {time.perf_counter() - t0:.0f}s", flush=True)
                if ep - best_ep >= self.patience:
                    break
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        os.remove(partial)
        return model.eval(), time.perf_counter() - t0


def pooled(key_fn, names):
    return np.concatenate([key_fn(f) for f in names])


# ================================================================================================ RCNN
def rcnn_method():
    X = torch.from_numpy(pooled(lambda f: data(f)["rcnn"], FIT))
    Y = torch.from_numpy(pooled(labels, FIT))
    bs = 32

    def epoch(m, opt):
        perm, tot = torch.randperm(len(Y)), 0.0
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            loss = F.mse_loss(m(X[b].to(DEVICE)), Y[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        return tot / len(Y)

    def predict(m, f):
        Xf = torch.from_numpy(data(f)["rcnn"])
        return batched(lambda s: m(Xf[s].to(dev(m))).cpu().numpy(), len(Xf))
    tr = Trainer("rcnn", max_epochs=500, every=5, patience=50)
    return [tr.run(s, *_mk(s, lambda: pm.RCNN(), lambda p: torch.optim.Adam(p, lr=1e-3)), epoch, predict)
            for s in SEEDS], predict


# ================================================================================================ CGNN
def _adj_t(f):
    return pm.sparse_torch(data(f)["M"] if "M" in data(f) else data(f)["A"])


def cgnn_method():
    """CGNN's score sigma(||e||) can only take values in (0.5, 1), so the labels (in (0, 1]) are mapped to
    0.5 + 0.5 y. This is monotone, so the ranking the model is asked to learn is unchanged."""
    fit = [(torch.from_numpy(data(f)["cgnn"]).to(DEVICE), _adj_t(f).to(DEVICE),
            torch.from_numpy(0.5 + 0.5 * labels(f)).to(DEVICE)) for f in FIT]

    def epoch(m, opt):
        tot = 0.0
        for i in np.random.permutation(len(fit)):
            X, A, y = fit[i]
            loss = F.mse_loss(m(X, A), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        return tot / len(fit)

    def predict(m, f):
        with torch.no_grad():
            return m(torch.from_numpy(data(f)["cgnn"]).to(dev(m)), _adj_t(f).to(dev(m))).cpu().numpy()
    tr = Trainer("cgnn", max_epochs=500, every=5, patience=50)
    return [tr.run(s, *_mk(s, lambda: pm.CGNN(), lambda p: torch.optim.Adam(p, lr=0.01)), epoch, predict)
            for s in SEEDS], predict


# ================================================================================================ InfGCN
def infgcn_train_set():
    """Sec. 4 / 5.1: top 5% = influential; non-influential nodes sampled to a 2:1 negative:positive ratio;
    nodes with degree < 3 are left out of training (as in the paper)."""
    rng = np.random.default_rng(0)
    Xs, As, Ys = [], [], []
    for f in FIT:
        d, y = data(f)["infgcn"], labels(f)
        k = max(1, int(round(0.05 * len(y))))
        top = np.zeros(len(y), bool)
        top[np.argsort(-y, kind="stable")[:k]] = True
        ok = d["deg"] >= 3
        pos = np.where(top & ok)[0]
        neg = np.where(~top & ok)[0]
        neg = rng.choice(neg, size=min(len(neg), 2 * len(pos)), replace=False)
        sel = np.concatenate([pos, neg])
        Xs.append(d["X"][sel])
        As.append(d["a0"][sel])
        Ys.append(top[sel].astype(np.int64))
    return torch.from_numpy(np.concatenate(Xs)), torch.from_numpy(np.concatenate(As)), \
        torch.from_numpy(np.concatenate(Ys))


def infgcn_method():
    X, A0, Y = infgcn_train_set()
    bs = 32

    def epoch(m, opt):
        perm, tot = torch.randperm(len(Y)), 0.0
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            loss = F.nll_loss(m(X[b].to(DEVICE), A0[b].to(DEVICE)), Y[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        return tot / len(Y)

    def predict(m, f):
        d = data(f)["infgcn"]
        Xf, Af = torch.from_numpy(d["X"]), torch.from_numpy(d["a0"])
        return batched(lambda s: pm.InfGCN.score(m(Xf[s].to(dev(m)), Af[s].to(dev(m)))).cpu().numpy(), len(Xf))
    tr = Trainer("infgcn", max_epochs=200, every=2, patience=20)
    return [tr.run(s, *_mk(s, lambda: pm.InfGCN(),
                           lambda p: torch.optim.Adam(p, lr=1e-4, weight_decay=1e-4)), epoch, predict)
            for s in SEEDS], predict


# ================================================================================================ LCNN
def lcnn_arrays(f):
    d = data(f)["lcnn"]
    W, idx = d["W"], d["idx"]
    Wp = np.concatenate([W, np.zeros((1, 6), np.float32)])[np.where(idx < 0, len(W), idx)]   # [n, S, 6]
    return d["adj"], Wp.astype(np.float32), W


def lcnn_method():
    arrs = [lcnn_arrays(f) for f in FIT]
    ADJ = torch.from_numpy(np.concatenate([a[0] for a in arrs]))
    WP = torch.from_numpy(np.concatenate([a[1] for a in arrs]))
    W0 = torch.from_numpy(np.concatenate([a[2] for a in arrs]))
    Y = torch.from_numpy(pooled(labels, FIT))
    del arrs
    bs = 4

    def epoch(m, opt):
        perm, tot = torch.randperm(len(Y)), 0.0
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            loss = F.mse_loss(m(pm.lcnn_channels(ADJ[b].to(DEVICE), WP[b].to(DEVICE), W0[b].to(DEVICE))),
                              Y[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        return tot / len(Y)

    def predict(m, f):
        adj, wp, w0 = (torch.from_numpy(a) for a in lcnn_arrays(f))
        d = dev(m)
        return batched(lambda s: m(pm.lcnn_channels(adj[s].to(d), wp[s].to(d), w0[s].to(d))).cpu().numpy(),
                       len(adj), bs=512)
    tr = Trainer("lcnn", max_epochs=200, every=1, patience=10)
    return [tr.run(s, *_mk(s, lambda: pm.LCNN(), lambda p: torch.optim.Adam(p, lr=5e-4)), epoch, predict)
            for s in SEEDS], predict


# ================================================================================================ AGNN
AGNN_EMB = os.path.join(cr.CACHE_DIR, "published_features", "agnn_embeddings" + SUFFIX)


def agnn_embedding(f):
    """Per-graph autoencoder (Sec. 4.1; code: Adam lr 0.01, weight decay 5e-4, 500 epochs, seed 17)."""
    os.makedirs(AGNN_EMB, exist_ok=True)
    path = os.path.join(AGNN_EMB, f"{f}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["H"], float(z["t"])
    A = data(f)["M"] if "M" in data(f) else data(f)["A"]          # weighted variant: weighted adjacency
    n = A.shape[0]
    At = A + sp.eye(n)
    dinv = 1.0 / np.sqrt(np.asarray(At.sum(axis=1)).ravel())
    Ahat = pm.sparse_torch(sp.diags(dinv) @ At @ sp.diags(dinv))
    deg = torch.from_numpy(np.asarray(A.sum(axis=1)).astype(np.float32)).view(-1, 1)
    set_seed(17)
    ae = pm.AGNNAutoencoder(n)
    opt = torch.optim.Adam(ae.parameters(), lr=0.01, weight_decay=5e-4)
    t0 = time.perf_counter()
    with torch.enable_grad():
        for _ in range(500):
            _, Z = ae(Ahat)
            loss = torch.norm(Z - deg, p="fro")
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        H = ae(Ahat)[0].numpy()
    t = time.perf_counter() - t0
    np.savez(path, H=H, t=t)
    return H, t


def _a1(f):
    A = data(f)["M"] if "M" in data(f) else data(f)["A"]
    return pm.sparse_torch(A + sp.eye(A.shape[0]))


def agnn_method():
    fit = [(torch.from_numpy(agnn_embedding(f)[0]).to(DEVICE), _a1(f).to(DEVICE),
            torch.from_numpy(labels(f)).to(DEVICE)) for f in FIT]

    def epoch(m, opt):
        tot = 0.0
        for i in np.random.permutation(len(fit)):
            H, A1, y = fit[i]
            loss = pm.list_mle(m(H, A1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        return tot / len(fit)

    def predict(m, f):
        with torch.no_grad():
            H = agnn_embedding(f)[0]
            return m(torch.from_numpy(H).to(dev(m)), _a1(f).to(dev(m))).cpu().numpy()
    tr = Trainer("agnn", max_epochs=3000, every=1, patience=100)
    return [tr.run(s, *_mk(s, lambda: pm.AGNNRanker(),
                           lambda p: torch.optim.Adam(p, lr=1e-3, weight_decay=5e-4)), epoch, predict)
            for s in SEEDS], predict


def _mk(seed, model_fn, opt_fn):
    set_seed(seed)
    m = model_fn()
    return m, opt_fn(m.parameters())


# ================================================================================================ main
METHODS = {"RCNN (Yu et al. 2020)": rcnn_method, "InfGCN (Zhao et al. 2020)": infgcn_method,
           "CGNN (Zhang et al. 2022)": cgnn_method, "LCNN (Ahmad et al. 2024)": lcnn_method,
           "AGNN (Xiong et al. 2024)": agnn_method}
if WEIGHTED:
    METHODS = {k.replace(" (", " - weighted ("): v for k, v in METHODS.items()}
FEAT_KEY = {"RCNN (Yu et al. 2020)": "RCNN", "InfGCN (Zhao et al. 2020)": "InfGCN",
            "CGNN (Zhang et al. 2022)": "CGNN", "LCNN (Ahmad et al. 2024)": "LCNN"}


def main():
    torch.set_num_threads(TRAIN_THREADS)
    for f in FIT + VAL + TEST:
        data(f)
    tpath = os.path.join(OUT, "train_times.json")
    train_times = json.load(open(tpath)) if os.path.exists(tpath) else {}
    predictors = {}
    for name, fn in METHODS.items():
        print(f"\n=== {name}", flush=True)
        runs, predict = fn()
        models = [m.cpu().eval() for m, _ in runs]
        t = [x for _, x in runs if x is not None]
        if t:
            train_times[name] = sum(t)
            json.dump(train_times, open(tpath, "w"), indent=2)
        predictors[name] = (models, predict)

    ens = cr.load_ensemble()
    budget = pd.read_csv(os.path.join(cr.REVIEW_DIR, "01_sir_equal_time_budget", "results",
                                      "sir_budget_summary.csv")).set_index("dataset")
    torch.set_num_threads(1)                    # inference timed on one core, like every other timing
    rows = []
    for f in VAL + TEST:
        y_lab, y_ref = hc.load_labels(f), cr.sir_reference(f)
        preds = {"Ours (Hybrid G-L)": (cr.ensemble_predict(ens, hc.load_local_X(f), hc.get_global_features(f)[0]),
                                       budget.loc[f, "model_time_s"])}
        for name, (models, predict) in predictors.items():
            t0 = time.perf_counter()
            s = np.mean([hc.zscore(predict(m, f)) for m in models], axis=0)
            t_inf = time.perf_counter() - t0
            t_feat = (agnn_embedding(f)[1] if name.startswith("AGNN")
                      else data(f)["feat_time"][FEAT_KEY[name.replace(" - weighted (", " (")]])
            preds[name] = (s, t_inf + t_feat)
        for name, (s, t) in preds.items():
            ml, mr = cr.all_metrics(s, y_lab), cr.all_metrics(s, y_ref)
            rows.append({"dataset": f, "split": cr.SPLIT_OF[f], "nodes": len(y_lab), "method": name,
                         "tau20": ml["tau20"], "overlap20": ml["overlap20"], "tau20_ref": mr["tau20"],
                         "overlap20_ref": mr["overlap20"], "time_to_rank_s": t})
        print(f"  evaluated {f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ml_per_graph.csv"), index=False)

    test = df[df.split == "test"]
    ours = test[test.method.str.startswith("Ours")].set_index("dataset")
    js = json.load(open(os.path.join(cr.REVIEW_DIR, "02_computational_cost", "results", "training_cost_summary.json")))
    summ = []
    for name in ["Ours (Hybrid G-L)"] + list(METHODS):
        t = test[test.method == name].set_index("dataset").loc[ours.index]
        v = df[(df.split == "val") & (df.method == name)]
        r = {"method": name, "test_tau20_ref": t.tau20_ref.mean(), "test_overlap20_ref": t.overlap20_ref.mean(),
             "test_tau20": t.tau20.mean(), "test_overlap20": t.overlap20.mean(), "val_tau20": v.tau20.mean(),
             "time_to_rank_s": t.time_to_rank_s.mean(),
             "train_time_s_3seeds": js["training_60_epochs_3_seeds_s_extrapolated"] if name.startswith("Ours")
             else train_times.get(name)}
        if not name.startswith("Ours"):
            r["ours_wins_tau20_ref"] = int((ours.tau20_ref > t.tau20_ref).sum())
            r["ours_losses_tau20_ref"] = int((ours.tau20_ref < t.tau20_ref).sum())
            try:
                r["wilcoxon_p_tau20_ref"] = wilcoxon(ours.tau20_ref, t.tau20_ref).pvalue
                r["wilcoxon_p_tau20"] = wilcoxon(ours.tau20, t.tau20).pvalue
            except ValueError:
                pass
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(OUT, "ml_summary.csv"), index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
