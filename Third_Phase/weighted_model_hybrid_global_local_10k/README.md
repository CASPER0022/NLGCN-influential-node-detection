# Hybrid Global-Local WNLGCN retrained on 10,000-run SIR labels

This folder holds a **copy** of the hybrid model, retrained on more precise training labels. The original model in
`../weighted_model_hybrid_global_local/` is unchanged.

## Why this was done
The paper's labels average 500 SIR simulations per node. Outbreaks in this setting are small (about 1.7% of nodes),
so a single simulation is mostly luck. As a result the 500-run labels agree with a 10,000-run estimate at only
Kendall τ@top-20% ≈ 0.80 (0.68–0.94 per graph, see `results/make_labels_log.txt`). The question was whether the
model would rank spreaders better if it learned from precise labels.

## What changed (and what did not)
| | Original model | This model |
|---|---|---|
| Training / validation labels | 500-run SIR | **10,000-run SIR** (same SIR process and β rule) |
| Architecture, descriptors, local patches, loss, hyper-parameters | — | identical |
| Seeds, epochs, data split (21 fit / 3 val / 17 test graphs) | 42, 43, 44 · 60 | identical |

The only code change is in `hybrid_common.py`: `load_labels()` now reads `labels_10k/`, and `load_labels_500()`
returns the old labels. `train_hybrid.py` is an unchanged copy.

## Files
| File | What it is |
|---|---|
| `make_10k_labels.py` | Step 1: 10,000-run labels for all 41 graphs → `labels_10k/` (log in `results/make_labels_log.txt`) |
| `train_hybrid.py` | Step 2: training (unchanged copy) → `checkpoints/` (log in `results/train_log.txt`) |
| `evaluate_10k.py` | Step 3: original vs new model → `results/per_graph.csv`, `summary.csv`, `stats.json`, `old_vs_new.png` |
| `hybrid_common.py` | Shared code, the 10k-label version |
| `feature_cache/` | Copy of the global descriptors (they do not depend on the labels) |

Run order: `python make_10k_labels.py` → `python train_hybrid.py` → `python evaluate_10k.py`
(about 6 min for the labels, 35 min for training, 5 min for the evaluation).

## Results (17 unseen test graphs)
Both models are scored against **ref B**, an independent 10,000-run SIR estimate with different random numbers. The
new model never saw it, not even for checkpoint selection, so it is a fair target for both. The best any method can
score is about 0.927, set by the noise between two 10,000-run estimates.

| Method | τ@20% (ref B) | overlap@20% (ref B) | τ@20% (paper's 500-run labels) |
|---|---:|---:|---:|
| **New model (10k labels)** | **0.907** | **0.961** | **0.792** |
| Original model (500-run labels) | 0.905 | 0.956 | 0.791 |
| SIR, 2000 runs | 0.874 | 0.943 | 0.784 |
| DS (k=4) | 0.844 | 0.934 | 0.757 |
| MF-reach (k=3) | 0.844 | 0.932 | 0.763 |
| SIR, 500 runs | 0.800 | 0.897 | 0.740 |
| W-Eigenvector | 0.762 | 0.897 | 0.704 |
| Strength | 0.619 | 0.769 | 0.589 |

Comparing the new and original models graph by graph (`results/stats.json`):
* mean gain **+0.002 τ@20%**; the new model is better on 10 of 17 graphs; **Wilcoxon p = 0.19, not significant**
* the result is the same against ref A (+0.003, p = 0.15) and the 500-run labels (+0.002)
* both models beat 500-run SIR on 15–16 of 17 graphs and 2000-run SIR on 11 of 17

## Conclusion
**Training on 10,000-run labels does not meaningfully improve the model.** It is about +0.002, within seed noise.
This is a useful result in its own right:

1. **The model is robust to label noise.** The 500-run labels score only 0.79 against precise SIR, yet the model
   trained on them scores 0.905. Training across many nodes and graphs averages out the label noise, so the expensive
   10,000-run labels are not needed. The cheap 500-run labelling used in the paper is sufficient.
2. **The remaining gap to the ceiling (0.905 vs 0.927) is not caused by label noise.** It comes from the model's
   inputs and architecture.
3. **Recommendation:** keep the original model and the paper's results as they are. Report this experiment as a
   robustness check: "retraining on 10,000-run labels changes τ@20% by only +0.002 (p = 0.19)". It also answers a
   likely follow-up question about the reliability of the training labels.

Note: SIR baseline numbers differ slightly from `review edits` Experiment 1 (for example SIR-2000 0.874 vs 0.879)
because they use a different random seed and are scored against ref B instead of ref A.
