# Review edits: experiments added for the reviewer

This folder holds everything added after the review of the Hybrid Global-Local WNLGCN paper.
Nothing outside it was changed: the trained checkpoints, datasets and SIR labels of the paper are only read.

## What the reviewer asked

| # | Reviewer point | Answered by |
|---|---|---|
| 1 | The model costs more than classical centralities; compare with other ML methods of similar cost | `02_computational_cost`, `03_ml_baselines` |
| 2 | Why not simply simulate SIR? (Random-walk centralities might also work well) | `01_sir_equal_time_budget`, `04_extra_centralities` |
| 3 | Discuss the computational demand, and make a stronger case for usefulness | `02_computational_cost`, `01`, `05_epidemic_regimes` |

A draft reply is in [`RESPONSE_TO_REVIEWER.md`](RESPONSE_TO_REVIEWER.md).

## Folder layout

```
review edits/
├── README.md                    <- this file: what was done + all final results
├── RESPONSE_TO_REVIEWER.md      <- draft point-by-point reply
├── results_pdf/                 <- SHAREABLE PDF result sheets (currently: 05_ML_baseline_comparison.pdf)
├── make_result_pdfs.py          <- builds results_pdf/ from the CSV results (python make_result_pdfs.py [sheet ...])
├── common_review.py             <- shared code (loading, metrics, SIR estimator, model pipeline)
├── sir_worker.py                <- torch-free SIR worker used by the parallel reference simulations
├── cache/                       <- 10,000-run SIR reference scores and baseline input features (re-usable)
├── 00_fast_features/            <- step 0: faster patch builder, checked to give identical tensors
├── 01_sir_equal_time_budget/    <- Exp 1: model vs direct SIR simulation at equal compute
├── 02_computational_cost/       <- Exp 2: cost vs network size, and one-time training cost
├── 03_ml_baselines/             <- Exp 3: 5 published ML methods (as published + weighted), papers, diagrams
├── 04_extra_centralities/       <- Exp 4: 18 classical measures incl. random-walk ones
└── 05_epidemic_regimes/         <- Exp 5: model used zero-shot at other infection rates
```
The retraining check on 10,000-run labels lives in its own folder, `../../weighted_model_hybrid_global_local_10k/`
(see its README). Outcome: +0.002 τ@20%, not significant, so **the original model is kept**.
Each experiment folder holds one script (its header explains the method) and a `results/` folder with CSVs, figures and logs.
Run any script from its own folder with `python <script>.py`. Use the system Python (it has pandas); the `venv` does not.

## Setup shared by all experiments

* **Graphs.** The paper's 20 held-out graphs: 3 validation graphs (only used to pick checkpoints) and 17 unseen test graphs.
  Means below are over the **17 test graphs** unless stated otherwise.
* **Metrics.** Same as the paper: Kendall tau on the true top-20% nodes (`tau20`) and top-20% overlap (`overlap20`).
* **A better ground truth for scoring.** The paper's labels are a 500-run SIR estimate, and that estimate is noisy.
  Against a 10,000-run simulation they reach only tau20 = 0.80. So every experiment also scores against a **10,000-run
  reference** (`*_ref` columns). Two independent 10,000-run references agree at tau20 = 0.927 (overlap 0.96). That is
  the ceiling any score can reach in this setting (`01_sir_equal_time_budget/results/reference_reliability.csv`).
  Outbreaks in the paper's regime (beta = 1.5 / lambda_max) are small, only 1.7% of nodes on average, so the nodes'
  scores differ very little and are hard to estimate.
* **Fair timing.** All timings use one CPU core (training excepted). The simulation baseline uses the **fastest exact
  SIR estimator we have**, live-edge sampling (one sample scores every seed node at once), not the slow per-seed
  loop of the paper.

---

## Step 0: faster patch builder (`00_fast_features`)
The original `process_dataset()` builds the local patches with pure-Python loops. `common_review.fast_local_patches()`
does the same work with C-level Dijkstra and numpy.
**Result:** identical tensors on 5 graphs (max abs difference 0.0, identical model predictions), about **12× faster**.
Without this, every timing would make the model look worse than it is.

## Exp 1: direct SIR simulation vs the model at equal compute (`01_sir_equal_time_budget`)
SIR was run with R = 1 ... 2000 runs (3 repeats each) and the model was timed from scratch: global descriptors,
local patches and 3-model inference.

| Method (17 test graphs) | tau20 vs 10k reference | overlap20 | single-core time per graph |
|---|---:|---:|---:|
| **Hybrid model (from scratch)** | **0.906** | **0.952** | **2.7 s** |
| SIR, 100 runs | 0.660 | 0.780 | 0.56 s |
| SIR, 500 runs (same compute as the model) | 0.802 | 0.885 | 2.8 s |
| SIR, 1000 runs | 0.846 | 0.915 | 5.5 s |
| SIR, 2000 runs | 0.879 | 0.937 | 11.0 s |
| Two independent 10,000-run simulations (ceiling) | 0.927 | 0.959 | about 55 s |
| Paper's own 500-run labels | 0.799 | 0.883 | (2.5 s with the original simulator) |

* With the same compute, the model ranks much better than simulation (0.906 vs 0.802).
* Simulation needs between 2,000 and 10,000 runs to match the model, which is **4–20× more compute**.
* Graph by graph, the model beats SIR-2000 on **12 of 17** test graphs. The 5 losses (cargoshipsBB, sf_250, sf_500,
  sf_1000, sf_2000) are mostly graphs with **larger outbreaks**, where simulation is less noisy. The model's lead is
  largest on graphs with tiny outbreaks (0.05–0.2% of nodes): +0.06 to +0.09 tau20 over SIR-2000. Exp 5 shows the
  same pattern.
* By its own scale, the paper **understated** the model: against the 500-run labels the model scores 0.79, but against
  the precise reference it scores 0.91.
* Cost of the model: global descriptors 0.6 s, local patches 1.1 s, inference 1.0 s.

Figure: `results/sir_budget_curves.png`.

## Exp 2: computational cost (`02_computational_cost`)
**(a) Scaling.** Weighted scale-free BBV graphs with N = 1k to 20k nodes, single core, in seconds:

| N | Strength | PageRank | W-Eig. | W-Closeness | W-Betweenness | **Hybrid model** | SIR ×500 (paper β) | SIR ×500 (10% outbreak) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | <0.01 | <0.01 | <0.01 | 1.9 | 3.1 | **1.2** | 1.7 | 1.6 |
| 2,000 | <0.01 | 0.09 | <0.01 | 8.1 | 14.5 | **3.0** | 3.4 | 3.6 |
| 5,000 | <0.01 | 0.01 | <0.01 | 57.5 | 112 | **12.4** | 10.4 | 14.2 |
| 10,000 | <0.01 | 0.11 | <0.01 | 294* | 587* | **43.8** | 22.5 | 49.5 |
| 20,000 | <0.01 | 0.07 | 0.01 | 1388* | 2699* | **155** | 56 | 177 |

\* extrapolated from 200 source nodes. Breakdown of the model's 155 s at 20k: global descriptors 59 s,
shortest-path centralities for the patches 81 s, patches 3.5 s, inference 12.6 s.

What this means:
* The model is cheaper than exact W-Closeness (1.6× at 1k nodes up to 9× at 20k) and W-Betweenness (2.6× up to 17×);
  the gap grows with network size. It is much more expensive than Strength, PageRank or the eigenvector.
* Its cost is about the same as **500 SIR runs**. It grows roughly as N², because of two global steps: the all-pairs
  shortest paths for the NGI channel, and the mean-field outbreak descriptor.
* The honest claim is therefore **"simulation-level accuracy for less compute"** (Exp 1), not "far cheaper than
  simulation".
* Making those two global steps cheaper (for example sampled landmark nodes for NGI, or fewer mean-field iterations)
  is the obvious way to bring the cost down. This is future work.

**(b) One-time cost** (`results/training_cost_summary.json`), for 24 training/validation graphs with 37,560 nodes:

| Step | Time |
|---|---:|
| SIR labels, 500 runs per node (original simulator, single core) | 6.3 min (1.1 min with live-edge) |
| Input features | 0.8 min |
| Training: 60 epochs × 3 seeds (12 CPU threads; extrapolated from 2 timed epochs) | 35 min |
| **Total, paid once** | **about 37–42 min** |

Training is the main one-time cost. On graphs of the test-set size the model saves about 8 s per graph compared with
SIR at matching accuracy. Paying back the training cost on time alone would therefore take hundreds of graphs, so
speed is **not** the main argument. Accuracy per unit of compute and zero-shot use on new graphs are.

## Exp 3: published machine-learning methods (`03_ml_baselines`)
Five published deep-learning methods for influential-node identification, each implemented from its original paper
(PDFs in `03_ml_baselines/Paper/`; AGNN also checked against the authors' code): **RCNN** (Yu et al., 2020),
**InfGCN** (Zhao et al., 2020), **CGNN** (Zhang et al., 2022), **LCNN** (Ahmad et al., 2024), **AGNN** (Xiong et al.,
2024). Each keeps its own input, architecture, loss and optimiser settings; all use our data protocol (same 21 training
graphs and labels, checkpoint selection on the same 3 validation graphs, 3 seeds, same 17 test graphs).
What was taken from each paper and what had to be assumed is listed in `03_ml_baselines/IMPLEMENTATION_NOTES.md`;
simplified architecture diagrams are in `03_ml_baselines/Paper/architecture_*.pdf`.

All five were published for **unweighted** networks, so each is run twice: as published, and as a weighted variant
(strength instead of degree, weights instead of 0/1 adjacency, weighted closeness/betweenness; with equal weights the
variant is exactly the published method).

| Method | Version | test tau20 (paper labels) | **test tau20 (10k ref.)** | overlap20 (ref.) | ours better on | Wilcoxon p (ref.) | time to rank a new graph |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ours (Hybrid G-L)** | uses weights | **0.791** | **0.906** | **0.952** | – | – | 2.69 s |
| RCNN (Yu et al. 2020) | as published (unweighted) | 0.483 | 0.496 | 0.644 | 17/17 | <0.001 | 1.37 s |
| RCNN (Yu et al. 2020) | weighted variant | 0.457 | 0.451 | 0.581 | 17/17 | <0.001 | 1.45 s |
| InfGCN (Zhao et al. 2020) | as published (unweighted) | 0.515 | 0.507 | 0.736 | 17/17 | <0.001 | 11.34 s |
| InfGCN (Zhao et al. 2020) | weighted variant | 0.684 | 0.696 | 0.850 | 17/17 | <0.001 | 57.57 s |
| CGNN (Zhang et al. 2022) | as published (unweighted) | 0.530 | 0.542 | 0.672 | 17/17 | <0.001 | 0.76 s |
| CGNN (Zhang et al. 2022) | weighted variant | 0.586 | 0.617 | 0.764 | 17/17 | <0.001 | 0.90 s |
| LCNN (Ahmad et al. 2024) | as published (unweighted) | 0.547 | 0.591 | 0.718 | 17/17 | <0.001 | 4.36 s |
| LCNN (Ahmad et al. 2024) | weighted variant | 0.689 | 0.751 | 0.906 | 17/17 | <0.001 | 3.70 s |
| AGNN (Xiong et al. 2024) | as published (unweighted) | 0.462 | 0.462 | 0.607 | 17/17 | <0.001 | 4.96 s |
| AGNN (Xiong et al. 2024) | weighted variant | 0.727 | 0.776 | 0.883 | 17/17 | <0.001 | 4.98 s |

* Our model is the most accurate, and better than every published method (in both versions) on **all 17** test graphs.
* Edge weights help most of these methods a lot (AGNN +0.31, InfGCN +0.19, LCNN +0.16), but even the best weighted
  variant (AGNN, 0.776) stays well below our model (0.906).
* Cost: our model ranks a new graph in 2.7 s on average: faster than LCNN (3.7–4.4 s), AGNN (5.0 s, it must train an
  autoencoder on every new network) and InfGCN (11–58 s, exact closeness and betweenness), slower than RCNN (1.4 s)
  and CGNN (0.8–0.9 s).
* Implementation notes worth knowing: CGNN's output can only take values between 0.5 and 1, so its training labels
  are mapped to 0.5 + 0.5y (same ranking); AGNN's ranker collapses to all-zero output after a few epochs on our data,
  so its best (early) epoch is selected on validation. ReGCN (Wu et al., 2024) was examined but cannot rank an unseen
  network, so it is not included.

## Exp 4: 18 classical measures, including random-walk ones (`04_extra_centralities`)

| Measure (17 test graphs) | tau20 (ref.) | overlap20 (ref.) | mean time |
|---|---:|---:|---:|
| **Ours (Hybrid G-L)** | **0.906** | **0.952** | 2.7 s |
| Dynamics-Sensitive centrality (true β; input of our model) | 0.847 | 0.931 | 0.58 s* |
| Mean-field outbreak size k=3 (true β; input of our model) | 0.845 | 0.927 | 0.58 s* |
| Katz | 0.822 | 0.919 | 0.35 s |
| W-Eigenvector | 0.763 | 0.888 | <0.01 s |
| W-Closeness | 0.676 | 0.831 | 9.0 s |
| Strength / LeaderRank | 0.620 | 0.771 | <0.02 s |
| Gravity model | 0.600 | 0.765 | 0.27 s |
| Collective Influence (l=2) | 0.595 | 0.762 | 0.27 s |
| PageRank | 0.589 | 0.738 | <0.01 s |
| Degree | 0.551 | 0.689 | <0.01 s |
| Random-walk (current-flow) betweenness | 0.502 | 0.666 | 65 s |
| Non-backtracking centrality | 0.497 | 0.648 | <0.01 s |
| H-index | 0.489 | 0.655 | <0.01 s |
| W-Betweenness | 0.465 | 0.665 | 17 s |
| Expected Force | 0.425 | 0.582 | 0.33 s |
| k-shell | (ties: tau undefined on 16/17 graphs) | 0.076 | <0.01 s |

\* time of the whole global-descriptor step.

* The model beats every measure on at least 16 of the 17 test graphs (Wilcoxon p < 0.001).
* The random-walk measures the reviewer suggested do **not** do well. PageRank and LeaderRank are below the eigenvector,
  and random-walk betweenness is among the weakest while also being the slowest (65 s).
* The best classical competitors are the SIR-specific analytic measures, which already use the true β. The model
  beats its own best input by +0.06 tau20, so the learning adds real value.

## Exp 5: zero-shot use at other infection rates (`05_epidemic_regimes`), all 19 graphs
The model was trained only at β = 1.5/λ. Here only the β inside its descriptors is changed (no retraining), and it is
scored against a 2,000-run reference at each β. Mean tau20 over all 19 held-out graphs with ≤ 3000 nodes:

| β × λ_max | 1.0 | **1.5 (training)** | 2.5 | 4.0 |
|---|---:|---:|---:|---:|
| mean outbreak (fraction of nodes) | 0.7% | 1.6% | 5.7% | 9.3% |
| **Ours (zero-shot, 1.9 s)** | **0.837** | **0.868** | 0.788 | 0.694 |
| SIR 100 runs (0.42 s) | 0.582 | 0.644 | 0.730 | 0.708 |
| SIR 500 runs (2.1 s)† | 0.728 | 0.770 | **0.844** | **0.818** |
| W-Eigenvector | 0.748 | 0.768 | 0.677 | 0.600 |
| Strength | 0.645 | 0.645 | 0.701 | 0.686 |
| Graphs where ours beats SIR-500 | 19 / 19 | 19 / 19 | 3 / 19 | 1 / 19 |

† slightly optimistic, because it uses the same estimator as the 2,000-run reference.

* At and below the training rate, the model beats 500-run simulation at equal cost on **every** graph.
* At 2.5× and 4× the threshold (larger outbreaks) the model, used zero-shot, falls behind 500-run simulation on almost
  every graph. It still beats the classical measures at 2.5×; at 4× it is about level with Strength and 100-run SIR.
* **This is a limitation to state openly.** For large outbreaks the model needs training labels from that regime
  (future work: train on several β values).
* The cost of live-edge SIR barely changes with outbreak size here, so "simulation gets expensive in big outbreaks" is
  **not** an argument we can make for graphs of this size.
* Outputs: `results/regimes_summary.csv`, `results/regimes_per_graph.csv`, `results/regimes.png`.

---

## Bottom line for the paper
1. **Versus simulation:** at equal compute the model ranks the top spreaders far better than SIR (0.906 vs 0.802), and
   SIR needs 4–20× more compute to catch up. This is the strongest answer to the reviewer.
2. **Versus published ML methods:** better than RCNN, InfGCN, CGNN, LCNN and AGNN on all 17 test graphs, both as
   published and with edge weights added (best competitor: weighted AGNN, 0.776 vs 0.906).
3. **Versus classical and random-walk measures:** best of 19 on at least 16 of the 17 test graphs. The random-walk
   measures are weak.
4. **Be honest about:** the cost grows as N² (the same as SIR at 500 runs, slower than simple centralities); training
   takes about 35 min once; and the model, used zero-shot, loses its edge over simulation in large-outbreak regimes.
