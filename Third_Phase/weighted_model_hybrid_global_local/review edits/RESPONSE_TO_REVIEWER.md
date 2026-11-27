# Draft response to the reviewer

*Draft. Numbers come from the experiments in this folder (see README.md). Section and figure numbers in [brackets]
must be filled in once the paper is revised.*

---

We thank the reviewer for these comments. They led us to add five experiments, which together answer the questions
on computational cost, on simulation as an alternative, and on comparison with methods of similar complexity.

**A note on the ground truth.** While doing this work we found that the 500-run SIR labels used in the paper are
themselves noisy. In the paper's epidemic regime outbreaks are small (1.7% of nodes on average), so the nodes'
expected outbreak sizes differ very little. Against a 10,000-run simulation the 500-run labels reach only Kendall
τ@top-20% = 0.80. In the revision we therefore score all methods against a 10,000-run reference. Two independent
10,000-run references agree at τ = 0.93, which is the ceiling any method can reach. We report scores against the
original labels as well; the ranking of the methods is the same either way.

---

### Comment 1: "The computational cost of this method is surely much greater than the baseline measures ... A fairer comparison would be to compare with results of other ML approaches applied to the same problem."

We agree, and we have added both a cost analysis and a comparison with other ML methods.

*Cost* [new Section X, Table X, Fig. X]. We timed every method on one CPU core.
* On the 17 test graphs, ranking all nodes of a new graph from scratch takes the model 2.7 s on average: global
  descriptors 0.6 s, local patches 1.1 s, inference 1.0 s.
* On weighted scale-free graphs of 1k–20k nodes, the cost grows roughly as N² (1.2 s at 1k nodes, 155 s at 20k),
  because of the all-pairs shortest paths and the mean-field descriptor.
* The model is therefore far more expensive than Strength, PageRank or eigenvector centrality (< 0.1 s), but
  cheaper than exact weighted closeness and betweenness, by a factor that grows with network size (closeness
  1.6× at 1k nodes to 9× at 20k; betweenness 2.6× to 17×).
* Training is a one-time cost: about 6 min for the SIR labels of the 24 training graphs, plus 35 min for training
  (3 seeds, 12 CPU threads). The trained model is then applied to new graphs without retraining.

*ML baselines* [new Table Y, Appendix Fig. A1–A5]. We implemented five published deep-learning methods for
influential-node identification from their original papers: RCNN (Yu et al., 2020), InfGCN (Zhao et al., 2020),
CGNN (Zhang et al., 2022), LCNN (Ahmad et al., 2024) and AGNN (Xiong et al., 2024). Each keeps its own input,
architecture, loss and optimiser settings, and all are trained and evaluated under our protocol: the same training,
validation and test graphs, the same SIR labels and three seeds. All five were proposed for unweighted networks, so
we report each one twice: as published, and as a weighted variant in which strength replaces degree and edge weights
replace the 0/1 adjacency.

| Method | As published | Weighted variant |
|---|---:|---:|
| **Hybrid model (ours)** | **0.906** | – |
| AGNN (Xiong et al., 2024) | 0.462 | 0.776 |
| LCNN (Ahmad et al., 2024) | 0.591 | 0.751 |
| InfGCN (Zhao et al., 2020) | 0.507 | 0.696 |
| CGNN (Zhang et al., 2022) | 0.542 | 0.617 |
| RCNN (Yu et al., 2020) | 0.496 | 0.451 |

(τ@20% on the 17 test networks.) The hybrid model is the most accurate, and it is better than every one of the ten
on all 17 test networks (Wilcoxon, p < 0.001). Adding edge weights helps most of the published methods considerably,
but the best of them (weighted AGNN) remains 0.13 below our model. In cost, our model (2.7 s per new network on
average) is faster than LCNN (3.7–4.4 s), AGNN (5.0 s, which must train an autoencoder on every new network) and
InfGCN (11–58 s, which needs exact closeness and betweenness), and slower than RCNN (1.4 s) and CGNN (0.8–0.9 s).

### Comment 2: "I am not sure whether the proposed method would be more efficient than simply measuring the SIR spread directly through simulation. (Random walk centrality measures might also perform well.)"

*Direct simulation* [new Section Z, Fig. Z]. We compared the model with direct SIR simulation at equal compute. We
used the fastest exact estimator we know of (live-edge sampling, which scores every seed node in one sample) and
varied the number of runs R from 1 to 2000.

| Method (17 test graphs) | τ@20% | Single-core time |
|---|---:|---:|
| Hybrid model | **0.906** | 2.7 s |
| SIR, 500 runs (same compute) | 0.802 | 2.8 s |
| SIR, 2000 runs | 0.879 | 11.0 s |

Simulation needs between 2,000 and 10,000 runs to match the model, which is 4–20× more compute. The reason is that
SIR scores are averages of very noisy outbreak sizes, while the trained model gives a smooth estimate of the expected
value.

We also tested other infection rates on 19 held-out graphs, using the trained model without retraining. At and below
the training rate the model beats simulation at equal compute on all 19 graphs (τ@20% 0.84–0.87 vs 0.73–0.77). At much larger rates (mean outbreak 6–9%), simulation becomes less noisy
and overtakes the zero-shot model (0.69–0.79 vs 0.82–0.84); this is also where the model loses to SIR-2000 on some test graphs. We state this
limitation in the revision, and propose training on several infection rates as future work.

*Random-walk and other centralities* [extended Table W]. We added PageRank, LeaderRank, Katz, random-walk
(current-flow) betweenness, non-backtracking centrality, Collective Influence, the gravity model, the H-index,
Expected Force, and two SIR-specific analytic measures (dynamics-sensitive centrality and the mean-field outbreak
size).
* The random-walk measures do not do well: PageRank 0.59, LeaderRank 0.62, random-walk betweenness 0.50.
* The strongest classical competitors are the SIR-specific measures (0.85), which already use the true infection rate.
* The model beats all 18 measures on at least 16 of the 17 test graphs (Wilcoxon p < 0.001), including its own best
  input feature (+0.06).

### Comment 3: "... missing discussion of the computational demand of the method, comparison with methods of comparable complexity, and it needs stronger arguments for its usefulness."

The revised paper adds [Section X] on computational demand (complexity, scaling, one-time training cost), and
[Table Y] on methods of comparable complexity. We argue usefulness on three grounds:

1. **Accuracy per unit of compute.** For the same compute as 500 simulation runs, the model ranks spreaders about as
   well as 2,000–10,000 runs.
2. **No retraining on new networks.** Trained once, the model is applied to unseen networks of different size and
   origin. All test graphs were unseen during training.
3. **Best accuracy among published learning methods and classical measures**, at a cost between that of simple
   centralities and shortest-path centralities.

We also state the limitations plainly:
* The cost grows quadratically. Approximating the NGI channel and the mean-field descriptor is planned to reduce it.
* The model is trained at one infection rate, and its advantage over simulation shrinks in large-outbreak regimes.
* When only a single small graph has to be ranked, the cost of training is not recovered on time alone.
