# Experiment 3: published ML methods, implementation notes

Every method was implemented from its original paper (PDFs in `Paper/`). This file records, for each one,
what was taken from the paper and what had to be assumed because the paper does not state it.
Code: `published_features.py` (inputs), `published_models.py` (networks), `run_published_baselines.py`
(training and evaluation).

## Common protocol (identical for all methods, including ours)

| | Setting |
|---|---|
| Training graphs | the same 21 training graphs as our model |
| Model selection | best Kendall τ@top-20% on the same 3 validation graphs (checked during training) |
| Test | the same 17 unseen test graphs |
| Labels | the paper's 500-run SIR labels (each method uses them in its own way: regression, top-5% classes, or ranking) |
| Seeds | 3 seeds (42, 43, 44), z-scored predictions averaged |
| Scoring | τ@20% and top-20% overlap against the 10,000-run SIR reference, and against the 500-run labels |
| Time to rank a new graph | input construction + inference, single CPU core (AGNN: includes its per-graph autoencoder) |

**Two deliberate differences from the original papers, applied to all methods alike:**
1. **Training data.** The original papers trained on one synthetic BA network (RCNN, LCNN, CGNN, AGNN) or on
   part of each test network (InfGCN). Here every method trains on our 21 training graphs, so all methods
   (including ours) learn from exactly the same data.
2. **Epoch budget.** Each method keeps its paper's maximum number of epochs, but training stops early when the
   validation score has not improved for a while (patience given below). This keeps the run time manageable
   and uses the same model-selection rule as our model.

**Edge weights: two versions of every method.** All five methods were published for unweighted networks.
Each one is therefore run twice:

1. **As published (unweighted):** inputs built from the unweighted structure, exactly as described.
2. **Weighted variant:** identical architecture, loss and training; only the inputs see the edge weights,
   through standard substitutions:

| Unweighted quantity | Weighted replacement |
|---|---|
| adjacency entry A_ij (0/1) | edge weight w_ij divided by the network's mean edge weight |
| degree k | strength s in the same units |
| ordering of neighbours with equal hop distance | by strength instead of degree |
| closeness, betweenness (InfGCN) | weighted versions with edge length 1 / w |
| clustering coefficient (InfGCN) | weighted clustering (networkx) |
| H-index (LCNN) | H-index of the neighbours' strengths |
| contracted node linked to a 2nd-order neighbour (CGNN) | with the largest weight from the merged group |
| GCN / GNN propagation matrices (InfGCN, CGNN, AGNN) | built from the weighted adjacency |
| degree reconstructed by the AGNN autoencoder | strength |

Weights are measured in units of the mean edge weight, so on a network where all weights are equal each
weighted variant reduces exactly to the published method. Hop distances (which neighbours are 1, 2, 3 hops
away) are unchanged. Code: `VARIANT=weighted python run_published_baselines.py`; results in
`results_published_weighted/`.

## RCNN: Yu et al., Knowledge-Based Systems 198 (2020) 105893

| From the paper | |
|---|---|
| Input | node + L−1 nearest neighbours (closer hops first, larger degree first within a hop), L = 28; matrix B of Eq. (1): degree on the diagonal, A·k on the first row and column, adjacency elsewhere; zero padding |
| Network | conv 5×5 1→16 (stride 1, pad 2), ReLU, 2×2 max-pool; conv 5×5 16→32, ReLU, 2×2 max-pool; FC 32·7·7 → 1 |
| Loss / optimiser | squared loss; learning rate 0.001; 500 epochs |

| Assumed (not in the paper) | |
|---|---|
| Optimiser type | Adam |
| Batch size | 32 |
| Early stopping | validation every 5 epochs, patience 50 epochs |

## InfGCN: Zhao et al., Neurocomputing 414 (2020) 18–26

| From the paper | |
|---|---|
| Neighbour network | F = 50 nodes by BFS; an overflowing BFS level keeps its highest-betweenness nodes |
| Node features | degree, closeness, betweenness, clustering coefficient, rank-normalised f = rank/S − 0.5 (Eq. 1) |
| Network | one GCN layer, 8 units, ELU, skip connection, dropout 0.2; FC 16, 8, 2, each followed by ELU (dropout on the first two); LogSoftMax |
| Task / loss | classification: top 5% of nodes = influential; negatives sampled to 2:1; nodes with degree < 3 left out of training; negative log-likelihood |
| Optimiser | Adam, learning rate 1e-4, weight decay 1e-4, batch 32, at most 200 epochs, early stopping |

| Assumed | |
|---|---|
| GCN propagation matrix | renormalised adjacency D^-½(A+I)D^-½ of the neighbour network (the standard GCN form; the paper calls it the "symmetric normalized Laplacian") |
| Read-out | the target node's representation (consistent with the 8 → 16 first FC layer, also reported for InfGCN by Zhang et al. 2022) |
| Skip connection | linear projection of the target's input features added to the GCN output |
| Ranking score | predicted probability of the "influential" class |
| Early stopping | validation every 2 epochs, patience 20 epochs |

## CGNN: Zhang et al., Neurocomputing 497 (2022) 13–27

| From the paper | |
|---|---|
| Input | l = 16 BFS neighbours (degree breaks ties); feature matrix F = &#124;A(x) − B(x)&#124;, B = sub-graph after contracting x with its first-order neighbours (Sec. 2.3, 3.1); 17 × 17 |
| Network | conv 3×3 1→10 (pad 1), LeakyReLU, 2×2 max-pool; conv 3×3 10→20, LeakyReLU, 2×2 max-pool; FC → 6; two GNN layers e' = sigmoid(A e W + b), 6→2→4, A = adjacency of the whole network; score = sigmoid(‖e‖₂) |
| Loss / optimiser | MSE; Adam, learning rate 0.01 |

| Assumed / adapted | |
|---|---|
| Label range | CGNN's score σ(‖e‖₂) can only take values between 0.5 and 1, but our labels lie in (0, 1] with most below 0.5. Trained as published, the network collapsed to the same score for every node. The training targets are therefore mapped to 0.5 + 0.5·y. This is a monotone transform, so the node ranking to be learned is unchanged |
| FC input size | 20·4·4 = 320 (the actual size after two 2×2 poolings of a 17×17 input) |
| Epochs | not stated: at most 500, validation every 5, patience 50 |
| Batching | one full graph per step (the GNN layers need the whole network) |

## LCNN: Ahmad et al., Applied Intelligence 54 (2024) 3260–3278

| From the paper | |
|---|---|
| Node weights | WD1–3 (degree and its 2- and 3-hop sums, Eqs. 1–3), WH1–3 (H-index and its sums, Eqs. 4–6) |
| Input | one-hop neighbours sorted by WD3, top L = 40 → 41 × 41 binary adjacency; two channel sets (degree-based, H-index-based) of 3 channels each, built with Eqs. (7)–(8) |
| Network | per channel set: two conv layers (kernel 2×2, stride 1, "same" padding) with 2×2 max-pooling; global average pooling; node embedding; dense 1024 → 1; LeakyReLU α = 0.1 |
| Loss / optimiser | MSE; Adam, learning rate 5e-4; batch 4; 200 epochs |

| Assumed | |
|---|---|
| Number of filters | not stated: 32 and 64 |
| Combining the two branches | global average pooling of each branch, then concatenation |
| Input scaling | none (the paper describes none) |
| Early stopping | validation every epoch, patience 10 epochs |

## AGNN: Xiong et al., Applied Soft Computing 163 (2024) 111895 (+ authors' code, github.com/hbjix/AGNN)

| From the paper and code | |
|---|---|
| Autoencoder (one per graph) | input = one-hot node ids; two GCN layers on D^-½(A+I)D^-½, no bias, ReLU, N → 256 → 48; decoder FC 48 → 256 → 1 reconstructing the node degree; loss = Frobenius norm; Adam lr 0.01, weight decay 5e-4, 500 epochs, seed 17 |
| Ranker | two GNN layers x = ReLU((A+I) x W + b), 48 → 6 → 12; FC 12 → 1; ReLU |
| Loss / optimiser | listMLE (allRank version, as in the code); Adam lr 1e-3, weight decay 5e-4, 3000 epochs |

| Assumed | |
|---|---|
| Multiple training graphs | one listMLE step per training graph per epoch (the original trains on one graph) |
| Early stopping | validation every epoch, patience 100 epochs (the original code keeps the last epoch) |
| Observed behaviour | on our data the ranker's final ReLU collapses within about 5 epochs: listMLE pushes low-ranked nodes below zero, and once all outputs are 0 the gradients vanish (all three seeds). Its best validation score comes in the first few epochs, so validation is checked after every epoch. The architecture is kept as published: removing the final ReLU avoids the collapse but makes the ranking worse (validation τ@20% −0.77 instead of 0.76). |
| Cost | a new graph needs its own autoencoder (500 epochs) before it can be ranked; this is counted in its time to rank |

## Not included: ReGCN (Wu et al., Knowledge-Based Systems 301, 2024)

ReGCN's node features are the leading eigenvectors of a regular-equivalence similarity matrix,
S = (I − αA)⁻¹, where the number of eigenvectors k is chosen separately for every graph. The feature dimension
and the meaning of each feature therefore change from graph to graph, so a trained model cannot be applied to
a new network. The paper uses it only to label the remaining nodes of a network that is already partly
labelled (80/20 split of nodes in the same network). It does not fit the task studied here: ranking all nodes
of networks never seen in training.
