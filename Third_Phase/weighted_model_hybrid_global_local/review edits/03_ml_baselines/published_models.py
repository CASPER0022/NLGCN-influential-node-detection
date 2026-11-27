"""
The five published ML methods, implemented as described in their papers (see ./Paper/ and
IMPLEMENTATION_NOTES.md). Section / equation numbers refer to the original papers.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================== RCNN (Yu et al. 2020)
class RCNN(nn.Module):
    """Sec. 4(2): conv 5x5 1->16 (pad 2), ReLU, 2x2 max-pool; conv 5x5 16->32 (pad 2), ReLU, 2x2 max-pool;
    fully-connected 32*(L/4)*(L/4) -> 1. Squared loss."""

    def __init__(self, L=28):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=1, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5, stride=1, padding=2), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Linear(32 * (L // 4) * (L // 4), 1)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1)).view(-1)


# ============================================================================== CGNN (Zhang et al. 2022)
class CGNN(nn.Module):
    """Sec. 3.3: conv 3x3 1->10 (pad 1), LeakyReLU, 2x2 max-pool; conv 3x3 10->20 (pad 1), LeakyReLU,
    2x2 max-pool; FC -> 6; two GNN layers e' = sigmoid(A e W + b) with W0: 6x2, W1: 2x4 (Eq. 4, A = adjacency
    of the whole network); score = sigmoid(||e||_2). MSE loss, Adam lr 0.01."""

    def __init__(self, l=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 10, 3, stride=1, padding=1), nn.LeakyReLU(), nn.MaxPool2d(2),
            nn.Conv2d(10, 20, 3, stride=1, padding=1), nn.LeakyReLU(), nn.MaxPool2d(2))
        side = (l + 1) // 2 // 2
        self.fc = nn.Linear(20 * side * side, 6)
        self.g0 = nn.Linear(6, 2)
        self.g1 = nn.Linear(2, 4)

    def forward(self, x, A):
        e = self.fc(self.conv(x).flatten(1))
        e = torch.sigmoid(self.g0(torch.sparse.mm(A, e)))      # sigma(A e W + b)
        e = torch.sigmoid(self.g1(torch.sparse.mm(A, e)))
        return torch.sigmoid(e.norm(dim=1))


# ============================================================================== InfGCN (Zhao et al. 2020)
class InfGCN(nn.Module):
    """Sec. 3.2 / 5.3.2: one GCN layer (8 hidden units, ELU, skip connection, dropout 0.2) on the neighbour
    network; three FC layers 16, 8, 2, each followed by ELU (dropout on the first two); LogSoftMax; NLL loss.
    Read-out = the target node's representation (the FC input size is 8, as also reported by Zhang et al. 2022).
    Only the target row of the normalised adjacency is needed for that read-out."""

    def __init__(self, p=0.2):
        super().__init__()
        self.gcn = nn.Linear(4, 8)
        self.skip = nn.Linear(4, 8, bias=False)
        self.fc1, self.fc2, self.fc3 = nn.Linear(8, 16), nn.Linear(16, 8), nn.Linear(8, 2)
        self.p = p

    def forward(self, X, a0):
        agg = torch.bmm(a0.unsqueeze(1), X).squeeze(1)                  # (A_hat H0)[target]
        h = F.elu(self.gcn(agg)) + self.skip(X[:, 0])
        h = F.dropout(h, self.p, self.training)
        h = F.dropout(F.elu(self.fc1(h)), self.p, self.training)
        h = F.dropout(F.elu(self.fc2(h)), self.p, self.training)
        return F.log_softmax(F.elu(self.fc3(h)), dim=1)

    @staticmethod
    def score(logp):
        return logp[:, 1].exp()                                          # P(influential)


# ============================================================================== LCNN (Ahmad et al. 2024)
def lcnn_channels(adj, wp, w0):
    """Eqs. (7)-(8). adj [B, S, S] binary one-hop adjacency (node first); wp [B, S, 6] weights of the patch
    nodes (WD1..3, WH1..3); w0 [B, 6] weights of the target node. Returns [B, 6, S, S]:
      diagonal: a_ll + W_i ; first row / column: a_1k W_k / a_l1 W_l ; elsewhere a_lk."""
    B, S, _ = adj.shape
    a = adj.float().unsqueeze(1).expand(B, 6, S, S).clone()
    w = wp.permute(0, 2, 1)                                              # [B, 6, S]
    a[:, :, 0, 1:] = a[:, :, 0, 1:] * w[:, :, 1:]
    a[:, :, 1:, 0] = a[:, :, 1:, 0] * w[:, :, 1:]
    d = torch.arange(S, device=adj.device)
    a[:, :, d, d] = adj.float()[:, d, d].unsqueeze(1) + w0.unsqueeze(2)
    return a


class LCNN(nn.Module):
    """Sec. 4.5 + Table 1: two channel sets (degree-based, H-index-based), each through two conv layers
    (kernel 2x2, stride 1, 'same' padding, 2x2 max-pooling), global average pooling, node embedding,
    dense 1024 -> 1, LeakyReLU (alpha 0.1). MSE, Adam lr 5e-4, batch 4, 200 epochs.
    The number of filters is not stated in the paper: 32 and 64 are assumed."""

    def __init__(self, c1=32, c2=64):
        super().__init__()

        def branch():
            return nn.Sequential(
                nn.Conv2d(3, c1, 2, stride=1, padding="same"), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
                nn.Conv2d(c1, c2, 2, stride=1, padding="same"), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.bd, self.bh = branch(), branch()
        self.head = nn.Sequential(nn.Linear(2 * c2, 1024), nn.LeakyReLU(0.1), nn.Linear(1024, 1))

    def forward(self, x):
        return self.head(torch.cat([self.bd(x[:, :3]), self.bh(x[:, 3:])], dim=1)).view(-1)


# ============================================================================== AGNN (Xiong et al. 2024)
class AGNNAutoencoder(nn.Module):
    """Sec. 4.1 + authors' code: input = one-hot node ids (identity); encoder = two GCN layers with the
    symmetric-normalised A + I, no bias, ReLU (N -> 256 -> 48); decoder = FC 48 -> 256 -> 1 (no activation)
    reconstructing the node degree; loss = Frobenius norm of (Z - degree). Trained separately per graph."""

    def __init__(self, n, hidden=256, d=48):
        super().__init__()
        self.w0 = nn.Parameter(torch.empty(n, hidden))
        self.w1 = nn.Parameter(torch.empty(hidden, d))
        nn.init.xavier_uniform_(self.w0)
        nn.init.xavier_uniform_(self.w1)
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, 1)

    def forward(self, Ahat):
        h = torch.relu(torch.sparse.mm(Ahat, self.w0))                    # A_hat @ I @ W0
        h = torch.relu(torch.sparse.mm(Ahat, h @ self.w1))
        return h, self.fc2(self.fc1(h))


class AGNNRanker(nn.Module):
    """Sec. 4.2 + authors' code: two GNN layers x = ReLU((A + I) x W + b), 48 -> 6 -> 12, FC 12 -> 1, ReLU.
    Trained with listMLE."""

    def __init__(self, d=48):
        super().__init__()
        self.w0, self.w1 = nn.Parameter(torch.empty(d, 6)), nn.Parameter(torch.empty(6, 12))
        self.b0, self.b1 = nn.Parameter(torch.empty(1, 6)), nn.Parameter(torch.empty(1, 12))
        for p in (self.w0, self.w1, self.b0, self.b1):
            nn.init.xavier_uniform_(p)
        self.fc = nn.Linear(12, 1)

    def forward(self, x, A1):
        x = torch.relu(torch.sparse.mm(A1, x @ self.w0) + self.b0)
        x = torch.relu(torch.sparse.mm(A1, x @ self.w1) + self.b1)
        return torch.relu(self.fc(x)).view(-1)


def list_mle(y_pred, y_true, eps=1e-4):
    """listMLE (allRank implementation, as used in the AGNN code): one list per graph."""
    order = torch.argsort(y_true, descending=True)
    p = y_pred[order]
    p = p - p.max()
    cums = torch.flip(torch.cumsum(torch.flip(p.exp(), [0]), 0), [0])
    return (torch.log(cums + eps) - p).sum()


# ============================================================================== helpers
def sparse_torch(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()
