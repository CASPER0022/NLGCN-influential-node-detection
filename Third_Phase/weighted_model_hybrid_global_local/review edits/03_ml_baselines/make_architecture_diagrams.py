"""
Simplified architecture diagrams of the five published ML baselines, drawn in the style of Fig. 1 of our
paper (rounded boxes, lavender = per-node / neighbourhood input, green = graph-level information,
peach = output). Each diagram follows the implementation in published_models.py.

Usage:  python make_architecture_diagrams.py
Output: Paper/architecture_<method>.pdf and .png, Paper/ML_baseline_architectures.pdf (all five)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Paper")

plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 9})
STYLE = {
    "local": ("#EEEEFB", "#3C3C78"),     # lavender: node / neighbourhood view
    "global": ("#EAF6EA", "#2F6B2F"),    # green: graph-level view
    "out": ("#FDF0E4", "#8A5A2B"),       # peach: output
}
W_FIG = 7.0


def box(ax, x, y, w, h, text, kind="local", fs=8.6, ls="-"):
    face, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                                fc=face, ec=edge, lw=0.9, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, a, b, dx_a=0.0, dx_b=0.0):
    """from bottom of box a to top of box b"""
    xa, ya, _, ha = a
    xb, yb, _, hb = b
    ax.annotate("", xy=(xb + dx_b, yb + hb / 2 + 0.008), xytext=(xa + dx_a, ya - ha / 2 - 0.008),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7, shrinkA=0, shrinkB=0))


BASE_H, CAP_H = 3.6, 0.5        # inches for the full 0..1 drawing range; caption band


def figure(ylo):
    """Drawing range y in [ylo, 1]; boxes keep the same physical size in every diagram."""
    content = BASE_H * (1 - ylo)
    H = content + CAP_H
    fig = plt.figure(figsize=(W_FIG, H))
    ax = fig.add_axes([0, CAP_H / H, 1, content / H])
    ax.set_xlim(0, 1)
    ax.set_ylim(ylo, 1)
    ax.axis("off")
    return fig, ax


def caption(fig, text):
    fig.text(0.04, 0.02, text, fontsize=8.4, va="bottom", ha="left", wrap=True)


# ------------------------------------------------------------------------------------------- diagrams
def rcnn():
    fig, ax = figure(0.13)
    b = [box(ax, 0.5, 0.92, 0.70, 0.11, r"Node $v$ and its $L-1$ nearest neighbours (BFS; larger degree first), $L = 28$"),
         box(ax, 0.5, 0.74, 0.70, 0.13, "Feature matrix $B_v \\in \\mathbb{R}^{1\\times 28\\times 28}$:\n"
             "degree $k$ on the diagonal, $A \\cdot k$ on the first row and column, adjacency elsewhere"),
         box(ax, 0.5, 0.55, 0.70, 0.10, r"Conv $5\times5$, 16 filters $\rightarrow$ ReLU $\rightarrow$ max-pool $2\times2$"),
         box(ax, 0.5, 0.39, 0.70, 0.10, r"Conv $5\times5$, 32 filters $\rightarrow$ ReLU $\rightarrow$ max-pool $2\times2$"),
         box(ax, 0.5, 0.22, 0.70, 0.11, r"FC $32\cdot7\cdot7 \rightarrow 1$ $\rightarrow$ influence score $\hat{y}_v$"
             "\n(regression, squared loss)", "out")]
    for a, c in zip(b, b[1:]):
        arrow(ax, a, c)
    caption(fig, "Fig. A1. RCNN (Yu et al., 2020). A convolutional network reads a fixed-size matrix built from "
                 "each node's nearest neighbours and regresses its SIR influence.")
    return fig


def infgcn():
    fig, ax = figure(0.25)
    l1 = box(ax, 0.29, 0.91, 0.50, 0.12, "Neighbour network of $v$: $F = 50$ nodes by BFS\n"
             "(an overflowing level keeps the highest-betweenness nodes)")
    g1 = box(ax, 0.77, 0.91, 0.40, 0.12, "4 centralities per node: degree, closeness,\n"
             r"betweenness, clustering; $f = \mathrm{rank}/S - 0.5$", "global")
    m1 = box(ax, 0.5, 0.71, 0.80, 0.11, "GCN layer on the neighbour network, 8 units, ELU, + skip connection;\n"
             r"read-out at the target node $v$ $\rightarrow h_v \in \mathbb{R}^{8}$")
    m2 = box(ax, 0.5, 0.53, 0.80, 0.09, r"FC $8 \rightarrow 16 \rightarrow 8 \rightarrow 2$ (ELU; dropout 0.2)")
    o = box(ax, 0.5, 0.34, 0.80, 0.12, "LogSoftmax $\\rightarrow$ $P(v$ in the top 5%$)$, used as the score\n"
            "(classification, negative log-likelihood; negatives sampled 2 : 1)", "out")
    arrow(ax, l1, m1, dx_a=0.10, dx_b=-0.11)
    arrow(ax, g1, m1, dx_b=0.27)
    arrow(ax, m1, m2)
    arrow(ax, m2, o)
    caption(fig, "Fig. A2. InfGCN (Zhao et al., 2020). A one-layer GCN on each node's BFS neighbour network, "
                 "with four classical centralities as node features, classifies the node as influential or not.")
    return fig


def cgnn():
    fig, ax = figure(0.12)
    l1 = box(ax, 0.30, 0.92, 0.54, 0.09, r"Node $v$ and $l = 16$ BFS neighbours (larger degree first)")
    l2 = box(ax, 0.30, 0.78, 0.54, 0.12, "Contraction: merge $v$ with its 1-hop neighbours;\n"
             r"$F_v = |A(v) - B(v)| \in \mathbb{R}^{1\times17\times17}$")
    l3 = box(ax, 0.30, 0.62, 0.54, 0.12, r"Conv $3\times3$, 10 $\rightarrow$ LeakyReLU $\rightarrow$ pool" "\n"
             r"Conv $3\times3$, 20 $\rightarrow$ LeakyReLU $\rightarrow$ pool")
    l4 = box(ax, 0.30, 0.48, 0.54, 0.08, r"FC $\rightarrow e_v \in \mathbb{R}^{6}$ (one vector per node)")
    g1 = box(ax, 0.80, 0.62, 0.32, 0.12, "Adjacency matrix $A$\nof the whole network", "global")
    m1 = box(ax, 0.5, 0.33, 0.84, 0.10, r"Two GNN layers over all nodes: $e \leftarrow \sigma(A\,e\,W + b)$, "
             r"$6 \rightarrow 2 \rightarrow 4$")
    o = box(ax, 0.5, 0.19, 0.84, 0.09, r"Score $= \sigma(\|e_v\|_2)$ (regression, MSE)", "out")
    for a, c in ((l1, l2), (l2, l3), (l3, l4)):
        arrow(ax, a, c)
    arrow(ax, l4, m1, dx_b=-0.20)
    arrow(ax, g1, m1, dx_b=0.30)
    arrow(ax, m1, o)
    caption(fig, "Fig. A3. CGNN (Zhang et al., 2022). A CNN encodes each node's contraction matrix, then GNN "
                 "layers over the whole network combine the encodings of neighbouring nodes.")
    return fig


def lcnn():
    fig, ax = figure(0.16)
    t1 = box(ax, 0.5, 0.92, 0.86, 0.10, "Multi-scale node weights: $WD_{1\\text{-}3}$ (degree and its 2-, 3-hop sums), "
             "$WH_{1\\text{-}3}$ (H-index and its sums)", "global")
    t2 = box(ax, 0.5, 0.78, 0.86, 0.10, r"One-hop neighbours of $v$, top $L = 40$ by $WD_3$ $\rightarrow$ "
             r"$41\times41$ binary adjacency")
    d1 = box(ax, 0.27, 0.62, 0.42, 0.11, "Degree channels\n$E^{(D)}_v \\in \\mathbb{R}^{3\\times41\\times41}$")
    h1 = box(ax, 0.73, 0.62, 0.42, 0.11, "H-index channels\n$E^{(H)}_v \\in \\mathbb{R}^{3\\times41\\times41}$")
    d2 = box(ax, 0.27, 0.45, 0.42, 0.13, r"$2\times$[Conv $2\times2$ $\rightarrow$ LeakyReLU" "\n"
             r"$\rightarrow$ max-pool $2\times2$] $\rightarrow$ GAP")
    h2 = box(ax, 0.73, 0.45, 0.42, 0.13, r"$2\times$[Conv $2\times2$ $\rightarrow$ LeakyReLU" "\n"
             r"$\rightarrow$ max-pool $2\times2$] $\rightarrow$ GAP")
    o = box(ax, 0.5, 0.25, 0.86, 0.11, r"Concatenate $\rightarrow$ Dense 1024 $\rightarrow$ Dense 1 $\rightarrow$ "
            r"influence score $\hat{y}_v$" "\n(regression, MSE)", "out")
    arrow(ax, t1, t2)
    arrow(ax, t2, d1, dx_a=-0.23)
    arrow(ax, t2, h1, dx_a=0.23)
    arrow(ax, d1, d2)
    arrow(ax, h1, h2)
    arrow(ax, d2, o, dx_b=-0.23)
    arrow(ax, h2, o, dx_b=0.23)
    caption(fig, "Fig. A4. LCNN (Ahmad et al., 2024). Degree-based and H-index-based weights are embedded in "
                 "each node's one-hop adjacency matrix and read by two convolutional branches.")
    return fig


def agnn():
    fig, ax = figure(0.29)
    a1 = box(ax, 0.27, 0.91, 0.46, 0.09, "Stage 1, separately for every network:\none-hot node ids $I_n$", "global")
    a2 = box(ax, 0.27, 0.75, 0.46, 0.13, "GCN encoder on $\\tilde{D}^{-1/2}(A+I)\\tilde{D}^{-1/2}$:\n"
             r"$n \rightarrow 256 \rightarrow 48$ (ReLU) $\Rightarrow H \in \mathbb{R}^{n\times48}$", "global")
    a3 = box(ax, 0.27, 0.57, 0.46, 0.13, "Decoder FC $48 \\rightarrow 256 \\rightarrow 1$\n"
             "reconstructs node degree (only trains the encoder)", "global", ls="--")
    r1 = box(ax, 0.75, 0.75, 0.42, 0.13, "Stage 2: ranker on $H$\nGNN $x \\leftarrow \\mathrm{ReLU}((A+I)\\,x\\,W + b)$,\n"
             r"$48 \rightarrow 6 \rightarrow 12$")
    r2 = box(ax, 0.75, 0.57, 0.42, 0.09, r"FC $12 \rightarrow 1$, ReLU")
    o = box(ax, 0.5, 0.37, 0.90, 0.11, r"Influence score $\hat{y}_v$ for every node" "\n"
            "(trained with the listMLE ranking loss on the SIR order)", "out")
    arrow(ax, a1, a2)
    arrow(ax, a2, a3)
    ax.annotate("", xy=(0.54, 0.75), xytext=(0.50, 0.75),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7))
    arrow(ax, r1, r2)
    arrow(ax, r2, o, dx_b=0.25)
    caption(fig, "Fig. A5. AGNN (Xiong et al., 2024). A GCN autoencoder trained on each network gives node "
                 "embeddings; a GNN ranker trained with a list-wise loss turns them into influence scores.")
    return fig


def main():
    figs = {"RCNN": rcnn(), "InfGCN": infgcn(), "CGNN": cgnn(), "LCNN": lcnn(), "AGNN": agnn()}
    with PdfPages(os.path.join(OUT, "ML_baseline_architectures.pdf")) as pdf:
        for name, fig in figs.items():
            fig.savefig(os.path.join(OUT, f"architecture_{name}.pdf"))
            fig.savefig(os.path.join(OUT, f"architecture_{name}.png"), dpi=220)
            pdf.savefig(fig)
            plt.close(fig)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
