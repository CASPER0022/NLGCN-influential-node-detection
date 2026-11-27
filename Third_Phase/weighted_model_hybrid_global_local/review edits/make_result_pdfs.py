"""
Builds shareable PDF result sheets (one per experiment / table) from the CSV results in this folder.

Usage:  python make_result_pdfs.py [sheet ...]   (default: ml only; "all" builds every sheet)
Output: results_pdf/01_...pdf ... results_pdf/08_...pdf  and  results_pdf/00_All_results.pdf (all sheets combined)

Every number is read from the result files of the experiments; nothing is typed in by hand.
"""
import os
import sys
import re
import json
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
                                KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfWriter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_pdf")
os.makedirs(OUT, exist_ok=True)

FONT_DIR = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("Arial", os.path.join(FONT_DIR, "arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", os.path.join(FONT_DIR, "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Italic", os.path.join(FONT_DIR, "ariali.ttf")))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")

INK, MUTED, ACCENT, HEAD_BG, OURS_BG, GRID = (colors.HexColor(c) for c in
                                              ("#1f2933", "#52606d", "#b03a3e", "#e4e7eb", "#fbeaea", "#cbd2d9"))
S_TITLE = ParagraphStyle("t", fontName="Arial-Bold", fontSize=16, leading=20, textColor=INK, spaceAfter=4)
S_SUB = ParagraphStyle("s", fontName="Arial", fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=8)
S_H = ParagraphStyle("h", fontName="Arial-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=8, spaceAfter=4)
S_BODY = ParagraphStyle("b", fontName="Arial", fontSize=9.5, leading=13, textColor=INK)
S_NOTE = ParagraphStyle("n", fontName="Arial-Italic", fontSize=8, leading=10.5, textColor=MUTED, spaceBefore=3)
S_CELL = ParagraphStyle("c", fontName="Arial", fontSize=8.2, leading=10, textColor=INK)
S_CELLH = ParagraphStyle("ch", fontName="Arial-Bold", fontSize=8.2, leading=10, textColor=INK)

FOOTER = "Hybrid Global-Local WNLGCN - reviewer-response experiments"
SETUP = ("Evaluation: 17 unseen test graphs (never used in training). Main metric: Kendall τ on the true top-20% "
         "spreaders (τ@20%) and top-20% overlap, scored against a high-precision 10,000-run SIR reference. "
         "Times are single-CPU-core seconds.")


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fs(x, d=None):
    """seconds, sensible precision"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if d is not None:
        return f"{x:.{d}f}"
    return f"{x:.4f}" if x < 0.01 else f"{x:.3f}" if x < 1 else f"{x:.2f}" if x < 100 else f"{x:.0f}"


def fp(p):
    return "—" if p is None or np.isnan(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def gname(f):
    return f.replace("synthetic_test_", "test_").replace(".txt", "").replace(".edge", "")


def _num(cell):
    """numeric value of a formatted cell ('0.906', '12 / 17', '2.1×', '<b>x</b>'), or None"""
    m = re.search(r"-?\d+(?:\.\d+)?", re.sub(r"<[^>]+>", "", str(cell)).replace(",", ""))
    return float(m.group()) if m and str(cell).strip() not in ("—", "") else None


def _bold(cell):
    c = str(cell)
    return c if c.startswith("<b>") else f"<b>{c}</b>"


def table(header, rows, widths=None, highlight=(), bold_rows=(), align_left=1, font=8.2, pad=3,
          col_best=(), row_best=(), skip_rows=None, tint_cols=()):
    """
    Bold marks the BEST value only:
      col_best : columns where the highest value (over all rows except skip_rows) is bolded
      row_best : columns compared within each row; the highest is bolded
    highlight  : rows tinted (our model); bold_rows: summary rows (only their label is bold)
    tint_cols  : columns tinted (our model's column in cost tables)
    Ties (equal after rounding) are all bolded.
    """
    rows = [list(r) for r in rows]
    skip = set(bold_rows if skip_rows is None else skip_rows)
    for c in col_best:
        vals = [(_num(r[c]), i) for i, r in enumerate(rows) if i not in skip]
        vals = [(v, i) for v, i in vals if v is not None]
        if vals:
            best = max(v for v, _ in vals)
            for v, i in vals:
                if v == best:
                    rows[i][c] = _bold(rows[i][c])
    for i, r in enumerate(rows):
        if i in skip or not row_best:
            continue
        vals = [(_num(r[c]), c) for c in row_best]
        vals = [(v, c) for v, c in vals if v is not None]
        if vals:
            best = max(v for v, _ in vals)
            for v, c in vals:
                if v == best:
                    rows[i][c] = _bold(rows[i][c])
    for i in bold_rows:
        rows[i][0] = _bold(rows[i][0])
    cs = ParagraphStyle("c2", parent=S_CELL, fontSize=font, leading=font + 2)
    ch = ParagraphStyle("ch2", parent=S_CELLH, fontSize=font, leading=font + 2)
    data = [[Paragraph(str(h), ch) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), cs) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for c in tint_cols:
        style.append(("BACKGROUND", (c, 1), (c, -1), OURS_BG))
    for i in highlight:
        style.append(("BACKGROUND", (0, i + 1), (-1, i + 1), OURS_BG))
    t.setStyle(TableStyle(style))
    return t


def bullets(items):
    return [Paragraph(f"• {s}", ParagraphStyle("bl", parent=S_BODY, leftIndent=10, firstLineIndent=-8,
                                               spaceAfter=2)) for s in items]


def figure(path, width_cm=17):
    if not os.path.exists(path):
        return []
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    w = width_cm * cm
    return [Spacer(1, 6), Image(path, width=w, height=w * ih / iw)]


def build(fname, title, subtitle, story, land=False, legend=True):
    path = os.path.join(OUT, fname)
    size = landscape(A4) if land else A4

    def deco(canv, doc):
        canv.saveState()
        canv.setFont("Arial", 7.5)
        canv.setFillColor(MUTED)
        canv.drawString(1.6 * cm, 1.0 * cm, FOOTER)
        canv.drawRightString(size[0] - 1.6 * cm, 1.0 * cm, f"{title}  ·  page {doc.page}")
        canv.restoreState()

    doc = SimpleDocTemplate(path, pagesize=size, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title=title, author="", subject=FOOTER)
    use_legend = legend
    legend = Paragraph("How to read the tables: <b>bold</b> = best value in that column (in per-graph tables: best "
                       "method in that row); shaded = our model.", S_NOTE)
    head = [Paragraph(title, S_TITLE), Paragraph(subtitle, S_SUB)] + ([legend, Spacer(1, 4)] if use_legend else [])
    doc.build(head + story, onFirstPage=deco, onLaterPages=deco)
    print("wrote", path)
    return path


R = lambda *p: os.path.join(HERE, *p)  # noqa: E731


# =====================================================================================================
def sheet_reference():
    d = pd.read_csv(R("01_sir_equal_time_budget", "results", "reference_reliability.csv"))
    t = d[d.split == "test"]
    rows = [[gname(r.dataset), r.split, r.nodes, f3(r.refA_vs_refB_tau20), f3(r.refA_vs_refB_overlap20),
             f3(r.paper_labels_vs_ref_tau20), f3(r.paper_labels_vs_ref_overlap20)] for r in d.itertuples()]
    rows.append(["<b>Mean, 17 test graphs</b>", "", "", f3(t.refA_vs_refB_tau20.mean()),
                 f3(t.refA_vs_refB_overlap20.mean()), f3(t.paper_labels_vs_ref_tau20.mean()),
                 f3(t.paper_labels_vs_ref_overlap20.mean())])
    story = bullets([
        "The paper's ground-truth labels average <b>500</b> SIR simulations per node. Outbreaks in this regime are "
        "small (about 1.7% of nodes), so a single simulation is mostly chance and 500 runs leave visible noise.",
        "We therefore built a high-precision reference: <b>10,000</b> runs per node (reference A), and a second, "
        "fully independent 10,000-run estimate with different random numbers (reference B).",
        f"The two 10,000-run references agree at τ@20% = <b>{t.refA_vs_refB_tau20.mean():.3f}</b>. This is the "
        "practical ceiling: no method can be measured as more accurate than this.",
        f"The paper's 500-run labels agree with the reference at only τ@20% = "
        f"<b>{t.paper_labels_vs_ref_tau20.mean():.3f}</b>. All later sheets therefore score methods against the "
        "10,000-run reference (scores against the original labels are also given where relevant).",
    ]) + [Paragraph("Agreement per graph", S_H),
          table(["Graph", "Split", "Nodes", "Ref A vs Ref B τ@20%", "Ref A vs Ref B overlap@20%",
                 "500-run labels vs ref τ@20%", "500-run labels vs ref overlap@20%"], rows,
                widths=[4.2 * cm, 1.2 * cm, 1.3 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm, 2.6 * cm],
                bold_rows=[len(rows) - 1]),
          Paragraph("val = validation graphs (used only for checkpoint selection), test = unseen test graphs.", S_NOTE)]
    return build("01_Ground_truth_reliability.pdf", "1. How reliable is the SIR ground truth?",
                 "10,000-run SIR reference vs a second independent 10,000-run estimate and vs the paper's 500-run labels.",
                 story, legend=False)


# =====================================================================================================
def sheet_sir_budget():
    s = pd.read_csv(R("01_sir_equal_time_budget", "results", "sir_budget_summary.csv"))
    c = pd.read_csv(R("01_sir_equal_time_budget", "results", "sir_budget_curves.csv"))
    rel = pd.read_csv(R("01_sir_equal_time_budget", "results", "reference_reliability.csv"))
    st, ct = s[s.split == "test"], c[c.split == "test"]
    m = ct.groupby("R")[["tau20_mean", "overlap20_mean", "time_s_mean", "tau20_mean_vs_labels"]].mean()
    model_t = st.model_time_s.mean()

    rows = [["<b>Hybrid model (ours)</b>", "—", f3(st.model_tau20.mean()), f3(st.model_overlap20.mean()),
             fs(model_t, 2), "1.0×", f3(st.model_tau20_vs_labels.mean())]]
    for Rr in [10, 50, 100, 200, 500, 1000, 2000]:
        r = m.loc[Rr]
        rows.append([f"Direct SIR simulation", f"{Rr:,}", f3(r.tau20_mean), f3(r.overlap20_mean),
                     fs(r.time_s_mean, 2), (f"{r.time_s_mean / model_t:.2f}×" if r.time_s_mean < model_t else f"{r.time_s_mean / model_t:.1f}×"), f3(r.tau20_mean_vs_labels)])
    rows.append(["Paper's 500-run labels", "500", f3(st.paper_labels_tau20.mean()), f3(st.paper_labels_overlap20.mean()),
                 "—", "—", "—"])
    rows.append(["Ceiling: two 10,000-run references", "10,000", f3(rel[rel.split == "test"].refA_vs_refB_tau20.mean()),
                 f3(rel[rel.split == "test"].refA_vs_refB_overlap20.mean()), "—", "—", "—"])

    c2000 = ct[ct.R == 2000].set_index("dataset")
    prow, wins = [], 0
    for r in st.itertuples():
        t2000 = c2000.loc[r.dataset, "tau20_mean"]
        win = r.model_tau20 > t2000
        wins += win
        prow.append([gname(r.dataset), r.nodes, f"{100 * r.mean_outbreak_frac:.2f}%", f3(r.model_tau20),
                     fs(r.model_time_s, 2), f3(r.sir500_tau20), fs(r.sir500_time_s, 2), f3(t2000),
                     fs(c2000.loc[r.dataset, "time_s_mean"], 2), "model" if win else "SIR-2000"])

    story = bullets([
        "Reviewer question: would it be cheaper to simply simulate SIR? We ran direct SIR simulation with the "
        "<b>fastest exact estimator</b> we know (live-edge sampling, one sample scores every seed node) and varied "
        "the number of runs, so the simulation baseline is as strong as possible.",
        f"For the <b>same compute</b> as the model (~500 runs, {model_t:.1f} s per graph), simulation reaches τ@20% "
        f"{m.loc[500].tau20_mean:.3f} against the model's <b>{st.model_tau20.mean():.3f}</b>.",
        f"Even 2,000 runs (about {m.loc[2000].time_s_mean / model_t:.0f}× the model's cost) reach only "
        f"{m.loc[2000].tau20_mean:.3f}. The model beats SIR-2000 on <b>{wins} of {len(st)}</b> test graphs.",
    ]) + [Paragraph("Table A - Accuracy vs compute (mean over 17 test graphs)", S_H),
          table(["Method", "SIR runs", "τ@20% (vs 10k ref)", "overlap@20% (vs 10k ref)", "Time per graph (s)",
                 "Cost vs model", "τ@20% (vs paper labels)"], rows,
                widths=[5.4 * cm, 1.6 * cm, 2.4 * cm, 2.6 * cm, 2.3 * cm, 2 * cm, 2.6 * cm], highlight=[0],
                col_best=[2, 3, 6], skip_rows=[len(rows) - 2, len(rows) - 1]),
          Paragraph("Model time = from scratch for a new graph: global descriptors + local patches + inference "
                    "(3-seed ensemble). SIR time = live-edge simulation for all seed nodes at once.", S_NOTE),
          PageBreak(),
          Paragraph("Table B - Per test graph", S_H),
          table(["Graph", "Nodes", "Mean outbreak", "Model τ@20%", "Model time (s)", "SIR-500 τ@20%",
                 "SIR-500 time (s)", "SIR-2000 τ@20%", "SIR-2000 time (s)", "Better: model or SIR-2000"], prow,
                widths=[3.0 * cm, 1.2 * cm, 1.7 * cm, 1.7 * cm, 1.6 * cm, 1.8 * cm, 1.7 * cm, 1.9 * cm, 1.8 * cm,
                        2.2 * cm], font=7.8, row_best=[3, 5, 7]),
          Paragraph("SIR scores are the mean of 3 independent repeats. Mean outbreak = average fraction of nodes "
                    "infected by a single-seed epidemic.", S_NOTE)]
    story += figure(R("01_sir_equal_time_budget", "results", "sir_budget_curves.png"), 16)
    return build("02_Model_vs_direct_SIR_simulation.pdf", "2. Model vs direct SIR simulation at equal compute",
                 SETUP, story, land=True)


# =====================================================================================================
def sheet_scaling():
    d = pd.read_csv(R("02_computational_cost", "results", "scaling_times.csv"))
    rows = []
    for _, r in d.iterrows():
        x = "*" if r["exact_paths_extrapolated"] else ""
        rows.append([f"{int(r.N):,}", f"{int(r.M):,}", fs(r["Strength"]), fs(r["PageRank"]), fs(r["W-Eigenvector"]),
                     fs(r["k-shell"]), fs(r["W-Closeness"]) + x, fs(r["W-Betweenness"]) + x,
                     fs(r['Hybrid model (total)']), fs(r["SIR x500 (paper rule)"]),
                     fs(r["SIR x500 (10% outbreak)"])])
    brk = [[f"{int(r.N):,}", fs(r.model_global_features), fs(r.model_local_centralities), fs(r.model_local_patches),
            fs(r.model_inference), fs(r['Hybrid model (total)']),
            f"{100 * r.sir_rule_mean_outbreak_frac:.3f}%", fs(r.sir_rule_time_per_run),
            f"{100 * r.sir_10pct_mean_outbreak_frac:.1f}%", fs(r.sir_10pct_time_per_run)] for _, r in d.iterrows()]
    a, b = d.iloc[0], d.iloc[-1]
    story = bullets([
        "Weighted scale-free graphs (BBV model, same generator settings as the paper's synthetic graphs) with "
        "1,000 to 20,000 nodes. Every method ranks all nodes of one new graph from scratch, on one CPU core.",
        f"The model grows roughly as N²: {fs(a['Hybrid model (total)'])} s at 1k nodes, "
        f"{fs(b['Hybrid model (total)'])} s at 20k nodes (all-pairs shortest paths in the local NGI channel and the "
        "mean-field descriptor dominate).",
        f"It is about as expensive as 500 SIR runs and far more expensive than Strength / PageRank / eigenvector. "
        f"It is cheaper than exact weighted closeness ({a['W-Closeness'] / a['Hybrid model (total)']:.1f}× at 1k "
        f"nodes to {b['W-Closeness'] / b['Hybrid model (total)']:.0f}× at 20k) and betweenness "
        f"({a['W-Betweenness'] / a['Hybrid model (total)']:.1f}× to {b['W-Betweenness'] / b['Hybrid model (total)']:.0f}×); "
        "the gap grows with network size.",
        "The cost of one SIR run barely depends on the outbreak size here (compare the two regimes in Table B).",
    ]) + [Paragraph("Table A - Time to rank all nodes of one network (single-core seconds)", S_H),
          table(["Nodes N", "Edges M", "Strength", "PageRank", "W-Eigenvector", "k-shell", "W-Closeness",
                 "W-Betweenness", "Hybrid model (total)", "SIR ×500 (paper β)", "SIR ×500 (10% outbreak)"], rows,
                widths=[1.8 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 2.5 * cm, 1.8 * cm, 2.4 * cm, 2.9 * cm, 2.8 * cm,
                        2.7 * cm, 3.0 * cm], tint_cols=[8]),
          Paragraph("* extrapolated from a 200-source sample (exact computation too slow above 5,000 nodes). "
                    "Paper β = min(1.5 / λmax, 0.9), the ground-truth rule; '10% outbreak' = transmission rate tuned "
                    "so the mean outbreak covers 10% of the network.", S_NOTE),
          Paragraph("Table B - Breakdown of the model's cost and of one SIR run", S_H),
          table(["Nodes N", "Global descriptors", "Local centralities (NGI / NLI)", "Local patches",
                 "Inference (3 seeds)", "Model total", "SIR mean outbreak (paper β)", "Time per SIR run (paper β)",
                 "SIR mean outbreak (10% regime)", "Time per SIR run (10% regime)"], brk,
                widths=[1.7 * cm, 2.2 * cm, 2.6 * cm, 2.0 * cm, 2.2 * cm, 2.0 * cm, 2.6 * cm, 2.5 * cm, 2.6 * cm,
                        2.6 * cm], tint_cols=[5])]
    story += [PageBreak()] + figure(R("02_computational_cost", "results", "scaling_times.png"), 18)
    return build("03_Computational_cost_vs_network_size.pdf", "3. Computational cost vs network size",
                 "Single-core seconds to rank every node of one new network, 1,000 - 20,000 nodes.", story, land=True)


# =====================================================================================================
def sheet_training():
    d = pd.read_csv(R("02_computational_cost", "results", "training_cost.csv"))
    js = json.load(open(R("02_computational_cost", "results", "training_cost_summary.json")))
    tot = [
        ["SIR labels, original simulator (500 runs, 24 graphs)", fs(js["labels_original_simulator_s"], 0),
         f"{js['labels_original_simulator_s'] / 60:.1f}"],
        ["SIR labels, live-edge simulator (500 runs, 24 graphs)", fs(js["labels_live_edge_s"], 0),
         f"{js['labels_live_edge_s'] / 60:.1f}"],
        ["Features: global descriptors + local patches", fs(js["features_s"], 0), f"{js['features_s'] / 60:.1f}"],
        ["Training: 60 epochs × 3 seeds (12 CPU threads)", fs(js["training_60_epochs_3_seeds_s_extrapolated"], 0),
         f"{js['training_60_epochs_3_seeds_s_extrapolated'] / 60:.1f}"],
        ["Total one-time cost (live-edge labels)", fs(js['one_time_total_s_live_edge_labels'], 0),
         f"{js['one_time_total_s_live_edge_labels'] / 60:.1f}"],
        ["Total one-time cost (original labels)", fs(js["one_time_total_s_original_labels"], 0),
         f"{js['one_time_total_s_original_labels'] / 60:.1f}"],
    ]
    rows = [[gname(r.dataset), r.split, r.nodes, f"{r.edges:,}", fs(r.labels_original_simulator_s, 2),
             fs(r.labels_live_edge_s, 2), fs(r.features_s, 2)] for r in d.itertuples()]
    rows.append(["<b>Total</b>", "", f"{d.nodes.sum():,}", f"{d.edges.sum():,}",
                 fs(d.labels_original_simulator_s.sum(), 0), fs(d.labels_live_edge_s.sum(), 0),
                 fs(d.features_s.sum(), 0)])
    story = bullets([
        f"The model is trained once on {js['n_training_graphs']} graphs ({js['n_training_nodes']:,} nodes) and then "
        "applied to new graphs without retraining. This sheet lists that one-time cost.",
        f"Total about <b>{js['one_time_total_s_live_edge_labels'] / 60:.0f} minutes</b>, most of it training "
        f"({js['training_60_epochs_3_seeds_s_extrapolated'] / 60:.0f} min).",
        "Labels and features are timed on one CPU core; training uses all 12 threads, as in the paper. Training time "
        "is measured over 2 epochs and scaled to 60 epochs × 3 seeds.",
    ]) + [Paragraph("Table A - One-time cost", S_H),
          table(["Step", "Seconds", "Minutes"], tot, widths=[10 * cm, 2.5 * cm, 2.5 * cm], bold_rows=[4]),
          Paragraph("Table B - Per training graph (single core, seconds)", S_H),
          table(["Graph", "Split", "Nodes", "Edges", "Labels, original simulator", "Labels, live-edge",
                 "Features"], rows,
                widths=[4.0 * cm, 1.3 * cm, 1.5 * cm, 1.7 * cm, 3.2 * cm, 2.6 * cm, 2.0 * cm],
                bold_rows=[len(rows) - 1], font=7.8)]
    return build("04_One_time_training_cost.pdf", "4. One-time training cost",
                 "Cost of producing the trained model: SIR labels, features and training.", story, legend=False)


# =====================================================================================================
def sheet_ml():
    base = R("03_ml_baselines", "results_published")
    paper = R("03_ml_baselines", "Paper")
    du = pd.read_csv(os.path.join(base, "ml_summary.csv"))
    dw = pd.read_csv(base + "_weighted" + os.sep + "ml_summary.csv")
    pg = pd.concat([pd.read_csv(os.path.join(base, "ml_per_graph.csv")),
                    pd.read_csv(base + "_weighted" + os.sep + "ml_per_graph.csv").query("~method.str.startswith('Ours')",
                                                                                         engine="python")])
    o = du.iloc[0]
    names = ["RCNN", "InfGCN", "CGNN", "LCNN", "AGNN"]

    def find(df, n):
        return df[df.method.str.startswith(n + " ")].iloc[0]
    order = [o.method]
    rows = [["<b>Ours (Hybrid G-L)</b>", "weighted"] + [None] * 0]
    recs = [("Ours (Hybrid G-L)", "uses weights", o)]
    for n in names:
        u, w = find(du, n), find(dw, n)
        cite = u.method[u.method.index("("):]
        recs.append((f"{n} {cite}", "as published (unweighted)", u))
        recs.append((f"{n} {cite}", "weighted variant", w))
    rows = []
    for i, (name, var, r) in enumerate(recs):
        ours = i == 0
        rows.append([("<b>%s</b>" % name) if ours else name, var,
                     f3(r.test_tau20_ref), f3(r.test_overlap20_ref), f3(r.test_tau20), f3(r.test_overlap20),
                     f3(r.val_tau20),
                     "—" if ours else f"{int(r.ours_wins_tau20_ref)} / {int(r.ours_losses_tau20_ref)}",
                     "—" if ours else fp(r.wilcoxon_p_tau20_ref),
                     fs(r.time_to_rank_s, 2), fs(r.train_time_s_3seeds, 0)])
    others = pd.DataFrame([r for _, _, r in recs[1:]]).reset_index(drop=True)
    best = others.loc[others.test_tau20_ref.idxmax()]
    all_sig = bool((others.wilcoxon_p_tau20_ref < 0.05).all())
    gain = {n: find(dw, n).test_tau20_ref - find(du, n).test_tau20_ref for n in names}
    best_name = best.method.split(" (")[0].replace(" - weighted", ", weighted")
    story = bullets([
        "Reviewer request: compare with other machine-learning approaches applied to the same problem. We implemented "
        "five published deep-learning methods for influential-node identification from their original papers: RCNN "
        "(Yu et al., 2020), InfGCN (Zhao et al., 2020), CGNN (Zhang et al., 2022), LCNN (Ahmad et al., 2024) and AGNN "
        "(Xiong et al., 2024; checked against the authors' code). Their architectures are shown at the end of this sheet.",
        "Every method keeps its own input, architecture, loss and optimiser settings from its paper, and all use the same "
        "data as our model: the same 21 training graphs and SIR labels, checkpoint selection on the same 3 validation "
        "graphs, 3 seeds, and the same 17 unseen test graphs.",
        "All five were published for unweighted networks, so each is run twice: <b>as published</b> (unweighted "
        "structure) and as a <b>weighted variant</b> (same network, inputs built from the edge weights: strength "
        "instead of degree, weights instead of 0/1 adjacency). Weights change τ@20% by "
        + ", ".join(f"{n} {gain[n]:+.3f}" for n in names) + ".",
        f"Our model has the highest accuracy (τ@20% = <b>{o.test_tau20_ref:.3f}</b>); the best other method is "
        f"{best_name} ({best.test_tau20_ref:.3f}). "
        + ("Our lead is statistically significant against all ten (Wilcoxon signed-rank test over the 17 test graphs)."
           if all_sig else "See the Wilcoxon column for which differences are significant."),
    ]) + [Paragraph("Table A - Published ML methods, 17 unseen test graphs", S_H),
          table(["Method", "Version", "τ@20% (vs 10k ref)", "overlap@20% (vs 10k ref)", "τ@20% (vs paper labels)",
                 "overlap@20% (vs paper labels)", "Validation τ@20%", "Graphs where ours is better / worse",
                 "Wilcoxon p (ours vs method)", "Time to rank a new graph (s)", "Training time, 3 seeds (s)"], rows,
                widths=[4.1 * cm, 3.0 * cm, 1.9 * cm, 2.1 * cm, 2.0 * cm, 2.2 * cm, 1.8 * cm, 2.3 * cm, 2.1 * cm,
                        2.2 * cm, 2.0 * cm], highlight=[0], col_best=[2, 3, 4, 5, 6], font=7.4, pad=1.5),
          Paragraph("Time to rank a new graph: building the method's input from the raw network plus inference "
                    "(3-seed ensemble), single CPU core, mean over the test graphs; for AGNN it includes training the "
                    "per-network autoencoder that the method needs. Training times (same machine) are indicative only: ours "
                    "and the unweighted runs on 12 CPU threads; weighted RCNN on 6 CPU threads; the other weighted runs "
                    "on an RTX 3050 GPU. Validation τ is "
                    "against the paper's labels. ReGCN (Wu et al., 2024) was also examined but cannot rank an unseen "
                    "network: its features are eigenvectors of a graph-specific similarity matrix whose number changes "
                    "from graph to graph.", S_NOTE)]

    t = pg[pg.split == "test"].pivot(index="dataset", columns="method", values="tau20_ref")
    cols = [r.method for _, _, r in recs]
    short = ["Ours"] + [x for n in names for x in (n, n + "-W")]
    nodes = pg.drop_duplicates("dataset").set_index("dataset").nodes
    t = t[cols].loc[sorted(t.index, key=lambda f: (nodes[f], f))]
    prow = [[gname(f), int(nodes[f])] + [f3(t.loc[f, m]) for m in cols] for f in t.index]
    prow.append(["<b>Mean</b>", ""] + [f3(t[m].mean()) for m in cols])
    story += [PageBreak(), Paragraph("Table B - τ@20% (vs 10k reference) on each test graph "
                                     "(-W = weighted variant)", S_H),
              table(["Graph", "Nodes"] + short, prow,
                    widths=[3.0 * cm, 1.2 * cm] + [1.9 * cm] * len(cols), font=7.6,
                    row_best=list(range(2, 2 + len(cols))), bold_rows=[len(prow) - 1], skip_rows=[])]

    impl = [
        ["RCNN", "L = 28 neighbourhood matrix (Eq. 1); 2 conv layers 5×5 (16, 32), ReLU, max-pool; FC; squared loss; lr 1e-3",
         "optimiser Adam; batch 32"],
        ["InfGCN", "50-node BFS neighbour network; degree, closeness, betweenness, clustering, rank-normalised; 1 GCN layer "
         "(8, ELU, skip); FC 16-8-2; top-5% classification; Adam lr 1e-4, wd 1e-4, batch 32",
         "read-out at the target node; renormalised adjacency"],
        ["CGNN", "l = 16 BFS neighbours; contraction matrix |A − B|; 2 conv 3×3 (10, 20), LeakyReLU; FC 6; 2 GNN layers "
         "σ(AeW+b) 6-2-4; score σ(‖e‖); MSE; Adam lr 0.01",
         "number of epochs; labels mapped to 0.5 + 0.5y (the score cannot go below 0.5)"],
        ["LCNN", "WD1–3, WH1–3 weights; top-40 one-hop adjacency; 2 branches × 2 conv 2×2 + max-pool; dense 1024; "
         "LeakyReLU 0.1; MSE; Adam lr 5e-4, batch 4", "32 / 64 filters; GAP + concatenation"],
        ["AGNN", "per-graph GCN autoencoder (n-256-48) reconstructing degree; ranker 2 GNN layers 48-6-12 + FC; listMLE; "
         "settings from the authors' code",
         "one listMLE step per training graph per epoch; validation every epoch (the ranker collapses after a few)"],
    ]
    story += [Spacer(1, 8), Paragraph("Table C - What was taken from each paper, and what had to be assumed", S_H),
              table(["Method", "From the paper (and code for AGNN)", "Assumed (not stated)"], impl,
                    widths=[2.2 * cm, 16.8 * cm, 6.5 * cm], font=7.8),
              Paragraph("All methods: trained on our 21 training graphs instead of the single synthetic network used "
                        "in the papers; checkpoint chosen on the validation graphs with early stopping. Weighted variants: "
                        "edge weights in units of the network's mean weight, so with equal weights each variant is exactly "
                        "the published method. Full details: 03_ml_baselines/IMPLEMENTATION_NOTES.md.", S_NOTE)]
    for name in ["RCNN", "InfGCN", "CGNN", "LCNN", "AGNN"]:
        story += [PageBreak(), Paragraph(f"Architecture: {name}", S_H)]
        story += figure(os.path.join(paper, f"architecture_{name}.png"), 21)
    return build("05_ML_baseline_comparison.pdf", "5. Comparison with published machine-learning methods", SETUP,
                 story, land=True)


# =====================================================================================================
def sheet_centralities():
    d = pd.read_csv(R("04_extra_centralities", "results", "centralities_summary.csv"))
    fam = {"Dynamics-Sensitive (k=4)": "SIR-specific", "Mean-field reach (k=3)": "SIR-specific",
           "Mean-field reach (k=12)": "SIR-specific", "Katz": "walk-based", "W-Eigenvector": "spectral",
           "W-Closeness": "shortest-path", "W-Betweenness": "shortest-path", "Strength": "local",
           "Degree": "local", "LeaderRank": "random walk", "PageRank": "random walk",
           "RW-Betweenness": "random walk", "Gravity": "semi-local", "Collective Influence": "semi-local",
           "Non-backtracking": "spectral", "H-index": "local", "Expected Force": "semi-local",
           "k-shell": "local"}
    rows = []
    for r in d.itertuples():
        ours = r.method.startswith("Ours")
        rows.append([("<b>%s</b>" % r.method) if ours else r.method + (" †" if r.method == "k-shell" else ""),
                     "learned" if ours else fam.get(r.method, ""), f3(r.test_tau20_ref), f3(r.test_overlap20_ref),
                     f3(r.test_tau20), f3(r.test_overlap20),
                     "—" if ours else f"{int(r.ours_wins_tau20_ref)} / 17", fp(r.wilcoxon_p_tau20_ref),
                     "see sheet 2" if ours else fs(r.mean_time_s)])
    rw = d.set_index("method")
    story = bullets([
        "Reviewer suggestion: random-walk centralities might also perform well. We added PageRank, LeaderRank, "
        "random-walk (current-flow) betweenness, Katz, non-backtracking centrality, Collective Influence, the gravity "
        "model, H-index, Expected Force and two SIR-specific analytic measures, 18 measures in total.",
        f"The random-walk measures do poorly: PageRank {rw.loc['PageRank'].test_tau20_ref:.2f}, LeaderRank "
        f"{rw.loc['LeaderRank'].test_tau20_ref:.2f}, random-walk betweenness {rw.loc['RW-Betweenness'].test_tau20_ref:.2f} "
        f"(and {rw.loc['RW-Betweenness'].mean_time_s:.0f} s per graph).",
        "The strongest classical competitors are the SIR-specific measures, which already use the true infection "
        f"rate. The model beats every measure on at least 16 of the 17 graphs, including its own best input feature "
        f"(+{d.iloc[0].test_tau20_ref - d.iloc[1].test_tau20_ref:.2f} τ@20%).",
    ]) + [Paragraph("Classical, random-walk and SIR-specific centralities, 17 unseen test graphs", S_H),
          table(["Method", "Family", "τ@20% (vs 10k ref)", "overlap@20% (vs 10k ref)", "τ@20% (vs paper labels)",
                 "overlap@20% (vs paper labels)", "Graphs where ours is better", "Wilcoxon p", "Mean time (s)"],
                rows, widths=[5.0 * cm, 2.3 * cm, 2.2 * cm, 2.4 * cm, 2.3 * cm, 2.5 * cm, 2.4 * cm, 2.0 * cm,
                              2.2 * cm], highlight=[0], font=7.6, pad=1.6,
                col_best=[2, 3, 4, 5]),
          Paragraph("† k-shell: τ@20% is undefined on 16 of 17 test graphs, because every node in these BBV graphs "
                    "(m = 3) has the same core number; the scores shown come from the one graph where it is defined. "
                    "Random-walk betweenness: exact up to 1,500 nodes, approximated above. Mean time is single-core.",
                    S_NOTE)]
    return build("06_Centrality_comparison.pdf", "6. Comparison with classical and random-walk centralities", SETUP,
                 story, land=True)


# =====================================================================================================
def sheet_regimes():
    s = pd.read_csv(R("05_epidemic_regimes", "results", "regimes_summary.csv"))
    pg = pd.read_csv(R("05_epidemic_regimes", "results", "regimes_per_graph.csv"))
    mults = sorted(s.mult.unique())
    order = ["Ours (Hybrid G-L, zero-shot)", "SIR R=10", "SIR R=50", "SIR R=100", "SIR R=500",
             "Mean-field reach (k=12)", "W-Eigenvector", "Strength"]
    label = {"Ours (Hybrid G-L, zero-shot)": "<b>Hybrid model (zero-shot)</b>", "SIR R=10": "SIR, 10 runs",
             "SIR R=50": "SIR, 50 runs", "SIR R=100": "SIR, 100 runs", "SIR R=500": "SIR, 500 runs"}
    piv = s.pivot(index="method", columns="mult", values="tau20")
    tim = s.groupby("method").time_s.mean()
    out = s.groupby("mult").mean_outbreak_frac.first()
    rows = [["Mean outbreak size (fraction of nodes)", ""] + [f"{100 * out[m]:.1f}%" for m in mults]]
    for meth in order:
        rows.append([label.get(meth, meth), fs(tim[meth], 2) if not np.isnan(tim[meth]) else "—"] +
                    [f3(piv.loc[meth, m]) for m in mults])
    o = pg[pg.method.str.startswith("Ours")].set_index(["dataset", "mult"]).tau20
    sr = pg[pg.method == "SIR R=500"].set_index(["dataset", "mult"]).tau20
    w = (o > sr).groupby(level=1).sum()
    n = pg.dataset.nunique()
    rows.append(["Graphs where the model beats SIR-500", ""] + [f"{int(w[m])} / {n}" for m in mults])
    story = bullets([
        "The model was trained at a single infection rate (β = 1.5 / λmax). Here it is applied <b>without "
        "retraining</b> at other rates: only the β inside its SIR-aware descriptors is changed. Each regime is scored "
        f"against its own 2,000-run SIR reference, on {n} held-out graphs with up to 3,000 nodes.",
        "At and below the training rate the model beats 500-run simulation on every graph, at about the same cost.",
        "At 2.5× and 4× the epidemic threshold (larger outbreaks), simulation becomes less noisy and overtakes the "
        "zero-shot model. This is a limitation of training at one rate; training on several rates is future work.",
    ]) + [Paragraph("τ@20% at different infection rates (mean over held-out graphs)", S_H),
          table(["Method", "Time per graph (s)"] + [("<b>β × λmax = %.1f (training)</b>" % m) if m == 1.5
                                                    else f"β × λmax = {m:.1f}" for m in mults],
                rows, widths=[6.0 * cm, 2.4 * cm] + [3.0 * cm] * len(mults), highlight=[1],
                bold_rows=[0, len(rows) - 1], col_best=list(range(2, 2 + len(mults)))),
          Paragraph("SIR-500 is slightly favoured because it uses the same "
                    "estimator as the 2,000-run reference. β × λmax = 1.5 is the paper's ground-truth rate.", S_NOTE)]
    story += figure(R("05_epidemic_regimes", "results", "regimes.png"), 15)
    return build("07_Other_infection_rates.pdf", "7. Using the model at other infection rates (zero-shot)",
                 "Robustness of the trained model when the epidemic regime changes.", story, land=True)


# =====================================================================================================
# =====================================================================================================
def sheet_fast():
    d = pd.read_csv(R("00_fast_features", "results", "validation.csv")).rename(columns={"allclose_1e-4": "allclose"})
    rows = [[gname(r.dataset), r.nodes, f"{r.max_abs_diff_patches:.1e}" if r.max_abs_diff_patches else "0",
             "yes" if r.allclose else "no", f3(r.kendall_tau_pred_fast_vs_cached), f3(r.tau20_cached),
             f3(r.tau20_fast), fs(r.time_original_s, 2), fs(r.time_fast_s, 2), f"{r.speedup:.1f}×"]
            for r in d.itertuples()]
    story = bullets([
        "For a fair timing comparison, the original Python patch builder was re-implemented in vectorised form "
        "(same formulas, chunked shortest-path computation).",
        "The new code produces <b>identical</b> input tensors (maximum difference 0) and identical predictions, "
        f"and is about {d.speedup.iloc[1:].mean():.0f}× faster. All model timings in sheets 2 and 3 use it.",
    ]) + [Paragraph("Validation on five graphs", S_H),
          table(["Graph", "Nodes", "Max difference in patches", "Identical (1e-4)",
                 "τ between predictions (fast vs original)", "τ@20% original", "τ@20% fast",
                 "Time original (s)", "Time fast (s)", "Speed-up"], rows,
                widths=[3.3 * cm, 1.3 * cm, 2.2 * cm, 1.9 * cm, 3.0 * cm, 1.9 * cm, 1.7 * cm, 2.0 * cm, 1.8 * cm,
                        1.7 * cm])]
    return build("08_Appendix_fast_feature_validation.pdf", "8. Appendix: validation of the fast feature code",
                 "The faster local-patch code gives exactly the same model inputs as the original code.", story,
                 land=True, legend=False)


SHEETS = {"reference": sheet_reference, "sir": sheet_sir_budget, "scaling": sheet_scaling,
          "training": sheet_training, "ml": sheet_ml, "centralities": sheet_centralities,
          "regimes": sheet_regimes, "fast": sheet_fast}
DEFAULT = ["ml"]          # sheets currently kept in results_pdf/ (others are added on request)


def main():
    """python make_result_pdfs.py [sheet ...]   (default: only the ML comparison; 'all' = every sheet)"""
    names = sys.argv[1:] or DEFAULT
    if names == ["all"]:
        names = list(SHEETS)
    for n in names:
        SHEETS[n]()


if __name__ == "__main__":
    main()
