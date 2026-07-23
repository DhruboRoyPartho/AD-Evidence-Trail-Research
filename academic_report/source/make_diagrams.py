"""
Generates all publication-quality diagrams for the academic report from
scratch using matplotlib only (no Graphviz / Mermaid CLI available in this
environment). Each diagram is saved as both PNG (300 dpi) and SVG into
academic_report/figures/.

Run: python academic_report/source/make_diagrams.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Shared palette (consistent across every diagram) ----------------------
C_STAGE   = "#e8f0fb"   # light blue fill — pipeline stage boxes
C_STAGE_E = "#2c5aa0"   # border
C_DATA    = "#fdf3e0"   # light amber fill — data artifacts
C_DATA_E  = "#b7791f"
C_DECISION= "#eafaf1"   # light green — decision / verification
C_DECISION_E = "#1e8449"
C_WARN    = "#fdecea"
C_WARN_E  = "#c0392b"
C_TEXT    = "#1a1a1a"
C_ARROW   = "#5a5a5a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
})


def box(ax, xy, w, h, text, fc=C_STAGE, ec=C_STAGE_E, fontsize=10, weight="normal", rounding=0.02):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h,
                        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                        linewidth=1.4, facecolor=fc, edgecolor=ec, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=C_TEXT, weight=weight, zorder=3, wrap=True)
    return p


def arrow(ax, p0, p1, text=None, color=C_ARROW, style="-|>", connectionstyle="arc3,rad=0.0", lw=1.4, fontsize=8.5, text_offset=(0, 0.012)):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14,
                         color=color, lw=lw, connectionstyle=connectionstyle, zorder=1)
    ax.add_patch(a)
    if text:
        mx, my = (p0[0] + p1[0]) / 2 + text_offset[0], (p0[1] + p1[1]) / 2 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="bottom", fontsize=fontsize, color="#333333", style="italic")


def new_fig(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_title(title, fontsize=13, weight="bold", pad=14)
    return fig, ax


def save(fig, name):
    png = os.path.join(OUT_DIR, f"{name}.png")
    svg = os.path.join(OUT_DIR, f"{name}.svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print("saved", png)


# ============================================================================
# Figure 1 — System / Research Pipeline Architecture (end-to-end)
# ============================================================================
def fig_system_architecture():
    fig, ax = new_fig(12, 8.5, "Figure 3.1 — End-to-End System Architecture")

    # Data sources
    box(ax, (0.3, 7.2), 2.6, 0.9, "PrimeKG\nkg.csv + nodes.csv\n(8.10M edges)", fc=C_DATA, ec=C_DATA_E)
    box(ax, (3.2, 7.2), 2.6, 0.9, "DALK AD-literature KG\ntrain.txt + extracted JSON\n(196,294 triples)", fc=C_DATA, ec=C_DATA_E)
    box(ax, (6.1, 7.2), 2.6, 0.9, "Patient tabular data\nalzheimer.csv /\nOASIS cross / longitudinal", fc=C_DATA, ec=C_DATA_E)

    # Knowledge layer
    box(ax, (0.3, 5.9), 5.4, 0.9, "Knowledge Layer\n2-hop AD subgraph + DALK merge + hub-degree pruning\n(networkx.MultiDiGraph, provenance on every edge)", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (1.6, 7.2), (2.0, 6.8))
    arrow(ax, (4.5, 7.2), (3.8, 6.8))

    # Patient anchoring
    box(ax, (6.1, 5.9), 2.6, 0.9, "Patient-Anchored\nSubgraph\n(idempotent anchoring)", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (5.7, 6.35), (6.1, 6.35))
    arrow(ax, (7.4, 7.2), (7.4, 6.8))

    # Retrieval
    box(ax, (0.3, 4.6), 3.6, 0.9, "Path Retrieval\nBFS-ordered enumeration →\nembedding + evidence-weight ranking →\ndiversity filter", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (7.4, 5.9), (2.1, 5.5), connectionstyle="arc3,rad=-0.25")

    # Strict-mode branch
    box(ax, (4.2, 4.6), 2.2, 0.9, "strict=True ?\nexclude CDR-derived\nedge from traversal", fc=C_DECISION, ec=C_DECISION_E, fontsize=9)
    arrow(ax, (3.9, 5.05), (4.2, 5.05))

    # Claims
    box(ax, (0.3, 3.3), 3.6, 0.9, "Deterministic Claim\nObjects (build_claims.py)\ntemplated gloss, no LLM", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (2.1, 4.6), (2.1, 4.2))

    # Composition
    box(ax, (4.2, 3.3), 3.6, 0.9, "Constrained LLM Composition\nmedgemma:4b via Ollama, T=0\nevery sentence tagged [claim_id]", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (3.9, 3.75), (4.2, 3.75))

    # Verification
    box(ax, (8.2, 3.3), 3.5, 0.9, "Verification Pass\nclaim_id ∈ retrieved set ?\ngroundedness_score computed", fc=C_DECISION, ec=C_DECISION_E)
    arrow(ax, (7.8, 3.75), (8.2, 3.75))

    # Confidence + evaluation
    box(ax, (4.2, 2.0), 3.6, 0.9, "Confidence Aggregation\nweighted evidence_strength\n→ high / medium / low", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (9.9, 3.3), (6.5, 2.9), connectionstyle="arc3,rad=0.2")

    box(ax, (8.2, 2.0), 3.5, 0.9, "Baseline-Ladder Evaluation\nLLM-only / Vanilla-RAG / Full Pipeline\n× visible / strict modes", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (7.8, 2.45), (8.2, 2.45))

    box(ax, (4.2, 0.6), 7.5, 0.9, "Metrics, Bootstrap CIs, Figures, Case Studies  (results/final/)", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (6.0, 2.0), (6.0, 1.5))
    arrow(ax, (9.95, 2.0), (9.95, 1.5))

    save(fig, "fig_system_architecture")


# ============================================================================
# Figure 2 — Graph construction / preprocessing pipeline
# ============================================================================
def fig_graph_construction():
    fig, ax = new_fig(11, 7.5, "Figure 3.2 — Knowledge-Graph Construction Pipeline")

    box(ax, (0.3, 6.2), 3.0, 0.8, "kg.csv, nodes.csv\n(PrimeKG, 129,375 nodes,\n8,100,498 edges)", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (1.8, 6.2), (1.8, 5.6))
    box(ax, (0.3, 4.8), 3.0, 0.8, "2-hop ego-graph around\nthe AD anchor node", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (1.8, 4.8), (1.8, 4.2))
    box(ax, (0.3, 3.4), 3.0, 0.8, "Relation allowlist +\nhub-degree pruning (>500)", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (1.8, 3.4), (1.8, 2.8))
    box(ax, (0.3, 2.0), 3.0, 0.8, "ad_subgraph.gpickle\n5,435 nodes / 20,988 edges", fc=C_DATA, ec=C_DATA_E)

    box(ax, (4.0, 6.2), 3.0, 0.8, "DALK repository\ntrain.txt +\nLLM4KG/extracted/*.json", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (5.5, 6.2), (5.5, 5.6))
    box(ax, (4.0, 4.8), 3.0, 0.8, "Triple normalisation +\ndeduplication\n(196,294 unique)", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (5.5, 4.8), (3.3, 4.2), connectionstyle="arc3,rad=0.2")
    arrow(ax, (5.5, 4.8), (5.5, 4.2))
    box(ax, (4.0, 3.4), 3.0, 0.8, "MESH-ID / name bridging\nonto PrimeKG nodes", fc=C_STAGE, ec=C_STAGE_E)

    arrow(ax, (1.8, 2.0), (5.5, 1.4), connectionstyle="arc3,rad=-0.15")
    arrow(ax, (5.5, 3.4), (5.5, 1.9))
    box(ax, (3.5, 1.0), 3.5, 0.8, "Merged graph, hub-pruned\n(degree > 100)\n21,662 nodes / 63,257 edges", fc=C_STAGE, ec=C_STAGE_E, fontsize=9)

    box(ax, (8.0, 6.2), 2.7, 0.8, "Patient CSV\n(alzheimer.csv, 373 rows)", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (9.35, 6.2), (9.35, 5.2))
    box(ax, (7.8, 4.4), 3.1, 0.8, "MMSE / CDR / nWBV →\nphenotype-catalogue matching\n(idempotent edge keys)", fc=C_STAGE, ec=C_STAGE_E, fontsize=9)
    arrow(ax, (7.0, 1.4), (7.8, 4.5), connectionstyle="arc3,rad=0.3")

    box(ax, (7.8, 2.6), 3.1, 1.0, "ad_subgraph_anchored.gpickle\ncurated_db 10,116 /\nliterature 52,952 /\npatient_derived 189 edges", fc=C_DATA, ec=C_DATA_E, fontsize=9)
    arrow(ax, (9.35, 4.4), (9.35, 3.6))

    save(fig, "fig_graph_construction")


# ============================================================================
# Figure 3 — Path retrieval algorithm flowchart
# ============================================================================
def fig_retrieval_flowchart():
    fig, ax = new_fig(8.5, 10.5, "Figure 3.3 — Path Retrieval Algorithm Flowchart")

    steps = [
        ("Start: patient_node_id, hop, top_n, strict", C_STAGE, C_STAGE_E),
        ("strict=True?\nbuild restricted view excluding\nthe CDR-derived edge", C_DECISION, C_DECISION_E),
        ("Frontier ← [[patient_node]]", C_STAGE, C_STAGE_E),
        ("For depth = 1 .. hop:\nexpand every partial path by one\nunvisited neighbour (single traversal)", C_STAGE, C_STAGE_E),
        ("len(raw_paths) ≥ max_candidates ?", C_DECISION, C_DECISION_E),
        ("Encode query text + all path texts\n(all-MiniLM-L6-v2)", C_STAGE, C_STAGE_E),
        ("score = α·cosine_similarity +\n(1−α)·mean_evidence_weight", C_STAGE, C_STAGE_E),
        ("Sort descending; diversity filter\n(cap per first-hop relation)", C_STAGE, C_STAGE_E),
        ("Return top_n RankedPath objects", C_STAGE, C_STAGE_E),
    ]
    y = 9.6
    h = 0.85
    xw = 6.0
    x0 = 1.25
    centers = []
    for label, fc, ec in steps:
        box(ax, (x0, y), xw, h, label, fc=fc, ec=ec, fontsize=9.3)
        centers.append((x0 + xw / 2, y))
        y -= 1.15
    for i in range(len(centers) - 1):
        arrow(ax, (centers[i][0], centers[i][1]), (centers[i + 1][0], centers[i + 1][1] + h))
    # loop-back arrow for the cap-check decision
    x_loop = x0 + xw + 0.6
    ax.plot([centers[4][0] + xw / 2, x_loop, x_loop, centers[3][0] + xw / 2],
            [centers[4][1], centers[4][1], centers[3][1], centers[3][1]],
            color=C_ARROW, lw=1.4)
    ax.annotate("", xy=(centers[3][0] + xw / 2, centers[3][1]), xytext=(centers[3][0] + xw / 2 + 0.05, centers[3][1]),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=1.4))
    ax.text(x_loop + 0.15, (centers[3][1] + centers[4][1]) / 2, "no, next depth level", fontsize=8, rotation=90, va="center")

    save(fig, "fig_retrieval_flowchart")


# ============================================================================
# Figure 4 — Verification / hallucination-firewall flowchart
# ============================================================================
def fig_verification_flowchart():
    fig, ax = new_fig(9, 7.5, "Figure 3.4 — Deterministic Verification (Hallucination Firewall)")

    box(ax, (0.4, 6.2), 4.0, 0.9, "Composed Explanation\n(sentences, each with claim_ids)", fc=C_STAGE, ec=C_STAGE_E)
    box(ax, (5.0, 6.2), 3.6, 0.9, "Retrieved Claim set\n{claim_id : Claim}", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (2.4, 6.2), (3.6, 5.3), connectionstyle="arc3,rad=0.15")
    arrow(ax, (6.8, 6.2), (4.6, 5.3), connectionstyle="arc3,rad=-0.15")

    box(ax, (2.6, 4.5), 4.0, 0.9, "For each sentence:\nclaim_ids non-empty AND\nall IDs ∈ valid_ids ?", fc=C_DECISION, ec=C_DECISION_E)

    box(ax, (0.4, 3.0), 3.4, 0.9, "PASS\nsentence kept,\ncounted in groundedness", fc=C_DECISION, ec=C_DECISION_E)
    box(ax, (5.4, 3.0), 3.4, 0.9, "FAIL\nsentence flagged,\nbad_ids recorded", fc=C_WARN, ec=C_WARN_E)
    arrow(ax, (3.6, 4.5), (2.1, 3.9))
    ax.text(2.7, 4.15, "yes", fontsize=9)
    arrow(ax, (5.6, 4.5), (7.1, 3.9))
    ax.text(6.3, 4.15, "no", fontsize=9)

    box(ax, (2.6, 1.6), 4.0, 0.9, "groundedness_score =\npassed / total sentences", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (2.1, 3.0), (4.0, 2.5), connectionstyle="arc3,rad=0.15")
    arrow(ax, (7.1, 3.0), (5.2, 2.5), connectionstyle="arc3,rad=-0.15")

    box(ax, (2.6, 0.3), 4.0, 0.9, "Aggregate Confidence\n(weighted evidence_strength\nof cited claims)", fc=C_STAGE, ec=C_STAGE_E)
    arrow(ax, (4.6, 1.6), (4.6, 1.2))

    save(fig, "fig_verification_flowchart")


# ============================================================================
# Figure 5 — Evaluation / baseline-ladder workflow
# ============================================================================
def fig_evaluation_workflow():
    fig, ax = new_fig(11, 7.0, "Figure 5.1 — Baseline-Ladder Evaluation Workflow")

    box(ax, (3.55, 5.6), 3.0, 0.8, "Patient cohort\n(n = 50, alzheimer.csv)", fc=C_DATA, ec=C_DATA_E)

    conds = [
        ("LLM-only\n(no graph, no claims)", 0.3),
        ("Vanilla-RAG\n(raw path text, pseudo-claims)", 3.8),
        ("Full Pipeline\n(deterministic Claim objects)", 7.3),
    ]
    for label, x in conds:
        box(ax, (x, 4.2), 3.2, 0.9, label, fc=C_STAGE, ec=C_STAGE_E)
        arrow(ax, (5.05, 5.6), (x + 1.6, 5.1), connectionstyle="arc3,rad=0.0")

    for label, x in conds:
        box(ax, (x, 2.9), 3.2, 0.9, "× label-visible\n× label-withheld (strict)", fc=C_DECISION, ec=C_DECISION_E, fontsize=8.7)
        arrow(ax, (x + 1.6, 4.2), (x + 1.6, 3.8))

    box(ax, (2.0, 1.5), 7.0, 0.9, "Metrics: citation & entity groundedness, hallucination rate,\ncoverage, no-evidence rate, AUROC / sensitivity / specificity", fc=C_STAGE, ec=C_STAGE_E)
    for label, x in conds:
        arrow(ax, (x + 1.6, 2.9), (5.5, 2.4), connectionstyle="arc3,rad=0.1")

    box(ax, (2.0, 0.3), 7.0, 0.9, "95% bootstrap CIs (2000 resamples) + comparison figures + case studies", fc=C_DATA, ec=C_DATA_E)
    arrow(ax, (5.5, 1.5), (5.5, 1.2))

    save(fig, "fig_evaluation_workflow")


# ============================================================================
# Figure 6 — Software module interaction / component diagram
# ============================================================================
def fig_module_interaction():
    fig, ax = new_fig(11, 8.0, "Figure 4.1 — Software Module Interaction Diagram")

    modules = {
        "graph.load_primekg":    (0.3, 6.4, 2.6, "PrimeKG loading +\nAD-subgraph extraction"),
        "graph.load_ad_kg":      (3.2, 6.4, 2.6, "DALK merge +\nhub pruning"),
        "graph.patient_anchor":  (6.1, 6.4, 2.6, "Patient node/edge\nanchoring (idempotent)"),
        "data.patient_io":       (8.9, 6.4, 2.0, "Unified\nPatientRecord"),

        "retrieval.path_retrieval": (0.3, 4.8, 3.6, "Path enumeration,\nembedding rank, strict filter"),
        "claims.build_claims":      (4.2, 4.8, 3.2, "Deterministic Claim\nconstruction"),
        "composition.compose_explanation": (7.7, 4.8, 3.2, "Ollama / medgemma:4b\ncomposition"),

        "verification.verify_claims": (0.3, 3.2, 3.6, "Groundedness +\nconfidence aggregation"),
        "eval.baselines":             (4.2, 3.2, 3.2, "3-condition\nbaseline ladder"),
        "eval.metrics":               (7.7, 3.2, 3.2, "AUROC, bootstrap CI,\nsensitivity/specificity"),

        "eval.figures":   (0.3, 1.6, 2.6, "Matplotlib figure\ngeneration"),
        "eval.reporting": (3.2, 1.6, 2.6, "Case studies,\nmetrics_summary.md"),
        "run_final / main": (6.1, 1.6, 4.8, "CLI entry points (src/main.py, src/run_final.py)"),
    }
    geo = {name: (x, y, w, 1.0) for name, (x, y, w, _) in modules.items()}
    for name, (x, y, w, label) in modules.items():
        box(ax, (x, y), w, 1.0, f"{name}\n{label}", fontsize=7.6)

    def edge_points(a, b):
        """Return (point_on_a, point_on_b) on the facing edges of two boxes."""
        ax0, ay0, aw, ah = geo[a]
        bx0, by0, bw, bh = geo[b]
        acx, acy = ax0 + aw / 2, ay0 + ah / 2
        bcx, bcy = bx0 + bw / 2, by0 + bh / 2
        if abs(acy - bcy) < 0.05:  # same row -> horizontal connection
            if acx < bcx:
                return (ax0 + aw, acy), (bx0, bcy)
            return (ax0, acy), (bx0 + bw, bcy)
        # different row -> vertical connection (top/bottom edges)
        if acy > bcy:
            return (acx, ay0), (bcx, by0 + bh)
        return (acx, ay0 + ah), (bcx, by0)

    edges = [
        ("graph.load_primekg", "graph.load_ad_kg"),
        ("graph.load_ad_kg", "graph.patient_anchor"),
        ("data.patient_io", "graph.patient_anchor"),
        ("graph.patient_anchor", "retrieval.path_retrieval"),
        ("retrieval.path_retrieval", "claims.build_claims"),
        ("claims.build_claims", "composition.compose_explanation"),
        ("composition.compose_explanation", "verification.verify_claims"),
        ("retrieval.path_retrieval", "verification.verify_claims"),
        ("verification.verify_claims", "eval.baselines"),
        ("eval.baselines", "eval.metrics"),
        ("eval.metrics", "eval.figures"),
        ("eval.metrics", "eval.reporting"),
        ("eval.baselines", "run_final / main"),
    ]
    for a, b in edges:
        p0, p1 = edge_points(a, b)
        arrow(ax, p0, p1, connectionstyle="arc3,rad=0.05", lw=1.2)

    save(fig, "fig_module_interaction")


if __name__ == "__main__":
    fig_system_architecture()
    fig_graph_construction()
    fig_retrieval_flowchart()
    fig_verification_flowchart()
    fig_evaluation_workflow()
    fig_module_interaction()
    print("All diagrams generated.")
