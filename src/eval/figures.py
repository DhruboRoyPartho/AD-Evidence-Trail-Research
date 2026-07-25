"""
src/eval/figures.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 — Figure generation (§10.2).

Produces the three required figures using matplotlib and networkx only.
No heavy new dependencies — matplotlib is added to requirements.txt.

Public API
──────────
plot_hallucination_bar(tables, output_path)               → None
plot_roc_curve(results_by_cond, labels, output_path)      → None
plot_evidence_trail(G, patient_id, claims, output_path)   → None
plot_groundedness_comparison(tables, output_path)         → None
plot_auroc_leakage(tables_vis, tables_str, output_path)   → None
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("figures")

# Condition display labels for charts
_COND_LABELS = {
    "llm_only":      "LLM-only",
    "vanilla_rag":   "Vanilla-RAG",
    "full_pipeline": "Full Pipeline",
}

_BAR_COLORS = {
    "llm_only":      "#e74c3c",   # red
    "vanilla_rag":   "#f39c12",   # amber
    "full_pipeline": "#27ae60",   # green
}


# ── Hallucination bar chart ───────────────────────────────────────────────────

def plot_hallucination_bar(
    tables: list,           # list[MetricsTable]
    output_path: str | Path,
) -> None:
    """
    Grouped bar chart comparing groundedness and hallucination rate across
    all three baseline conditions.

    Parameters
    ----------
    tables      : list of MetricsTable objects (one per condition)
    output_path : destination PNG path
    """
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conditions   = [t.condition for t in tables]
    labels_disp  = [_COND_LABELS.get(c, c) for c in conditions]
    groundedness = [t.mean_groundedness for t in tables]
    hallucination = [t.mean_hallucination_rate for t in tables]

    x = np.arange(len(conditions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, groundedness, width,
                   label="Groundedness", color="#27ae60", alpha=0.85)
    bars2 = ax.bar(x + width / 2, hallucination, width,
                   label="Hallucination Rate", color="#e74c3c", alpha=0.85)

    # Value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Condition", fontsize=11)
    ax.set_ylabel("Rate (0–1)", fontsize=11)
    ax.set_title("Groundedness vs Hallucination Rate by Condition", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_disp, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved hallucination bar chart → %s", output_path)


# ── ROC curve ─────────────────────────────────────────────────────────────────

def plot_roc_curve(
    results_by_cond: dict[str, list],    # condition → list[BaselineResult]
    patient_labels:  dict[str, int],     # patient_id → 0 | 1
    output_path:     str | Path,
) -> None:
    """
    ROC curve for diagnostic accuracy, one line per condition.

    Maps aggregate_confidence → continuous score:
      high=1.0, medium=0.5, low=0.0

    Parameters
    ----------
    results_by_cond : condition name → list of BaselineResult
    patient_labels  : patient_id → binary label (1=Demented, 0=Other)
    output_path     : destination PNG path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc

    CONFIDENCE_TO_SCORE = {"high": 1.0, "medium": 0.5, "low": 0.0}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))

    plotted_any = False
    for cond, results in results_by_cond.items():
        pairs = [
            (patient_labels[r.patient_id],
             CONFIDENCE_TO_SCORE.get(r.confidence, 0.0))
            for r in results
            if r.patient_id in patient_labels
        ]
        if not pairs:
            continue
        lbls, scores = zip(*pairs)
        lbls, scores = list(lbls), list(scores)
        if len(set(lbls)) < 2:
            log.warning("ROC: skipping %s — fewer than 2 unique labels", cond)
            continue

        fpr, tpr, _ = roc_curve(lbls, scores)
        roc_auc = auc(fpr, tpr)
        label = f"{_COND_LABELS.get(cond, cond)} (AUC={roc_auc:.2f})"
        ax.plot(fpr, tpr, lw=2, label=label,
                color=_BAR_COLORS.get(cond, "blue"))
        plotted_any = True

    if not plotted_any:
        # Compute the total n across all conditions for the annotation
        total_n = sum(len(v) for v in results_by_cond.values())
        from src.eval.metrics import MIN_AUROC_N  # noqa: PLC0415
        # Draw a placeholder so the file is always produced
        ax.text(
            0.5, 0.5,
            f"ROC suppressed\n"
            f"(n={total_n} patients, minimum for reporting: {MIN_AUROC_N})\n"
            "Insufficient label diversity or sample size.",
            ha="center", va="center", transform=ax.transAxes, fontsize=10,
            color="gray",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — Diagnostic Accuracy by Condition", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved ROC curve → %s", output_path)


# ── Evidence-trail diagram ────────────────────────────────────────────────────

def plot_evidence_trail(
    G: Any,              # nx.MultiDiGraph
    patient_id: str,
    claims: list,        # list[Claim]
    output_path: str | Path,
) -> None:
    """
    Node-link drawing of the evidence trail for one patient.

    Shows: Patient node → intermediate phenotype/disease nodes → AD node,
    with claim_ids labeled on edges.

    Parameters
    ----------
    G           : the anchored MultiDiGraph
    patient_id  : e.g. "patient:row_0000"
    claims      : list of Claim objects (from build_claims)
    output_path : destination PNG path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Claim.subject/object store PrimeKG's `node_id` attribute (e.g. "12638"),
    # which is *not* the same as the graph's internal node key (e.g. 33238,
    # the node_index used as the networkx key). Patient nodes are the
    # exception — they're keyed by their own "patient:row_NNNN" node_id. To
    # resolve a human-readable name for a KG entity we therefore need a
    # node_id -> graph-key lookup, not a direct `n in G.nodes` check.
    id_to_key: dict[str, Any] = {
        str(d.get("node_id")): k for k, d in G.nodes(data=True)
    }

    def _resolve_name(n: Any) -> str:
        key = n if n in G.nodes else id_to_key.get(str(n))
        if key is not None:
            return str(G.nodes[key].get("node_name", str(n)))
        return str(n)

    # Build a small subgraph containing only claim-relevant nodes+edges
    subG = nx.DiGraph()

    node_labels: dict[Any, str] = {}
    edge_labels: dict[tuple, str] = {}

    if patient_id in G.nodes:
        pat_data = G.nodes[patient_id]
        subG.add_node(patient_id)
        node_labels[patient_id] = f"Patient\n{patient_id.split(':')[-1]}"

    for claim in claims:
        subj = claim.subject
        obj  = claim.object
        rel  = claim.relation
        cid  = claim.claim_id

        # Add nodes with display labels
        for n in (subj, obj):
            if n not in subG:
                subG.add_node(n)
            if n not in node_labels:
                name = _resolve_name(n)
                # Truncate long names
                node_labels[n] = (name[:18] + "…") if len(name) > 20 else name

        subG.add_edge(subj, obj, claim_id=cid, relation=rel)
        edge_key = (subj, obj)
        existing = edge_labels.get(edge_key, "")
        edge_labels[edge_key] = (existing + "\n" + cid).strip() if existing else cid

    if subG.number_of_nodes() == 0:
        log.warning("Evidence trail: no claim nodes to plot for %s", patient_id)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No evidence claims to display",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return

    # Layout
    try:
        pos = nx.kamada_kawai_layout(subG)
    except Exception:
        pos = nx.spring_layout(subG, seed=42)

    # Node colours: patient=blue, others=lightgrey
    colors = [
        "#3498db" if n == patient_id else "#ecf0f1"
        for n in subG.nodes()
    ]

    # Scale figure size with node count so labels have room to breathe on
    # denser evidence trails instead of overlapping.
    n_nodes = subG.number_of_nodes()
    fig_w = max(10, min(16, 8 + 0.35 * n_nodes))
    fig_h = max(7, min(11, 6 + 0.25 * n_nodes))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    nx.draw_networkx_nodes(subG, pos, ax=ax, node_color=colors,
                           node_size=1200, alpha=0.9)
    nx.draw_networkx_labels(subG, pos, labels=node_labels, ax=ax,
                            font_size=7)
    nx.draw_networkx_edges(subG, pos, ax=ax, arrows=True,
                           arrowsize=15, edge_color="#7f8c8d",
                           connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_edge_labels(subG, pos, edge_labels=edge_labels,
                                 ax=ax, font_size=6, font_color="#c0392b")

    n_claims = len(claims)
    ax.set_title(
        f"Evidence Trail — {patient_id}\n({n_claims} claim(s))",
        fontsize=11, fontweight="bold"
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved evidence trail diagram → %s", output_path)


# ── Groundedness / hallucination / coverage comparison (with CI) ─────────────

def plot_groundedness_comparison(
    tables,                 # list[MetricsTable], one per condition
    output_path: str | Path,
) -> None:
    """
    Grouped bar chart comparing citation groundedness, entity groundedness,
    hallucination rate, and coverage across all three baseline conditions,
    with a 95% bootstrap-CI error bar on citation groundedness (the metric
    for which compute_metrics_table() computes a CI).

    Parameters
    ----------
    tables      : list of MetricsTable objects (one per condition)
    output_path : destination PNG path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conditions = [t.condition for t in tables]
    labels_disp = [_COND_LABELS.get(c, c) for c in conditions]

    cit_g = [t.mean_groundedness for t in tables]
    ent_g = [getattr(t, "mean_semantic_groundedness", 0.0) for t in tables]
    hal_r = [t.mean_hallucination_rate for t in tables]
    cov = [t.mean_coverage for t in tables]

    # Asymmetric error bars for citation groundedness, from bootstrap CI.
    cit_err_lo, cit_err_hi = [], []
    for t, g in zip(tables, cit_g):
        ci = getattr(t, "groundedness_ci", None)
        if ci is not None:
            cit_err_lo.append(max(0.0, g - ci[0]))
            cit_err_hi.append(max(0.0, ci[1] - g))
        else:
            cit_err_lo.append(0.0)
            cit_err_hi.append(0.0)

    x = np.arange(len(conditions))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - 1.5 * width, cit_g, width, label="Citation Groundedness",
                    color="#27ae60", alpha=0.9,
                    yerr=[cit_err_lo, cit_err_hi], capsize=4,
                    error_kw={"ecolor": "#1b5e20", "elinewidth": 1.2})
    bars2 = ax.bar(x - 0.5 * width, ent_g, width, label="Entity Groundedness",
                    color="#2980b9", alpha=0.9)
    bars3 = ax.bar(x + 0.5 * width, hal_r, width, label="Hallucination Rate",
                    color="#e74c3c", alpha=0.9)
    bars4 = ax.bar(x + 1.5 * width, cov, width, label="Coverage",
                    color="#8e44ad", alpha=0.9)

    for bars in (bars1, bars2, bars3, bars4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score / Rate (0–1)", fontsize=11)
    ax.set_title(
        f"Groundedness, Hallucination & Coverage by Condition "
        f"(n={tables[0].n_patients}, error bars = 95% bootstrap CI)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_disp, fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved groundedness comparison chart → %s", output_path)


# ── AUROC label-leakage comparison ────────────────────────────────────────────

def plot_auroc_leakage(
    tables_vis,             # list[MetricsTable], label-visible mode
    tables_str,             # list[MetricsTable], label-withheld (strict) mode
    output_path: str | Path,
) -> None:
    """
    Grouped bar chart comparing diagnostic AUROC with the label-correlated
    fields (CDR/Group) visible to the prompt vs. withheld ("strict" mode),
    per condition — the project's central label-leakage finding.

    Parameters
    ----------
    tables_vis : list of MetricsTable, one per condition, label-visible run
    tables_str : list of MetricsTable, one per condition, label-withheld run
    output_path : destination PNG path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    by_cond_vis = {t.condition: t for t in tables_vis}
    by_cond_str = {t.condition: t for t in tables_str}
    conditions = [t.condition for t in tables_vis]
    labels_disp = [_COND_LABELS.get(c, c) for c in conditions]

    def _val(t, attr="auroc"):
        v = getattr(t, attr, None)
        return v if v is not None else 0.0

    def _err(t, attr="auroc", ci_attr="auroc_ci"):
        ci = getattr(t, ci_attr, None)
        v = _val(t, attr)
        if ci is None:
            return (0.0, 0.0)
        return (max(0.0, v - ci[0]), max(0.0, ci[1] - v))

    auc_vis = [_val(by_cond_vis[c]) for c in conditions]
    auc_str = [_val(by_cond_str[c]) for c in conditions]
    # Deterministic MMSE/nWBV AUROC never sees the label, so it is identical in
    # both modes; take it from the visible run.
    auc_det = [_val(by_cond_vis[c], "auroc_deterministic") for c in conditions]
    err_vis = [_err(by_cond_vis[c]) for c in conditions]
    err_str = [_err(by_cond_str[c]) for c in conditions]
    err_det = [_err(by_cond_vis[c], "auroc_deterministic",
                    "auroc_deterministic_ci") for c in conditions]

    x = np.arange(len(conditions))
    width = 0.27

    fig, ax = plt.subplots(figsize=(10, 6))
    bars_vis = ax.bar(
        x - width, auc_vis, width, label="LLM AUROC (label visible)",
        color="#EF6C00", alpha=0.9,
        yerr=list(zip(*err_vis)), capsize=4,
        error_kw={"ecolor": "#8a4a00", "elinewidth": 1.2},
    )
    bars_str = ax.bar(
        x, auc_str, width, label="LLM AUROC (label withheld, strict)",
        color="#6A1B9A", alpha=0.9,
        yerr=list(zip(*err_str)), capsize=4,
        error_kw={"ecolor": "#3d0f57", "elinewidth": 1.2},
    )
    bars_det = ax.bar(
        x + width, auc_det, width,
        label="Deterministic MMSE/nWBV AUROC (label-independent)",
        color="#1B7A3D", alpha=0.9,
        yerr=list(zip(*err_det)), capsize=4,
        error_kw={"ecolor": "#0d3d1e", "elinewidth": 1.2},
    )

    for bars in (bars_vis, bars_str, bars_det):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(y=0.5, color="gray", linestyle="--", lw=1.2, label="Random baseline (AUC=0.50)")

    ax.set_ylabel("AUROC", fontsize=11)
    n_note = f"n={tables_vis[0].n_patients}" if tables_vis else ""
    ax.set_title(
        f"Diagnostic AUROC by condition ({n_note}, 95% bootstrap CI)",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_disp, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Saved AUROC leakage comparison chart → %s", output_path)
