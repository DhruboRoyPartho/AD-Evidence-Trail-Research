"""
src/eval/reporting.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 — Result artifact writer (§10.2).

Takes the in-memory outputs from the baseline ladder and writes the full
``results/run_<name>/`` folder structure to disk — no manual post-processing
needed after a run.

Required output layout
──────────────────────
results/run_<name>/
├── metrics.csv              one row per (patient, condition)
├── metrics_summary.md       aggregated table across conditions
├── figures/
│   ├── hallucination_by_condition.png
│   ├── diagnostic_roc.png
│   └── evidence_trail_<patient_id>.png
└── case_studies/
    ├── case_<patient_id>_1.md
    └── ...   (3–5 total)

Public API
──────────
write_run_artifacts(
    run_dir, results_by_cond, tables,
    patient_labels, G, case_patient_ids
) → None
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("reporting")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "N/A"


# ── metrics.csv ───────────────────────────────────────────────────────────────

def write_metrics_csv(
    run_dir: Path,
    results_by_cond: dict[str, list],    # condition → list[BaselineResult]
) -> None:
    """Write one row per (patient, condition) to metrics.csv."""
    path = run_dir / "metrics.csv"
    fieldnames = [
        "condition", "patient_id",
        "groundedness_score", "hallucination_rate", "no_evidence_rate", "coverage", "confidence",
        "semantic_groundedness", "predicted_diagnosis", "predicted_risk_score",
        "sentences",
    ]
    rows = []
    for cond, results in results_by_cond.items():
        for r in results:
            rows.append({
                "condition":             cond,
                "patient_id":           r.patient_id,
                "groundedness_score":   f"{r.groundedness_score:.4f}",
                "hallucination_rate":   f"{r.hallucination_rate:.4f}",
                "no_evidence_rate":     "1" if getattr(r, "n_candidate_claims", len(r.claims)) == 0 else "0",
                "coverage":             f"{r.coverage:.4f}",
                "confidence":           r.confidence,
                "semantic_groundedness": f"{getattr(r, 'semantic_groundedness', 0.0):.4f}",
                "predicted_diagnosis":   getattr(r, "predicted_diagnosis", ""),
                "predicted_risk_score":  getattr(r, "predicted_risk_score", 0.0),
                "sentences":             len(r.explanation.sentences) if hasattr(r, "explanation") else 0,
            })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log.info("Wrote %d rows → %s", len(rows), path)


# ── metrics_summary.md ────────────────────────────────────────────────────────

def write_metrics_summary(
    run_dir: Path,
    tables: list,    # list[MetricsTable]
) -> None:
    """Write the aggregated markdown metrics table."""
    path = run_dir / "metrics_summary.md"

    lines = [
        "# Metrics Summary",
        "",
        "Aggregated evaluation results across all patients and conditions.",
        "",
        "| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | No-Evidence | Coverage | AUROC | 95% CI | Sensitivity | Specificity |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    cond_display = {
        "llm_only":      "**LLM-only**",
        "vanilla_rag":   "**Vanilla-RAG**",
        "full_pipeline": "**Full Pipeline**",
    }

    for t in tables:
        name = cond_display.get(t.condition, t.condition)
        sem_g = getattr(t, "mean_semantic_groundedness", None)
        lines.append(
            f"| {name} | {t.n_patients} "
            f"| {_fmt(t.mean_groundedness)} "
            f"| {_fmt_ci(getattr(t, 'groundedness_ci', None))} "
            f"| {_fmt(sem_g)} "
            f"| {_fmt(t.mean_hallucination_rate)} "
            f"| {_fmt(t.mean_no_evidence_rate)} "
            f"| {_fmt(t.mean_coverage)} "
            f"| {_fmt(t.auroc)} "
            f"| {_fmt_ci(getattr(t, 'auroc_ci', None))} "
            f"| {_fmt(t.sensitivity)} "
            f"| {_fmt(t.specificity)} |"
        )

    # Determine if ROC was suppressed due to small n
    any_auroc = any(getattr(t, "auroc", None) is not None for t in tables)
    roc_note = (
        "- **AUROC / Sensitivity / Specificity** reported above."
        if any_auroc
        else (
            "- **AUROC / Sensitivity / Specificity** suppressed: "
            "sample size below minimum threshold for statistically "
            "meaningful ROC computation (see `MIN_AUROC_N` in `metrics.py`)."
        )
    )

    lines += [
        "",
        "## Key Findings",
        "",
        "- **Grounded (cit)**: citation-based score — measures whether "
        "the model used the citation-tag format correctly. "
        "For `llm_only` this is structurally 0.0 by construction.",
        "- **Grounded (ent)**: entity-matching score — condition-agnostic. "
        "Checks whether sentence text contains entity names from the KG "
        "candidate pool. Valid for all three conditions.",
        "- **LLM-only** baseline: citation groundedness=0 by construction "
        "(no claims to cite); entity groundedness measures factual alignment.",
        "- **Vanilla-RAG** scores without sentence pre-filtering "
        "(pre-filter bug removed in Round 2).",
        "- **Full Pipeline** uses deterministic `Claim` objects — "
        "verified structurally.",
        roc_note,
        "- **95% CI** columns are percentile bootstrap confidence intervals "
        "(2000 resamples, seed=42) — see `bootstrap_ci()` in `src/eval/metrics.py`. "
        "They quantify sampling uncertainty at this cohort size; point estimates "
        "alone should not be read as exact.",
        "",
        "> Numbers generated automatically by `src/eval/reporting.py`.",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote metrics summary → %s", path)


# ── Case study markdown ───────────────────────────────────────────────────────

def _format_case_study(result: Any, patient_summary: str, G: Any) -> str:
    """Format a full-pipeline BaselineResult as a detailed Markdown case study."""
    lines: list[str] = []

    lines += [
        f"# Case Study: `{result.patient_id}`",
        "",
        "## Patient Summary",
        f"> {patient_summary}",
        "",
        "## Generated Explanation",
    ]

    valid_ids = {c.claim_id for c in result.claims}
    for i, sentence in enumerate(result.explanation.sentences, 1):
        all_valid = bool(sentence.claim_ids) and all(
            cid in valid_ids for cid in sentence.claim_ids
        )
        status = "✅" if all_valid else "❌"
        lines.append(f"**[{i}]** {sentence.text} {status}")
        if sentence.claim_ids:
            lines.append(f"  *Cites: {', '.join(sentence.claim_ids)}*")
        else:
            lines.append("  *Uncited*")
        lines.append("")

    lines += [
        "## Verification Metrics",
        f"- **Groundedness Score**: {result.groundedness_score:.3f}",
        f"- **Hallucination Rate**: {result.hallucination_rate:.3f}",
        f"- **Aggregate Confidence**: {result.confidence.upper()}",
        f"- **Coverage**: {result.coverage:.3f}",
        "",
        "## Evidence Trail",
    ]

    cited_ids: set[str] = set()
    for s in result.explanation.sentences:
        cited_ids.update(s.claim_ids)

    claims_by_id = {c.claim_id: c for c in result.claims}
    if not cited_ids:
        lines.append("*No valid evidence was cited.*")
    else:
        for cid in sorted(cited_ids):
            if cid not in claims_by_id:
                continue
            c = claims_by_id[cid]
            lines += [
                f"### Claim `{cid}`",
                f"**Gloss**: {c.gloss}",
                f"- **Subject**: `{c.subject}`",
                f"- **Relation**: `{c.relation}`",
                f"- **Object**: `{c.object}`",
                f"- **Source type**: {c.source_type}",
                f"- **Source ID**: {c.source_id}",
                f"- **Evidence strength**: {c.evidence_strength}",
                "",
            ]

    return "\n".join(lines)


def write_case_studies(
    run_dir: Path,
    full_pipeline_results: list,    # list[BaselineResult], condition=full_pipeline
    G: Any,
    max_cases: int = 5,
) -> None:
    """
    Write 3–5 case-study Markdown files for atypical/ambiguous patients.

    Selection priority:
      1. Patients with group="Converted" (atypical progression)
      2. Patients with CDR > 0 but MMSE >= 24 (ambiguous)
      3. First N patients as fallback
    """
    from src.retrieval.path_retrieval import build_query  # noqa: PLC0415

    case_dir = run_dir / "case_studies"
    case_dir.mkdir(parents=True, exist_ok=True)

    def _score(r: Any) -> int:
        """Priority score for case selection (higher = more interesting)."""
        node_attrs = G.nodes.get(r.patient_id, {})
        grp = str(node_attrs.get("group", "")).lower()
        mmse = node_attrs.get("mmse")
        cdr  = node_attrs.get("cdr")
        if grp == "converted":
            return 3
        if mmse is not None and cdr is not None:
            try:
                if float(cdr) > 0 and float(mmse) >= 24:
                    return 2
            except (TypeError, ValueError):
                pass
        return 1

    sorted_results = sorted(full_pipeline_results, key=_score, reverse=True)
    selected = sorted_results[:max_cases]

    for i, result in enumerate(selected, 1):
        pid = result.patient_id
        try:
            summary = build_query(G, pid)
        except Exception:
            summary = f"Patient {pid}"

        md = _format_case_study(result, summary, G)
        safe_pid = pid.replace(":", "_").replace("/", "_")
        filepath = case_dir / f"case_{safe_pid}_{i}.md"
        filepath.write_text(md, encoding="utf-8")
        log.info("Wrote case study → %s", filepath)


# ── Master artifact writer ────────────────────────────────────────────────────

def write_run_artifacts(
    run_dir: Path | str,
    results_by_cond: dict[str, list],   # condition → list[BaselineResult]
    tables: list,                        # list[MetricsTable]
    patient_labels: dict[str, int],      # patient_id → 0|1
    G: Any,                              # nx.MultiDiGraph (anchored)
    case_patient_ids: list[str] | None = None,  # IDs to use for evidence trail
) -> None:
    """
    Write the complete §10.2 output folder for one experiment run.

    Parameters
    ----------
    run_dir         : target directory (e.g. results/run_20250721_143000/)
    results_by_cond : dict mapping condition name → list[BaselineResult]
    tables          : list of MetricsTable (one per condition run)
    patient_labels  : patient_id → binary diagnosis label (1=Demented)
    G               : the anchored MultiDiGraph (for the evidence trail diagram)
    case_patient_ids: optional override list of patient IDs for evidence trail
    """
    from src.eval.figures import (           # noqa: PLC0415
        plot_hallucination_bar,
        plot_roc_curve,
        plot_evidence_trail,
    )

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. metrics.csv
    write_metrics_csv(run_dir, results_by_cond)

    # 2. metrics_summary.md
    write_metrics_summary(run_dir, tables)

    # 3. Hallucination bar chart
    if tables:
        plot_hallucination_bar(
            tables,
            fig_dir / "hallucination_by_condition.png",
        )

    # 4. ROC curve
    plot_roc_curve(
        results_by_cond,
        patient_labels,
        fig_dir / "diagnostic_roc.png",
    )

    # 5. Evidence trail diagram — pick one representative patient
    _pick_trail_patient(results_by_cond, case_patient_ids, G, fig_dir)

    # 6. Case studies (uses full_pipeline results if available)
    fp_results = results_by_cond.get("full_pipeline", [])
    if not fp_results:
        # Fall back to whichever condition has results
        for cond_results in results_by_cond.values():
            if cond_results:
                fp_results = cond_results
                break
    if fp_results:
        write_case_studies(run_dir, fp_results, G)

    log.info("All artifacts written to %s", run_dir)


def _pick_trail_patient(
    results_by_cond: dict[str, list],
    case_patient_ids: list[str] | None,
    G: Any,
    fig_dir: Path,
) -> None:
    """Choose one patient and draw their evidence trail diagram."""
    from src.eval.figures import plot_evidence_trail   # noqa: PLC0415

    # Prefer an explicitly requested ID
    fp_results = results_by_cond.get("full_pipeline", [])
    if not fp_results:
        for v in results_by_cond.values():
            if v:
                fp_results = v
                break

    if not fp_results:
        log.warning("No results available for evidence trail diagram.")
        return

    # Pick first from the hint list, or first full_pipeline result
    target_result = fp_results[0]
    if case_patient_ids:
        for r in fp_results:
            if r.patient_id in case_patient_ids:
                target_result = r
                break

    pid = target_result.patient_id
    claims = target_result.claims
    safe_pid = pid.replace(":", "_").replace("/", "_")

    plot_evidence_trail(
        G, pid, claims,
        fig_dir / f"evidence_trail_{safe_pid}.png",
    )
