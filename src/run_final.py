"""
src/run_final.py
─────────────────────────────────────────────────────────────────────────────
Canonical, reproducible final-evaluation entrypoint (§10, §12 of
docs/PROJECT_CONTEXT.md).

Runs the full three-condition baseline ladder (llm_only, vanilla_rag,
full_pipeline) across --n-patients patients from --dataset, under both
label-visible (strict=False) and label-withheld (strict=True) modes, and
writes ONE consolidated results/final/ folder. This is the single source of
truth that README.md, docs/RESEARCH_PROPOSAL_UPDATED.docx, and
docs/VERIFICATION_REPORT.md all reference — every number quoted elsewhere in
this repo should trace back to this run's metrics.csv / metrics_summary.md.

Deterministic by construction: temperature=0 LLM calls plus deterministic
retrieval/anchoring mean re-running this command reproduces metrics.csv
exactly (see the Verification section of docs/VERIFICATION_REPORT.md).

Usage
─────
    python -m src.run_final
    python -m src.run_final --n-patients 50 --dataset alzheimer
    python -m src.run_final --n-patients 5 --output-dir results/run_smoke_test
"""

from __future__ import annotations

import argparse
import csv
import logging
import pickle
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("run_final")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"

CONDITIONS = ["llm_only", "vanilla_rag", "full_pipeline"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Canonical final evaluation run — the AD Evidence Trail "
        "baseline ladder across N patients, both label-visible and "
        "label-withheld (strict) modes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--n-patients", type=int, default=50, metavar="N",
        help="Number of patients to evaluate (this is what defines the "
        "cohort size quoted everywhere as 'n=...').",
    )
    p.add_argument(
        "--dataset", default="alzheimer",
        choices=["alzheimer", "oasis_cross", "oasis_long"],
        help="Patient dataset to draw the cohort from.",
    )
    p.add_argument(
        "--graph", default=str(DEFAULT_GRAPH), metavar="PATH",
        help="Path to the anchored graph pickle.",
    )
    p.add_argument(
        "--model", default="medgemma:4b",
        help="Ollama model name for LLM composition.",
    )
    p.add_argument(
        "--output-dir", default="results/final", metavar="DIR",
        help="Directory to write the consolidated results into.",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Resume from an existing .checkpoint.pkl in --output-dir instead "
        "of starting fresh. Use this to recover from a crash partway through "
        "a long run without re-paying for already-completed LLM calls. "
        "Omit this flag for a from-scratch reproducible run (the default, "
        "and what README.md documents).",
    )
    return p.parse_args(argv)


def _checkpoint_path(output_dir: Path) -> Path:
    return output_dir / ".checkpoint.pkl"


def _save_checkpoint(output_dir: Path, results_store: dict) -> None:
    """Atomically persist progress so a crash doesn't lose completed patients."""
    ckpt = _checkpoint_path(output_dir)
    tmp = ckpt.with_suffix(".tmp")
    # Convert to a plain (picklable) dict — no defaultdict/lambda.
    plain = {pid: {cond: dict(modes) for cond, modes in conds.items()}
             for pid, conds in results_store.items()}
    with open(tmp, "wb") as f:
        pickle.dump(plain, f)
    tmp.replace(ckpt)


def _load_checkpoint(output_dir: Path) -> dict:
    ckpt = _checkpoint_path(output_dir)
    if not ckpt.exists():
        return {}
    with open(ckpt, "rb") as f:
        return pickle.load(f)


def _patient_is_complete(entry: dict) -> bool:
    return (
        set(entry.keys()) == set(CONDITIONS)
        and all(set(modes.keys()) == {False, True} for modes in entry.values())
    )


def _fmt(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "N/A"


def _summary_table_block(title: str, tables: dict) -> list[str]:
    """Render one mode's (visible or strict) per-condition table as markdown."""
    cond_display = {
        "llm_only":      "**LLM-only**",
        "vanilla_rag":   "**Vanilla-RAG**",
        "full_pipeline": "**Full Pipeline**",
    }
    lines = [
        f"### {title}",
        "",
        "| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | "
        "Hallucination | Coverage | No-Evidence | AUROC (LLM) | 95% CI | "
        "AUROC (det) | Sensitivity | Specificity |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for cond in CONDITIONS:
        t = tables[cond]
        lines.append(
            f"| {cond_display[cond]} | {t.n_patients} "
            f"| {_fmt(t.mean_groundedness)} "
            f"| {_fmt_ci(t.groundedness_ci)} "
            f"| {_fmt(t.mean_semantic_groundedness)} "
            f"| {_fmt(t.mean_hallucination_rate)} "
            f"| {_fmt(t.mean_coverage)} "
            f"| {_fmt(t.mean_no_evidence_rate)} "
            f"| {_fmt(t.auroc)} "
            f"| {_fmt_ci(t.auroc_ci)} "
            f"| {_fmt(t.auroc_deterministic)} "
            f"| {_fmt(t.sensitivity)} "
            f"| {_fmt(t.specificity)} |"
        )
    lines.append("")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.data.patient_io import load_dataset, label_for
    from src.graph.patient_anchor import anchor_all_records
    from src.graph.load_primekg import load_saved_graph
    from src.eval.baselines import run_llm_only, run_vanilla_rag, run_full_pipeline
    from src.eval.metrics import compute_metrics_table
    from src.eval.reporting import write_case_studies
    from src.eval.figures import (
        plot_groundedness_comparison,
        plot_auroc_leakage,
        plot_roc_curve,
        plot_evidence_trail,
    )

    output_dir = Path(args.output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading graph from %s...", args.graph)
    G = load_saved_graph(args.graph)
    log.info("Graph loaded: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())

    log.info("Loading %d patient(s) from dataset '%s'...", args.n_patients, args.dataset)
    records = load_dataset(args.dataset, max_records=args.n_patients)

    log.info("Anchoring patients...")
    anchor_results = anchor_all_records(G, records)

    patient_labels: dict[str, int] = {}
    record_by_id = {r.patient_id: r for r in records}
    for ar in anchor_results:
        rec = record_by_id.get(ar.patient_id)
        if rec is not None:
            patient_labels[ar.node_id] = label_for(rec)

    all_patients = sorted(patient_labels.keys())
    log.info("Selected %d patients for evaluation (n-patients=%d requested).",
             len(all_patients), args.n_patients)

    run_fns = {
        "llm_only":      run_llm_only,
        "vanilla_rag":   run_vanilla_rag,
        "full_pipeline": run_full_pipeline,
    }

    # results_store[patient_id][condition][strict_mode] = BaselineResult
    results_store: dict = defaultdict(lambda: defaultdict(dict))

    if args.resume:
        loaded = _load_checkpoint(output_dir)
        n_complete = sum(1 for pid, e in loaded.items() if _patient_is_complete(e))
        log.info("Resuming from checkpoint: %d/%d patients already complete.",
                  n_complete, len(all_patients))
        for pid, conds in loaded.items():
            for cond, modes in conds.items():
                for mode, res in modes.items():
                    results_store[pid][cond][mode] = res
    else:
        # Fresh run: an old checkpoint from a previous crash must not silently
        # mix into this run's results.
        ckpt = _checkpoint_path(output_dir)
        if ckpt.exists():
            ckpt.unlink()

    for i, pid in enumerate(all_patients, 1):
        if pid in results_store and _patient_is_complete(results_store[pid]):
            log.info("=== Patient %d/%d: %s (skipped, already in checkpoint) ===",
                      i, len(all_patients), pid)
            continue
        log.info("=== Patient %d/%d: %s ===", i, len(all_patients), pid)
        for cond in CONDITIONS:
            for strict_mode in (False, True):
                res = run_fns[cond](G, pid, model=args.model, strict=strict_mode)
                results_store[pid][cond][strict_mode] = res
        _save_checkpoint(output_dir, results_store)
        log.info("Completed %d/%d patients. Checkpoint saved.", i, len(all_patients))

    # ── 1. metrics.csv — one row per (patient, condition), both modes ────────
    csv_path = output_dir / "metrics.csv"
    fieldnames = [
        "patient_id", "condition",
        "groundedness_score_visible", "semantic_groundedness_visible",
        "hallucination_rate_visible", "coverage_visible",
        "groundedness_score_strict", "semantic_groundedness_strict",
        "hallucination_rate_strict", "coverage_strict",
        "no_evidence_rate",
        "predicted_diagnosis_visible", "predicted_risk_score_visible",
        "predicted_diagnosis_strict", "predicted_risk_score_strict",
        "deterministic_risk_score",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pid in all_patients:
            for cond in CONDITIONS:
                rv = results_store[pid][cond][False]
                rs = results_store[pid][cond][True]
                writer.writerow({
                    "patient_id": pid,
                    "condition": cond,
                    "groundedness_score_visible":   _fmt(rv.groundedness_score),
                    "semantic_groundedness_visible": _fmt(rv.semantic_groundedness),
                    "hallucination_rate_visible":    _fmt(rv.hallucination_rate),
                    "coverage_visible":              _fmt(rv.coverage),
                    "groundedness_score_strict":     _fmt(rs.groundedness_score),
                    "semantic_groundedness_strict":  _fmt(rs.semantic_groundedness),
                    "hallucination_rate_strict":     _fmt(rs.hallucination_rate),
                    "coverage_strict":               _fmt(rs.coverage),
                    "no_evidence_rate": 1 if rv.n_candidate_claims == 0 else 0,
                    "predicted_diagnosis_visible": rv.predicted_diagnosis,
                    "predicted_risk_score_visible": rv.predicted_risk_score,
                    "predicted_diagnosis_strict": rs.predicted_diagnosis,
                    "predicted_risk_score_strict": rs.predicted_risk_score,
                    # deterministic score depends only on patient MMSE/nWBV,
                    # so it is identical in visible and strict modes.
                    "deterministic_risk_score": rv.deterministic_risk_score,
                })
    log.info("Wrote %s", csv_path)

    # ── 2. Aggregate metrics tables, both modes ──────────────────────────────
    metrics_vis, metrics_str = {}, {}
    results_by_cond_vis: dict[str, list] = {}
    for cond in CONDITIONS:
        list_vis = [results_store[pid][cond][False] for pid in all_patients]
        list_str = [results_store[pid][cond][True] for pid in all_patients]
        metrics_vis[cond] = compute_metrics_table(list_vis, patient_labels)
        metrics_str[cond] = compute_metrics_table(list_str, patient_labels)
        results_by_cond_vis[cond] = list_vis

    # ── 3. metrics_summary.md ────────────────────────────────────────────────
    md_path = output_dir / "metrics_summary.md"
    lines = [
        "# Final Evaluated Metrics Summary",
        "",
        f"Cohort: **n={len(all_patients)}** patients, dataset=`{args.dataset}`, "
        f"model=`{args.model}`. Every condition is evaluated under both a "
        "label-visible prompt (CDR/Group fields shown) and a label-withheld "
        "'strict' prompt (CDR/Group withheld) — see §7.4 / §10.2 of the "
        "research report for why this split matters.",
        "",
        "95% CI columns are percentile bootstrap confidence intervals "
        "(2000 resamples, seed=42; see `bootstrap_ci()` in "
        "`src/eval/metrics.py`) and should be read alongside the point "
        "estimate, not in place of it.",
        "",
    ]
    lines += _summary_table_block("Label-Visible Mode", metrics_vis)
    lines += _summary_table_block("Label-Withheld Mode (Strict)", metrics_str)
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", md_path)

    # ── 4. Figures ────────────────────────────────────────────────────────────
    plot_groundedness_comparison(
        list(metrics_vis.values()), fig_dir / "groundedness_comparison.png",
    )
    plot_auroc_leakage(
        list(metrics_vis.values()), list(metrics_str.values()),
        fig_dir / "auroc_leakage.png",
    )
    plot_roc_curve(
        results_by_cond_vis, patient_labels, fig_dir / "diagnostic_roc.png",
    )

    # Evidence-trail diagram: prefer a full_pipeline patient whose claims are
    # actually AD-relevant (not just non-empty) so the flagship figure shows
    # a meaningful trail rather than an arbitrary, possibly off-topic path —
    # PrimeKG's vocabulary mismatch (see Limitations) means "first patient
    # with any claims" can otherwise land on an unrelated phenotype link.
    _AD_TERMS = (
        "alzheimer", "dementia", "cognitive impair", "amyloid", "tau ",
        "neurodegener", "presenilin", "apolipoprotein",
    )
    fp_results = results_by_cond_vis.get("full_pipeline", [])

    def _is_ad_relevant(r) -> bool:
        return any(
            any(t in c.gloss.lower() for t in _AD_TERMS) for c in r.claims
        )

    ad_relevant = [r for r in fp_results if r.claims and _is_ad_relevant(r)]
    trail_result = max(ad_relevant, key=lambda r: len(r.claims), default=None)
    if trail_result is None:
        trail_result = next((r for r in fp_results if r.n_candidate_claims > 0), None)
    trail_result = trail_result or (fp_results[0] if fp_results else None)
    if trail_result is not None:
        safe_pid = trail_result.patient_id.replace(":", "_").replace("/", "_")
        plot_evidence_trail(
            G, trail_result.patient_id, trail_result.claims,
            fig_dir / f"evidence_trail_{safe_pid}.png",
        )

    # ── 5. Case studies (label-visible, full_pipeline) ───────────────────────
    if fp_results:
        write_case_studies(output_dir, fp_results, G)

    # Run completed successfully end-to-end — the checkpoint has served its
    # purpose (crash recovery) and is not itself a result artifact.
    ckpt = _checkpoint_path(output_dir)
    if ckpt.exists():
        ckpt.unlink()

    log.info("Done. All artifacts written to %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
