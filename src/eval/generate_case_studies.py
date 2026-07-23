"""
src/eval/generate_case_studies.py
─────────────────────────────────────────────────────────────────────────────
Milestone 7 — Case Studies Generator (§10).

Selects interesting patients (e.g., Converted status) from the dataset,
runs the full pipeline on them, and writes a detailed Markdown report
showing the explanation, metrics, and the full end-to-end evidence trail
for every cited claim.

Runnable as a script:
    python -m src.eval.generate_case_studies
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import networkx as nx

from src.eval.baselines import run_full_pipeline, BaselineResult
from src.retrieval.path_retrieval import build_query

log = logging.getLogger("generate_case_studies")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"
DEFAULT_PATIENTS = REPO_ROOT / "data" / "patients" / "alzheimer_synthetic.csv"
RESULTS_DIR = REPO_ROOT / "results"

def format_case_study(result: BaselineResult, patient_summary: str) -> str:
    """Format a BaselineResult as a detailed Markdown case study."""
    lines = []
    lines.append(f"# Case Study: {result.patient_id}")
    lines.append("")
    lines.append("## Patient Summary")
    lines.append(f"> {patient_summary}")
    lines.append("")
    
    lines.append("## Generated Explanation")
    for i, sentence in enumerate(result.explanation.sentences, 1):
        status = "✅" if (sentence.claim_ids and all(cid in [c.claim_id for c in result.claims] for cid in sentence.claim_ids)) else "❌"
        lines.append(f"**[{i}]** {sentence.text} {status}")
        if sentence.claim_ids:
            lines.append(f"  *Cites: {', '.join(sentence.claim_ids)}*")
        else:
            lines.append("  *Uncited*")
        lines.append("")

    lines.append("## Verification Metrics")
    lines.append(f"- **Groundedness Score**: {result.groundedness_score:.3f}")
    lines.append(f"- **Hallucination Rate**: {result.hallucination_rate:.3f}")
    lines.append(f"- **Aggregate Confidence**: {result.confidence.upper()}")
    lines.append(f"- **Coverage**: {result.coverage:.3f}")
    lines.append("")

    lines.append("## Evidence Trail")
    
    # Collect all valid claims that were cited
    cited_ids = set()
    for sentence in result.explanation.sentences:
        cited_ids.update(sentence.claim_ids)
        
    claims_by_id = {c.claim_id: c for c in result.claims}
    
    for cid in sorted(cited_ids):
        if cid in claims_by_id:
            c = claims_by_id[cid]
            lines.append(f"### Claim {cid}")
            lines.append(f"**Gloss**: {c.gloss}")
            lines.append(f"- **Subject**: {c.subject}")
            lines.append(f"- **Relation**: {c.relation}")
            lines.append(f"- **Object**: {c.object}")
            lines.append(f"- **Source**: {c.source_type} ({c.source_id})")
            lines.append(f"- **Strength**: {c.evidence_strength}")
            lines.append("")
            
    if not cited_ids:
        lines.append("*No valid evidence was cited.*")
        lines.append("")
        
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate qualitative case studies.")
    p.add_argument("--graph", default=str(DEFAULT_GRAPH))
    p.add_argument("--patients", default=str(DEFAULT_PATIENTS))
    p.add_argument("--model", default="medgemma:4b")
    p.add_argument("--outdir", default=str(RESULTS_DIR))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph          # noqa: PLC0415
    from src.graph.patient_anchor import anchor_all_patients     # noqa: PLC0415
    import pandas as pd                                          # noqa: PLC0415
    
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        G = load_saved_graph(args.graph)
        df = pd.read_csv(args.patients)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    # Find a few interesting cases: e.g. "Converted" patients or first few
    df_interesting = df[df["Group"] == "Converted"].head(3)
    if df_interesting.empty:
        df_interesting = df.head(3)

    anchor_results = anchor_all_patients(G, df_interesting)
    
    for ar in anchor_results:
        pid = ar.patient_node_id
        log.info(f"Generating case study for {pid}...")
        
        patient_summary = build_query(G, pid)
        try:
            result = run_full_pipeline(G, pid, model=args.model)
            md_content = format_case_study(result, patient_summary)
            
            # Write to results/
            filename = pid.replace(":", "_") + "_case_study.md"
            filepath = outdir / filename
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(md_content)
                
            log.info(f"Wrote case study to {filepath}")
        except Exception as exc:
            log.error(f"Failed to generate case study for {pid}: {exc}")

    return 0

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
