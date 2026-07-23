"""
src/main.py
─────────────────────────────────────────────────────────────────────────────
Milestone 8 — Single flexible CLI entrypoint (§10.1).

Runs the full AD Evidence Trail pipeline end-to-end for one or all patients
across one or all baseline conditions, then writes the complete §10.2 output
folder.  No interactive prompts — designed for scripting and batch runs.

Usage
─────
    python -m src.main \\
        --dataset    alzheimer|oasis_cross|oasis_long \\
        --patient-id <id or "all">                   \\
        --condition  full|llm_only|vanilla_rag|all   \\
        --hop-limit  4                               \\
        --output-dir results/run_<name>              \\
        [--max-patients N]                           \\
        [--model medgemma:4b]

Examples
────────
Single patient, full pipeline:
    python -m src.main --dataset alzheimer --patient-id row_0000 --condition full

Full dataset, all conditions (§12 acceptance check):
    python -m src.main --dataset alzheimer --patient-id all --condition all \\
        --output-dir results/run_alzheimer_full

CPU-budget run (first 5 patients):
    python -m src.main --dataset alzheimer --patient-id all --condition all \\
        --max-patients 5 --output-dir results/run_quick

Exit codes
──────────
0   success
1   graph or data not found
2   Ollama unavailable
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("main")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"


# ── Argument parsing ──────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AD Evidence Trail — flexible evaluation CLI (§10.1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        choices=["alzheimer", "oasis_cross", "oasis_long"],
        default="alzheimer",
        help="Patient dataset to use.",
    )
    p.add_argument(
        "--patient-id",
        default="all",
        metavar="ID_OR_ALL",
        help="Patient ID to run (e.g. 'row_0000'), or 'all' for the full dataset.",
    )
    p.add_argument(
        "--condition",
        choices=["full", "llm_only", "vanilla_rag", "all"],
        default="full",
        help="Baseline condition(s) to run.",
    )
    p.add_argument(
        "--hop-limit",
        type=int,
        default=4,
        metavar="N",
        help="Maximum hop distance for graph path retrieval.",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory to write artifacts. "
            "Defaults to results/run_<dataset>_<timestamp>."
        ),
    )
    p.add_argument(
        "--max-patients",
        type=int,
        default=10,
        metavar="N",
        help="Cap on number of patients to process (CPU budget). 0 = no cap.",
    )
    p.add_argument(
        "--graph",
        default=str(DEFAULT_GRAPH),
        metavar="PATH",
        help="Path to the anchored graph pickle (ad_subgraph_anchored.gpickle).",
    )
    p.add_argument(
        "--model",
        default="medgemma:4b",
        help="Ollama model name for LLM composition.",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=10,
        metavar="N",
        help="Number of top-ranked paths to retrieve per patient.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Withhold label-defining fields (Group, CDR) from prompts",
    )
    return p.parse_args(argv)


# ── Condition normalisation ───────────────────────────────────────────────────

_COND_MAP = {
    "full":        "full_pipeline",
    "full_pipeline": "full_pipeline",
    "llm_only":    "llm_only",
    "vanilla_rag": "vanilla_rag",
    "all":         "all",
}


# ── Core runner ───────────────────────────────────────────────────────────────

def run(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # ── Resolve output directory ──────────────────────────────────────────────
    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = REPO_ROOT / "results" / f"run_{args.dataset}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", run_dir)

    # ── Conditions to run ─────────────────────────────────────────────────────
    cond_key = _COND_MAP.get(args.condition, "full_pipeline")
    if cond_key == "all":
        conditions = ["llm_only", "vanilla_rag", "full_pipeline"]
    else:
        conditions = [cond_key]

    # ── Load graph ────────────────────────────────────────────────────────────
    from src.graph.load_primekg import load_saved_graph                # noqa: PLC0415

    graph_path = Path(args.graph)
    if not graph_path.exists():
        log.error("Graph not found: %s\nRun setup.sh then patient_anchor.py first.", graph_path)
        return 1
    log.info("Loading graph from %s…", graph_path)
    G = load_saved_graph(graph_path)
    log.info("Graph loaded: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())

    # ── Load patient dataset ──────────────────────────────────────────────────
    from src.data.patient_io import load_dataset, label_for            # noqa: PLC0415

    max_rec = args.max_patients if args.max_patients > 0 else None
    log.info("Loading dataset '%s' (max_patients=%s)…", args.dataset, max_rec or "all")
    try:
        records = load_dataset(args.dataset, max_records=max_rec)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    # Filter to a single patient if --patient-id is not "all"
    if args.patient_id.lower() != "all":
        records = [r for r in records if r.patient_id == args.patient_id]
        if not records:
            log.error(
                "Patient ID '%s' not found in dataset '%s'.",
                args.patient_id, args.dataset,
            )
            return 1
        log.info("Running single-patient mode: %s", args.patient_id)
    else:
        log.info("Running %d patient(s) from dataset '%s'.", len(records), args.dataset)

    # ── Anchor patients ───────────────────────────────────────────────────────
    from src.graph.patient_anchor import anchor_all_records            # noqa: PLC0415

    anchor_results = anchor_all_records(G, records)

    # Build ground-truth label map for AUROC / sensitivity / specificity
    patient_labels: dict[str, int] = {}
    record_by_id = {r.patient_id: r for r in records}
    for ar in anchor_results:
        pid_raw = ar.patient_id          # e.g. "row_0000"
        node_id = ar.node_id             # e.g. "patient:row_0000"
        rec = record_by_id.get(pid_raw)
        if rec is not None:
            patient_labels[node_id] = label_for(rec)

    # ── Run baseline conditions ───────────────────────────────────────────────
    from src.eval.baselines import (                                   # noqa: PLC0415
        run_llm_only, run_vanilla_rag, run_full_pipeline,
        OllamaUnavailableError,
    )
    from src.eval.metrics import compute_metrics_table                 # noqa: PLC0415

    run_fns = {
        "llm_only":      lambda G, pid: run_llm_only(
                             G, pid, model=args.model,
                             hop=args.hop_limit, top_n=args.top_n, strict=args.strict,
                         ),
        "vanilla_rag":   lambda G, pid: run_vanilla_rag(
                             G, pid, model=args.model,
                             hop=args.hop_limit, top_n=args.top_n, strict=args.strict,
                         ),
        "full_pipeline": lambda G, pid: run_full_pipeline(
                             G, pid, model=args.model,
                             hop=args.hop_limit, top_n=args.top_n, strict=args.strict,
                         ),
    }

    results_by_cond: dict[str, list] = {c: [] for c in conditions}
    tables: list = []

    for cond in conditions:
        log.info("=== Running condition: %s ===", cond)
        fn = run_fns[cond]

        for ar in anchor_results:
            node_id = ar.node_id          # e.g. "patient:row_0000"
            try:
                res = fn(G, node_id)
                results_by_cond[cond].append(res)
                log.info(
                    "[%s] %s: g=%.3f h=%.3f conf=%s",
                    cond, node_id,
                    res.groundedness_score,
                    res.hallucination_rate,
                    res.confidence,
                )
            except OllamaUnavailableError as exc:
                log.error("Ollama unavailable: %s", exc)
                return 2
            except KeyError as exc:
                log.warning("Patient not in graph (%s): %s", node_id, exc)
            except Exception as exc:
                log.warning("Skipping %s due to error: %s", node_id, exc)

        if results_by_cond[cond]:
            table = compute_metrics_table(results_by_cond[cond], patient_labels)
            tables.append(table)
            _print_table_summary(table)

    # ── Write all artifacts ───────────────────────────────────────────────────
    from src.eval.reporting import write_run_artifacts                  # noqa: PLC0415

    write_run_artifacts(
        run_dir=run_dir,
        results_by_cond=results_by_cond,
        tables=tables,
        patient_labels=patient_labels,
        G=G,
    )

    log.info("Done. Results written to %s", run_dir)
    return 0


# ── Pretty summary ────────────────────────────────────────────────────────────

def _print_table_summary(table) -> None:
    def _f(v):
        return f"{v:.4f}" if v is not None else "N/A"

    sep = "=" * 56
    print(f"\n{sep}")
    print(f"  Condition : {table.condition}")
    print(f"  Patients  : {table.n_patients}")
    print(sep)
    print(f"  Groundedness       : {_f(table.mean_groundedness)}")
    print(f"  Hallucination rate : {_f(table.mean_hallucination_rate)}")
    print(f"  No-evidence rate   : {_f(table.mean_no_evidence_rate)}")
    print(f"  Coverage           : {_f(table.mean_coverage)}")
    print(f"  AUROC              : {_f(table.auroc)}")
    print(f"  Sensitivity        : {_f(table.sensitivity)}")
    print(f"  Specificity        : {_f(table.specificity)}")
    print(sep)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
