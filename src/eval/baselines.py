"""
src/eval/baselines.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 — Three-condition baseline ladder (§9).

Implements the three evaluation conditions so their outputs are directly
comparable via the metrics module:

  1. LLM-only    — medgemma:4b answers from raw patient attributes alone.
                   No graph, no claims.  groundedness_score = 0.0 by
                   construction (no valid claim_ids to cite).

  2. Vanilla-RAG — Retrieve KG paths, convert to numbered pseudo-claims
                   (ID = "P0001", "P0002", …), feed as context.  The LLM
                   can cite path IDs; verification checks those IDs.

  3. Full pipeline — Re-uses M1–M5 end-to-end (graph → claims →
                     composition → verification).

All three return a `BaselineResult` dataclass so `compute_metrics_table`
can aggregate across patients for the same condition.

Public API
──────────
BaselineResult                              — dataclass
run_llm_only(G, patient_id, model)          -> BaselineResult
run_vanilla_rag(G, patient_id, model)       -> BaselineResult
run_full_pipeline(G, patient_id, model)     -> BaselineResult
run_all_conditions(G, patient_id, model)    -> dict[str, BaselineResult]
results_to_rows(results)                    -> list[dict]   (for CSV/reporting)
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from src.composition.compose_explanation import (
    Explanation,
    ExplanationSentence,
    OllamaUnavailableError,
    _RISK_SCORING_GUIDANCE,
    _call_ollama,
    _parse_response,
    build_prompt,
    compose_explanation,
)
from src.verification.verify_claims import (
    VerifiedExplanation,
    aggregate_confidence,
    verify_claims,
    entity_grounded_score,
)
from src.eval.metrics import (
    coverage,
    deterministic_risk_score,
    groundedness_score,
    hallucination_rate,
)

log = logging.getLogger("baselines")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"
DEFAULT_MODEL = "medgemma:4b"


def _patient_deterministic_risk(G: nx.MultiDiGraph, patient_id: str) -> float:
    """
    Read a patient node's stored MMSE/nWBV attributes and return the
    deterministic risk score (metrics.deterministic_risk_score). Returns the
    neutral 0.5 if the node or its attributes are missing.
    """
    node = G.nodes.get(patient_id, {})

    def _num(key: str) -> float | None:
        val = node.get(key)
        if val is None or val == "":
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    return deterministic_risk_score(_num("mmse"), _num("nwbv"))

# ── LLM-only prompt template ──────────────────────────────────────────────────
_LLM_ONLY_PROMPT = """\
You are a clinical AI assistant. Based ONLY on the following patient's \
clinical data, describe their Alzheimer's disease risk in 2-3 sentences.

Patient: {patient_summary}

{risk_scoring_guidance}

Respond with this exact JSON schema (claim_ids must be empty lists — \
there are no source documents to cite):
{{
  "sentences": [
    {{"text": "<one factual sentence>", "claim_ids": []}},
    {{"text": "<another sentence>",    "claim_ids": []}}
  ],
  "diagnosis": "<positive or negative>",
  "risk_score": <computed float 0.0-1.0>
}}

Do not add any text outside the JSON.\
"""

# ── Vanilla-RAG prompt template ───────────────────────────────────────────────
_VANILLA_RAG_PROMPT = """\
You are a clinical AI assistant. Using the retrieved evidence below, \
describe this Alzheimer's disease patient's condition in 2-3 sentences.

Patient: {patient_summary}

Retrieved evidence (cite by ID):
{context_block}

{risk_scoring_guidance}

Respond with this exact JSON schema:
{{
  "sentences": [
    {{"text": "<sentence>", "claim_ids": ["P0001"]}},
    {{"text": "<sentence>", "claim_ids": ["P0002", "P0003"]}}
  ],
  "diagnosis": "<positive or negative>",
  "risk_score": <computed float 0.0-1.0>
}}

Rules:
- "claim_ids": must reference IDs from the list above (P0001, P0002, …).
- Each "claim_ids" list must be non-empty.
- "diagnosis": strictly "positive" or "negative".
- "risk_score": float between 0.0 and 1.0, computed per the scoring guidance above.
- Do not add text outside the JSON.\
"""


# ── Data structure ────────────────────────────────────────────────────────────

@dataclass
class BaselineResult:
    """
    Full evaluation result for one patient under one baseline condition.

    All metric fields are pre-computed for convenience; they exactly mirror
    what `metrics.py` would compute from `verified` and `claims`.

    Metric notes
    ------------
    groundedness_score    : citation-based score (requires claim_ids in output).
                            For llm_only this is structurally 0.0 by design.
    semantic_groundedness : entity-matching score computed via
                            entity_grounded_score() — condition-agnostic.
                            All three conditions are measured on the same
                            question: "Does the sentence mention KG entities?"
    hallucination_rate    : 1 - groundedness_score (citation-based).
    """
    condition: str                    # "llm_only" | "vanilla_rag" | "full_pipeline"
    patient_id: str
    explanation: Explanation
    verified: VerifiedExplanation
    claims: list                      # list[Claim] — empty for llm_only
    confidence: str                   # "high" | "medium" | "low"
    predicted_diagnosis: str          # "positive" | "negative" | "unknown"
    predicted_risk_score: float       # 0.0 to 1.0
    groundedness_score: float         # citation-based
    hallucination_rate: float         # 1 - groundedness_score
    coverage: float
    n_candidate_claims: int = 0         # size of candidate pool for no-evidence tracking
    semantic_groundedness: float = 0.0  # entity-matching, condition-agnostic
    # Deterministic MMSE/nWBV risk score (metrics.deterministic_risk_score),
    # computed from the patient node's stored attributes. Independent of the
    # LLM's self-reported predicted_risk_score and of the label (CDR/Group).
    deterministic_risk_score: float = 0.5


# ── Condition 1: LLM-only ─────────────────────────────────────────────────────

def run_llm_only(
    G: nx.MultiDiGraph,
    patient_id: str,
    model: str = DEFAULT_MODEL,
    hop: int = 4,
    top_n: int = 10,
    strict: bool = False,
) -> BaselineResult:
    """
    Baseline 1 — LLM-only: answer from raw patient attributes, no KG context.

    Citation groundedness is structurally 0.0 for this condition (the prompt
    mandates empty claim_ids, so verify_claims fails every sentence).

    Semantic groundedness is computed via entity_grounded_score() using the
    same candidate claim pool that full_pipeline would retrieve.  This makes
    the comparison fair: we check whether the LLM happens to say things that
    the KG actually supports, independent of citation format.

    Raises
    ------
    OllamaUnavailableError if Ollama is not reachable.
    """
    from src.retrieval.path_retrieval import build_query, retrieve_paths  # noqa
    from src.claims.build_claims import paths_to_claims                   # noqa

    patient_summary = build_query(G, patient_id, withhold_label_fields=strict)
    prompt = _LLM_ONLY_PROMPT.format(
        patient_summary=patient_summary,
        risk_scoring_guidance=_RISK_SCORING_GUIDANCE,
    )

    # Retrieve candidate claim pool for semantic groundedness check.
    # The LLM does NOT see this context — it is used only for post-hoc
    # entity-matching to measure what fraction of sentences assert things
    # the KG actually supports.
    try:
        ranked = retrieve_paths(G, patient_id, hop=hop, top_n=top_n, strict=strict)
        candidate_claims = paths_to_claims(G, ranked)
    except Exception as exc:
        log.warning(
            "[llm_only] %s: could not build candidate pool for semantic "
            "groundedness (%s) — semantic_groundedness will be 0.0.",
            patient_id, exc,
        )
        candidate_claims = []

    raw = _call_ollama(prompt, model=model)
    sentences, diag, risk = _parse_response(raw)

    # Keep sentences as-is (with empty claim_ids) — don't filter
    explanation = Explanation(
        patient_id=patient_id,
        sentences=sentences,
        predicted_diagnosis=diag,
        predicted_risk_score=risk,
        raw_json=raw,
        prompt_used=prompt,
        model=model,
    )

    # Citation check: verify against empty claims → all sentences fail → 0.0
    verified = verify_claims(explanation, [])
    confidence = aggregate_confidence(verified, [])
    g = groundedness_score(verified)
    h = hallucination_rate(verified)
    cov = coverage(verified, [])

    # Entity-grounded check: condition-agnostic measurement
    sem_g = entity_grounded_score(explanation.sentences, candidate_claims)

    log.info(
        "[llm_only] %s: g=%.3f h=%.3f sem_g=%.3f cov=%.3f conf=%s",
        patient_id, g, h, sem_g, cov, confidence,
    )

    return BaselineResult(
        condition="llm_only",
        patient_id=patient_id,
        explanation=explanation,
        verified=verified,
        claims=[],
        confidence=confidence,
        predicted_diagnosis=diag,
        predicted_risk_score=risk,
        groundedness_score=g,
        hallucination_rate=h,
        coverage=cov,
        n_candidate_claims=len(candidate_claims),
        semantic_groundedness=sem_g,
        deterministic_risk_score=_patient_deterministic_risk(G, patient_id),
    )


# ── Condition 2: Vanilla-RAG ──────────────────────────────────────────────────

def run_vanilla_rag(
    G: nx.MultiDiGraph,
    patient_id: str,
    model: str = DEFAULT_MODEL,
    hop: int = 4,
    top_n: int = 10,
    strict: bool = False,
) -> BaselineResult:
    """
    Baseline 2 — Vanilla-RAG: retrieve paths, skip the Claims layer.

    Paths are converted to numbered pseudo-claims (P0001, P0002, …) whose
    `gloss` is the raw path text.  The LLM is asked to cite these IDs;
    verification checks them against the pseudo-claim set.

    **Fix (Round 2 audit):** Sentences are NO LONGER filtered before
    verify_claims.  All generated sentences are evaluated, exactly as in
    llm_only and full_pipeline.  Pre-filtering was a data leak that
    guaranteed groundedness=1.0 for any sentence that survived the filter.

    Semantic groundedness uses structured candidate_claims (paths_to_claims)
    for entity-matching, same as llm_only and full_pipeline.

    Raises
    ------
    OllamaUnavailableError if Ollama is not reachable.
    """
    from src.retrieval.path_retrieval import retrieve_paths, build_query  # noqa
    from src.claims.build_claims import Claim, paths_to_claims            # noqa

    patient_summary = build_query(G, patient_id, withhold_label_fields=strict)
    ranked = retrieve_paths(G, patient_id, hop=hop, top_n=top_n, strict=strict)

    # Structured candidate claims — used for entity-grounded score across
    # all three conditions on equal footing.
    candidate_claims = paths_to_claims(G, ranked)

    # Build pseudo-claims from path texts (used for citation verification)
    pseudo_claims: list[Claim] = [
        Claim(
            claim_id=f"P{i + 1:04d}",
            subject=str(rp.path_nodes[0]) if rp.path_nodes else "",
            relation="retrieved_context",
            object=str(rp.path_nodes[-1]) if rp.path_nodes else "",
            source_type="literature",
            source_id=f"path_{i}",
            evidence_strength="moderate",
            gloss=rp.path_text,
        )
        for i, rp in enumerate(ranked)
    ]

    # Build context block for the prompt
    if pseudo_claims:
        context_block = "\n".join(
            f"[{c.claim_id}] {c.gloss}" for c in pseudo_claims
        )
    else:
        context_block = "(no paths retrieved)"

    prompt = _VANILLA_RAG_PROMPT.format(
        patient_summary=patient_summary,
        context_block=context_block,
        risk_scoring_guidance=_RISK_SCORING_GUIDANCE,
    )

    raw = _call_ollama(prompt, model=model)
    sentences, diag, risk = _parse_response(raw)

    # FIX (Round 2): Do NOT pre-filter sentences before verify_claims.
    # All generated sentences are passed through — including those that
    # cite invalid or no claim IDs.  verify_claims will fail those sentences
    # as it does for llm_only and full_pipeline.  Pre-filtering was a data
    # leak that forced groundedness=1.0 for the surviving subset.
    explanation = Explanation(
        patient_id=patient_id,
        sentences=sentences,
        predicted_diagnosis=diag,
        predicted_risk_score=risk,
        raw_json=raw,
        prompt_used=prompt,
        model=model,
    )

    # Citation check against pseudo-claims (unfiltered sentences)
    verified = verify_claims(explanation, pseudo_claims)
    confidence = aggregate_confidence(verified, pseudo_claims)
    g = groundedness_score(verified)
    h = hallucination_rate(verified)
    cov = coverage(verified, pseudo_claims)

    # Entity-grounded check using structured candidate claims
    sem_g = entity_grounded_score(explanation.sentences, candidate_claims)

    log.info(
        "[vanilla_rag] %s: g=%.3f h=%.3f sem_g=%.3f cov=%.3f conf=%s",
        patient_id, g, h, sem_g, cov, confidence,
    )

    return BaselineResult(
        condition="vanilla_rag",
        patient_id=patient_id,
        explanation=explanation,
        verified=verified,
        claims=pseudo_claims,
        confidence=confidence,
        predicted_diagnosis=diag,
        predicted_risk_score=risk,
        groundedness_score=g,
        hallucination_rate=h,
        coverage=cov,
        n_candidate_claims=len(candidate_claims),
        semantic_groundedness=sem_g,
        deterministic_risk_score=_patient_deterministic_risk(G, patient_id),
    )


# ── Condition 3: Full pipeline ────────────────────────────────────────────────

def run_full_pipeline(
    G: nx.MultiDiGraph,
    patient_id: str,
    model: str = DEFAULT_MODEL,
    hop: int = 4,
    top_n: int = 10,
    strict: bool = False,
) -> BaselineResult:
    """
    Baseline 3 — Full pipeline: M1–M5 end-to-end.

    graph → retrieval → structured Claims → constrained composition
    → deterministic verification.

    Also computes semantic_groundedness via entity_grounded_score() using
    the same structured claims, so all three conditions share a common
    entity-matching metric.

    Raises
    ------
    OllamaUnavailableError if Ollama is not reachable.
    """
    from src.retrieval.path_retrieval import retrieve_paths, build_query  # noqa
    from src.claims.build_claims import paths_to_claims                   # noqa

    patient_summary = build_query(G, patient_id, withhold_label_fields=strict)
    ranked = retrieve_paths(G, patient_id, hop=hop, top_n=top_n, strict=strict)
    claims = paths_to_claims(G, ranked)

    explanation = compose_explanation(
        claims, patient_id, patient_summary, model=model
    )

    verified = verify_claims(explanation, claims)
    confidence = aggregate_confidence(verified, claims)
    g = groundedness_score(verified)
    h = hallucination_rate(verified)
    cov = coverage(verified, claims)

    # Entity-grounded score — same candidate pool, same metric, all conditions
    sem_g = entity_grounded_score(explanation.sentences, claims)

    log.info(
        "[full_pipeline] %s: g=%.3f h=%.3f sem_g=%.3f cov=%.3f conf=%s",
        patient_id, g, h, sem_g, cov, confidence,
    )

    return BaselineResult(
        condition="full_pipeline",
        patient_id=patient_id,
        explanation=explanation,
        verified=verified,
        claims=claims,
        confidence=confidence,
        predicted_diagnosis=explanation.predicted_diagnosis,
        predicted_risk_score=explanation.predicted_risk_score,
        groundedness_score=g,
        hallucination_rate=h,
        coverage=cov,
        n_candidate_claims=len(claims),
        semantic_groundedness=sem_g,
        deterministic_risk_score=_patient_deterministic_risk(G, patient_id),
    )


# ── Convenience wrapper ───────────────────────────────────────────────────────

def run_all_conditions(
    G: nx.MultiDiGraph,
    patient_id: str,
    model: str = DEFAULT_MODEL,
    hop: int = 4,
    top_n: int = 10,
    strict: bool = False,
) -> dict[str, BaselineResult]:
    """
    Run all three conditions for one patient and return a dict keyed by
    condition name.

    Raises
    ------
    OllamaUnavailableError if Ollama is not reachable.
    """
    return {
        "llm_only": run_llm_only(G, patient_id, model=model,
                                 hop=hop, top_n=top_n, strict=strict),
        "vanilla_rag": run_vanilla_rag(G, patient_id, model=model,
                                       hop=hop, top_n=top_n, strict=strict),
        "full_pipeline": run_full_pipeline(G, patient_id, model=model,
                                           hop=hop, top_n=top_n, strict=strict),
    }


def results_to_rows(results: list[BaselineResult]) -> list[dict]:
    """
    Convert a list of BaselineResult into a list of plain dicts suitable
    for ``csv.DictWriter`` or pandas ``DataFrame``.

    Parameters
    ----------
    results : list[BaselineResult] (any condition, mixed OK)

    Returns
    -------
    list[dict]  — keys: condition, patient_id, groundedness_score,
                          hallucination_rate, coverage, confidence,
                          semantic_groundedness
    """
    rows = []
    for r in results:
        rows.append({
            "condition":             r.condition,
            "patient_id":           r.patient_id,
            "groundedness_score":   r.groundedness_score,
            "hallucination_rate":   r.hallucination_rate,
            "no_evidence_rate":     1 if r.n_candidate_claims == 0 else 0,
            "coverage":             r.coverage,
            "confidence":           r.confidence,
            "semantic_groundedness": r.semantic_groundedness,
            "predicted_diagnosis":   r.predicted_diagnosis,
            "predicted_risk_score":  r.predicted_risk_score,
            "sentences":             len(r.explanation.sentences),
        })
    return rows


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run all three baseline conditions for a cohort of patients.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--graph", default=str(DEFAULT_GRAPH))
    p.add_argument("--patients",
                   default=str(REPO_ROOT / "data" / "patients"
                               / "alzheimer_synthetic.csv"),
                   help="CSV of patient records (OASIS schema)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-patients", type=int, default=5,
                   help="Limit to first N patients for a quick run")
    p.add_argument("--condition",
                   choices=["llm_only", "vanilla_rag", "full_pipeline", "all"],
                   default="all")
    p.add_argument("--strict", action="store_true",
                   help="Withhold label-defining fields (Group, CDR) from prompts")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph          # noqa: PLC0415
    from src.graph.patient_anchor import anchor_all_patients     # noqa: PLC0415
    from src.eval.metrics import compute_metrics_table, print_metrics_table  # noqa
    import pandas as pd                                          # noqa: PLC0415

    try:
        G = load_saved_graph(args.graph)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    try:
        df = pd.read_csv(args.patients)
    except FileNotFoundError as exc:
        log.error("Patient CSV not found: %s", exc)
        return 1

    df = df.head(args.max_patients)

    # Anchor all patients into the graph
    anchor_results = anchor_all_patients(G, df)
    patient_labels: dict[str, int] = {}
    for ar in anchor_results:
        label = 1 if str(G.nodes[ar.patient_node_id].get("group", "")).lower() \
                     == "demented" else 0
        patient_labels[ar.patient_node_id] = label

    conditions_to_run = (
        ["llm_only", "vanilla_rag", "full_pipeline"]
        if args.condition == "all"
        else [args.condition]
    )

    for cond in conditions_to_run:
        results: list[BaselineResult] = []
        run_fn = {
            "llm_only": run_llm_only,
            "vanilla_rag": run_vanilla_rag,
            "full_pipeline": run_full_pipeline,
        }[cond]

        for ar in anchor_results:
            pid = ar.patient_node_id
            try:
                res = run_fn(G, pid, model=args.model, strict=args.strict)
                results.append(res)
            except OllamaUnavailableError as exc:
                log.error("Ollama unavailable for %s: %s", pid, exc)
                return 1
            except Exception as exc:
                log.warning("Skipping %s due to error: %s", pid, exc)

        table = compute_metrics_table(results, patient_labels)
        print_metrics_table(table)

    return 0


if __name__ == "__main__":
    sys.exit(main())
