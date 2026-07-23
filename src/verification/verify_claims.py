"""
src/verification/verify_claims.py
─────────────────────────────────────────────────────────────────────────────
Milestone 5b — Deterministic verification pass (§8.6).

Given a composed Explanation and the original Claim list, checks every
sentence's `claim_ids` against the set of known valid IDs.  A sentence fails
if any of its IDs are absent from the valid set, or if its `claim_ids` list
is empty.

**Zero LLM calls.**  This is the hallucination firewall (§3 research property):
"hallucination checking is a deterministic lookup (does this claim_id map to a
real retrieved edge?), not a trained classifier."

Also exposes `aggregate_confidence` (§8.7): a lightweight roll-up of the
evidence_strength values of all cited claims into a single label.

Public API
──────────
SentenceVerdict                         — dataclass
VerifiedExplanation                     — dataclass
verify_claims(explanation, claims)      -> VerifiedExplanation
aggregate_confidence(verified, claims)  -> str  ("high" | "medium" | "low")

Runnable as a script
────────────────────
    python -m src.verification.verify_claims --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("verify_claims")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"

# Evidence-strength → numeric weight (mirrors §8.4)
_STRENGTH_SCORE: dict[str, float] = {
    "strong": 1.0,
    "moderate": 0.67,
    "weak": 0.33,
}

# Confidence thresholds
_HIGH_THRESHOLD = 0.75
_MEDIUM_THRESHOLD = 0.40


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SentenceVerdict:
    """Verification result for one ExplanationSentence."""
    text: str
    claim_ids: list[str]          # as declared by the model
    passed: bool                  # True iff all IDs resolve AND list non-empty
    bad_ids: list[str] = field(default_factory=list)   # IDs that didn't resolve


@dataclass
class VerifiedExplanation:
    """
    Verification result for a full Explanation.

    Attributes
    ----------
    patient_id          : echoed from the input Explanation
    verdicts            : one SentenceVerdict per input sentence
    groundedness_score  : fraction of sentences that passed (0.0 – 1.0)
    verified_sentences  : texts of sentences that passed only
    """
    patient_id: str
    verdicts: list[SentenceVerdict]
    groundedness_score: float
    verified_sentences: list[str]


# ── Core verification ─────────────────────────────────────────────────────────

def verify_claims(
    explanation,        # Explanation from compose_explanation
    claims,             # list[Claim] — the ground-truth retrieved set
) -> VerifiedExplanation:
    """
    Check every sentence's claim_ids against the valid set.

    A sentence passes if and only if:
      1. Its `claim_ids` list is non-empty.
      2. Every ID in `claim_ids` is present in the `claims` list.

    Parameters
    ----------
    explanation : Explanation dataclass from compose_explanation
    claims      : list[Claim] — the original retrieved claims (ground truth)

    Returns
    -------
    VerifiedExplanation
    """
    valid_ids: set[str] = {c.claim_id for c in claims}
    verdicts: list[SentenceVerdict] = []

    for sentence in explanation.sentences:
        cids = sentence.claim_ids

        # Fail: empty citation list
        if not cids:
            verdicts.append(SentenceVerdict(
                text=sentence.text,
                claim_ids=[],
                passed=False,
                bad_ids=[],
            ))
            log.warning("Uncited sentence (no claim_ids): %r", sentence.text[:80])
            continue

        bad = [cid for cid in cids if cid not in valid_ids]
        passed = len(bad) == 0

        if bad:
            log.warning(
                "Sentence cites unresolvable claim IDs %s: %r",
                bad, sentence.text[:80],
            )

        verdicts.append(SentenceVerdict(
            text=sentence.text,
            claim_ids=cids,
            passed=passed,
            bad_ids=bad,
        ))

    n = len(verdicts)
    n_passed = sum(1 for v in verdicts if v.passed)
    score = n_passed / n if n > 0 else 0.0

    verified_texts = [v.text for v in verdicts if v.passed]

    log.info(
        "Verification: %d/%d sentences passed → groundedness_score=%.3f",
        n_passed, n, score,
    )

    return VerifiedExplanation(
        patient_id=explanation.patient_id,
        verdicts=verdicts,
        groundedness_score=score,
        verified_sentences=verified_texts,
    )


# ── Condition-agnostic entity-grounded score ──────────────────────────────────

def _names_from_gloss(gloss: str) -> tuple[str, str]:
    """
    Extract (subject_name, object_name) from a claim gloss string.

    Handles two formats:
    1. Standard template: "SubjectName is linked to ObjectName via relation [source: id]"
    2. Path text: "NodeA →[relation]→ NodeB →[relation]→ NodeC"
       (returns first and last node names from the path)
    """
    # Standard template
    if " is linked to " in gloss:
        try:
            left, rest = gloss.split(" is linked to ", 1)
            right_part = rest.split(" via ")[0]
            return left.strip(), right_part.strip()
        except (ValueError, IndexError):
            pass

    # Path text: split on →[...]→ markers and return first / last segment
    import re
    parts = [p.strip() for p in re.split(r"→\[.*?\]→", gloss) if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    if parts:
        return parts[0], ""
    return gloss[:40], ""


def entity_grounded_score(sentences, claims) -> float:
    """
    Condition-agnostic groundedness: fraction of sentences whose text
    contains both entity names of at least one claim in the candidate pool.

    This metric is deliberately simple and auditable:
      - No LLM calls.
      - Uses pure Python substring matching (case-insensitive).
      - Works whether or not the model cited the claim explicitly.

    A sentence is considered **entity-grounded** if there exists at least
    one claim C in the candidate pool such that BOTH ``C.subject_name``
    AND ``C.object_name`` appear as substrings in the sentence text
    (case-insensitive).  Short entity names (≤ 2 chars) are skipped to
    avoid trivial false positives.

    Motivation: this makes the hallucination comparison *fair* — all three
    conditions are measured against the same question: "Is the sentence
    asserting something that actually exists in the KG?"

    Parameters
    ----------
    sentences : list of ExplanationSentence (from compose_explanation)
    claims    : list[Claim] — the full candidate pool (from paths_to_claims)

    Returns
    -------
    float in [0.0, 1.0]; 0.0 if sentences or claims is empty.
    """
    if not sentences or not claims:
        return 0.0

    # Pre-compute (subject_name, object_name) pairs from all claims.
    entity_pairs: list[tuple[str, str]] = []
    for c in claims:
        subj, obj = _names_from_gloss(c.gloss)
        subj_l = subj.lower().strip()
        obj_l = obj.lower().strip()
        # Skip trivially short names (single letters, node indices, etc.)
        if len(subj_l) > 2 and len(obj_l) > 2:
            entity_pairs.append((subj_l, obj_l))

    if not entity_pairs:
        log.warning(
            "entity_grounded_score: no usable entity pairs from %d claim(s) — "
            "returning 0.0.  Check claim glosses.",
            len(claims),
        )
        return 0.0

    grounded = 0
    for sentence in sentences:
        text_l = sentence.text.lower()
        for subj_l, obj_l in entity_pairs:
            if subj_l in text_l and obj_l in text_l:
                grounded += 1
                break  # one matching claim is sufficient

    score = grounded / len(sentences)
    log.info(
        "entity_grounded_score: %d/%d sentences entity-grounded → %.3f",
        grounded, len(sentences), score,
    )
    return score



def aggregate_confidence(
    verified: VerifiedExplanation,
    claims,    # list[Claim]
) -> str:
    """
    Roll up the evidence_strength of all cited claims into a confidence label.

    Algorithm:
    - Collect the evidence_strength of every claim_id cited by passing
      sentences (duplicates count once).
    - Compute the weighted mean using _STRENGTH_SCORE.
    - Map to "high" / "medium" / "low" via thresholds.

    Returns "low" when no passing sentences exist.

    Parameters
    ----------
    verified : VerifiedExplanation from verify_claims()
    claims   : list[Claim] — same set used in verification

    Returns
    -------
    str — "high" | "medium" | "low"
    """
    claims_by_id = {c.claim_id: c for c in claims}

    cited_ids: set[str] = set()
    for verdict in verified.verdicts:
        if verdict.passed:
            cited_ids.update(verdict.claim_ids)

    if not cited_ids:
        return "low"

    scores = [
        _STRENGTH_SCORE.get(
            claims_by_id[cid].evidence_strength, 0.33
        )
        for cid in cited_ids
        if cid in claims_by_id
    ]

    if not scores:
        return "low"

    mean_score = sum(scores) / len(scores)

    if mean_score >= _HIGH_THRESHOLD:
        return "high"
    if mean_score >= _MEDIUM_THRESHOLD:
        return "medium"
    return "low"


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify claim citations in a composed explanation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--patient", required=True,
                   help="Patient node ID, e.g. 'patient:row_0000'")
    p.add_argument("--graph", default=str(DEFAULT_GRAPH))
    p.add_argument("--model", default="medgemma:4b")
    p.add_argument("--hop", type=int, default=4)
    p.add_argument("--top-n", type=int, default=10)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph            # noqa: PLC0415
    from src.retrieval.path_retrieval import retrieve_paths, build_query  # noqa
    from src.claims.build_claims import paths_to_claims            # noqa: PLC0415
    from src.composition.compose_explanation import (               # noqa: PLC0415
        compose_explanation, OllamaUnavailableError,
    )

    try:
        G = load_saved_graph(args.graph)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    try:
        ranked = retrieve_paths(G, args.patient, hop=args.hop, top_n=args.top_n)
    except KeyError as exc:
        log.error("%s", exc)
        return 1

    claims = paths_to_claims(G, ranked)
    summary = build_query(G, args.patient)

    try:
        explanation = compose_explanation(claims, args.patient, summary,
                                          model=args.model)
    except OllamaUnavailableError as exc:
        log.error("%s", exc)
        return 1

    verified = verify_claims(explanation, claims)
    confidence = aggregate_confidence(verified, claims)

    print(f"\n{'='*70}")
    print(f"Verification for {args.patient}")
    print(f"  groundedness_score : {verified.groundedness_score:.3f}")
    print(f"  confidence         : {confidence}")
    print(f"{'='*70}")
    for v in verified.verdicts:
        status = "✓" if v.passed else "✗"
        print(f"\n  [{status}] {v.text}")
        if v.bad_ids:
            print(f"       ⚠ unresolvable: {v.bad_ids}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
