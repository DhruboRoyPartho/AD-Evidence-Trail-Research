"""
tests/verification/test_verify_claims.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.verification.verify_claims.

Zero LLM calls — all tests are deterministic Python-only assertions.
"""

from __future__ import annotations

import pytest

from src.claims.build_claims import Claim
from src.composition.compose_explanation import Explanation, ExplanationSentence
from src.verification.verify_claims import (
    SentenceVerdict,
    VerifiedExplanation,
    aggregate_confidence,
    verify_claims,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_claims(ids=("C0001", "C0002", "C0003"),
                 strengths=("strong", "strong", "weak")) -> list[Claim]:
    return [
        Claim(
            claim_id=cid,
            subject="subj",
            relation="rel",
            object="obj",
            source_type="curated_db" if s == "strong" else "patient_derived",
            source_id="PrimeKG",
            evidence_strength=s,
            gloss=f"Node A is linked to Node B via rel [source: PrimeKG] ({cid})",
        )
        for cid, s in zip(ids, strengths)
    ]


def _make_explanation(sentences: list[tuple[str, list[str]]]) -> Explanation:
    """Build a synthetic Explanation with the given (text, claim_ids) pairs."""
    return Explanation(
        patient_id="patient:P001",
        sentences=[
            ExplanationSentence(text=t, claim_ids=ids)
            for t, ids in sentences
        ],
        predicted_diagnosis="unknown",
        predicted_risk_score=0.0,
        raw_json="{}",
        prompt_used="(test)",
        model="medgemma:4b",
    )


# ── Tests: verify_claims ──────────────────────────────────────────────────────

class TestVerifyClaims:
    def test_returns_verified_explanation(self):
        exp = _make_explanation([("Sentence.", ["C0001"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert isinstance(result, VerifiedExplanation)

    def test_all_valid_ids_score_one(self):
        exp = _make_explanation([
            ("Sentence A.", ["C0001"]),
            ("Sentence B.", ["C0002"]),
        ])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.groundedness_score == pytest.approx(1.0)

    def test_fabricated_id_fails_sentence(self):
        """§8.6 acceptance check: injecting CXXX_FAKE is caught."""
        exp = _make_explanation([
            ("Valid sentence.",   ["C0001"]),
            ("Hallucinated one.", ["CXXX_FAKE"]),
        ])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        # groundedness_score < 1 — fabricated sentence failed
        assert result.groundedness_score < 1.0

    def test_fabricated_id_in_bad_ids(self):
        """§8.6: the bad_ids field of the failing verdict holds the fake ID."""
        exp = _make_explanation([("Bad.", ["CXXX_FAKE"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert "CXXX_FAKE" in result.verdicts[0].bad_ids

    def test_empty_claim_ids_fails_sentence(self):
        exp = _make_explanation([("No citation.", [])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.groundedness_score == pytest.approx(0.0)
        assert result.verdicts[0].passed is False

    def test_mixed_valid_and_invalid_partial_score(self):
        exp = _make_explanation([
            ("Good.",      ["C0001"]),       # passes
            ("Bad.",       ["CXXX_FAKE"]),   # fails
            ("Also good.", ["C0002"]),       # passes
        ])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.groundedness_score == pytest.approx(2 / 3)

    def test_score_is_fraction_not_count(self):
        exp = _make_explanation([
            ("A.", ["C0001"]),
            ("B.", ["C0002"]),
            ("C.", ["C0003"]),
        ])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        # 3 out of 3 pass
        assert 0.0 <= result.groundedness_score <= 1.0
        assert result.groundedness_score == pytest.approx(1.0)

    def test_verified_sentences_contains_only_passing_texts(self):
        exp = _make_explanation([
            ("Pass.",  ["C0001"]),
            ("Fail.",  ["BAD_ID"]),
        ])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert "Pass." in result.verified_sentences
        assert "Fail." not in result.verified_sentences

    def test_empty_explanation_returns_zero_score(self):
        exp = _make_explanation([])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.groundedness_score == pytest.approx(0.0)
        assert result.verdicts == []

    def test_empty_claims_all_sentences_fail(self):
        """No valid IDs in claims → every cited ID is 'bad'."""
        exp = _make_explanation([("Sentence.", ["C0001"])])
        result = verify_claims(exp, [])     # empty claims
        assert result.groundedness_score == pytest.approx(0.0)
        assert result.verdicts[0].passed is False

    def test_verdicts_are_sentence_verdict_objects(self):
        exp = _make_explanation([("S.", ["C0001"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        for v in result.verdicts:
            assert isinstance(v, SentenceVerdict)

    def test_patient_id_echoed(self):
        exp = _make_explanation([("S.", ["C0001"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.patient_id == "patient:P001"

    def test_sentence_with_mixed_good_and_bad_ids_fails(self):
        """One bad ID in the list → whole sentence fails."""
        exp = _make_explanation([("Mixed.", ["C0001", "BAD_ID"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert result.verdicts[0].passed is False
        assert "BAD_ID" in result.verdicts[0].bad_ids

    def test_verdict_passed_field_is_bool(self):
        exp = _make_explanation([("S.", ["C0001"])])
        claims = _make_claims()
        result = verify_claims(exp, claims)
        assert isinstance(result.verdicts[0].passed, bool)


# ── Tests: §8.6 acceptance check (fabricated ID) ─────────────────────────────

class TestFabricatedIdAcceptanceCheck:
    """
    This is the §8.6 acceptance test that matters most:
    'Deliberately inject one fabricated claim_id into a test explanation
    and confirm this component catches it.'
    """

    def test_fabricated_id_reduces_groundedness_score(self):
        claims = _make_claims(("C0001", "C0002", "C0003"))
        # Inject one fake ID
        exp = _make_explanation([
            ("Real sentence.", ["C0001"]),
            ("FAKE sentence.", ["CXXX_FAKE"]),
        ])
        result = verify_claims(exp, claims)
        assert result.groundedness_score < 1.0, (
            "Fabricated ID should lower groundedness_score below 1.0"
        )

    def test_fabricated_id_appears_in_bad_ids(self):
        claims = _make_claims()
        exp = _make_explanation([("Fake.", ["CXXX_FAKE"])])
        result = verify_claims(exp, claims)
        failing = [v for v in result.verdicts if not v.passed]
        assert len(failing) == 1
        assert "CXXX_FAKE" in failing[0].bad_ids

    def test_fabricated_id_not_in_verified_sentences(self):
        claims = _make_claims()
        exp = _make_explanation([
            ("Good.", ["C0001"]),
            ("Fake.", ["CXXX_FAKE"]),
        ])
        result = verify_claims(exp, claims)
        assert "Fake." not in result.verified_sentences

    def test_zero_valid_ids_gives_zero_score(self):
        """All sentences cite fabricated IDs → groundedness_score=0."""
        claims = _make_claims()
        exp = _make_explanation([
            ("Fake 1.", ["CX1"]),
            ("Fake 2.", ["CX2"]),
        ])
        result = verify_claims(exp, claims)
        assert result.groundedness_score == pytest.approx(0.0)


# ── Tests: aggregate_confidence ───────────────────────────────────────────────

class TestAggregateConfidence:
    def test_all_strong_gives_high(self):
        claims = _make_claims(("C0001", "C0002"), ("strong", "strong"))
        exp = _make_explanation([
            ("A.", ["C0001"]),
            ("B.", ["C0002"]),
        ])
        verified = verify_claims(exp, claims)
        conf = aggregate_confidence(verified, claims)
        assert conf == "high"

    def test_all_weak_gives_low(self):
        claims = _make_claims(("C0001",), ("weak",))
        exp = _make_explanation([("A.", ["C0001"])])
        verified = verify_claims(exp, claims)
        conf = aggregate_confidence(verified, claims)
        assert conf == "low"

    def test_mixed_strong_weak_gives_medium_or_high(self):
        claims = _make_claims(("C0001", "C0002"), ("strong", "weak"))
        exp = _make_explanation([
            ("A.", ["C0001"]),
            ("B.", ["C0002"]),
        ])
        verified = verify_claims(exp, claims)
        conf = aggregate_confidence(verified, claims)
        assert conf in ("medium", "high")

    def test_no_passing_sentences_gives_low(self):
        claims = _make_claims()
        exp = _make_explanation([("Bad.", ["FAKE"])])
        verified = verify_claims(exp, claims)
        conf = aggregate_confidence(verified, claims)
        assert conf == "low"

    def test_returns_string(self):
        claims = _make_claims()
        exp = _make_explanation([("A.", ["C0001"])])
        verified = verify_claims(exp, claims)
        result = aggregate_confidence(verified, claims)
        assert isinstance(result, str)

    def test_result_is_valid_label(self):
        claims = _make_claims()
        exp = _make_explanation([("A.", ["C0001"])])
        verified = verify_claims(exp, claims)
        result = aggregate_confidence(verified, claims)
        assert result in ("high", "medium", "low")
