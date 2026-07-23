"""
tests/eval/test_generate_case_studies.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for formatting logic in generate_case_studies.py
"""

import pytest
from src.eval.generate_case_studies import format_case_study
from src.eval.baselines import BaselineResult
from src.composition.compose_explanation import Explanation, ExplanationSentence
from src.verification.verify_claims import VerifiedExplanation, SentenceVerdict
from src.claims.build_claims import Claim

def test_format_case_study_content():
    # Build a synthetic BaselineResult
    claim = Claim(
        claim_id="C0001",
        subject="patient:P001",
        relation="has_phenotype",
        object="HP:001",
        source_type="patient_derived",
        source_id="patient:P001",
        evidence_strength="weak",
        gloss="Test gloss"
    )
    
    sentence = ExplanationSentence(text="Patient has dementia.", claim_ids=["C0001"])
    explanation = Explanation(
        patient_id="patient:P001",
        sentences=[sentence],
        predicted_diagnosis="unknown",
        predicted_risk_score=0.0,
        raw_json="{}",
        prompt_used="",
        model="medgemma:4b"
    )
    
    verdict = SentenceVerdict(text=sentence.text, claim_ids=["C0001"], passed=True)
    verified = VerifiedExplanation(
        patient_id="patient:P001",
        verdicts=[verdict],
        groundedness_score=1.0,
        verified_sentences=[sentence.text]
    )
    
    result = BaselineResult(
        condition="full_pipeline",
        patient_id="patient:P001",
        explanation=explanation,
        verified=verified,
        claims=[claim],
        confidence="low",
        predicted_diagnosis="unknown",
        predicted_risk_score=0.0,
        groundedness_score=1.0,
        hallucination_rate=0.0,
        coverage=1.0
    )
    
    summary = "A test patient."
    
    md = format_case_study(result, summary)
    
    assert "Case Study: patient:P001" in md
    assert "A test patient." in md
    assert "Patient has dementia." in md
    assert "Groundedness Score**: 1.000" in md
    assert "Claim C0001" in md
    assert "Test gloss" in md
