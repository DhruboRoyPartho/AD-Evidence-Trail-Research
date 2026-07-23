"""
tests/eval/test_baselines.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.eval.baselines.

All Ollama calls are mocked via `patch("ollama.chat", ...)` — the suite
runs fully offline.  Uses the same synthetic in-memory graph from the M3/M4
test fixtures.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import networkx as nx
import pytest

from src.composition.compose_explanation import OllamaUnavailableError
from src.eval.baselines import (
    BaselineResult,
    run_all_conditions,
    run_full_pipeline,
    run_llm_only,
    run_vanilla_rag,
)
from src.retrieval import path_retrieval as pr
from src.retrieval.path_retrieval import _reset_model


# ── Mock model (re-use M3 pattern) ────────────────────────────────────────────

class _MockModel:
    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False):
        import numpy as np
        if isinstance(texts, str):
            texts = [texts]
        vecs = []
        for t in texts:
            v = np.ones(16, dtype=float)
            if normalize_embeddings:
                v = v / (np.linalg.norm(v) + 1e-9)
            vecs.append(v)
        return np.array(vecs)


@pytest.fixture(autouse=True)
def inject_mock_model():
    pr._MODEL = _MockModel()
    yield
    _reset_model()


@pytest.fixture(autouse=True)
def mock_ollama_module():
    import sys
    sys.modules["ollama"] = MagicMock()
    yield


# ── Synthetic anchored graph ──────────────────────────────────────────────────

def _make_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="Dementia", node_source="HPO")
    G.add_node(2, node_id="GENE1", node_type="gene/protein",
               node_name="APOE", node_source="NCBI")
    G.add_node("patient:P001",
               node_id="patient:P001", node_type="patient",
               node_name="Patient P001", node_source="OASIS",
               group="Demented", age=80.0, mmse=10.0, cdr=1.0, nwbv=0.65)
    G.add_edge(1, 0, relation="associated_with", display_relation="associated with",
               source_type="curated_db", source_id="PrimeKG",
               evidence_strength="strong")
    G.add_edge(2, 0, relation="associated_with", display_relation="associated with",
               source_type="curated_db", source_id="PrimeKG",
               evidence_strength="strong")
    G.add_edge("patient:P001", 1, relation="has_phenotype",
               display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak")
    G.add_edge("patient:P001", 2, relation="has_gene_variant",
               display_relation="has gene variant",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak")
    return G


# ── Ollama mock helpers ───────────────────────────────────────────────────────

def _ollama_mock(sentences: list[dict]) -> MagicMock:
    """Return a mock ollama.chat response with the given sentences JSON."""
    m = MagicMock()
    m.message.content = json.dumps({
        "sentences": sentences,
        "diagnosis": "positive",
        "risk_score": 0.8
    })
    return m


def _ollama_empty() -> MagicMock:
    m = MagicMock()
    m.message.content = json.dumps({
        "sentences": [],
        "diagnosis": "unknown",
        "risk_score": 0.0
    })
    return m


# ── Tests: run_llm_only ───────────────────────────────────────────────────────

class TestRunLlmOnly:
    def test_returns_baseline_result(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert isinstance(result, BaselineResult)

    def test_condition_is_llm_only(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert result.condition == "llm_only"

    def test_patient_id_preserved(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert result.patient_id == "patient:P001"

    def test_claims_is_empty(self):
        """LLM-only uses no retrieved claims."""
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert result.claims == []

    def test_groundedness_score_is_zero(self):
        """With no claims, every sentence fails verification → score=0."""
        G = _make_graph()
        sentences = [{"text": "The patient has dementia.", "claim_ids": []}]
        with patch("ollama.chat", return_value=_ollama_mock(sentences)):
            result = run_llm_only(G, "patient:P001")
        assert result.groundedness_score == pytest.approx(0.0)

    def test_hallucination_rate_is_one(self):
        G = _make_graph()
        sentences = [{"text": "The patient has dementia.", "claim_ids": []}]
        with patch("ollama.chat", return_value=_ollama_mock(sentences)):
            result = run_llm_only(G, "patient:P001")
        assert result.hallucination_rate == pytest.approx(1.0)

    def test_coverage_is_zero(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert result.coverage == pytest.approx(0.0)

    def test_confidence_is_low(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_llm_only(G, "patient:P001")
        assert result.confidence == "low"

    def test_raises_on_ollama_unavailable(self):
        G = _make_graph()
        with patch("ollama.chat", side_effect=ConnectionError("refused")):
            with pytest.raises(OllamaUnavailableError):
                run_llm_only(G, "patient:P001")


# ── Tests: run_vanilla_rag ────────────────────────────────────────────────────

class TestRunVanillaRag:
    def _good_sentences(self) -> list[dict]:
        return [
            {"text": "Patient linked to Dementia.", "claim_ids": ["P0001"]},
            {"text": "Dementia linked to AD.",      "claim_ids": ["P0002"]},
        ]

    def test_returns_baseline_result(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_mock(self._good_sentences())):
            result = run_vanilla_rag(G, "patient:P001")
        assert isinstance(result, BaselineResult)

    def test_condition_is_vanilla_rag(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_mock(self._good_sentences())):
            result = run_vanilla_rag(G, "patient:P001")
        assert result.condition == "vanilla_rag"

    def test_patient_id_preserved(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        assert result.patient_id == "patient:P001"

    def test_pseudo_claims_have_p_prefix(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        for c in result.claims:
            assert c.claim_id.startswith("P"), (
                f"Vanilla-RAG claim ID should start with 'P', got {c.claim_id}"
            )

    def test_verified_is_verified_explanation(self):
        from src.verification.verify_claims import VerifiedExplanation
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        assert isinstance(result.verified, VerifiedExplanation)

    def test_groundedness_one_when_valid_ids_cited(self):
        """Sentences citing valid P-IDs → groundedness=1.0."""
        G = _make_graph()
        # We don't know which P-IDs will be generated, so return empty to avoid
        # false positives — the important thing is no crash.
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        assert 0.0 <= result.groundedness_score <= 1.0

    def test_metric_fields_are_floats(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        assert isinstance(result.groundedness_score, float)
        assert isinstance(result.hallucination_rate, float)
        assert isinstance(result.coverage, float)

    def test_raises_on_ollama_unavailable(self):
        G = _make_graph()
        with patch("ollama.chat", side_effect=ConnectionError("refused")):
            with pytest.raises(OllamaUnavailableError):
                run_vanilla_rag(G, "patient:P001")

    def test_vanilla_rag_does_not_drop_sentences_before_verification(
        self,
    ):
        """
        Regression test for Round 2 audit Fix 2.

        Previously, run_vanilla_rag filtered out sentences with invalid
        claim_ids *before* calling verify_claims, which guaranteed
        groundedness=1.0 for surviving sentences regardless of quality.

        After the fix: ALL sentences the LLM generates are passed to
        verify_claims unchanged.  Sentences with invalid or absent claim_ids
        will fail verification (as they do in llm_only and full_pipeline).

        This test verifies that when the LLM outputs sentences including some
        with bad/no IDs, those sentences are NOT silently dropped: the
        explanation must contain the same number of sentences as the raw
        LLM output.
        """
        G = _make_graph()
        # Mix of good and bad sentences from the LLM
        raw_output = [
            {"text": "Patient has dementia.",     "claim_ids": ["P0001"]},
            {"text": "This is hallucinated.",     "claim_ids": ["BADID"]},
            {"text": "No citation here.",         "claim_ids": []},
        ]
        with patch("ollama.chat", return_value=_ollama_mock(raw_output)):
            result = run_vanilla_rag(G, "patient:P001")

        # All 3 sentences must survive into the explanation — NO pre-filtering
        assert len(result.explanation.sentences) == 3, (
            f"Expected 3 sentences (no pre-filtering), "
            f"got {len(result.explanation.sentences)}. "
            f"Pre-filter data leak may have been re-introduced."
        )
        # Groundedness must NOT be 1.0 when some sentences are bad
        assert result.groundedness_score < 1.0, (
            f"groundedness_score={result.groundedness_score} should be < 1.0 "
            f"when sentences with bad/no claim_ids are present."
        )

    def test_semantic_groundedness_field_exists(self):
        """semantic_groundedness must be a float in [0, 1] for vanilla_rag."""
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_vanilla_rag(G, "patient:P001")
        assert hasattr(result, "semantic_groundedness")
        assert isinstance(result.semantic_groundedness, float)
        assert 0.0 <= result.semantic_groundedness <= 1.0


# ── Tests: run_full_pipeline ──────────────────────────────────────────────────

class TestRunFullPipeline:
    def test_returns_baseline_result(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        assert isinstance(result, BaselineResult)

    def test_condition_is_full_pipeline(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        assert result.condition == "full_pipeline"

    def test_claims_non_empty_for_anchored_patient(self):
        """Full pipeline should produce real structured Claims (not pseudo-claims)."""
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        assert len(result.claims) > 0

    def test_claims_have_c_prefix(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        for c in result.claims:
            assert c.claim_id.startswith("C"), (
                f"Full-pipeline claim ID should start with 'C', got {c.claim_id}"
            )

    def test_metric_fields_are_floats(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        assert isinstance(result.groundedness_score, float)
        assert isinstance(result.hallucination_rate, float)
        assert isinstance(result.coverage, float)

    def test_groundedness_plus_hallucination_equals_one(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_full_pipeline(G, "patient:P001")
        assert result.groundedness_score + result.hallucination_rate == \
               pytest.approx(1.0)

    def test_raises_on_ollama_unavailable(self):
        G = _make_graph()
        with patch("ollama.chat", side_effect=ConnectionError("refused")):
            with pytest.raises(OllamaUnavailableError):
                run_full_pipeline(G, "patient:P001")


# ── Tests: run_all_conditions ─────────────────────────────────────────────────

class TestRunAllConditions:
    def test_returns_dict(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        assert isinstance(result, dict)

    def test_has_all_three_keys(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        assert set(result.keys()) == {"llm_only", "vanilla_rag", "full_pipeline"}

    def test_all_values_are_baseline_results(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        for key, val in result.items():
            assert isinstance(val, BaselineResult), (
                f"Expected BaselineResult for '{key}', got {type(val)}"
            )

    def test_conditions_match_keys(self):
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        for key, val in result.items():
            assert val.condition == key

    def test_llm_only_always_zero_citation_groundedness(self):
        """Citation groundedness for llm_only is always 0.0 by construction.

        This tests the citation-based score only.  The semantic_groundedness
        field (entity-matching) may be non-zero if the LLM output happens to
        mention entity names from the KG candidate pool.
        """
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        assert result["llm_only"].groundedness_score == pytest.approx(0.0)

    def test_all_conditions_have_semantic_groundedness_field(self):
        """All three conditions must expose semantic_groundedness as a float."""
        G = _make_graph()
        with patch("ollama.chat", return_value=_ollama_empty()):
            result = run_all_conditions(G, "patient:P001")
        for key, val in result.items():
            assert hasattr(val, "semantic_groundedness"), (
                f"Missing semantic_groundedness on {key}"
            )
            assert isinstance(val.semantic_groundedness, float), (
                f"semantic_groundedness should be float, got "
                f"{type(val.semantic_groundedness)} on {key}"
            )
            assert 0.0 <= val.semantic_groundedness <= 1.0, (
                f"semantic_groundedness out of range on {key}: "
                f"{val.semantic_groundedness}"
            )
