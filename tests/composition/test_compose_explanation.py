"""
tests/composition/test_compose_explanation.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.composition.compose_explanation.

All tests mock `ollama.chat` — the suite runs with Ollama offline.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.claims.build_claims import Claim
from src.composition.compose_explanation import (
    Explanation,
    ExplanationSentence,
    OllamaUnavailableError,
    _call_ollama,
    _parse_response,
    build_prompt,
    compose_explanation,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_claims() -> list[Claim]:
    return [
        Claim(
            claim_id="C0001",
            subject="patient:P001",
            relation="has_phenotype",
            object="HP:001",
            source_type="patient_derived",
            source_id="patient:P001",
            evidence_strength="weak",
            gloss="Patient P001 is linked to Dementia via has_phenotype [source: patient:P001]",
        ),
        Claim(
            claim_id="C0002",
            subject="HP:001",
            relation="associated_with",
            object="D000544",
            source_type="curated_db",
            source_id="PrimeKG",
            evidence_strength="strong",
            gloss="Dementia is linked to Alzheimer's disease via associated_with [source: PrimeKG]",
        ),
        Claim(
            claim_id="C0003",
            subject="GENE1",
            relation="associated_with",
            object="D000544",
            source_type="curated_db",
            source_id="PrimeKG",
            evidence_strength="strong",
            gloss="APOE is linked to Alzheimer's disease via associated_with [source: PrimeKG]",
        ),
    ]


def _valid_ollama_response(sentences=None) -> MagicMock:
    """Return a mock ollama response with valid JSON content."""
    if sentences is None:
        sentences = [
            {"text": "The patient shows signs of dementia.", "claim_ids": ["C0001"]},
            {"text": "This is linked to Alzheimer's disease.", "claim_ids": ["C0002"]},
        ]
    mock = MagicMock()
    mock.message.content = json.dumps({
        "sentences": sentences,
        "diagnosis": "positive",
        "risk_score": 0.8
    })
    return mock


def _bad_json_response() -> MagicMock:
    mock = MagicMock()
    mock.message.content = "This is not JSON at all."
    return mock


def _fenced_json_response() -> MagicMock:
    """Model sometimes wraps output in markdown fences."""
    sentences = [{"text": "Patient has dementia.", "claim_ids": ["C0001"]}]
    content = "```json\n" + json.dumps({"sentences": sentences}) + "\n```"
    mock = MagicMock()
    mock.message.content = content
    return mock


# ── Tests: build_prompt ───────────────────────────────────────────────────────

class TestBuildPrompt:
    def test_returns_non_empty_string(self):
        prompt = build_prompt(_make_claims(), "Test patient")
        assert isinstance(prompt, str) and len(prompt) > 0

    def test_contains_all_claim_ids(self):
        claims = _make_claims()
        prompt = build_prompt(claims, "Test patient")
        for c in claims:
            assert c.claim_id in prompt, f"Missing ID {c.claim_id} in prompt"

    def test_contains_claim_glosses(self):
        claims = _make_claims()
        prompt = build_prompt(claims, "Test patient")
        for c in claims:
            assert c.gloss in prompt, f"Missing gloss for {c.claim_id}"

    def test_contains_patient_summary(self):
        prompt = build_prompt(_make_claims(), "Demented patient, age 80, MMSE 10")
        assert "Demented patient" in prompt

    def test_contains_json_schema_instruction(self):
        prompt = build_prompt(_make_claims(), "Patient")
        assert "sentences" in prompt
        assert "claim_ids" in prompt

    def test_empty_claims_produces_placeholder(self):
        prompt = build_prompt([], "Patient summary")
        assert "no claims available" in prompt.lower()

    def test_prompt_is_deterministic(self):
        claims = _make_claims()
        assert build_prompt(claims, "A") == build_prompt(claims, "A")


# ── Tests: _parse_response ────────────────────────────────────────────────────

class TestParseResponse:
    def test_valid_json_returns_sentences(self):
        raw = json.dumps({
            "sentences": [
                {"text": "Sentence one.", "claim_ids": ["C0001"]},
                {"text": "Sentence two.", "claim_ids": ["C0002", "C0003"]},
            ],
            "diagnosis": "negative",
            "risk_score": 0.1
        })
        sentences, diag, risk = _parse_response(raw)
        assert len(sentences) == 2
        assert all(isinstance(s, ExplanationSentence) for s in sentences)
        assert diag == "negative"
        assert risk == 0.1

    def test_valid_json_text_correct(self):
        raw = json.dumps({"sentences": [{"text": "Hello.", "claim_ids": ["C0001"]}]})
        sentences, _, _ = _parse_response(raw)
        assert sentences[0].text == "Hello."

    def test_valid_json_ids_correct(self):
        raw = json.dumps({"sentences": [{"text": "X.", "claim_ids": ["C0001", "C0002"]}]})
        sentences, _, _ = _parse_response(raw)
        assert sentences[0].claim_ids == ["C0001", "C0002"]

    def test_malformed_json_returns_empty(self):
        sentences, diag, risk = _parse_response("not valid json {{{")
        assert sentences == []
        assert diag == "unknown"
        assert risk == 0.0

    def test_empty_string_returns_empty(self):
        sentences, _, _ = _parse_response("")
        assert sentences == []

    def test_missing_sentences_key_returns_empty(self):
        raw = json.dumps({"result": "something else"})
        sentences, _, _ = _parse_response(raw)
        assert sentences == []

    def test_markdown_fence_stripped(self):
        sentences = [{"text": "Hi.", "claim_ids": ["C0001"]}]
        raw = "```json\n" + json.dumps({"sentences": sentences}) + "\n```"
        result_sentences, _, _ = _parse_response(raw)
        assert len(result_sentences) == 1
        assert result_sentences[0].text == "Hi."

    def test_empty_text_items_skipped(self):
        raw = json.dumps({"sentences": [
            {"text": "", "claim_ids": ["C0001"]},
            {"text": "Valid sentence.", "claim_ids": ["C0002"]},
        ]})
        sentences, _, _ = _parse_response(raw)
        assert len(sentences) == 1
        assert sentences[0].text == "Valid sentence."

    def test_sentences_not_list_returns_empty(self):
        raw = json.dumps({"sentences": "should be a list"})
        sentences, _, _ = _parse_response(raw)
        assert sentences == []


# ── Tests: _call_ollama ───────────────────────────────────────────────────────

class TestCallOllama:
    def test_returns_string(self):
        """_call_ollama returns the model's text content as a plain string."""
        import sys
        sys.modules['ollama'] = MagicMock()
        mock_resp = MagicMock()
        mock_resp.message.content = '{"sentences": []}'
        with patch("ollama.chat", return_value=mock_resp):
            result = _call_ollama("test prompt")
        assert isinstance(result, str)
        assert result == '{"sentences": []}'

    def test_raises_unavailable_on_connection_error(self):
        """Any exception from ollama.chat is wrapped in OllamaUnavailableError."""
        import sys
        sys.modules['ollama'] = MagicMock()
        with patch("ollama.chat", side_effect=ConnectionError("refused")):
            with pytest.raises(OllamaUnavailableError):
                _call_ollama("prompt")


# ── Tests: compose_explanation ────────────────────────────────────────────────

class TestComposeExplanation:
    def _mock_call(self, response_mock):
        """Patch _call_ollama to return response_mock.message.content."""
        return patch(
            "src.composition.compose_explanation._call_ollama",
            return_value=response_mock.message.content,
        )

    def test_returns_explanation_instance(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert isinstance(result, Explanation)

    def test_patient_id_preserved(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert result.patient_id == "patient:P001"

    def test_sentences_non_empty_on_valid_response(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert len(result.sentences) > 0

    def test_sentences_are_explanation_sentence_objects(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        for s in result.sentences:
            assert isinstance(s, ExplanationSentence)

    def test_prompt_used_populated(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert len(result.prompt_used) > 0

    def test_raw_json_populated(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert len(result.raw_json) > 0

    def test_model_field_set(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient",
                                          model="medgemma:4b")
        assert result.model == "medgemma:4b"

    def test_malformed_json_on_first_attempt_retries(self):
        """First call returns bad JSON; second returns valid JSON → success."""
        claims = _make_claims()
        good_content = json.dumps({
            "sentences": [{"text": "Retry succeeded.", "claim_ids": ["C0001"]}],
            "diagnosis": "positive",
            "risk_score": 0.9
        })
        call_count = {"n": 0}

        def side_effect(prompt, model="medgemma:4b"):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return "NOT JSON"
            return good_content

        with patch("src.composition.compose_explanation._call_ollama",
                   side_effect=side_effect):
            result = compose_explanation(claims, "patient:P001", "Test patient",
                                          max_retries=1)
        assert len(result.sentences) == 1
        assert result.sentences[0].text == "Retry succeeded."

    def test_all_retries_exhausted_returns_empty_sentences(self):
        """Both attempts return bad JSON → empty sentences, no exception."""
        claims = _make_claims()
        with patch("src.composition.compose_explanation._call_ollama",
                   return_value="BAD JSON"):
            result = compose_explanation(claims, "patient:P001", "Test patient",
                                          max_retries=1)
        assert result.sentences == []
        assert isinstance(result, Explanation)

    def test_ollama_unavailable_raises(self):
        claims = _make_claims()
        with patch("src.composition.compose_explanation._call_ollama",
                   side_effect=OllamaUnavailableError("offline")):
            with pytest.raises(OllamaUnavailableError):
                compose_explanation(claims, "patient:P001", "Test patient")

    def test_unknown_claim_ids_stripped_from_sentences(self):
        """Sentences citing non-existent IDs lose those IDs; dropped if all bad."""
        claims = _make_claims()   # valid IDs: C0001, C0002, C0003
        sentences = [
            {"text": "Valid sentence.", "claim_ids": ["C0001"]},
            {"text": "Invalid sentence.", "claim_ids": ["C9999"]},  # unknown
        ]
        with patch("src.composition.compose_explanation._call_ollama",
                   return_value=json.dumps({"sentences": sentences})):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        # Only the sentence with valid ID should survive
        assert len(result.sentences) == 1
        assert result.sentences[0].text == "Valid sentence."

    def test_all_cited_ids_property(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        ids = result.all_cited_ids
        assert isinstance(ids, list)
        assert all(isinstance(i, str) for i in ids)

    def test_full_text_property(self):
        claims = _make_claims()
        with self._mock_call(_valid_ollama_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert isinstance(result.full_text, str)

    def test_markdown_fenced_response_parsed(self):
        claims = _make_claims()
        with self._mock_call(_fenced_json_response()):
            result = compose_explanation(claims, "patient:P001", "Test patient")
        assert len(result.sentences) >= 1

    def test_empty_claims_returns_explanation(self):
        """Empty claim list → no sentences (all would be uncited)."""
        with patch("src.composition.compose_explanation._call_ollama",
                   return_value=json.dumps({"sentences": []})):
            result = compose_explanation([], "patient:P001", "Test patient")
        assert isinstance(result, Explanation)


# ── Tests: prompt has no constant risk-score anchor (Round 8 regression) ───────

class TestNoRiskScoreAnchor:
    """
    Guards the fix for the strict-mode AUROC collapse: every prompt template
    once carried a literal `"risk_score": 0.85` example that the small model
    copied verbatim for every patient, driving diagnostic AUROC to 0.50. The
    templates must contain the MMSE/nWBV scoring rubric and no constant anchor.
    """

    def test_compose_prompt_has_no_085_anchor(self):
        claims = _make_claims()
        prompt = build_prompt(claims, "Patient with MMSE 20, nWBV 0.68")
        assert "0.85" not in prompt
        assert "MMSE" in prompt and "risk" in prompt.lower()

    def test_baseline_prompts_have_no_085_anchor(self):
        from src.eval.baselines import _LLM_ONLY_PROMPT, _VANILLA_RAG_PROMPT
        from src.composition.compose_explanation import _RISK_SCORING_GUIDANCE

        p_llm = _LLM_ONLY_PROMPT.format(
            patient_summary="X", risk_scoring_guidance=_RISK_SCORING_GUIDANCE)
        p_rag = _VANILLA_RAG_PROMPT.format(
            patient_summary="X", context_block="C",
            risk_scoring_guidance=_RISK_SCORING_GUIDANCE)
        for p in (p_llm, p_rag):
            assert "0.85" not in p
            assert "LOWER MMSE" in p
