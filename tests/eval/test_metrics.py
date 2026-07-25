"""
tests/eval/test_metrics.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.eval.metrics.

All tests use synthetic VerifiedExplanation / Claim fixtures.
No LLM calls, no Ollama, no graph pickles.
"""

from __future__ import annotations

import pytest

from src.claims.build_claims import Claim
from src.composition.compose_explanation import Explanation, ExplanationSentence
from src.eval.metrics import (
    CONFIDENCE_TO_SCORE,
    MetricsTable,
    auroc,
    bootstrap_ci,
    compute_metrics_table,
    coverage,
    deterministic_risk_score,
    groundedness_score,
    hallucination_rate,
    print_metrics_table,
    sensitivity_specificity,
)
from src.verification.verify_claims import (
    SentenceVerdict,
    VerifiedExplanation,
    verify_claims,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_claims(
    ids=("C0001", "C0002", "C0003"),
    strengths=("strong", "strong", "weak"),
) -> list[Claim]:
    return [
        Claim(
            claim_id=cid,
            subject="subj",
            relation="rel",
            object="obj",
            source_type="curated_db" if s == "strong" else "patient_derived",
            source_id="PrimeKG",
            evidence_strength=s,
            gloss=f"A linked to B via rel [source: PrimeKG] ({cid})",
        )
        for cid, s in zip(ids, strengths)
    ]


def _make_explanation(sentences: list[tuple[str, list[str]]]) -> Explanation:
    return Explanation(
        patient_id="patient:P001",
        sentences=[ExplanationSentence(text=t, claim_ids=ids) for t, ids in sentences],
        predicted_diagnosis="unknown",
        predicted_risk_score=0.0,
        raw_json="{}",
        prompt_used="(test)",
        model="medgemma:4b",
    )


def _make_verified(
    sentences: list[tuple[str, list[str]]],
    claims: list[Claim],
) -> VerifiedExplanation:
    exp = _make_explanation(sentences)
    return verify_claims(exp, claims)


# ── Tests: groundedness_score ─────────────────────────────────────────────────

class TestGroundedness:
    def test_all_pass_gives_one(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"]), ("B.", ["C0002"])], claims)
        assert groundedness_score(v) == pytest.approx(1.0)

    def test_all_fail_gives_zero(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["BAD"])], claims)
        assert groundedness_score(v) == pytest.approx(0.0)

    def test_half_pass_gives_half(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"]), ("B.", ["BAD"])], claims)
        assert groundedness_score(v) == pytest.approx(0.5)

    def test_returns_float(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"])], claims)
        assert isinstance(groundedness_score(v), float)

    def test_delegates_to_verified_attribute(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"])], claims)
        assert groundedness_score(v) == v.groundedness_score


# ── Tests: hallucination_rate ─────────────────────────────────────────────────

class TestHallucinationRate:
    def test_complements_groundedness(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"]), ("B.", ["BAD"])], claims)
        g = groundedness_score(v)
        h = hallucination_rate(v)
        assert g + h == pytest.approx(1.0)

    def test_all_pass_gives_zero(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"])], claims)
        assert hallucination_rate(v) == pytest.approx(0.0)

    def test_all_fail_gives_one(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["BAD"])], claims)
        assert hallucination_rate(v) == pytest.approx(1.0)


# ── Tests: coverage ───────────────────────────────────────────────────────────

class TestCoverage:
    def test_all_claims_cited_gives_one(self):
        claims = _make_claims(("C0001", "C0002"))
        v = _make_verified([
            ("A.", ["C0001"]),
            ("B.", ["C0002"]),
        ], claims)
        assert coverage(v, claims) == pytest.approx(1.0)

    def test_no_claims_cited_gives_zero(self):
        claims = _make_claims(("C0001", "C0002"))
        v = _make_verified([("A.", ["BAD"])], claims)
        assert coverage(v, claims) == pytest.approx(0.0)

    def test_half_cited(self):
        claims = _make_claims(("C0001", "C0002"))
        v = _make_verified([("A.", ["C0001"])], claims)
        # C0001 cited (1 out of 2)
        assert coverage(v, claims) == pytest.approx(0.5)

    def test_empty_claims_returns_zero(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"])], claims)
        assert coverage(v, []) == pytest.approx(0.0)

    def test_returns_float_in_unit_interval(self):
        claims = _make_claims()
        v = _make_verified([("A.", ["C0001"])], claims)
        c = coverage(v, claims)
        assert isinstance(c, float)
        assert 0.0 <= c <= 1.0


# ── Tests: auroc ──────────────────────────────────────────────────────────────

class TestAuroc:
    def test_perfect_predictions_give_one(self):
        labels = [0, 0, 1, 1]
        scores = [0.0, 0.0, 1.0, 1.0]
        result = auroc(labels, scores)
        assert result == pytest.approx(1.0)

    def test_inverted_predictions_give_zero(self):
        labels = [0, 0, 1, 1]
        scores = [1.0, 1.0, 0.0, 0.0]
        result = auroc(labels, scores)
        assert result == pytest.approx(0.0)

    def test_random_predictions_near_half(self):
        # All same score → 0.5
        labels = [0, 1, 0, 1]
        scores = [0.5, 0.5, 0.5, 0.5]
        result = auroc(labels, scores)
        assert result == pytest.approx(0.5)

    def test_single_label_returns_none(self):
        labels = [1, 1, 1]
        scores = [1.0, 0.5, 0.0]
        assert auroc(labels, scores) is None

    def test_fewer_than_two_samples_returns_none(self):
        assert auroc([1], [1.0]) is None

    def test_empty_returns_none(self):
        assert auroc([], []) is None

    def test_returns_float_when_valid(self):
        result = auroc([0, 1], [0.0, 1.0])
        assert isinstance(result, float)


# ── Tests: sensitivity_specificity ───────────────────────────────────────────

class TestSensitivitySpecificity:
    def test_all_tp_gives_sensitivity_one(self):
        labels = [1, 1]
        preds  = [1, 1]
        sens, spec = sensitivity_specificity(labels, preds)
        assert sens == pytest.approx(1.0)

    def test_all_tn_gives_specificity_one(self):
        labels = [0, 0]
        preds  = [0, 0]
        sens, spec = sensitivity_specificity(labels, preds)
        assert spec == pytest.approx(1.0)

    def test_all_fn_gives_sensitivity_zero(self):
        labels = [1, 1]
        preds  = [0, 0]
        sens, spec = sensitivity_specificity(labels, preds)
        assert sens == pytest.approx(0.0)

    def test_all_fp_gives_specificity_zero(self):
        labels = [0, 0]
        preds  = [1, 1]
        sens, spec = sensitivity_specificity(labels, preds)
        assert spec == pytest.approx(0.0)

    def test_mixed_balanced(self):
        labels = [1, 1, 0, 0]
        preds  = [1, 0, 0, 1]  # TP=1, FN=1 → sens=0.5; TN=1, FP=1 → spec=0.5
        sens, spec = sensitivity_specificity(labels, preds)
        assert sens == pytest.approx(0.5)
        assert spec == pytest.approx(0.5)

    def test_returns_tuple_of_floats(self):
        result = sensitivity_specificity([0, 1], [0, 1])
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(x, float) for x in result)

    def test_no_positives_sensitivity_zero(self):
        labels = [0, 0, 0]
        preds  = [0, 0, 1]
        sens, spec = sensitivity_specificity(labels, preds)
        assert sens == pytest.approx(0.0)

    def test_no_negatives_specificity_zero(self):
        labels = [1, 1, 1]
        preds  = [1, 0, 1]
        sens, spec = sensitivity_specificity(labels, preds)
        assert spec == pytest.approx(0.0)


# ── Tests: compute_metrics_table ──────────────────────────────────────────────

class TestComputeMetricsTable:
    """Uses a minimal stub BaselineResult to avoid importing baselines."""

    class _FakeResult:
        def __init__(self, pid, cond, g, h, cov, conf, diag="unknown", risk=0.0,
                     det_risk=0.5):
            self.patient_id = pid
            self.condition = cond
            self.groundedness_score = g
            self.hallucination_rate = h
            self.coverage = cov
            self.confidence = conf
            self.predicted_diagnosis = diag
            self.predicted_risk_score = risk
            self.deterministic_risk_score = det_risk
            self.n_candidate_claims = 10
            self.claims = [1, 2, 3]

    def _results(self, n=3):
        return [
            self._FakeResult(f"p{i}", "full_pipeline", 0.8, 0.2, 0.5, "high", diag="positive", risk=0.9)
            for i in range(n)
        ]

    def test_returns_metrics_table(self):
        results = self._results()
        labels = {f"p{i}": 1 for i in range(3)}
        table = compute_metrics_table(results, labels)
        assert isinstance(table, MetricsTable)

    def test_condition_echoed(self):
        results = self._results()
        table = compute_metrics_table(results, {})
        assert table.condition == "full_pipeline"

    def test_n_patients_correct(self):
        results = self._results(5)
        table = compute_metrics_table(results, {})
        assert table.n_patients == 5

    def test_mean_groundedness_correct(self):
        results = self._results(2)
        table = compute_metrics_table(results, {})
        assert table.mean_groundedness == pytest.approx(0.8)

    def test_mean_hallucination_correct(self):
        results = self._results(2)
        table = compute_metrics_table(results, {})
        assert table.mean_hallucination_rate == pytest.approx(0.2)

    def test_empty_results_returns_zero_table(self):
        table = compute_metrics_table([], {})
        assert table.n_patients == 0
        assert table.mean_groundedness == pytest.approx(0.0)
        assert table.auroc is None

    def test_single_label_auroc_is_none(self):
        """AUROC is None when all patients have the same diagnosis label."""
        results = self._results(10)
        labels = {f"p{i}": 1 for i in range(10)}   # all Demented
        table = compute_metrics_table(results, labels)
        assert table.auroc is None
        assert table.sensitivity is None
        assert table.specificity is None

    def test_two_label_auroc_is_float(self):
        results = [
            self._FakeResult(f"p{i}", "full_pipeline", 0.9, 0.1, 0.6, "high", diag="positive", risk=0.9)
            for i in range(5)
        ] + [
            self._FakeResult(f"p{i}", "full_pipeline", 0.1, 0.9, 0.1, "low", diag="negative", risk=0.1)
            for i in range(5, 10)
        ]
        labels = {f"p{i}": 1 if i < 5 else 0 for i in range(10)}
        table = compute_metrics_table(results, labels)
        assert isinstance(table.auroc, float)

    def test_fields_are_floats_or_none(self):
        results = self._results(10)
        labels = {f"p{i}": 0 if i < 5 else 1 for i in range(10)}
        table = compute_metrics_table(results, labels)
        for field in ("mean_groundedness", "mean_hallucination_rate", "mean_coverage", "mean_semantic_groundedness"):
            assert isinstance(getattr(table, field), float)


# ── Tests: deterministic_risk_score ───────────────────────────────────────────

class TestDeterministicRiskScore:
    def test_bounds(self):
        """Score is always within [0, 1] across the full MMSE/nWBV range."""
        for mmse in range(0, 31):
            for nwbv in (0.55, 0.65, 0.72, 0.80, 0.90):
                s = deterministic_risk_score(float(mmse), nwbv)
                assert 0.0 <= s <= 1.0

    def test_monotonic_in_mmse(self):
        """Lower MMSE must not produce a lower risk (holding nWBV fixed)."""
        prev = -1.0
        for mmse in range(30, -1, -1):   # high → low MMSE
            s = deterministic_risk_score(float(mmse), 0.75)
            assert s >= prev - 1e-9, f"non-monotonic at MMSE={mmse}"
            prev = s

    def test_monotonic_in_nwbv(self):
        """Lower nWBV must not produce a lower risk (holding MMSE fixed)."""
        prev = -1.0
        for nwbv in [0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55]:  # high → low
            s = deterministic_risk_score(20.0, nwbv)
            assert s >= prev - 1e-9, f"non-monotonic at nWBV={nwbv}"
            prev = s

    def test_low_mmse_high_risk(self):
        assert deterministic_risk_score(3.0, 0.65) > 0.5

    def test_normal_low_risk(self):
        assert deterministic_risk_score(30.0, 0.82) < 0.15

    def test_missing_both_is_neutral(self):
        assert deterministic_risk_score(None, None) == 0.5

    def test_missing_one_uses_other(self):
        """A single available field still yields a valid, sensible score."""
        assert deterministic_risk_score(2.0, None) > 0.5     # very low MMSE
        assert deterministic_risk_score(None, 0.62) > 0.5    # low brain volume
        assert deterministic_risk_score(30.0, None) < 0.15   # normal MMSE

    def test_ignores_label_fields(self):
        """The function signature admits only MMSE/nWBV — never CDR/Group.

        This guards the leakage-free property: the score cannot depend on the
        label or its clinical proxy because they are not inputs at all.
        """
        import inspect
        params = set(inspect.signature(deterministic_risk_score).parameters)
        assert params == {"mmse", "nwbv"}


# ── Tests: print_metrics_table ────────────────────────────────────────────────

class TestPrintMetricsTable:
    def test_does_not_raise(self, capsys):
        table = MetricsTable(
            condition="full_pipeline",
            n_patients=5,
            mean_groundedness=0.85,
            mean_hallucination_rate=0.15,
            mean_coverage=0.60,
            mean_no_evidence_rate=0.0,
            mean_semantic_groundedness=0.80,
            auroc=0.78,
            sensitivity=0.80,
            specificity=0.75,
        )
        print_metrics_table(table)
        captured = capsys.readouterr()
        assert "full_pipeline" in captured.out
        assert "0.8500" in captured.out

    def test_none_values_printed_as_na(self, capsys):
        table = MetricsTable(
            condition="llm_only",
            n_patients=3,
            mean_groundedness=0.0,
            mean_hallucination_rate=1.0,
            mean_coverage=0.0,
            mean_no_evidence_rate=1.0,
            mean_semantic_groundedness=0.0,
            auroc=None,
            sensitivity=None,
            specificity=None,
        )
        print_metrics_table(table)
        captured = capsys.readouterr()
        assert "N/A" in captured.out


# ── Tests: bootstrap_ci ───────────────────────────────────────────────────────

class TestBootstrapCi:
    def test_none_for_fewer_than_two_values(self):
        assert bootstrap_ci([]) is None
        assert bootstrap_ci([0.5]) is None

    def test_returns_tuple_for_two_or_more_values(self):
        ci = bootstrap_ci([0.5, 0.6, 0.7, 0.8])
        assert isinstance(ci, tuple)
        assert len(ci) == 2

    def test_lower_bound_le_upper_bound(self):
        lo, hi = bootstrap_ci([0.1, 0.9, 0.5, 0.4, 0.6])
        assert lo <= hi

    def test_ci_brackets_the_sample_mean_for_constant_values(self):
        # All-identical values -> every bootstrap resample has the same mean.
        lo, hi = bootstrap_ci([0.7] * 10)
        assert lo == pytest.approx(0.7)
        assert hi == pytest.approx(0.7)

    def test_deterministic_given_seed(self):
        values = [0.2, 0.9, 0.5, 0.3, 0.6, 0.7]
        ci1 = bootstrap_ci(values, seed=7)
        ci2 = bootstrap_ci(values, seed=7)
        assert ci1 == ci2

    def test_ci_within_data_range(self):
        values = [0.2, 0.4, 0.6, 0.8]
        lo, hi = bootstrap_ci(values)
        assert min(values) <= lo <= hi <= max(values)


# ── Tests: CONFIDENCE_TO_SCORE ────────────────────────────────────────────────

class TestConfidenceToScore:
    def test_high_maps_to_one(self):
        assert CONFIDENCE_TO_SCORE["high"] == 1.0

    def test_medium_maps_to_half(self):
        assert CONFIDENCE_TO_SCORE["medium"] == 0.5

    def test_low_maps_to_zero(self):
        assert CONFIDENCE_TO_SCORE["low"] == 0.0
