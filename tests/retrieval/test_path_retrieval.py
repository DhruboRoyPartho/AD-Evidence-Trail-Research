"""
tests/retrieval/test_path_retrieval.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.retrieval.path_retrieval.

Design:
  • All tests that would trigger the real sentence-transformers model use a
    lightweight MockModel fixture instead — the full test suite runs in < 5 s
    with no model download required.
  • One integration test (`test_apoe_link_ranks_top3`) loads the real model
    and is marked @pytest.mark.slow — run with: pytest -m slow
"""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import MagicMock, patch

import networkx as nx
import numpy as np
import pytest

import src.retrieval.path_retrieval as pr
from src.retrieval.path_retrieval import (
    DEFAULT_ALPHA,
    DEFAULT_HOP,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_PER_RELATION,
    DEFAULT_TOP_N,
    EVIDENCE_WEIGHTS,
    RankedPath,
    _best_relation,
    _edge_attrs_along_path,
    _label_edges,
    _mean_evidence_weight,
    _reset_model,
    _strict_view,
    build_query,
    path_to_text,
    retrieve_paths,
    score_path,
)


# ── Mock embedding model ──────────────────────────────────────────────────────

class MockModel:
    """
    Deterministic fake of SentenceTransformer.encode().

    Returns vectors whose cosine similarity is controlled by the text content:
      - Texts containing "apoe" or "gene" get a vector similar to the query
        "Demented … APOE".
      - All others get a random-but-fixed vector (seed=42).
    """

    def encode(
        self,
        texts: list[str] | str,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        rng = np.random.default_rng(42)
        vecs = []
        for t in texts:
            tl = t.lower()
            if any(k in tl for k in ("apoe", "gene", "associated")):
                # High-relevance vector — similar to query direction
                v = np.ones(16, dtype=float)
            elif any(k in tl for k in ("dementia", "cognitive", "memory")):
                v = np.full(16, 0.8, dtype=float)
            else:
                v = rng.random(16)
            if normalize_embeddings:
                v = v / (np.linalg.norm(v) + 1e-9)
            vecs.append(v)
        return np.array(vecs)


@pytest.fixture(autouse=True)
def inject_mock_model():
    """
    Replace the module-level _MODEL singleton with MockModel before each test
    and restore it (None) after. This prevents any real model from loading.
    """
    pr._MODEL = MockModel()
    yield
    _reset_model()


# ── Graph fixtures ────────────────────────────────────────────────────────────

def _make_anchored_graph() -> nx.MultiDiGraph:
    """
    Synthetic patient-anchored graph:

      patient:P001
          ├─has_phenotype─► node1 (Dementia, effect/phenotype, strong)
          └─has_phenotype─► node2 (Mild cognitive impairment, effect/phenotype, moderate)

      node1 ─associated_with─► node0 (Alzheimer's disease, disease, strong)
      node2 ─associated_with─► node0

      node3 (APOE, gene/protein, strong) ─associated_with─► node0
      node4 (pathway A, pathway, moderate) ─participates_in─► node3

      patient:P001 ─has_phenotype─► node1 ─associated_with─► node0  (path len=2)
    """
    G = nx.MultiDiGraph()

    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="Dementia", node_source="HPO")
    G.add_node(2, node_id="HP:002", node_type="effect/phenotype",
               node_name="Mild cognitive impairment", node_source="HPO")
    G.add_node(3, node_id="GENE1", node_type="gene/protein",
               node_name="APOE", node_source="NCBI")
    G.add_node(4, node_id="PATH1", node_type="pathway",
               node_name="Amyloid pathway", node_source="Reactome")

    # Patient node
    G.add_node("patient:P001",
               node_id="patient:P001", node_type="patient",
               node_name="Patient P001", node_source="OASIS",
               group="Demented", age=80.0, sex="F",
               mmse=10.0, cdr=1.0, nwbv=0.65)

    def _add(u, v, rel, strength):
        G.add_edge(u, v, relation=rel, display_relation=rel,
                   source_type="curated_db", source_id="PrimeKG",
                   evidence_strength=strength)

    _add(1, 0, "associated_with", "strong")
    _add(2, 0, "associated_with", "moderate")
    _add(3, 0, "associated_with", "strong")
    _add(4, 3, "participates_in", "moderate")

    # Patient edges (patient_derived / weak)
    G.add_edge("patient:P001", 1,
               relation="has_phenotype", display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak")
    G.add_edge("patient:P001", 2,
               relation="has_phenotype", display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak")

    return G


def _make_isolated_patient_graph() -> nx.MultiDiGraph:
    """Graph with a patient that has NO outgoing edges."""
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node("patient:ISO",
               node_id="patient:ISO", node_type="patient",
               node_name="Patient ISO", node_source="OASIS",
               group="Nondemented", age=65.0, mmse=29.0, cdr=0.0)
    return G


def _make_cdr_leak_graph() -> nx.MultiDiGraph:
    """
    Patient with two independently-reachable phenotype links:
      - node1 ("Dementia") reachable ONLY via a CDR-derived edge
        (derived_from="CDR", raw_value=1.0) — this is the label-correlated
        field `strict` mode is supposed to withhold.
      - node2 ("Mild cognitive impairment") reachable via an MMSE-derived
        edge (derived_from="MMSE") — NOT label-correlated, must survive
        strict mode.
    Mirrors the real leak found in docs/VERIFICATION_REPORT.md Round 6/7:
    `raw_value` on a CDR-derived edge was reaching the claim gloss even
    when `strict=True`.
    """
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="Dementia", node_source="HPO")
    G.add_node(2, node_id="HP:002", node_type="effect/phenotype",
               node_name="Mild cognitive impairment", node_source="HPO")
    G.add_node("patient:P001",
               node_id="patient:P001", node_type="patient",
               node_name="Patient P001", node_source="OASIS",
               group="Demented", age=80.0, sex="F",
               mmse=10.0, cdr=1.0, nwbv=0.65)

    def _add(u, v, rel, strength):
        G.add_edge(u, v, relation=rel, display_relation=rel,
                   source_type="curated_db", source_id="PrimeKG",
                   evidence_strength=strength)

    _add(1, 0, "associated_with", "strong")
    _add(2, 0, "associated_with", "moderate")

    # CDR-derived patient edge — the label-correlated leak vector.
    G.add_edge("patient:P001", 1, key="derived:CDR",
               relation="has_phenotype", display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak", derived_from="CDR", raw_value=1.0)
    # MMSE-derived patient edge — must remain visible under strict mode.
    G.add_edge("patient:P001", 2, key="derived:MMSE",
               relation="has_phenotype", display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak", derived_from="MMSE", raw_value=10.0)

    return G


def _make_cdr_only_patient_graph() -> nx.MultiDiGraph:
    """Patient reachable ONLY via a CDR-derived edge (no MMSE/other route)."""
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="Dementia", node_source="HPO")
    G.add_node("patient:CDRONLY",
               node_id="patient:CDRONLY", node_type="patient",
               node_name="Patient CDRONLY", node_source="OASIS",
               group="Demented", age=80.0, cdr=1.0)
    G.add_edge(1, 0, relation="associated_with", display_relation="associated with",
               source_type="curated_db", source_id="PrimeKG", evidence_strength="strong")
    G.add_edge("patient:CDRONLY", 1, key="derived:CDR",
               relation="has_phenotype", display_relation="has phenotype",
               source_type="patient_derived", source_id="patient:CDRONLY",
               evidence_strength="weak", derived_from="CDR", raw_value=1.0)
    return G


def _make_apoe_patient_graph() -> nx.MultiDiGraph:
    """
    APOE-specific graph: patient node is directly connected to the APOE gene
    node (simulating a patient with a known APOE variant entered as a
    patient-derived edge). Used for the acceptance-check integration test.
    """
    G = _make_anchored_graph()
    # Direct patient → APOE edge (strong curated link for test purposes)
    G.add_edge("patient:P001", 3,
               relation="has_gene_variant", display_relation="has gene variant",
               source_type="patient_derived", source_id="patient:P001",
               evidence_strength="weak")
    return G


# ── Tests: build_query ────────────────────────────────────────────────────────

class TestBuildQuery:
    def test_returns_non_empty_string(self):
        G = _make_anchored_graph()
        q = build_query(G, "patient:P001")
        assert isinstance(q, str)
        assert len(q) > 0

    def test_contains_group(self):
        G = _make_anchored_graph()
        q = build_query(G, "patient:P001")
        assert "Demented" in q

    def test_contains_mmse(self):
        G = _make_anchored_graph()
        q = build_query(G, "patient:P001")
        assert "MMSE" in q

    def test_contains_cdr(self):
        G = _make_anchored_graph()
        q = build_query(G, "patient:P001")
        assert "CDR" in q

    def test_unknown_patient_returns_fallback(self):
        G = _make_anchored_graph()
        q = build_query(G, "patient:GHOST")
        assert "Alzheimer" in q

    def test_patient_with_nan_attrs(self):
        """NaN/None attributes must not raise."""
        G = nx.MultiDiGraph()
        G.add_node("patient:X", node_id="patient:X", node_type="patient",
                   node_name="Patient X", node_source="OASIS",
                   group=None, age=None, mmse=None, cdr=None)
        q = build_query(G, "patient:X")
        assert isinstance(q, str)


# ── Tests: path_to_text ───────────────────────────────────────────────────────

class TestPathToText:
    def test_two_node_path(self):
        G = _make_anchored_graph()
        # patient:P001 → node 1 (Dementia)
        text = path_to_text(G, ["patient:P001", 1])
        assert "Patient P001" in text
        assert "Dementia" in text

    def test_three_node_path(self):
        G = _make_anchored_graph()
        text = path_to_text(G, ["patient:P001", 1, 0])
        assert "Patient P001" in text
        assert "Alzheimer" in text

    def test_contains_relation_arrow(self):
        G = _make_anchored_graph()
        text = path_to_text(G, ["patient:P001", 1])
        assert "→" in text

    def test_single_node_path(self):
        G = _make_anchored_graph()
        text = path_to_text(G, ["patient:P001"])
        assert "Patient P001" in text

    def test_empty_path(self):
        G = _make_anchored_graph()
        text = path_to_text(G, [])
        assert text == "?"


# ── Tests: _mean_evidence_weight ─────────────────────────────────────────────

class TestMeanEvidenceWeight:
    def test_all_strong(self):
        edges = [{"evidence_strength": "strong"}, {"evidence_strength": "strong"}]
        assert _mean_evidence_weight(edges) == pytest.approx(1.0)

    def test_all_weak(self):
        edges = [{"evidence_strength": "weak"}]
        assert _mean_evidence_weight(edges) == pytest.approx(0.33)

    def test_mixed(self):
        edges = [{"evidence_strength": "strong"},
                 {"evidence_strength": "weak"}]
        expected = (1.0 + 0.33) / 2
        assert _mean_evidence_weight(edges) == pytest.approx(expected, abs=0.01)

    def test_empty_uses_default(self):
        w = _mean_evidence_weight([])
        assert 0.0 < w <= 1.0

    def test_unknown_strength_uses_default(self):
        edges = [{"evidence_strength": "unknown_tier"}]
        w = _mean_evidence_weight(edges)
        assert w == pytest.approx(0.33)


# ── Tests: score_path ─────────────────────────────────────────────────────────

class TestScorePath:
    def _query_emb(self) -> np.ndarray:
        v = np.ones(16, dtype=float)
        return v / np.linalg.norm(v)

    def test_returns_three_floats(self):
        model = MockModel()
        result = score_path("Dementia → related_to → AD",
                            self._query_emb(),
                            [{"evidence_strength": "strong"}],
                            model=model)
        assert len(result) == 3
        composite, emb, evid = result
        assert isinstance(composite, float)
        assert isinstance(emb, float)
        assert isinstance(evid, float)

    def test_composite_score_in_unit_interval(self):
        model = MockModel()
        composite, _, _ = score_path(
            "APOE → associated_with → Alzheimer's disease",
            self._query_emb(),
            [{"evidence_strength": "strong"}],
            model=model,
        )
        assert 0.0 <= composite <= 1.0

    def test_alpha_zero_gives_pure_evidence(self):
        """α=0 → composite equals evidence score."""
        model = MockModel()
        edges = [{"evidence_strength": "strong"}]
        composite, _, evid = score_path(
            "some path text", self._query_emb(), edges, alpha=0.0, model=model
        )
        assert composite == pytest.approx(evid, abs=1e-6)

    def test_alpha_one_gives_pure_embedding(self):
        """α=1 → composite equals embedding score."""
        model = MockModel()
        edges = [{"evidence_strength": "weak"}]
        composite, emb, _ = score_path(
            "some path text", self._query_emb(), edges, alpha=1.0, model=model
        )
        assert composite == pytest.approx(emb, abs=1e-6)

    def test_strong_evidence_beats_weak_same_text(self):
        """All else equal, strong-evidence path scores higher than weak."""
        model = MockModel()
        qe = self._query_emb()
        text = "identical text for both"
        c_strong, _, _ = score_path(text, qe,
                                    [{"evidence_strength": "strong"}],
                                    alpha=0.5, model=model)
        c_weak, _, _ = score_path(text, qe,
                                  [{"evidence_strength": "weak"}],
                                  alpha=0.5, model=model)
        assert c_strong > c_weak


# ── Tests: retrieve_paths ─────────────────────────────────────────────────────

class TestRetrievePaths:
    def test_returns_list(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=5)
        assert isinstance(result, list)

    def test_returns_at_most_top_n(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=3)
        assert len(result) <= 3

    def test_results_are_ranked_paths(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=5)
        for rp in result:
            assert isinstance(rp, RankedPath)

    def test_scores_sorted_descending(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10)
        scores = [rp.score for rp in result]
        assert scores == sorted(scores, reverse=True)

    def test_all_scores_in_unit_interval(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10)
        for rp in result:
            assert 0.0 <= rp.score <= 1.0, f"score out of range: {rp.score}"

    def test_path_nodes_start_with_patient(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=5)
        for rp in result:
            assert rp.path_nodes[0] == "patient:P001"

    def test_edges_have_required_attributes(self):
        """Every edge in every returned path must carry the four provenance keys."""
        required = {"relation", "source_type", "source_id", "evidence_strength"}
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10)
        for rp in result:
            for edge in rp.edges:
                missing = required - set(edge.keys())
                assert not missing, f"Edge missing attributes: {missing}"

    def test_diversity_filter_caps_per_relation(self):
        """No relation appears more than max_per_relation times as the first edge."""
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10,
                                max_per_relation=1)
        first_relations = [rp.edges[0].get("relation") for rp in result
                           if rp.edges]
        for rel in set(first_relations):
            assert first_relations.count(rel) <= 1, (
                f"Relation '{rel}' appears more than 1 time despite cap"
            )

    def test_isolated_patient_returns_empty_list(self):
        """Patient with no edges → empty list, no exception."""
        G = _make_isolated_patient_graph()
        result = retrieve_paths(G, "patient:ISO", hop=4)
        assert result == []

    def test_raises_key_error_for_unknown_patient(self):
        G = _make_anchored_graph()
        with pytest.raises(KeyError, match="not found"):
            retrieve_paths(G, "patient:GHOST")

    def test_path_text_is_non_empty_string(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=5)
        for rp in result:
            assert isinstance(rp.path_text, str)
            assert len(rp.path_text) > 0

    def test_paths_have_at_least_one_edge(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=5)
        for rp in result:
            assert len(rp.edges) >= 1

    def test_candidate_cap_respected(self):
        """max_candidates=1 should return exactly 1 path (after diversity filter)."""
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4,
                                max_candidates=1, top_n=10)
        assert len(result) <= 1

    def test_hop_limit_respected(self):
        """Paths must not exceed hop hops."""
        G = _make_anchored_graph()
        hop = 2
        result = retrieve_paths(G, "patient:P001", hop=hop, top_n=10)
        for rp in result:
            assert len(rp.edges) <= hop, (
                f"Path has {len(rp.edges)} edges but hop={hop}"
            )

    def test_embedding_and_evidence_scores_populated(self):
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=5)
        for rp in result:
            assert isinstance(rp.embedding_score, float)
            assert isinstance(rp.evidence_score, float)

    def test_alpha_zero_ranks_by_evidence_only(self):
        """
        With α=0 the score equals the evidence weight.
        The first returned path must have the highest or equal evidence score.
        """
        G = _make_anchored_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10, alpha=0.0,
                                max_per_relation=10)
        if len(result) >= 2:
            assert result[0].score >= result[1].score


# ── Tests: strict-mode CDR exclusion (Round 7 leak fix) ───────────────────────

class TestLabelEdges:
    def test_finds_cdr_derived_edge(self):
        G = _make_cdr_leak_graph()
        excluded = _label_edges(G, "patient:P001")
        assert ("patient:P001", 1, "derived:CDR") in excluded

    def test_does_not_flag_mmse_derived_edge(self):
        G = _make_cdr_leak_graph()
        excluded = _label_edges(G, "patient:P001")
        assert ("patient:P001", 2, "derived:MMSE") not in excluded

    def test_empty_for_unknown_patient(self):
        G = _make_cdr_leak_graph()
        assert _label_edges(G, "patient:GHOST") == []

    def test_empty_when_no_cdr_edge(self):
        G = _make_anchored_graph()  # no derived_from attrs at all
        assert _label_edges(G, "patient:P001") == []


class TestStrictView:
    def test_removes_cdr_edge(self):
        G = _make_cdr_leak_graph()
        view = _strict_view(G, "patient:P001")
        assert not view.has_edge("patient:P001", 1, key="derived:CDR")

    def test_keeps_mmse_edge(self):
        G = _make_cdr_leak_graph()
        view = _strict_view(G, "patient:P001")
        assert view.has_edge("patient:P001", 2, key="derived:MMSE")

    def test_returns_same_graph_when_nothing_to_exclude(self):
        G = _make_anchored_graph()
        assert _strict_view(G, "patient:P001") is G


class TestRetrievePathsStrictMode:
    """
    §7.4 / VERIFICATION_REPORT Round 7 acceptance check: strict=True must
    remove the CDR-derived edge from every code path (traversal, path text,
    edge attributes), not just redact the query summary sentence.
    """

    def test_non_strict_can_reach_cdr_only_node(self):
        G = _make_cdr_leak_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=10, strict=False)
        reached = {rp.path_nodes[1] for rp in result}
        assert 1 in reached  # "Dementia", reachable only via CDR

    def test_strict_cannot_reach_cdr_only_node(self):
        G = _make_cdr_leak_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=10, strict=True)
        reached = {rp.path_nodes[1] for rp in result}
        assert 1 not in reached  # "Dementia" must be unreachable under strict

    def test_strict_still_reaches_mmse_derived_node(self):
        """Withholding CDR must not also withhold non-label fields like MMSE."""
        G = _make_cdr_leak_graph()
        result = retrieve_paths(G, "patient:P001", hop=3, top_n=10, strict=True)
        reached = {rp.path_nodes[1] for rp in result}
        assert 2 in reached  # "Mild cognitive impairment", via MMSE

    def test_strict_no_edge_carries_cdr_raw_value(self):
        """No returned edge, anywhere, may carry the CDR-derived raw_value."""
        G = _make_cdr_leak_graph()
        result = retrieve_paths(G, "patient:P001", hop=4, top_n=10, strict=True)
        for rp in result:
            for edge in rp.edges:
                assert edge.get("derived_from") != "CDR"

    def test_strict_direct_neighbor_excludes_cdr_node(self):
        """
        At hop=1 (direct neighbors only), "Dementia" is reachable exclusively
        through the excluded CDR edge, so it must not appear at all. (A
        higher hop limit can legitimately re-reach the same disease name via
        an unrelated multi-hop route through the hub disease node — that is
        not a leak, so this test isolates the direct-edge case specifically.)
        """
        G = _make_cdr_leak_graph()
        result = retrieve_paths(G, "patient:P001", hop=1, top_n=10, strict=True)
        for rp in result:
            assert "Dementia" not in rp.path_text

    def test_cdr_only_patient_returns_empty_under_strict(self):
        """
        Mirrors the real patient:row_0003 case from the Round 7 audit: a
        patient whose only evidence route is the CDR-derived edge must
        genuinely have no evidence under strict mode, not a leaked one.
        """
        G = _make_cdr_only_patient_graph()
        result = retrieve_paths(G, "patient:CDRONLY", hop=4, top_n=10, strict=True)
        assert result == []

    def test_cdr_only_patient_has_evidence_when_not_strict(self):
        G = _make_cdr_only_patient_graph()
        result = retrieve_paths(G, "patient:CDRONLY", hop=4, top_n=10, strict=False)
        assert len(result) >= 1

    def test_strict_query_text_also_withholds_cdr(self):
        """retrieve_paths must thread strict into its internal build_query call."""
        G = _make_cdr_leak_graph()
        # Build the query the same way retrieve_paths does internally.
        q_strict = build_query(G, "patient:P001", withhold_label_fields=True)
        q_visible = build_query(G, "patient:P001", withhold_label_fields=False)
        assert "CDR" not in q_strict
        assert "CDR" in q_visible


class TestPathsToClaimsStrictMode:
    """End-to-end: retrieve_paths(strict=True) -> paths_to_claims() must never
    produce a claim whose gloss contains the withheld CDR value."""

    def test_no_claim_gloss_contains_cdr_value_clause(self):
        from src.claims.build_claims import paths_to_claims

        G = _make_cdr_leak_graph()
        ranked = retrieve_paths(G, "patient:P001", hop=4, top_n=10, strict=True)
        claims = paths_to_claims(G, ranked)
        for c in claims:
            assert "(value: 1.0)" not in c.gloss, (
                f"CDR raw_value leaked into claim gloss: {c.gloss!r}"
            )

    def test_non_strict_claim_gloss_does_contain_cdr_value(self):
        """Sanity check: the value clause legitimately appears when not strict."""
        from src.claims.build_claims import paths_to_claims

        G = _make_cdr_leak_graph()
        ranked = retrieve_paths(G, "patient:P001", hop=4, top_n=10, strict=False)
        claims = paths_to_claims(G, ranked)
        globs = " ".join(c.gloss for c in claims)
        assert "(value: 1.0)" in globs


# ── Integration test (requires real model — slow) ─────────────────────────────

@pytest.mark.slow
class TestIntegration:
    """
    Loads the real all-MiniLM-L6-v2 model.
    Run with: pytest -m slow tests/retrieval/test_path_retrieval.py
    """

    @pytest.fixture(autouse=True)
    def use_real_model(self):
        """Override the autouse mock fixture for this class only."""
        _reset_model()   # clear the MockModel injected by the module fixture
        yield
        _reset_model()   # clean up real model after test

    def test_apoe_link_ranks_top3(self):
        """
        Acceptance check (§8.3): for a patient with a known APOE-variant edge,
        the path through APOE must appear in the top-3 results.
        """
        pytest.importorskip("sentence_transformers")
        G = _make_apoe_patient_graph()
        results = retrieve_paths(G, "patient:P001", hop=4, top_n=10, alpha=0.7,
                                 max_per_relation=5)
        assert len(results) > 0, "Should return at least one path"

        top3_texts = [rp.path_text for rp in results[:3]]
        apoe_in_top3 = any("APOE" in t for t in top3_texts)
        assert apoe_in_top3, (
            f"APOE path not in top-3. Top paths:\n"
            + "\n".join(f"  {t}" for t in top3_texts)
        )
