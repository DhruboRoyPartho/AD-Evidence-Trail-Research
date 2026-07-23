"""
tests/claims/test_build_claims.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.claims.build_claims.

All tests use synthetic in-memory fixtures — no real graph pickle, no LLM.
"""

from __future__ import annotations

import networkx as nx
import pytest

from src.claims.build_claims import (
    GLOSS_TEMPLATE,
    SOURCE_TYPE_TO_STRENGTH,
    Claim,
    _derive_strength,
    _make_gloss,
    _node_id,
    _node_name,
    edge_to_claim,
    paths_to_claims,
    verify_gloss,
)
from src.retrieval.path_retrieval import RankedPath


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_graph() -> nx.MultiDiGraph:
    """
    Small anchored graph with three node types and representative edges:
      0  Alzheimer's disease  (disease)
      1  Dementia             (effect/phenotype)
      2  APOE                 (gene/protein)
      3  Amyloid pathway      (pathway)
      patient:P001            (patient)
    """
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="Dementia", node_source="HPO")
    G.add_node(2, node_id="GENE1", node_type="gene/protein",
               node_name="APOE", node_source="NCBI")
    G.add_node(3, node_id="PATH1", node_type="pathway",
               node_name="Amyloid pathway", node_source="Reactome")
    G.add_node("patient:P001",
               node_id="patient:P001", node_type="patient",
               node_name="Patient P001", node_source="OASIS",
               group="Demented", mmse=10.0, cdr=1.0)

    def _add(u, v, rel, stype, sid, strength):
        G.add_edge(u, v, relation=rel, display_relation=rel,
                   source_type=stype, source_id=sid,
                   evidence_strength=strength)

    _add(1, 0, "associated_with", "curated_db", "PrimeKG", "strong")
    _add(2, 0, "associated_with", "curated_db", "PrimeKG", "strong")
    _add(3, 2, "participates_in", "curated_db", "PrimeKG", "moderate")
    _add("patient:P001", 1, "has_phenotype",
         "patient_derived", "patient:P001", "weak")
    _add("patient:P001", 2, "has_gene_variant",
         "patient_derived", "patient:P001", "weak")
    return G


def _make_ranked_path(G, path_nodes) -> RankedPath:
    """Helper: build a synthetic RankedPath for a given node sequence."""
    from src.retrieval.path_retrieval import _edge_attrs_along_path, path_to_text
    edges = _edge_attrs_along_path(G, path_nodes)
    text = path_to_text(G, path_nodes)
    return RankedPath(
        path_nodes=path_nodes,
        edges=edges,
        score=0.9,
        embedding_score=0.85,
        evidence_score=0.80,
        path_text=text,
    )


# ── Tests: Claim dataclass ────────────────────────────────────────────────────

class TestClaim:
    def test_all_fields_present(self):
        c = Claim(
            claim_id="C0001",
            subject="D000544",
            relation="associated_with",
            object="HP:001",
            source_type="curated_db",
            source_id="PrimeKG",
            evidence_strength="strong",
            gloss="A is linked to B via associated_with [source: PrimeKG]",
        )
        for attr in ["claim_id", "subject", "relation", "object",
                     "source_type", "source_id", "evidence_strength", "gloss"]:
            assert hasattr(c, attr), f"Missing field: {attr}"

    def test_all_fields_are_strings(self):
        c = Claim("C0001", "D1", "rel", "D2", "curated_db", "PK", "strong", "gloss")
        for attr in ["claim_id", "subject", "relation", "object",
                     "source_type", "source_id", "evidence_strength", "gloss"]:
            assert isinstance(getattr(c, attr), str), (
                f"Field '{attr}' must be str, got {type(getattr(c, attr))}"
            )

    def test_gloss_non_empty(self):
        c = Claim("C0001", "A", "r", "B", "curated_db", "PK", "strong",
                  "A is linked to B via r [source: PK]")
        assert len(c.gloss) > 0

    def test_render_gloss_matches_template(self):
        c = Claim("C0001", "D000544", "associated_with", "HP:001",
                  "curated_db", "PrimeKG", "strong",
                  "Alzheimer's disease is linked to Dementia via associated_with [source: PrimeKG]")
        re_rendered = c.render_gloss("Alzheimer's disease", "Dementia")
        assert re_rendered == c.gloss

    def test_render_gloss_is_deterministic(self):
        c = Claim("C0001", "X", "rel", "Y", "curated_db", "SRC", "strong",
                  "NodeX is linked to NodeY via rel [source: SRC]")
        assert c.render_gloss("NodeX", "NodeY") == c.render_gloss("NodeX", "NodeY")


# ── Tests: _derive_strength ───────────────────────────────────────────────────

class TestEvidenceTiering:
    @pytest.mark.parametrize("stype,expected", [
        ("curated_db",      "strong"),
        ("literature",      "moderate"),
        ("patient_derived", "weak"),
        ("unknown_type",    "weak"),
        ("",                "weak"),
    ])
    def test_tiering_from_source_type(self, stype, expected):
        result = _derive_strength(stype, None)
        assert result == expected, (
            f"source_type='{stype}': expected '{expected}', got '{result}'"
        )

    def test_existing_strength_takes_priority(self):
        """Edge-level evidence_strength always wins over derived value."""
        result = _derive_strength("curated_db", "weak")
        assert result == "weak"

    def test_empty_existing_falls_back_to_derived(self):
        result = _derive_strength("curated_db", "")
        assert result == "strong"

    def test_all_three_source_types_covered(self):
        for stype in ("curated_db", "literature", "patient_derived"):
            assert stype in SOURCE_TYPE_TO_STRENGTH


# ── Tests: _make_gloss ────────────────────────────────────────────────────────

class TestMakeGloss:
    def test_contains_subject_name(self):
        g = _make_gloss("Alice", "Bob", "knows", "SRC")
        assert "Alice" in g

    def test_contains_object_name(self):
        g = _make_gloss("Alice", "Bob", "knows", "SRC")
        assert "Bob" in g

    def test_contains_relation(self):
        g = _make_gloss("Alice", "Bob", "knows", "SRC")
        assert "knows" in g

    def test_contains_source_id(self):
        g = _make_gloss("Alice", "Bob", "knows", "SRC-XYZ")
        assert "SRC-XYZ" in g

    def test_deterministic(self):
        args = ("NodeA", "NodeB", "associated_with", "PrimeKG")
        assert _make_gloss(*args) == _make_gloss(*args)

    def test_matches_template_structure(self):
        g = _make_gloss("X", "Y", "rel", "S")
        expected = GLOSS_TEMPLATE.format(
            subject_name="X", object_name="Y", relation="rel", value_clause="", source_id="S"
        )
        assert g == expected


# ── Tests: edge_to_claim ──────────────────────────────────────────────────────

class TestEdgeToClaim:
    def test_returns_claim_instance(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert isinstance(c, Claim)

    def test_claim_id_assigned(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0042")
        assert c.claim_id == "C0042"

    def test_gloss_contains_subject_name(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert "Dementia" in c.gloss

    def test_gloss_contains_object_name(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert "Alzheimer" in c.gloss

    def test_gloss_contains_relation(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert "associated_with" in c.gloss

    def test_gloss_contains_source_id(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert "PrimeKG" in c.gloss

    def test_subject_is_node_id_not_key(self):
        """subject should be the node's node_id attr, not the integer key."""
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert c.subject == "HP:001"   # node_id of node 1

    def test_object_is_node_id_not_key(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert c.object == "D000544"   # node_id of node 0

    def test_evidence_strength_from_edge(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert c.evidence_strength == "strong"

    def test_evidence_strength_tiered_from_source_when_missing(self):
        """If edge lacks evidence_strength, derive from source_type."""
        G = _make_graph()
        edata = {"relation": "r", "source_type": "literature", "source_id": "PMID123"}
        c = edge_to_claim(G, 1, 0, edata, "C0001")
        assert c.evidence_strength == "moderate"

    def test_patient_derived_edge_is_weak(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data("patient:P001", 1).values())[0])
        c = edge_to_claim(G, "patient:P001", 1, edata, "C0002")
        assert c.evidence_strength == "weak"
        assert c.source_type == "patient_derived"

    def test_missing_edge_attrs_handled_gracefully(self):
        """Empty edge_data dict must not raise."""
        G = _make_graph()
        c = edge_to_claim(G, 1, 0, {}, "C0001")
        assert isinstance(c, Claim)
        assert len(c.gloss) > 0

    def test_gloss_is_deterministic(self):
        G = _make_graph()
        edata = dict(list(G.get_edge_data(1, 0).values())[0])
        c1 = edge_to_claim(G, 1, 0, edata, "C0001")
        c2 = edge_to_claim(G, 1, 0, edata, "C0001")
        assert c1.gloss == c2.gloss


# ── Tests: paths_to_claims ────────────────────────────────────────────────────

class TestPathsToClaims:
    def test_returns_list(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        assert isinstance(result, list)

    def test_returns_list_of_claims(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        for item in result:
            assert isinstance(item, Claim)

    def test_empty_paths_returns_empty_list(self):
        G = _make_graph()
        assert paths_to_claims(G, []) == []

    def test_two_hop_path_yields_two_claims(self):
        G = _make_graph()
        # patient:P001 → node1 (hop1) → node0 (hop2) = 2 edges
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        assert len(result) == 2

    def test_claim_ids_are_unique(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        ids = [c.claim_id for c in result]
        assert len(ids) == len(set(ids))

    def test_claim_ids_start_at_prefix_0001(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        assert result[0].claim_id == "C0001"

    def test_custom_prefix(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp], id_prefix="X", start_index=5)
        assert result[0].claim_id == "X0005"

    def test_deduplication_same_edge_two_paths(self):
        """Same edge appearing in two paths → only one Claim."""
        G = _make_graph()
        rp1 = _make_ranked_path(G, ["patient:P001", 1, 0])
        rp2 = _make_ranked_path(G, ["patient:P001", 1, 0])  # exact duplicate
        result = paths_to_claims(G, [rp1, rp2])
        # patient:P001→1 and 1→0 are both duplicated
        assert len(result) == 2

    def test_deduplication_shared_interior_edge(self):
        """Two paths sharing an interior edge → that edge appears once."""
        G = _make_graph()
        # path A: patient → phenotype → AD
        # path B: patient → gene → pathway → gene → AD (shares 2→0 via different route)
        rp1 = _make_ranked_path(G, ["patient:P001", 1, 0])
        rp2 = _make_ranked_path(G, ["patient:P001", 2, 0])
        result = paths_to_claims(G, [rp1, rp2])
        # Edges: P001→1, 1→0, P001→2, 2→0 = 4 unique edges
        assert len(result) == 4

    def test_ordering_follows_path_rank_then_hop(self):
        """Claims from the first (highest-ranked) path come first."""
        G = _make_graph()
        rp1 = _make_ranked_path(G, ["patient:P001", 1, 0])
        rp1.score = 0.95
        rp2 = _make_ranked_path(G, ["patient:P001", 2, 0])
        rp2.score = 0.80
        result = paths_to_claims(G, [rp1, rp2])
        # First claim should be patient:P001 → Dementia (from rp1)
        assert "P001" in result[0].subject or "P001" in result[0].source_id

    def test_all_claims_have_non_empty_gloss(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        for c in result:
            assert len(c.gloss) > 0

    def test_all_claims_have_eight_string_fields(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        result = paths_to_claims(G, [rp])
        required = {"claim_id", "subject", "relation", "object",
                    "source_type", "source_id", "evidence_strength", "gloss"}
        for c in result:
            for field in required:
                val = getattr(c, field)
                assert isinstance(val, str), (
                    f"Claim.{field} must be str, got {type(val)}"
                )


# ── Tests: gloss determinism (§8.4 acceptance check) ─────────────────────────

class TestGlossDeterminism:
    def test_same_input_same_output(self):
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        claims_a = paths_to_claims(G, [rp], start_index=1)
        claims_b = paths_to_claims(G, [rp], start_index=1)
        for ca, cb in zip(claims_a, claims_b):
            assert ca.gloss == cb.gloss

    def test_gloss_derivable_from_claim_fields(self):
        """
        Core §8.4 acceptance check: verify_gloss() re-derives the gloss from
        graph lookups and asserts it matches claim.gloss exactly.
        """
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        claims = paths_to_claims(G, [rp])
        for c in claims:
            assert verify_gloss(c, G), (
                f"Gloss not self-consistent for {c.claim_id}: {c.gloss!r}"
            )

    def test_gloss_does_not_contain_llm_marker(self):
        """Sanity check: no LLM-generated placeholder text present."""
        G = _make_graph()
        rp = _make_ranked_path(G, ["patient:P001", 1, 0])
        claims = paths_to_claims(G, [rp])
        for c in claims:
            for bad in ["<|", "|>", "{{", "}}", "TODO", "PLACEHOLDER"]:
                assert bad not in c.gloss, (
                    f"Suspicious marker '{bad}' found in gloss: {c.gloss!r}"
                )

    def test_multiple_paths_all_glosses_self_consistent(self):
        G = _make_graph()
        rp1 = _make_ranked_path(G, ["patient:P001", 1, 0])
        rp2 = _make_ranked_path(G, ["patient:P001", 2, 0])
        claims = paths_to_claims(G, [rp1, rp2])
        for c in claims:
            assert verify_gloss(c, G), (
                f"Claim {c.claim_id} gloss not self-consistent: {c.gloss!r}"
            )
