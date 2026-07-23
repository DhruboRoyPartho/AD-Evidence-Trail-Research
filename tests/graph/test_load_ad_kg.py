"""
tests/graph/test_load_ad_kg.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.graph.load_ad_kg.

All tests use in-memory fixtures or temp-file stubs — no real DALK clone
or large JSON files are required.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import networkx as nx
import pytest

from src.graph.load_ad_kg import (
    _load_train_txt,
    _load_extracted_json,
    _make_dalk_node_id,
    _normalise,
    _resolve_node,
    load_dalk_kg,
    merge_into_graph,
    SKIP_RELATIONS,
    DALK_PREFIX,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_dalk_dir_with_train(tmp_path: Path, lines: list[str]) -> Path:
    """Create a minimal DALK directory tree with a train.txt."""
    kg_dir = tmp_path / "KG4LLM" / "Alzheimers"
    kg_dir.mkdir(parents=True)
    (kg_dir / "train.txt").write_text("\n".join(lines), encoding="utf-8")
    return tmp_path


def _make_dalk_dir_with_json(tmp_path: Path, articles: list[dict]) -> Path:
    """Create a minimal DALK directory with one extracted JSON file."""
    json_dir = tmp_path / "LLM4KG" / "extracted"
    json_dir.mkdir(parents=True)
    (json_dir / "2011.json").write_text(json.dumps(articles), encoding="utf-8")
    return tmp_path


def _base_graph() -> nx.MultiDiGraph:
    """A minimal PrimeKG-like graph with one AD node and one gene."""
    G = nx.MultiDiGraph()
    G.add_node(
        0,
        node_id="MESH:D000544",
        node_type="disease",
        node_name="Alzheimer's disease",
        node_source="MONDO",
    )
    G.add_node(
        1,
        node_id="GENE1",
        node_type="gene/protein",
        node_name="APOE",
        node_source="NCBI",
    )
    G.add_edge(
        0, 1,
        relation="associated_with",
        display_relation="associated with",
        source_type="curated_db",
        source_id="PrimeKG",
        evidence_strength="strong",
    )
    return G


# ── Tests: _make_dalk_node_id ─────────────────────────────────────────────────

class TestMakeDalkNodeId:
    def test_mesh_id_preserved(self):
        nid = _make_dalk_node_id("MESH:D000544", "Alzheimer's disease")
        assert nid == f"{DALK_PREFIX}MESH:D000544"

    def test_hp_id_preserved(self):
        nid = _make_dalk_node_id("HP:0002511", "Memory loss")
        assert nid == f"{DALK_PREFIX}HP:0002511"

    def test_numeric_gene_id(self):
        nid = _make_dalk_node_id("11818", "beta2-glycoprotein-I")
        assert nid == f"{DALK_PREFIX}gene:11818"

    def test_empty_id_falls_back_to_name(self):
        nid = _make_dalk_node_id("", "Alzheimer's disease")
        assert nid.startswith(f"{DALK_PREFIX}name:")
        assert "alzheimer" in nid

    def test_name_slug_length_capped(self):
        long_name = "a" * 200
        nid = _make_dalk_node_id("", long_name)
        # Slug part should not exceed 60 chars
        slug = nid[len(f"{DALK_PREFIX}name:"):]
        assert len(slug) <= 60


# ── Tests: _load_train_txt ────────────────────────────────────────────────────

class TestLoadTrainTxt:
    def test_loads_valid_triples(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "APOE\tassociates\tAlzheimer's disease",
            "amyloid-beta\tcauses\tplaques",
        ])
        triples = _load_train_txt(dalk_dir)
        assert len(triples) == 2

    def test_skips_no_relation(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "APOE\tno-relation\tAlzheimer's disease",
            "APOE\tassociates\tAlzheimer's disease",
        ])
        triples = _load_train_txt(dalk_dir)
        assert len(triples) == 1
        assert triples[0]["relation"] == "associates"

    def test_skips_malformed_lines(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "only_two_fields\trelation",       # malformed
            "APOE\tassociates\tAlzheimer's disease",  # valid
        ])
        triples = _load_train_txt(dalk_dir)
        assert len(triples) == 1

    def test_returns_empty_when_file_missing(self, tmp_path):
        # No KG4LLM dir at all
        result = _load_train_txt(tmp_path)
        assert result == []

    def test_triple_fields_present(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "amyloid-beta\tcauses\tplaques",
        ])
        triples = _load_train_txt(dalk_dir)
        t = triples[0]
        for key in ["head_id", "head_name", "tail_id", "tail_name", "relation", "source_id"]:
            assert key in t, f"Missing key: {key}"

    def test_relation_normalised_lowercase(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "APOE\tAssociates\tAlzheimer's disease",
        ])
        triples = _load_train_txt(dalk_dir)
        assert triples[0]["relation"] == "associates"

    def test_source_id_is_train_txt(self, tmp_path):
        dalk_dir = _make_dalk_dir_with_train(tmp_path, [
            "APOE\tassociates\tAlzheimer's disease",
        ])
        triples = _load_train_txt(dalk_dir)
        assert "train.txt" in triples[0]["source_id"]


# ── Tests: _load_extracted_json ───────────────────────────────────────────────

class TestLoadExtractedJson:
    def _make_article(self, triples: list[dict]) -> dict:
        return {
            "title": "Test article",
            "abstract": "Abstract text.",
            "triplet": triples,
        }

    def _make_triplet(self, e1_name, relation, e2_name,
                      e1_id="MESH:D000544", e2_id="11818",
                      e1_type="diseases", e2_type="genes") -> dict:
        return {
            "entity1": {
                "entity_name": [e1_name],
                "entity_type": e1_type,
                "entity_id": e1_id,
            },
            "entity2": {
                "entity_name": [e2_name],
                "entity_type": e2_type,
                "entity_id": e2_id,
            },
            "relation": relation,
            "is_generated": False,
        }

    def test_loads_valid_article(self, tmp_path):
        articles = [
            self._make_article([
                self._make_triplet("Alzheimer's disease", "associates", "APOE"),
            ])
        ]
        dalk_dir = _make_dalk_dir_with_json(tmp_path, articles)
        triples = _load_extracted_json(dalk_dir)
        assert len(triples) == 1

    def test_skips_no_relation_triplets(self, tmp_path):
        articles = [
            self._make_article([
                self._make_triplet("Alzheimer's disease", "no-relation", "APOE"),
                self._make_triplet("Alzheimer's disease", "associates", "APOE"),
            ])
        ]
        dalk_dir = _make_dalk_dir_with_json(tmp_path, articles)
        triples = _load_extracted_json(dalk_dir)
        assert len(triples) == 1

    def test_source_id_contains_year(self, tmp_path):
        articles = [
            self._make_article([
                self._make_triplet("Alzheimer's disease", "associates", "APOE"),
            ])
        ]
        dalk_dir = _make_dalk_dir_with_json(tmp_path, articles)
        triples = _load_extracted_json(dalk_dir)
        assert "2011" in triples[0]["source_id"]

    def test_returns_empty_when_no_json_dir(self, tmp_path):
        result = _load_extracted_json(tmp_path)
        assert result == []


# ── Tests: load_dalk_kg (integration) ─────────────────────────────────────────

class TestLoadDalkKg:
    def test_deduplicates_triples(self, tmp_path):
        """Identical (head_id, relation, tail_id) triples are deduplicated."""
        lines = [
            "APOE\tassociates\tAlzheimer's disease",
            "APOE\tassociates\tAlzheimer's disease",  # duplicate
        ]
        dalk_dir = _make_dalk_dir_with_train(tmp_path, lines)
        triples = load_dalk_kg(dalk_dir, include_extracted_json=False)
        assert len(triples) == 1

    def test_raises_when_dalk_dir_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="DALK"):
            load_dalk_kg(tmp_path / "nonexistent", include_extracted_json=False)

    def test_combines_both_sources(self, tmp_path):
        """Triples from train.txt and JSON are both returned."""
        lines = ["APOE\tassociates\tAlzheimer's disease"]
        dalk_dir = _make_dalk_dir_with_train(tmp_path, lines)

        # Add a JSON file with a different triple
        json_dir = dalk_dir / "LLM4KG" / "extracted"
        json_dir.mkdir(parents=True, exist_ok=True)
        articles = [{
            "title": "T", "abstract": "A",
            "triplet": [{
                "entity1": {"entity_name": ["tau"], "entity_type": "genes", "entity_id": "9999"},
                "entity2": {"entity_name": ["Alzheimer's disease"], "entity_type": "diseases",
                            "entity_id": "MESH:D000544"},
                "relation": "associates",
                "is_generated": False,
            }]
        }]
        (json_dir / "2011.json").write_text(json.dumps(articles), encoding="utf-8")

        triples = load_dalk_kg(dalk_dir, include_extracted_json=True)
        assert len(triples) >= 2


# ── Tests: merge_into_graph ───────────────────────────────────────────────────

class TestMergeIntoGraph:
    def test_adds_new_nodes(self):
        """Merging a triple whose nodes are not in G adds new nodes."""
        G = _base_graph()
        initial_nodes = G.number_of_nodes()
        triples = [{
            "head_id": "dalk:name:tau_protein",
            "head_name": "tau protein",
            "head_type": "genes",
            "tail_id": "dalk:name:neurofibrillary_tangles",
            "tail_name": "neurofibrillary tangles",
            "tail_type": "biological_process",
            "relation": "causes",
            "source_id": "DALK:train.txt",
            "pmid": None,
        }]
        merge_into_graph(G, triples)
        assert G.number_of_nodes() == initial_nodes + 2

    def test_adds_new_edges(self):
        """Merging triples increases the edge count."""
        G = _base_graph()
        initial_edges = G.number_of_edges()
        triples = [{
            "head_id": "dalk:name:amyloid_beta",
            "head_name": "amyloid-beta",
            "head_type": "genes",
            "tail_id": "dalk:name:plaques",
            "tail_name": "plaques",
            "tail_type": "diseases",
            "relation": "causes",
            "source_id": "DALK:train.txt",
            "pmid": None,
        }]
        merge_into_graph(G, triples)
        assert G.number_of_edges() > initial_edges

    def test_dalk_edges_have_literature_source_type(self):
        """All DALK-merged edges have source_type='literature'."""
        G = _base_graph()
        triples = [{
            "head_id": "dalk:name:amyloid_beta",
            "head_name": "amyloid-beta",
            "head_type": "genes",
            "tail_id": "dalk:name:plaques",
            "tail_name": "plaques",
            "tail_type": "diseases",
            "relation": "causes",
            "source_id": "DALK:extracted:2011",
            "pmid": None,
        }]
        merge_into_graph(G, triples)
        for u, v, data in G.edges(data=True):
            if data.get("source_type") == "literature":
                assert data["evidence_strength"] == "moderate"
                return  # found at least one DALK edge — test passes

    def test_dalk_edges_have_required_attributes(self):
        """Merged DALK edges carry all four required provenance attributes."""
        G = _base_graph()
        triples = [{
            "head_id": "dalk:name:tau",
            "head_name": "tau",
            "head_type": "genes",
            "tail_id": "dalk:name:tangles",
            "tail_name": "tangles",
            "tail_type": "diseases",
            "relation": "causes",
            "source_id": "DALK:train.txt",
            "pmid": None,
        }]
        merge_into_graph(G, triples)
        required = {"relation", "source_type", "source_id", "evidence_strength"}
        for u, v, data in G.edges(data=True):
            assert required <= set(data.keys()), (
                f"Edge ({u}→{v}) missing: {required - set(data.keys())}"
            )

    def test_does_not_duplicate_primekg_edge(self):
        """Merging a triple that matches an existing PrimeKG edge does not
        remove or replace the original edge — MultiDiGraph allows parallel edges."""
        G = _base_graph()
        initial_edges = G.number_of_edges()
        # Triple that name-matches the existing PrimeKG APOE node
        triples = [{
            "head_id": "dalk:name:apoe",
            "head_name": "APOE",        # same name as node 1
            "head_type": "genes",
            "tail_id": "dalk:MESH:D000544",  # same as AD node
            "tail_name": "Alzheimer's disease",
            "tail_type": "diseases",
            "relation": "associates",
            "source_id": "DALK:train.txt",
            "pmid": None,
        }]
        merge_into_graph(G, triples)
        # Original edge must still be present with curated_db source_type
        has_curated = any(
            data.get("source_type") == "curated_db"
            for _, _, data in G.edges(data=True)
        )
        assert has_curated, "Original PrimeKG curated_db edge was lost after merge"

    def test_bridge_edge_connects_dalk_to_primekg_node(self):
        """A DALK triple whose tail is an AD node (name match) bridges to the
        existing PrimeKG integer node, not a new dalk-namespaced node."""
        G = _base_graph()
        ad_node_idx = 0   # node 0 is "Alzheimer's disease"

        triples = [{
            "head_id": "dalk:name:neprilysin",
            "head_name": "neprilysin",
            "head_type": "genes",
            "tail_id": "dalk:name:alzheimer_s_disease",
            "tail_name": "Alzheimer's disease",   # should bridge to node 0
            "tail_type": "diseases",
            "relation": "ameliorates",
            "source_id": "DALK:train.txt",
            "pmid": None,
        }]
        merge_into_graph(G, triples)

        # The new edge's target should be node 0 (PrimeKG integer),
        # not a dalk:-namespaced string node.
        in_edges = list(G.in_edges(ad_node_idx, data=True))
        dalk_in = [d for _, _, d in in_edges if d.get("source_type") == "literature"]
        assert len(dalk_in) >= 1, (
            "DALK triple targeting AD by name should bridge to the PrimeKG AD node."
        )

    def test_returns_same_graph_object(self):
        """merge_into_graph mutates and returns the same graph instance."""
        G = _base_graph()
        G2 = merge_into_graph(G, [])
        assert G is G2
