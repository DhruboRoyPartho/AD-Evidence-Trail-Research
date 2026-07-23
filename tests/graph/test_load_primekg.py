"""
tests/graph/test_load_primekg.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.graph.load_primekg.

All tests use synthetic in-memory fixtures — no real kg.csv or nodes.csv
files are required to run the test suite.
"""

from __future__ import annotations

import io
import pickle
import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from src.graph.load_primekg import (
    _find_ad_node,
    get_ad_subgraph,
    load_full_graph,
    save_graph,
    load_saved_graph,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_nodes_csv(rows: list[dict]) -> Path:
    """Write a minimal nodes.csv to a temp file and return its path.

    Uses tab separator to match the real PrimeKG nodes.csv format (and
    the sep='\\t' used in load_primekg.load_full_graph).
    """
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    )
    df = pd.DataFrame(rows, columns=["node_index", "node_id", "node_type", "node_name", "node_source"])
    df.to_csv(tmp.name, index=False, sep="\t")
    return Path(tmp.name)


def _make_kg_csv(rows: list[dict]) -> Path:
    """Write a minimal kg.csv to a temp file and return its path."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    )
    df = pd.DataFrame(rows, columns=["relation", "display_relation", "x_index", "y_index"])
    df.to_csv(tmp.name, index=False)
    return Path(tmp.name)


@pytest.fixture
def synthetic_graph() -> nx.MultiDiGraph:
    """
    A small synthetic MultiDiGraph with:
      - Node 0: "Alzheimer's disease" (disease)
      - Nodes 1–4: connected entities at 1-hop
      - Nodes 5–7: connected entities at 2-hop
      - Node 8: isolated (3-hop from AD)
    """
    nodes_data = [
        {"node_index": 0, "node_id": "D000544", "node_type": "disease",
         "node_name": "Alzheimer's disease", "node_source": "MONDO"},
        {"node_index": 1, "node_id": "GENE1", "node_type": "gene/protein",
         "node_name": "APOE", "node_source": "NCBI"},
        {"node_index": 2, "node_id": "GENE2", "node_type": "gene/protein",
         "node_name": "APP", "node_source": "NCBI"},
        {"node_index": 3, "node_id": "DRUG1", "node_type": "drug",
         "node_name": "Donepezil", "node_source": "DrugBank"},
        {"node_index": 4, "node_id": "PHENO1", "node_type": "phenotype",
         "node_name": "Memory loss", "node_source": "HPO"},
        {"node_index": 5, "node_id": "PATH1", "node_type": "pathway",
         "node_name": "Amyloid pathway", "node_source": "Reactome"},
        {"node_index": 6, "node_id": "GENE3", "node_type": "gene/protein",
         "node_name": "PSEN1", "node_source": "NCBI"},
        {"node_index": 7, "node_id": "DISEASE2", "node_type": "disease",
         "node_name": "Dementia", "node_source": "MONDO"},
        {"node_index": 8, "node_id": "UNRELATED", "node_type": "gene/protein",
         "node_name": "TP53", "node_source": "NCBI"},
    ]
    edges_data = [
        # 1-hop edges from AD
        {"relation": "associated_with", "display_relation": "associated with",
         "x_index": 0, "y_index": 1},
        {"relation": "associated_with", "display_relation": "associated with",
         "x_index": 0, "y_index": 2},
        {"relation": "indication", "display_relation": "indication",
         "x_index": 3, "y_index": 0},
        {"relation": "phenotype_present", "display_relation": "phenotype",
         "x_index": 0, "y_index": 4},
        # 2-hop edges
        {"relation": "participates_in", "display_relation": "participates in",
         "x_index": 1, "y_index": 5},
        {"relation": "interacts_with", "display_relation": "interacts with",
         "x_index": 2, "y_index": 6},
        {"relation": "resembles", "display_relation": "resembles",
         "x_index": 7, "y_index": 4},
        # 3-hop (isolated from 2-hop view)
        {"relation": "associated_with", "display_relation": "associated with",
         "x_index": 8, "y_index": 6},   # PSEN1→TP53 would be 3-hop from AD
    ]

    nodes_csv = _make_nodes_csv(nodes_data)
    kg_csv = _make_kg_csv(edges_data)

    G = load_full_graph(kg_csv=kg_csv, nodes_csv=nodes_csv)
    return G


# ── Tests: load_full_graph ────────────────────────────────────────────────────

class TestLoadFullGraph:
    def test_returns_multidi_graph(self, synthetic_graph):
        """load_full_graph returns a MultiDiGraph."""
        assert isinstance(synthetic_graph, nx.MultiDiGraph)

    def test_node_count(self, synthetic_graph):
        """All 9 synthetic nodes are present."""
        assert synthetic_graph.number_of_nodes() == 9

    def test_edge_count(self, synthetic_graph):
        """All 8 synthetic edges are present."""
        assert synthetic_graph.number_of_edges() == 8

    def test_edge_has_required_attributes(self, synthetic_graph):
        """Every edge carries the four required provenance attributes."""
        required_keys = {"relation", "source_type", "source_id", "evidence_strength"}
        for u, v, data in synthetic_graph.edges(data=True):
            missing = required_keys - set(data.keys())
            assert not missing, (
                f"Edge ({u}→{v}) missing attributes: {missing}"
            )

    def test_primekg_edge_provenance(self, synthetic_graph):
        """PrimeKG edges have source_type='curated_db' and evidence_strength='strong'."""
        for u, v, data in synthetic_graph.edges(data=True):
            assert data["source_type"] == "curated_db"
            assert data["source_id"] == "PrimeKG"
            assert data["evidence_strength"] == "strong"

    def test_node_has_metadata(self, synthetic_graph):
        """Every node carries node_id, node_type, node_name, node_source."""
        required_keys = {"node_id", "node_type", "node_name", "node_source"}
        for node_idx, data in synthetic_graph.nodes(data=True):
            missing = required_keys - set(data.keys())
            assert not missing, (
                f"Node {node_idx} missing attributes: {missing}"
            )

    def test_missing_kg_csv_raises(self, tmp_path):
        """FileNotFoundError raised when kg.csv is missing."""
        nodes_csv = _make_nodes_csv([
            {"node_index": 0, "node_id": "X", "node_type": "disease",
             "node_name": "X", "node_source": "Y"}
        ])
        with pytest.raises(FileNotFoundError, match="kg.csv"):
            load_full_graph(
                kg_csv=tmp_path / "nonexistent_kg.csv",
                nodes_csv=nodes_csv,
            )

    def test_missing_nodes_csv_raises(self, tmp_path):
        """FileNotFoundError raised when nodes.csv is missing."""
        kg_csv = _make_kg_csv([
            {"relation": "r", "display_relation": "r", "x_index": 0, "y_index": 1}
        ])
        with pytest.raises(FileNotFoundError, match="nodes.csv"):
            load_full_graph(
                kg_csv=kg_csv,
                nodes_csv=tmp_path / "nonexistent_nodes.csv",
            )


# ── Tests: _find_ad_node ──────────────────────────────────────────────────────

class TestFindAdNode:
    def test_finds_exact_name(self, synthetic_graph):
        """_find_ad_node returns the node with name 'Alzheimer's disease'."""
        node = _find_ad_node(synthetic_graph)
        assert node is not None
        assert synthetic_graph.nodes[node]["node_name"] == "Alzheimer's disease"

    def test_case_insensitive(self):
        """Name lookup is case-insensitive."""
        G = nx.MultiDiGraph()
        G.add_node(42, node_id="X", node_type="disease",
                   node_name="ALZHEIMER'S DISEASE", node_source="Y")
        result = _find_ad_node(G)
        assert result == 42

    def test_returns_none_when_absent(self):
        """Returns None when no AD node is present."""
        G = nx.MultiDiGraph()
        G.add_node(0, node_id="G1", node_type="gene/protein",
                   node_name="APOE", node_source="NCBI")
        assert _find_ad_node(G) is None

    def test_partial_match_fallback(self):
        """Falls back to partial 'alzheimer' match for non-standard names."""
        G = nx.MultiDiGraph()
        G.add_node(99, node_id="D1", node_type="disease",
                   node_name="Alzheimer disease NOS", node_source="OMIM")
        result = _find_ad_node(G)
        assert result == 99


# ── Tests: get_ad_subgraph ────────────────────────────────────────────────────

class TestGetAdSubgraph:
    def test_returns_multidi_graph(self, synthetic_graph):
        """get_ad_subgraph returns a MultiDiGraph."""
        sub = get_ad_subgraph(synthetic_graph, hop=2)
        assert isinstance(sub, nx.MultiDiGraph)

    def test_subgraph_non_trivial(self, synthetic_graph):
        """2-hop subgraph has multiple nodes but fewer than the full graph."""
        sub = get_ad_subgraph(synthetic_graph, hop=2)
        total = synthetic_graph.number_of_nodes()
        sub_n = sub.number_of_nodes()
        assert sub_n >= 2, "Subgraph should have at least 2 nodes"
        assert sub_n < total, "2-hop subgraph should exclude isolated distant nodes"

    def test_subgraph_contains_ad_node(self, synthetic_graph):
        """The AD anchor node is always in the subgraph."""
        sub = get_ad_subgraph(synthetic_graph, hop=2)
        ad_node = _find_ad_node(synthetic_graph)
        assert ad_node in sub.nodes

    def test_hop1_smaller_than_hop2(self, synthetic_graph):
        """1-hop subgraph is ≤ 2-hop subgraph in node count."""
        sub1 = get_ad_subgraph(synthetic_graph, hop=1)
        sub2 = get_ad_subgraph(synthetic_graph, hop=2)
        assert sub1.number_of_nodes() <= sub2.number_of_nodes()

    def test_raises_when_no_ad_node(self):
        """ValueError raised if the graph has no Alzheimer's disease node."""
        G = nx.MultiDiGraph()
        G.add_node(0, node_id="G1", node_type="gene/protein",
                   node_name="BRCA1", node_source="NCBI")
        with pytest.raises(ValueError, match="Alzheimer"):
            get_ad_subgraph(G, hop=2)

    def test_subgraph_edges_have_required_attributes(self, synthetic_graph):
        """All edges in the returned subgraph have the four required attributes."""
        sub = get_ad_subgraph(synthetic_graph, hop=2)
        required_keys = {"relation", "source_type", "source_id", "evidence_strength"}
        for u, v, data in sub.edges(data=True):
            missing = required_keys - set(data.keys())
            assert not missing, f"Edge ({u}→{v}) missing: {missing}"

    def test_1hop_excludes_2hop_only_node(self, synthetic_graph):
        """
        Node 5 (Amyloid pathway) is 2 hops from AD; should NOT appear in 1-hop.
        Node 1 (APOE) is 1 hop from AD; should appear in 1-hop.
        """
        sub1 = get_ad_subgraph(synthetic_graph, hop=1)
        assert 1 in sub1.nodes, "APOE (1-hop) should be in 1-hop subgraph"
        assert 5 not in sub1.nodes, "Amyloid pathway (2-hop) should not be in 1-hop"


# ── Tests: save / load roundtrip ─────────────────────────────────────────────

class TestSaveLoadGraph:
    def test_roundtrip(self, synthetic_graph, tmp_path):
        """save_graph → load_saved_graph preserves nodes, edges, and attributes."""
        out = tmp_path / "test_graph.gpickle"
        save_graph(synthetic_graph, out)
        G2 = load_saved_graph(out)

        assert G2.number_of_nodes() == synthetic_graph.number_of_nodes()
        assert G2.number_of_edges() == synthetic_graph.number_of_edges()

        # Check one edge attribute survives pickle
        for u, v, data in G2.edges(data=True):
            assert "source_type" in data

    def test_save_creates_parent_dirs(self, synthetic_graph, tmp_path):
        """save_graph creates parent directories if they don't exist."""
        out = tmp_path / "nested" / "dir" / "graph.gpickle"
        save_graph(synthetic_graph, out)
        assert out.exists()

    def test_load_missing_file_raises(self, tmp_path):
        """load_saved_graph raises FileNotFoundError for missing path."""
        with pytest.raises(FileNotFoundError):
            load_saved_graph(tmp_path / "ghost.gpickle")
