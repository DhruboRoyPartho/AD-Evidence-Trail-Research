"""
src/graph/load_primekg.py
─────────────────────────────────────────────────────────────────────────────
Milestone 1 — Knowledge layer, PrimeKG half.

Public API
----------
load_full_graph(kg_csv, nodes_csv)  -> nx.MultiDiGraph
get_ad_subgraph(G, hop=2)           -> nx.MultiDiGraph

Runnable as a script
--------------------
    python -m src.graph.load_primekg [--kg PATH] [--nodes PATH] [--hop N] [--out PATH]

Exit-code 0 on success; non-zero on any error.
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Optional

import networkx as nx
import pandas as pd
from tqdm import tqdm

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("load_primekg")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KG_CSV = REPO_ROOT / "data" / "primekg" / "kg.csv"
DEFAULT_NODES_CSV = REPO_ROOT / "data" / "primekg" / "nodes.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "primekg" / "ad_subgraph.gpickle"
DEFAULT_HOP = 2

# AD disease anchor — PrimeKG uses this exact display name.
AD_ANCHOR_NAMES = {
    "alzheimer's disease",
    "alzheimer disease",
    "alzheimer's disease (disorder)",
}

# Relations considered AD-relevant for 2-hop subgraph expansion.
# Restricting to these prevents traversal through generic hub edges
# (e.g., protein-protein interactions that dominate degree in PrimeKG).
AD_RELEVANT_RELATIONS: frozenset[str] = frozenset({
    # Disease-phenotype / disease-disease
    "disease_phenotype_positive",
    "disease_phenotype_negative",
    "disease_disease",
    # Drug / treatment
    "drug_disease",
    "indication",
    "contraindication",
    "off-label use",
    # Gene / protein
    "disease_protein",
    "disease_gene_positive_correlation",
    "disease_gene_negative_correlation",
    # Pathway / function
    "pathway_association",
    # Generic catch-all used by several sources
    "associated_with",
    # Patient-derived edges (added by patient_anchor.py)
    "has_phenotype",
    "has_biomarker",
})

# Default hub degree threshold: nodes with undirected degree above this
# are considered non-informative structural hubs and are excluded from
# the AD subgraph (the AD anchor node itself is always retained).
DEFAULT_HUB_DEGREE_THRESHOLD: int = 500


# ── Core functions ────────────────────────────────────────────────────────────

def load_full_graph(
    kg_csv: str | Path = DEFAULT_KG_CSV,
    nodes_csv: str | Path = DEFAULT_NODES_CSV,
) -> nx.MultiDiGraph:
    """
    Parse PrimeKG CSV files and return a fully attributed MultiDiGraph.

    Every node carries:
        node_id, node_type, node_name, node_source

    Every edge carries:
        relation, display_relation,
        source_type="curated_db",
        source_id="PrimeKG",
        evidence_strength="strong"

    Parameters
    ----------
    kg_csv   : path to PrimeKG edge file (kg.csv)
    nodes_csv: path to PrimeKG node file (nodes.csv)

    Returns
    -------
    nx.MultiDiGraph
    """
    kg_csv = Path(kg_csv)
    nodes_csv = Path(nodes_csv)

    if not kg_csv.exists():
        raise FileNotFoundError(
            f"PrimeKG edge file not found: {kg_csv}\n"
            "Run setup.sh to download it, or pass --kg <path>."
        )
    if not nodes_csv.exists():
        raise FileNotFoundError(
            f"PrimeKG node file not found: {nodes_csv}\n"
            "Run setup.sh to download it, or pass --nodes <path>."
        )

    # ── Load node metadata ────────────────────────────────────────────────────
    log.info("Loading nodes from %s …", nodes_csv)
    nodes_df = pd.read_csv(
        nodes_csv,
        sep="\t",
        dtype={
            "node_index": int,
            "node_id": str,
            "node_type": str,
            "node_name": str,
            "node_source": str,
        },
        low_memory=False,
    )
    # Build fast index → metadata mapping
    node_meta: dict[int, dict] = {
        int(row.node_index): {
            "node_id": str(row.node_id),
            "node_type": str(row.node_type),
            "node_name": str(row.node_name),
            "node_source": str(row.node_source),
        }
        for row in nodes_df.itertuples(index=False)
    }
    log.info("  → %d nodes loaded.", len(node_meta))

    # ── Load edges ────────────────────────────────────────────────────────────
    log.info("Loading edges from %s …", kg_csv)
    edges_df = pd.read_csv(
        kg_csv,
        dtype={
            "relation": str,
            "display_relation": str,
            "x_index": int,
            "y_index": int,
        },
        low_memory=False,
    )
    log.info("  → %d edges loaded.", len(edges_df))

    # ── Build graph ───────────────────────────────────────────────────────────
    log.info("Building MultiDiGraph …")
    G: nx.MultiDiGraph = nx.MultiDiGraph()

    # Add all nodes
    for idx, meta in node_meta.items():
        G.add_node(idx, **meta)

    # Add all edges with standardised provenance attributes
    for row in tqdm(
        edges_df.itertuples(index=False),
        total=len(edges_df),
        desc="  edges",
        unit="edge",
        leave=False,
    ):
        G.add_edge(
            int(row.x_index),
            int(row.y_index),
            relation=str(row.relation),
            display_relation=str(row.display_relation),
            source_type="curated_db",
            source_id="PrimeKG",
            evidence_strength="strong",
        )

    log.info(
        "Full graph built: %d nodes, %d edges.",
        G.number_of_nodes(),
        G.number_of_edges(),
    )
    return G


def _find_ad_node(G: nx.MultiDiGraph) -> Optional[int]:
    """
    Return the node index of the Alzheimer's disease anchor node, or None.

    Searches node_name (case-insensitive) then node_id as fallback.
    """
    for node_idx, data in G.nodes(data=True):
        name = data.get("node_name", "").lower().strip()
        if name in AD_ANCHOR_NAMES:
            return node_idx

    # Fallback: partial match for robustness
    for node_idx, data in G.nodes(data=True):
        name = data.get("node_name", "").lower().strip()
        if "alzheimer" in name and data.get("node_type", "") == "disease":
            return node_idx

    return None


def get_ad_subgraph(
    G: nx.MultiDiGraph,
    hop: int = DEFAULT_HOP,
    hub_degree_threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
    relation_allowlist: frozenset[str] | None = AD_RELEVANT_RELATIONS,
) -> nx.MultiDiGraph:
    """
    Extract a focused AD-relevant subgraph within ``hop`` hops of the AD anchor.

    Two complementary filters shrink the neighbourhood to a meaningful size
    (instead of capturing ~50 % of PrimeKG via hub-node degree explosion):

    1. **Relation allowlist** — only edges whose ``relation`` is in
       ``relation_allowlist`` are traversed when computing the ego-graph.
       Generic high-volume relations (e.g. protein–protein interactions)
       are excluded.  Pass ``relation_allowlist=None`` to disable.

    2. **Hub-node pruning** — after the ego-graph is built, nodes whose
       *undirected* degree in the **full** graph exceeds
       ``hub_degree_threshold`` are removed.  These are structural hubs
       (e.g. "protein binding" GO terms) that do not add discriminative
       AD signal.  The AD anchor node is always retained regardless of
       its degree.

    Parameters
    ----------
    G                    : full PrimeKG MultiDiGraph (from load_full_graph)
    hop                  : neighbourhood radius (default 2)
    hub_degree_threshold : remove nodes with undirected degree above this
                           threshold (default 500).  0 = no pruning.
    relation_allowlist   : set of ``relation`` strings to traverse;
                           None = traverse all relations.

    Returns
    -------
    nx.MultiDiGraph — the focused AD-relevant subgraph

    Raises
    ------
    ValueError if the AD anchor node cannot be found.
    """
    ad_node = _find_ad_node(G)
    if ad_node is None:
        raise ValueError(
            "Could not locate an Alzheimer's disease node in the graph. "
            "Check that kg.csv / nodes.csv are the correct PrimeKG files."
        )

    ad_name = G.nodes[ad_node].get("node_name", "?")
    log.info("AD anchor node: '%s' (index=%d)", ad_name, ad_node)

    # ── Step 1: Build a relation-filtered undirected view ─────────────────────
    if relation_allowlist is not None:
        log.info(
            "Applying relation allowlist (%d relation types) …",
            len(relation_allowlist),
        )
        # Build a filtered undirected graph for ego-graph computation.
        # We keep the original MultiDiGraph (G) intact; only the ego-graph
        # traversal is restricted.
        filtered_undirected = nx.Graph()
        filtered_undirected.add_nodes_from(G.nodes(data=True))
        for u, v, data in G.edges(data=True):
            if data.get("relation") in relation_allowlist:
                filtered_undirected.add_edge(u, v)
        log.info(
            "Relation-filtered undirected graph: %d nodes, %d edges.",
            filtered_undirected.number_of_nodes(),
            filtered_undirected.number_of_edges(),
        )
    else:
        filtered_undirected = G.to_undirected(as_view=True)

    # ── Step 2: Ego-graph expansion ───────────────────────────────────────────
    log.info("Extracting %d-hop neighbourhood …", hop)
    ego = nx.ego_graph(filtered_undirected, ad_node, radius=hop)
    subgraph_nodes: set = set(ego.nodes())
    log.info(
        "Ego-graph (before hub pruning): %d nodes.", len(subgraph_nodes)
    )

    # ── Step 3: Hub-node pruning ──────────────────────────────────────────────
    if hub_degree_threshold > 0:
        # Compute degree on the *full* undirected graph so that hubs are
        # identified by their global connectivity, not their local subgraph role.
        full_undirected = G.to_undirected(as_view=True)
        hub_nodes = {
            n for n in subgraph_nodes
            if full_undirected.degree(n) > hub_degree_threshold
            and n != ad_node   # always keep the AD anchor
        }
        if hub_nodes:
            log.info(
                "Hub pruning (threshold=%d): removing %d hub nodes.",
                hub_degree_threshold, len(hub_nodes),
            )
            subgraph_nodes -= hub_nodes
        else:
            log.info(
                "Hub pruning (threshold=%d): no hub nodes found.",
                hub_degree_threshold,
            )

    # ── Step 4: Induce subgraph on original directed graph ────────────────────
    subgraph: nx.MultiDiGraph = G.subgraph(subgraph_nodes).copy()

    n = subgraph.number_of_nodes()
    e = subgraph.number_of_edges()
    total_n = G.number_of_nodes()
    log.info(
        "AD %d-hop subgraph (filtered): %d nodes, %d edges  "
        "(%.1f%% of full graph nodes).",
        hop, n, e, 100.0 * n / total_n if total_n else 0,
    )

    # Sanity checks
    if n < 10:
        log.warning(
            "Subgraph has only %d nodes — unexpectedly small. "
            "Verify the AD anchor node was found and the relation allowlist "
            "is not over-restrictive.",
            n,
        )
    if total_n > 0 and n / total_n > 0.10:
        log.warning(
            "Subgraph still covers %.1f%% of the full graph (%d / %d nodes). "
            "Consider lowering hub_degree_threshold or narrowing the "
            "relation_allowlist for a more focused neighbourhood.",
            100.0 * n / total_n, n, total_n,
        )

    return subgraph


def _relation_distribution(G: nx.MultiDiGraph, top_n: int = 10) -> None:
    """Log the top-N most frequent edge relation types."""
    from collections import Counter

    counts: Counter = Counter()
    for _, _, data in G.edges(data=True):
        counts[data.get("relation", "unknown")] += 1

    log.info("Top-%d edge relations in subgraph:", top_n)
    for rel, cnt in counts.most_common(top_n):
        log.info("  %-45s  %d", rel, cnt)


def save_graph(G: nx.MultiDiGraph, out_path: str | Path) -> None:
    """Serialise a NetworkX graph to a pickle file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info("Subgraph saved to %s", out_path)


def load_saved_graph(path: str | Path) -> nx.MultiDiGraph:
    """Load a previously pickled graph (faster than re-parsing CSV)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cached graph not found: {path}")
    with open(path, "rb") as f:
        G = pickle.load(f)
    log.info("Loaded cached graph from %s (%d nodes, %d edges)",
             path, G.number_of_nodes(), G.number_of_edges())
    return G


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Load PrimeKG and extract the AD-relevant subgraph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--kg", default=str(DEFAULT_KG_CSV),
                   help="Path to PrimeKG kg.csv")
    p.add_argument("--nodes", default=str(DEFAULT_NODES_CSV),
                   help="Path to PrimeKG nodes.csv")
    p.add_argument("--hop", type=int, default=DEFAULT_HOP,
                   help="Neighbourhood radius for AD subgraph")
    p.add_argument("--out", default=str(DEFAULT_OUT),
                   help="Output path for the pickled AD subgraph")
    p.add_argument("--no-save", action="store_true",
                   help="Do not write the pickle cache")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        G_full = load_full_graph(kg_csv=args.kg, nodes_csv=args.nodes)
        G_sub = get_ad_subgraph(G_full, hop=args.hop)
        _relation_distribution(G_sub)

        if not args.no_save:
            save_graph(G_sub, args.out)

    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
