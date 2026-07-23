"""
src/graph/load_ad_kg.py
─────────────────────────────────────────────────────────────────────────────
Milestone 1 — Knowledge layer, DALK AD-literature KG half.

Reads the two DALK KG sources:
  1. KG4LLM/Alzheimers/train.txt   — tab-separated (head, relation, tail) triples
                                      already filtered to AD-relevant content.
  2. LLM4KG/extracted/*.json       — per-article triplets with MESH entity IDs
                                      and PMID provenance (richer source_id).

Both sources use source_type="literature" and evidence_strength="moderate".

Public API
----------
load_dalk_kg(dalk_dir)                   -> list[dict]  (raw normalised triples)
merge_into_graph(G, triples)             -> nx.MultiDiGraph
prune_hub_nodes(G, threshold)            -> nx.MultiDiGraph

Runnable as a script
--------------------
    python -m src.graph.load_ad_kg [--dalk PATH] [--subgraph PATH] [--out PATH]

Exit-code 0 on success.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import networkx as nx
from tqdm import tqdm

# Re-use save/load helpers from load_primekg
from src.graph.load_primekg import save_graph, load_saved_graph, _find_ad_node

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("load_ad_kg")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DALK_DIR = REPO_ROOT / "data" / "dalk"
DEFAULT_SUBGRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph.gpickle"
DEFAULT_OUT = REPO_ROOT / "data" / "primekg" / "ad_subgraph_merged.gpickle"

# Relations to skip — DALK marks these as non-informative
SKIP_RELATIONS = {"no-relation", "no_relation", ""}

# Node-ID prefix for DALK entities (avoids collision with PrimeKG integer IDs)
DALK_PREFIX = "dalk:"

# Same hub-degree threshold load_primekg.get_ad_subgraph() uses to keep
# PrimeKG's ego-graph from being ~50% of the whole KG (see docs/VERIFICATION_REPORT.md
# Round 3). DALK's train.txt (149k triples) has the identical failure mode —
# a handful of very generic literature entities ("Alzheimer's disease" itself,
# "cognitive impairment", "patient", ...) end up connected to thousands of
# other nodes, which turns retrieve_paths()'s hop-limited path enumeration
# combinatorially slow. Applied post-merge in prune_hub_nodes().
DEFAULT_HUB_DEGREE_THRESHOLD = 500


# ── Internal helpers ──────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase + strip for consistent string matching."""
    return text.lower().strip()


def _make_dalk_node_id(entity_id: str, primary_name: str) -> str:
    """
    Prefer MESH / numeric entity_id when available; fall back to name slug.

    Examples:
        "MESH:D000544"  → "dalk:MESH:D000544"
        "11818"         → "dalk:gene:11818"
        ""              → "dalk:name:alzheimer_s_disease"
    """
    eid = entity_id.strip()
    if eid.startswith("MESH:") or eid.startswith("HP:"):
        return f"{DALK_PREFIX}{eid}"
    if eid.isdigit():
        return f"{DALK_PREFIX}gene:{eid}"
    if eid:
        return f"{DALK_PREFIX}{eid}"
    # Fallback: slug from primary name
    slug = _normalise(primary_name).replace(" ", "_")[:60]
    return f"{DALK_PREFIX}name:{slug}"


# ── Source 1: train.txt (tab-separated triples) ───────────────────────────────

def _load_train_txt(dalk_dir: Path) -> list[dict]:
    """
    Parse KG4LLM/Alzheimers/train.txt.

    Format (tab-separated, no header):
        head_name \\t relation \\t tail_name

    Returns a list of normalised triple dicts.
    """
    train_file = dalk_dir / "KG4LLM" / "Alzheimers" / "train.txt"
    if not train_file.exists():
        log.warning("train.txt not found at %s — skipping.", train_file)
        return []

    triples: list[dict] = []
    skipped = 0
    with open(train_file, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            parts = line.split("\t")
            if len(parts) != 3:
                skipped += 1
                continue
            head, relation, tail = (p.strip() for p in parts)
            relation = _normalise(relation)
            if relation in SKIP_RELATIONS or not head or not tail:
                skipped += 1
                continue

            triples.append({
                "head_id": _make_dalk_node_id("", head),
                "head_name": head,
                "head_type": "literature_entity",  # train.txt has no type info
                "tail_id": _make_dalk_node_id("", tail),
                "tail_name": tail,
                "tail_type": "literature_entity",
                "relation": relation,
                "source_id": "DALK:train.txt",
                "pmid": None,
            })

    log.info(
        "train.txt: %d triples loaded (%d skipped).",
        len(triples), skipped,
    )
    return triples


# ── Source 2: LLM4KG/extracted/*.json ────────────────────────────────────────

def _load_extracted_json(dalk_dir: Path, max_files: int | None = None) -> list[dict]:
    """
    Parse LLM4KG/extracted/{year}.json files.

    Each file is a JSON array of article objects:
        {
            "title": ...,
            "abstract": ...,
            "triplet": [
                {
                    "entity1": {"entity_name": [...], "entity_type": ..., "entity_id": ...},
                    "entity2": {"entity_name": [...], "entity_type": ..., "entity_id": ...},
                    "relation": ...,
                    "is_generated": bool
                },
                ...
            ]
        }

    The PMID is not directly embedded in the JSON but the filenames carry the
    year; we use "DALK:extracted:{year}" as source_id.

    Only triples where relation ∉ SKIP_RELATIONS are kept.
    """
    extracted_dir = dalk_dir / "LLM4KG" / "extracted"
    if not extracted_dir.exists():
        log.warning("Extracted dir not found: %s — skipping.", extracted_dir)
        return []

    json_files = sorted(extracted_dir.glob("*.json"))
    # Skip *_s2s.json (simplified seq2seq format — less structured)
    json_files = [f for f in json_files if "_s2s" not in f.name]
    if max_files:
        json_files = json_files[:max_files]

    triples: list[dict] = []
    skipped = 0

    for jf in tqdm(json_files, desc="  JSON files", unit="file"):
        year = jf.stem  # e.g. "2011"
        try:
            with open(jf, encoding="utf-8") as f:
                articles: list[dict] = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Could not read %s: %s", jf, exc)
            continue

        for article in articles:
            for triplet in article.get("triplet", []):
                rel = _normalise(triplet.get("relation", ""))
                if rel in SKIP_RELATIONS:
                    skipped += 1
                    continue

                e1: dict[str, Any] = triplet.get("entity1", {})
                e2: dict[str, Any] = triplet.get("entity2", {})

                e1_names: list[str] = e1.get("entity_name", [])
                e2_names: list[str] = e2.get("entity_name", [])
                if not e1_names or not e2_names:
                    skipped += 1
                    continue

                head_name = e1_names[0]
                tail_name = e2_names[0]

                triples.append({
                    "head_id": _make_dalk_node_id(
                        str(e1.get("entity_id", "")), head_name
                    ),
                    "head_name": head_name,
                    "head_type": str(e1.get("entity_type", "literature_entity")),
                    "tail_id": _make_dalk_node_id(
                        str(e2.get("entity_id", "")), tail_name
                    ),
                    "tail_name": tail_name,
                    "tail_type": str(e2.get("entity_type", "literature_entity")),
                    "relation": rel,
                    "source_id": f"DALK:extracted:{year}",
                    "pmid": None,  # not stored in JSON; year is our proxy
                })

    log.info(
        "extracted JSON: %d triples loaded (%d skipped).",
        len(triples), skipped,
    )
    return triples


# ── Public API ────────────────────────────────────────────────────────────────

def load_dalk_kg(
    dalk_dir: str | Path = DEFAULT_DALK_DIR,
    include_extracted_json: bool = True,
    max_json_files: int | None = None,
) -> list[dict]:
    """
    Load and combine all DALK KG triples from:
      - KG4LLM/Alzheimers/train.txt  (always loaded)
      - LLM4KG/extracted/*.json      (loaded if include_extracted_json=True)

    Deduplicate on (head_id, relation, tail_id) — keeps the first occurrence.

    Parameters
    ----------
    dalk_dir             : root of the cloned DALK repository
    include_extracted_json: also parse the per-year JSON extraction files
    max_json_files       : cap the number of JSON files (useful for dev/testing)

    Returns
    -------
    list[dict] — one dict per unique triple with keys:
        head_id, head_name, head_type,
        tail_id, tail_name, tail_type,
        relation, source_id, pmid
    """
    dalk_dir = Path(dalk_dir)
    if not dalk_dir.exists():
        raise FileNotFoundError(
            f"DALK directory not found: {dalk_dir}\n"
            "Run setup.sh to clone the repo, or pass --dalk <path>."
        )

    log.info("Loading DALK KG from %s …", dalk_dir)

    all_triples = _load_train_txt(dalk_dir)

    if include_extracted_json:
        all_triples += _load_extracted_json(dalk_dir, max_files=max_json_files)

    # Deduplicate
    seen: set[tuple] = set()
    unique: list[dict] = []
    for t in all_triples:
        key = (t["head_id"], t["relation"], t["tail_id"])
        if key not in seen:
            seen.add(key)
            unique.append(t)

    log.info(
        "DALK total: %d unique triples (before dedup: %d).",
        len(unique), len(all_triples),
    )
    return unique


def merge_into_graph(
    G: nx.MultiDiGraph,
    triples: list[dict],
) -> nx.MultiDiGraph:
    """
    Merge DALK triples into an existing NetworkX MultiDiGraph (in-place).

    Node identity / deduplication strategy:
      - DALK nodes with a MESH ID (e.g. "dalk:MESH:D000544") are checked
        against PrimeKG nodes' node_source field for a matching MESH ID;
        if a match is found the DALK triple is added as a new edge on the
        existing PrimeKG node (cross-source bridge edge), not as a new node.
      - All other DALK nodes are added with their dalk:-namespaced node_id.

    Every DALK-sourced edge gets:
        source_type="literature", source_id=<from triple>, evidence_strength="moderate"

    Parameters
    ----------
    G       : the target MultiDiGraph (typically the AD subgraph from load_primekg)
    triples : output of load_dalk_kg()

    Returns
    -------
    The same graph G, mutated in-place (also returned for chaining).
    """
    # Build a MESH-ID → PrimeKG node_index lookup for bridging
    mesh_to_primekg: dict[str, int] = {}
    for node_idx, data in G.nodes(data=True):
        src = str(data.get("node_source", ""))
        nid = str(data.get("node_id", ""))
        # PrimeKG stores MESH IDs in node_id for disease nodes, e.g. "D000544"
        if src == "MONDO" or ":" not in nid:
            # Also check node_name partial match handled below
            pass
        # Some PrimeKG disease nodes carry a MESH accession in node_id
        if nid.startswith("MESH:") or nid.startswith("D0"):
            mesh_to_primekg[nid] = node_idx

    # Also build a normalised name → PrimeKG node_index lookup (fallback)
    name_to_primekg: dict[str, int] = {}
    for node_idx, data in G.nodes(data=True):
        name = _normalise(data.get("node_name", ""))
        if name:
            name_to_primekg[name] = node_idx

    added_nodes = 0
    added_edges = 0
    bridged_edges = 0

    for triple in tqdm(triples, desc="  merging triples", unit="triple", leave=False):
        head_id = triple["head_id"]
        tail_id = triple["tail_id"]

        # Resolve head
        head_graph_id = _resolve_node(
            head_id, triple["head_name"], triple["head_type"],
            G, mesh_to_primekg, name_to_primekg
        )
        if head_graph_id is None:
            # New DALK-only node
            G.add_node(
                head_id,
                node_id=head_id,
                node_name=triple["head_name"],
                node_type=triple["head_type"],
                node_source="DALK",
            )
            head_graph_id = head_id
            added_nodes += 1

        # Resolve tail
        tail_graph_id = _resolve_node(
            tail_id, triple["tail_name"], triple["tail_type"],
            G, mesh_to_primekg, name_to_primekg
        )
        if tail_graph_id is None:
            G.add_node(
                tail_id,
                node_id=tail_id,
                node_name=triple["tail_name"],
                node_type=triple["tail_type"],
                node_source="DALK",
            )
            tail_graph_id = tail_id
            added_nodes += 1

        # Add edge (MultiDiGraph allows parallel edges; we still add one per triple)
        G.add_edge(
            head_graph_id,
            tail_graph_id,
            relation=triple["relation"],
            display_relation=triple["relation"],
            source_type="literature",
            source_id=triple["source_id"],
            evidence_strength="moderate",
        )
        added_edges += 1
        if isinstance(head_graph_id, int) or isinstance(tail_graph_id, int):
            bridged_edges += 1

    log.info(
        "Merge complete: +%d nodes, +%d edges (%d bridge edges to PrimeKG nodes).",
        added_nodes, added_edges, bridged_edges,
    )
    log.info(
        "Graph after merge: %d nodes, %d edges.",
        G.number_of_nodes(), G.number_of_edges(),
    )
    return G


def _resolve_node(
    dalk_node_id: str,
    name: str,
    node_type: str,
    G: nx.MultiDiGraph,
    mesh_to_primekg: dict[str, int],
    name_to_primekg: dict[str, int],
) -> int | str | None:
    """
    Try to map a DALK node onto an existing PrimeKG node.

    Priority:
    1. Direct MESH-ID match in mesh_to_primekg.
    2. Normalised name match in name_to_primekg (broad type-compatible check).
    3. Returns None → caller should add a new DALK-namespaced node.

    Type compatibility:
        DALK uses plural forms ("diseases", "genes") while PrimeKG uses
        singular ("disease", "gene/protein").  We accept a match when either
        type string starts with the other's root, or when either side is the
        catch-all "literature_entity".
    """
    # 1. MESH / structured ID match (strict — most reliable)
    if dalk_node_id.startswith(f"{DALK_PREFIX}MESH:"):
        mesh_key = dalk_node_id[len(DALK_PREFIX):]  # e.g. "MESH:D000544"
        if mesh_key in mesh_to_primekg:
            return mesh_to_primekg[mesh_key]

    # 2. Name match with permissive type check
    norm_name = _normalise(name)
    if norm_name in name_to_primekg:
        candidate = name_to_primekg[norm_name]
        candidate_type = _normalise(G.nodes[candidate].get("node_type", ""))
        dalk_type = _normalise(node_type)
        if _types_compatible(dalk_type, candidate_type):
            return candidate

    # 3. Already a known node in G (e.g. second reference to same DALK node)
    if dalk_node_id in G:
        return dalk_node_id

    return None


def _types_compatible(dalk_type: str, primekg_type: str) -> bool:
    """
    Return True when a DALK entity type and a PrimeKG node_type are compatible.

    Rules (all case-normalised):
    - Either side is "literature_entity" → always compatible (no type info).
    - Either string is a prefix of the other → compatible.
      Covers:  "disease" / "diseases", "gene" / "gene/protein", etc.
    - Exact match → compatible (trivially).
    """
    if not dalk_type or not primekg_type:
        return True
    if dalk_type == "literature_entity" or primekg_type == "literature_entity":
        return True
    # Prefix check (handles plural/singular, compound types)
    root_dalk = dalk_type.rstrip("s")      # "diseases" → "disease"
    root_primekg = primekg_type.split("/")[0]  # "gene/protein" → "gene"
    return (
        root_dalk == root_primekg
        or dalk_type.startswith(primekg_type)
        or primekg_type.startswith(dalk_type)
    )


def prune_hub_nodes(
    G: nx.MultiDiGraph,
    threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
) -> nx.MultiDiGraph:
    """
    Remove nodes whose undirected degree exceeds `threshold` (in-place).

    Mirrors load_primekg.get_ad_subgraph()'s hub pruning, applied here to the
    DALK-merged graph as a whole rather than to an ego-graph subset, since
    DALK's literature triples introduce their own hub nodes on top of
    PrimeKG's (already-pruned) ones. Without this, a handful of extremely
    generic literature entities make retrieve_paths()'s path enumeration
    combinatorially slow — a single patient's retrieval went from <1s to
    >2 minutes before this fix (docs/VERIFICATION_REPORT.md Round 7).

    The graph's AD anchor node is always protected from removal, regardless
    of its degree, since every retrieval and evaluation path depends on it
    remaining reachable.

    Parameters
    ----------
    G         : the merged MultiDiGraph (mutated in-place)
    threshold : undirected-degree cutoff; nodes above this are removed.
                Pass 0 to disable pruning entirely.

    Returns
    -------
    The same graph G (also returned for chaining).
    """
    if threshold <= 0:
        log.info("Hub pruning disabled (threshold<=0).")
        return G

    ad_node = _find_ad_node(G)
    undirected = G.to_undirected(as_view=True)
    hub_nodes = {
        n for n in G.nodes()
        if undirected.degree(n) > threshold and n != ad_node
    }

    if not hub_nodes:
        log.info("Hub pruning (threshold=%d): no hub nodes found.", threshold)
        return G

    log.info(
        "Hub pruning (threshold=%d): removing %d hub nodes (%d nodes, "
        "%d edges before pruning).",
        threshold, len(hub_nodes), G.number_of_nodes(), G.number_of_edges(),
    )
    G.remove_nodes_from(hub_nodes)
    log.info(
        "Graph after hub pruning: %d nodes, %d edges.",
        G.number_of_nodes(), G.number_of_edges(),
    )
    return G


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Load DALK AD-KG and merge into the PrimeKG AD subgraph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dalk", default=str(DEFAULT_DALK_DIR),
                   help="Root of the cloned DALK repository")
    p.add_argument("--subgraph", default=str(DEFAULT_SUBGRAPH),
                   help="Path to the pickled PrimeKG AD subgraph (from load_primekg)")
    p.add_argument("--out", default=str(DEFAULT_OUT),
                   help="Output path for the merged subgraph pickle")
    p.add_argument("--no-json", action="store_true",
                   help="Skip the LLM4KG/extracted JSON files (faster, smaller)")
    p.add_argument("--max-json-files", type=int, default=None,
                   help="Cap number of JSON files parsed (dev/testing shortcut)")
    p.add_argument("--no-save", action="store_true",
                   help="Do not write the output pickle")
    p.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_DEGREE_THRESHOLD,
                   help="Undirected-degree cutoff for post-merge hub pruning; 0 disables it")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        G = load_saved_graph(args.subgraph)
        triples = load_dalk_kg(
            dalk_dir=args.dalk,
            include_extracted_json=not args.no_json,
            max_json_files=args.max_json_files,
        )
        G = merge_into_graph(G, triples)
        G = prune_hub_nodes(G, threshold=args.hub_threshold)

        if not args.no_save:
            save_graph(G, args.out)

    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
