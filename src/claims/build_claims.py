"""
src/claims/build_claims.py
─────────────────────────────────────────────────────────────────────────────
Milestone 4 — Deterministic Claim object construction (§8.4).

Converts ranked `RankedPath` objects from M3 into a flat, deduplicated list
of `Claim` objects.  Every field in every Claim is derived mechanically from
the graph's structured edge data — **no LLM is involved at this stage**.

The `gloss` field is a deterministic templated sentence:
    "{subject_name} is linked to {object_name} via {relation} [source: {source_id}]"

This makes the evidence trail fully auditable: any downstream consumer can
re-render the gloss from the Claim's own fields and verify it matches exactly.

Public API
──────────
Claim                               — dataclass (§6.3 schema)
edge_to_claim(G, u, v, data, cid)  -> Claim
paths_to_claims(G, ranked_paths, …) -> list[Claim]

Runnable as a script
────────────────────
    python -m src.claims.build_claims --help

Exit-code 0 on success.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("build_claims")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]

# Evidence-strength tiering (§8.4) — applied only when edge lacks the attr
SOURCE_TYPE_TO_STRENGTH: dict[str, str] = {
    "curated_db": "strong",
    "literature": "moderate",
    "patient_derived": "weak",
}
DEFAULT_STRENGTH = "weak"

# Gloss template — deterministic, no LLM
GLOSS_TEMPLATE = (
    "{subject_name} is linked to {object_name} via {relation}{value_clause} [source: {source_id}]"
)


# ── Core data structure (§6.3) ────────────────────────────────────────────────

@dataclass
class Claim:
    """
    A single, source-cited evidence claim derived from one KG edge.

    Every field is a plain string.  The `gloss` is a fully deterministic
    natural-language rendering of the triple — re-derivable from the other
    fields alone, with no external lookup and no LLM.

    Attributes
    ----------
    claim_id         : stable unique ID within a session, e.g. "C0001"
    subject          : node_id of the source node (left-hand entity)
    relation         : edge relation type
    object           : node_id of the target node (right-hand entity)
    source_type      : "curated_db" | "literature" | "patient_derived"
    source_id        : provenance identifier (PrimeKG, PMID, patient node ID …)
    evidence_strength: "strong" | "moderate" | "weak"
    gloss            : templated human-readable sentence
    """
    claim_id: str
    subject: str
    relation: str
    object: str
    source_type: str
    source_id: str
    evidence_strength: str
    gloss: str

    def render_gloss(self, subject_name: str, object_name: str, value_clause: str = "") -> str:
        """
        Re-render the gloss from explicit name strings.

        Used by callers who have display names but not the graph handy.
        The result must equal self.gloss when subject_name / object_name
        were taken from the same graph at claim-construction time.
        """
        return GLOSS_TEMPLATE.format(
            subject_name=subject_name,
            object_name=object_name,
            relation=self.relation,
            value_clause=value_clause,
            source_id=self.source_id,
        )


# ── Helper functions ──────────────────────────────────────────────────────────

def _node_id(G: nx.MultiDiGraph, node_key: int | str) -> str:
    """Return the node's 'node_id' attribute, falling back to str(node_key)."""
    return str(G.nodes[node_key].get("node_id", node_key))


def _node_name(G: nx.MultiDiGraph, node_key: int | str) -> str:
    """Return the node's 'node_name' attribute, falling back to str(node_key)."""
    return str(G.nodes[node_key].get("node_name", node_key))


def _derive_strength(source_type: str, existing: str | None) -> str:
    """
    Return the appropriate evidence_strength.

    Priority:
    1. Use the edge's existing `evidence_strength` if present and non-empty.
    2. Derive from `source_type` via the §8.4 tiering table.
    3. Fall back to DEFAULT_STRENGTH.
    """
    if existing and existing.strip():
        return existing.strip()
    return SOURCE_TYPE_TO_STRENGTH.get(source_type, DEFAULT_STRENGTH)


def _make_gloss(
    subject_name: str,
    object_name: str,
    relation: str,
    source_id: str,
    value_clause: str = "",
) -> str:
    """Apply GLOSS_TEMPLATE — deterministic, no external calls."""
    return GLOSS_TEMPLATE.format(
        subject_name=subject_name,
        object_name=object_name,
        relation=relation,
        value_clause=value_clause,
        source_id=source_id,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def edge_to_claim(
    G: nx.MultiDiGraph,
    u: int | str,
    v: int | str,
    edge_data: dict[str, Any],
    claim_id: str,
) -> Claim:
    """
    Construct a single `Claim` from one graph edge.

    All fields are read from `G.nodes[u]`, `G.nodes[v]`, and `edge_data`.
    The `gloss` is generated by GLOSS_TEMPLATE — never by the LLM.

    Parameters
    ----------
    G         : the anchored graph (used for node name/id lookups)
    u         : source node key
    v         : target node key
    edge_data : dict of edge attributes (relation, source_type, source_id, …)
    claim_id  : pre-assigned unique ID string (e.g. "C0001")

    Returns
    -------
    Claim
    """
    subj_id = _node_id(G, u)
    obj_id = _node_id(G, v)
    subj_name = _node_name(G, u)
    obj_name = _node_name(G, v)

    relation = str(edge_data.get("relation", "related_to"))
    source_type = str(edge_data.get("source_type", "patient_derived"))
    source_id = str(edge_data.get("source_id", "unknown"))
    strength = _derive_strength(
        source_type,
        edge_data.get("evidence_strength"),
    )
    
    raw_value = edge_data.get("raw_value")
    value_clause = f" (value: {raw_value})" if raw_value is not None else ""
    
    gloss = _make_gloss(subj_name, obj_name, relation, source_id, value_clause)

    return Claim(
        claim_id=claim_id,
        subject=subj_id,
        relation=relation,
        object=obj_id,
        source_type=source_type,
        source_id=source_id,
        evidence_strength=strength,
        gloss=gloss,
    )


def paths_to_claims(
    G: nx.MultiDiGraph,
    ranked_paths,                 # list[RankedPath] — imported lazily to avoid circular
    id_prefix: str = "C",
    start_index: int = 1,
) -> list[Claim]:
    """
    Convert a list of ranked paths into a flat, deduplicated list of Claims.

    One Claim is produced per unique edge encountered across all paths.
    Paths are processed in rank order (highest score first), so the first
    occurrence of a duplicate edge always wins.

    Deduplication key: (subject_node_id, relation, object_node_id, source_id)

    Parameters
    ----------
    G            : the anchored graph
    ranked_paths : list of RankedPath objects from path_retrieval.retrieve_paths()
    id_prefix    : prefix character for claim IDs (default "C")
    start_index  : first numeric index (default 1 → "C0001")

    Returns
    -------
    list[Claim] — ordered by (path rank, edge position within path);
                  may be empty if ranked_paths is empty.
    """
    seen: set[tuple[str, str, str, str]] = set()
    claims: list[Claim] = []
    counter = start_index

    for ranked_path in ranked_paths:
        path_nodes = ranked_path.path_nodes
        edges = ranked_path.edges   # list[dict], one per hop

        for hop_idx, (u, v) in enumerate(
            zip(path_nodes, path_nodes[1:])
        ):
            # Retrieve the edge attribute dict from the path (pre-computed by
            # path_retrieval), falling back to a direct graph lookup.
            if hop_idx < len(edges):
                edge_data = edges[hop_idx]
            else:
                # Safety fallback: look up the best edge from the graph
                edge_data = _lookup_best_edge(G, u, v)

            subj_id = str(G.nodes[u].get("node_id", u)) if u in G else str(u)
            obj_id = str(G.nodes[v].get("node_id", v)) if v in G else str(v)
            relation = str(edge_data.get("relation", "related_to"))
            source_id = str(edge_data.get("source_id", "unknown"))

            dedup_key = (subj_id, relation, obj_id, source_id)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            cid = f"{id_prefix}{counter:04d}"
            counter += 1

            claim = edge_to_claim(G, u, v, edge_data, cid)
            claims.append(claim)

    log.info(
        "paths_to_claims: %d paths → %d unique claims.",
        len(ranked_paths), len(claims),
    )
    return claims


def _lookup_best_edge(
    G: nx.MultiDiGraph,
    u: int | str,
    v: int | str,
) -> dict[str, Any]:
    """
    Look up the highest-evidence-weight edge between u and v (either direction).
    Returns an empty dict if no edge exists.
    """
    from src.retrieval.path_retrieval import EVIDENCE_WEIGHTS  # noqa: PLC0415

    best: dict[str, Any] = {}
    best_w = -1.0

    for src, dst in [(u, v), (v, u)]:
        parallel = G.get_edge_data(src, dst) or {}
        for _, edata in parallel.items():
            w = EVIDENCE_WEIGHTS.get(edata.get("evidence_strength", ""), 0.0)
            if w > best_w:
                best_w = w
                best = dict(edata)

    return best


# ── Gloss verification helper (used by tests + M5 verification pass) ──────────

def verify_gloss(claim: Claim, G: nx.MultiDiGraph) -> bool:
    """
    Re-derive the gloss from the Claim's own fields + the graph and check
    that it matches claim.gloss exactly.

    Returns True if the gloss is self-consistent; False otherwise.
    This is the determinism acceptance check from §8.4.
    """
    # Find nodes whose node_id matches claim.subject / claim.object
    subj_name = _find_node_name(G, claim.subject)
    obj_name = _find_node_name(G, claim.object)
    
    # We must extract the value_clause from the original edge to verify
    value_clause = ""
    best_edge = _lookup_best_edge(G, claim.subject, claim.object)
    if best_edge:
        raw_value = best_edge.get("raw_value")
        if raw_value is not None:
            value_clause = f" (value: {raw_value})"
            
    expected = _make_gloss(subj_name, obj_name, claim.relation, claim.source_id, value_clause)
    return expected == claim.gloss


def _find_node_name(G: nx.MultiDiGraph, node_id_str: str) -> str:
    """
    Find the node_name for a given node_id string.
    Scans the graph; falls back to the node_id itself if not found.
    """
    for _, data in G.nodes(data=True):
        if str(data.get("node_id", "")) == node_id_str:
            return str(data.get("node_name", node_id_str))
    return node_id_str


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Claim objects from a patient's ranked paths.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--patient", required=True,
                   help="Patient node ID, e.g. 'patient:row_0014'")
    p.add_argument("--graph",
                   default=str(REPO_ROOT / "data" / "primekg"
                               / "ad_subgraph_anchored.gpickle"),
                   help="Path to the anchored graph pickle")
    p.add_argument("--hop", type=int, default=4)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph          # noqa: PLC0415
    from src.retrieval.path_retrieval import retrieve_paths      # noqa: PLC0415

    try:
        G = load_saved_graph(args.graph)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    try:
        ranked_paths = retrieve_paths(
            G, args.patient,
            hop=args.hop, top_n=args.top_n, alpha=args.alpha,
        )
    except KeyError as exc:
        log.error("%s", exc)
        return 1

    claims = paths_to_claims(G, ranked_paths)

    print(f"\n{'='*70}")
    print(f"Claims for {args.patient}  ({len(claims)} total)")
    print(f"{'='*70}")
    for c in claims:
        print(f"\n[{c.claim_id}] {c.evidence_strength.upper()} | {c.source_type}")
        print(f"  {c.gloss}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
