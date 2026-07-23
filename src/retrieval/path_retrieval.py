"""
src/retrieval/path_retrieval.py
─────────────────────────────────────────────────────────────────────────────
Milestone 3 — Hop-limited, ranked, diverse path retrieval (§8.3).

Given the patient-anchored graph and a patient node ID, returns a ranked list
of candidate evidence paths from the patient outward, scored by:
  • Embedding similarity (all-MiniLM-L6-v2, via sentence-transformers)
  • Evidence-strength weighting (strong=1.0 / moderate=0.67 / weak=0.33)

Diversity: at most `max_per_relation` paths sharing the same first-edge
relation are kept, preventing near-duplicate top-N results.

Public API
──────────
build_query(G, patient_node_id)             -> str
path_to_text(G, path_nodes)                 -> str
score_path(path_text, query_emb, edges, α)  -> tuple[float, float, float]
retrieve_paths(G, patient_node_id, ...)     -> list[RankedPath]

Runnable as a script
────────────────────
    python -m src.retrieval.path_retrieval \\
        --patient patient:row_0014 \\
        [--graph PATH] [--hop 4] [--top-n 10] [--alpha 0.7]

Exit-code 0 on success.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

# sentence-transformers is imported lazily inside _get_model() so that tests
# can mock it before the module-level import fires.

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("path_retrieval")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"

MODEL_NAME = "all-MiniLM-L6-v2"

# Evidence-strength → numeric weight (§8.4 tiering)
EVIDENCE_WEIGHTS: dict[str, float] = {
    "strong": 1.00,
    "moderate": 0.67,
    "weak": 0.33,
}
DEFAULT_EVIDENCE_WEIGHT = 0.33  # fallback for unlabelled edges

# Retrieval defaults
DEFAULT_HOP = 4
DEFAULT_TOP_N = 10
DEFAULT_ALPHA = 0.7
DEFAULT_MAX_CANDIDATES = 500
DEFAULT_MAX_PER_RELATION = 2

# ── Embedding model (module-level singleton) ──────────────────────────────────
_MODEL = None


def _get_model():
    """
    Return the sentence-transformers model, loading it on first call.

    The singleton pattern avoids reloading the 80 MB model for each patient.
    Tests can replace this with a mock before calling retrieve_paths().
    """
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        log.info("Loading embedding model '%s' …", MODEL_NAME)
        _MODEL = SentenceTransformer(MODEL_NAME)
        log.info("Model loaded.")
    return _MODEL


def _reset_model() -> None:
    """Clear the cached model (used in tests to inject a mock)."""
    global _MODEL
    _MODEL = None


# ── Data structure ────────────────────────────────────────────────────────────

@dataclass
class RankedPath:
    """One ranked evidence path from a patient node to some terminal node."""
    path_nodes: list[int | str]       # ordered node keys
    edges: list[dict[str, Any]]       # edge attribute dicts, one per hop
    score: float                      # composite score ∈ [0, 1]
    embedding_score: float            # cosine similarity component
    evidence_score: float             # mean evidence weight component
    path_text: str                    # "NodeA → relation → NodeB → …"

    def __repr__(self) -> str:
        return (
            f"RankedPath(score={self.score:.3f}, "
            f"emb={self.embedding_score:.3f}, "
            f"evid={self.evidence_score:.3f}, "
            f"hops={len(self.edges)}, "
            f"text={self.path_text!r})"
        )


# ── Helper functions ──────────────────────────────────────────────────────────

def _label_edges(
    G: nx.MultiDiGraph,
    patient_node_id: str,
) -> list[tuple[Any, Any, Any]]:
    """
    Return [(u, v, key), ...] for the patient's own outgoing edges that were
    derived from a label-correlated field (currently: CDR).

    These are exactly the edges whose ``raw_value`` is the patient's CDR
    score (see ``patient_anchor.anchor_patient``, ``derived_from="CDR"``).
    Excluding them from the traversal graph is what makes ``strict=True``
    an actual ablation of the retrieved-evidence channel, not just of the
    one-sentence query summary — see docs/VERIFICATION_REPORT.md Round 7.
    """
    if patient_node_id not in G:
        return []
    return [
        (u, v, k)
        for u, v, k, d in G.out_edges(patient_node_id, keys=True, data=True)
        if d.get("derived_from") == "CDR"
    ]


def _strict_view(G: nx.MultiDiGraph, patient_node_id: str) -> nx.MultiDiGraph:
    """
    Return a read-only view of G with the patient's CDR-derived edge(s)
    removed, or G itself if there is nothing to remove.

    Used for the entire retrieval pipeline (path enumeration, path text,
    edge-attribute lookup) so that a label-correlated edge cannot leak back
    into the retrieved-evidence channel through any code path.
    """
    excluded = _label_edges(G, patient_node_id)
    if not excluded:
        return G
    return nx.restricted_view(G, [], excluded)


def build_query(G: nx.MultiDiGraph, patient_node_id: str, withhold_label_fields: bool = False) -> str:
    """
    Build a plain-English query string from a patient node's stored attributes.

    Used as the embedding query for ranking paths by relevance.

    Example output:
        "Patient with Demented diagnosis, age 80, MMSE 10, CDR 1.0, nWBV 0.65"

    Parameters
    ----------
    G                     : the anchored graph
    patient_node_id       : the patient's node key (e.g. "patient:row_0014")
    withhold_label_fields : if True, strip Group and CDR to prevent label leakage

    Returns
    -------
    str — descriptive sentence, or a generic fallback if the node is not found.
    """
    if patient_node_id not in G:
        return "Alzheimer's disease patient"

    data = G.nodes[patient_node_id]
    parts: list[str] = []

    group = data.get("group", "")
    if group and not withhold_label_fields:
        parts.append(f"{group} diagnosis")

    age = data.get("age")
    if age is not None:
        try:
            parts.append(f"age {int(float(age))}")
        except (ValueError, TypeError):
            pass

    for attr, label in [("mmse", "MMSE"), ("cdr", "CDR"), ("nwbv", "nWBV")]:
        if withhold_label_fields and attr == "cdr":
            continue
        val = data.get(attr)
        if val is not None:
            try:
                parts.append(f"{label} {float(val):.1f}")
            except (ValueError, TypeError):
                pass

    query = "Patient with " + ", ".join(parts) if parts else "Alzheimer's disease patient"
    return query


def path_to_text(G: nx.MultiDiGraph, path_nodes: list[int | str]) -> str:
    """
    Convert an ordered list of node IDs to a human-readable path string.

    Format: "NodeName_A → relation → NodeName_B → relation → NodeName_C"

    The relation between consecutive nodes is taken from the first parallel
    edge found (MultiDiGraph may have multiple; we pick the one with the
    highest evidence weight for the text label).

    Parameters
    ----------
    G          : the anchored graph
    path_nodes : ordered list of node keys

    Returns
    -------
    str
    """
    if len(path_nodes) < 2:
        name = G.nodes[path_nodes[0]].get("node_name", str(path_nodes[0])) \
               if path_nodes else "?"
        return name

    parts: list[str] = []
    for i, node_key in enumerate(path_nodes):
        node_name = G.nodes[node_key].get("node_name", str(node_key))
        parts.append(node_name)
        if i < len(path_nodes) - 1:
            next_key = path_nodes[i + 1]
            # Pick the best relation across all parallel edges
            rel = _best_relation(G, node_key, next_key)
            parts.append(f"→[{rel}]→")

    return " ".join(parts)


def _best_relation(
    G: nx.MultiDiGraph,
    u: int | str,
    v: int | str,
) -> str:
    """
    Return the relation label of the highest-evidence-weight edge between u and v.
    Checks both directions since we traverse the undirected view.
    """
    best_rel = "related_to"
    best_w = -1.0

    for src, dst in [(u, v), (v, u)]:
        edges = G.get_edge_data(src, dst) or {}
        for _, edata in edges.items():
            w = EVIDENCE_WEIGHTS.get(edata.get("evidence_strength", ""), 0.0)
            if w > best_w:
                best_w = w
                best_rel = edata.get("relation", "related_to")

    return best_rel


def _edge_attrs_along_path(
    G: nx.MultiDiGraph,
    path_nodes: list[int | str],
) -> list[dict[str, Any]]:
    """
    Return a list of edge attribute dicts (one per hop) for a given node path.

    For each consecutive pair, selects the highest-evidence-weight edge.
    Works on both directed and undirected adjacency.
    """
    edge_attrs: list[dict[str, Any]] = []
    for i in range(len(path_nodes) - 1):
        u, v = path_nodes[i], path_nodes[i + 1]
        best: dict[str, Any] = {}
        best_w = -1.0

        for src, dst in [(u, v), (v, u)]:
            parallel = G.get_edge_data(src, dst) or {}
            for _, edata in parallel.items():
                w = EVIDENCE_WEIGHTS.get(edata.get("evidence_strength", ""), 0.0)
                if w > best_w:
                    best_w = w
                    best = dict(edata)

        edge_attrs.append(best)
    return edge_attrs


def _mean_evidence_weight(edges: list[dict[str, Any]]) -> float:
    """Compute the mean evidence weight across a path's edges."""
    if not edges:
        return DEFAULT_EVIDENCE_WEIGHT
    weights = [
        EVIDENCE_WEIGHTS.get(e.get("evidence_strength", ""), DEFAULT_EVIDENCE_WEIGHT)
        for e in edges
    ]
    return float(np.mean(weights))


def score_path(
    path_text: str,
    query_emb: np.ndarray,
    edges: list[dict[str, Any]],
    alpha: float = DEFAULT_ALPHA,
    model=None,
) -> tuple[float, float, float]:
    """
    Score a single path against the query embedding.

    Parameters
    ----------
    path_text : human-readable path string (from path_to_text)
    query_emb : pre-computed query embedding vector (shape: [dim])
    edges     : edge attribute dicts along the path
    alpha     : weight of embedding score vs evidence score
    model     : the SentenceTransformer model (pass to avoid global lookup)

    Returns
    -------
    (composite_score, embedding_score, evidence_score) — all in [0, 1]
    """
    if model is None:
        model = _get_model()

    path_emb = np.asarray(
        model.encode(path_text, normalize_embeddings=True)
    ).squeeze()   # (1, dim) → (dim,) when a single string is encoded
    query_norm = np.asarray(query_emb).squeeze()
    query_norm = query_norm / (np.linalg.norm(query_norm) + 1e-9)
    path_norm = path_emb / (np.linalg.norm(path_emb) + 1e-9)

    # Cosine similarity → shift from [-1,1] to [0,1]
    cos_sim = float(np.dot(query_norm, path_norm))
    emb_score = (cos_sim + 1.0) / 2.0

    evid_score = _mean_evidence_weight(edges)
    composite = alpha * emb_score + (1.0 - alpha) * evid_score

    return composite, emb_score, evid_score


# ── Core retrieval function ───────────────────────────────────────────────────

def retrieve_paths(
    G: nx.MultiDiGraph,
    patient_node_id: str,
    hop: int = DEFAULT_HOP,
    top_n: int = DEFAULT_TOP_N,
    alpha: float = DEFAULT_ALPHA,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_per_relation: int = DEFAULT_MAX_PER_RELATION,
    strict: bool = False,
) -> list[RankedPath]:
    """
    Retrieve, score, and return a ranked, diverse list of evidence paths.

    Algorithm
    ---------
    1. Enumerate simple paths up to `hop` hops (undirected view, capped at
       `max_candidates` to bound CPU time on dense graphs).
    2. Build a query string from the patient's stored attributes.
    3. Batch-encode query + all path texts with all-MiniLM-L6-v2.
    4. Score each path: α × cosine_similarity + (1−α) × mean_evidence_weight.
    5. Sort descending by composite score.
    6. Diversity filter: keep at most `max_per_relation` paths whose
       first-hop edge shares the same `relation` value.
    7. Return the first `top_n` survivors as RankedPath objects.

    Parameters
    ----------
    G                 : the patient-anchored MultiDiGraph
    patient_node_id   : node key of the patient (e.g. "patient:row_0000")
    hop               : maximum path length in hops (default 4)
    top_n             : maximum number of paths to return (default 10)
    alpha             : embedding weight in [0,1] (default 0.7)
    max_candidates    : cap on raw paths before scoring (default 500)
    max_per_relation  : diversity cap per first-edge relation (default 2)
    strict            : if True, the patient's CDR-derived edge is excluded
                         from traversal entirely — not just its value
                         redacted — so a label-correlated fact cannot reach
                         the retrieved-evidence channel by any route (direct
                         value, or being the only path to a phenotype node).
                         This is what makes `strict` a genuine ablation of
                         `vanilla_rag`/`full_pipeline`'s evidence, matching
                         what `build_query(..., withhold_label_fields=True)`
                         already does for the one-sentence summary.

    Returns
    -------
    list[RankedPath] — sorted descending by score; may be empty if the
    patient has no outgoing edges or the graph has no other nodes.

    Raises
    ------
    KeyError if patient_node_id is not in G.
    """
    if patient_node_id not in G:
        raise KeyError(
            f"Patient node '{patient_node_id}' not found in graph. "
            "Run patient_anchor.py first."
        )

    if strict:
        G = _strict_view(G, patient_node_id)

    # ── 1. Enumerate paths (BFS hop-depth ordered) ───────────────────────────
    # Strategy: expand the frontier of partial simple paths one hop at a
    # time (all length-2 paths, then all length-3 paths, ...) in a single
    # traversal. This guarantees that when max_candidates is reached, we
    # have already included all short (proximal) paths — the truncation is
    # relevance-ordered, not DFS-arbitrary — the same guarantee the
    # original per-target nx.all_simple_paths() loop made, but computed in
    # one pass instead of one independent DFS restart per reachable target.
    # That restart-per-target approach re-explored the same shared prefixes
    # once per target and became combinatorially slow on the denser,
    # DALK-merged graph (single-patient retrieval: >120s, sometimes >10min
    # — see docs/VERIFICATION_REPORT.md Round 7); this is algorithmically
    # equivalent (same set of simple paths up to `hop` hops) but expands
    # each shared prefix only once.
    undirected = G.to_undirected(as_view=True)

    raw_paths: list[list[int | str]] = []
    frontier: list[list[int | str]] = [[patient_node_id]]

    for _ in range(hop):
        if len(raw_paths) >= max_candidates:
            break
        next_frontier: list[list[int | str]] = []
        for path_nodes in frontier:
            if len(raw_paths) >= max_candidates:
                break
            visited = set(path_nodes)
            last = path_nodes[-1]
            for neighbour in undirected.neighbors(last):
                if neighbour in visited:
                    continue
                new_path = path_nodes + [neighbour]
                raw_paths.append(new_path)
                next_frontier.append(new_path)
                if len(raw_paths) >= max_candidates:
                    break
        frontier = next_frontier

    if len(raw_paths) >= max_candidates:
        log.debug(
            "Candidate cap (%d) reached during proximity-ordered enumeration.",
            max_candidates,
        )

    if not raw_paths:
        log.info(
            "Patient '%s': no paths found within %d hops.",
            patient_node_id, hop,
        )
        return []

    log.info(
        "Patient '%s': %d candidate paths enumerated (hop≤%d).",
        patient_node_id, len(raw_paths), hop,
    )

    # ── 2. Build query ────────────────────────────────────────────────────────
    query_text = build_query(G, patient_node_id, withhold_label_fields=strict)
    log.debug("Query: %r", query_text)

    # ── 3. Build path texts + edge lists ──────────────────────────────────────
    path_texts: list[str] = []
    path_edges: list[list[dict]] = []

    for pnodes in raw_paths:
        path_texts.append(path_to_text(G, pnodes))
        path_edges.append(_edge_attrs_along_path(G, pnodes))

    # ── 4. Batch encode ───────────────────────────────────────────────────────
    model = _get_model()
    all_texts = [query_text] + path_texts
    all_embs = model.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)
    query_emb: np.ndarray = all_embs[0]
    path_embs: np.ndarray = all_embs[1:]

    # ── 5. Score all paths ────────────────────────────────────────────────────
    scored: list[RankedPath] = []
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)

    for i, (pnodes, ptext, pedges, pemb) in enumerate(
        zip(raw_paths, path_texts, path_edges, path_embs)
    ):
        path_norm = pemb / (np.linalg.norm(pemb) + 1e-9)
        cos_sim = float(np.dot(query_norm, path_norm))
        emb_score = (cos_sim + 1.0) / 2.0
        evid_score = _mean_evidence_weight(pedges)
        composite = alpha * emb_score + (1.0 - alpha) * evid_score

        scored.append(RankedPath(
            path_nodes=pnodes,
            edges=pedges,
            score=composite,
            embedding_score=emb_score,
            evidence_score=evid_score,
            path_text=ptext,
        ))

    # ── 6. Sort descending ────────────────────────────────────────────────────
    scored.sort(key=lambda p: p.score, reverse=True)

    # ── 7. Diversity filter ───────────────────────────────────────────────────
    relation_counts: dict[str, int] = {}
    diverse: list[RankedPath] = []

    for ranked_path in scored:
        first_rel = (
            ranked_path.edges[0].get("relation", "__unknown__")
            if ranked_path.edges
            else "__unknown__"
        )
        count = relation_counts.get(first_rel, 0)
        if count < max_per_relation:
            diverse.append(ranked_path)
            relation_counts[first_rel] = count + 1
        if len(diverse) >= top_n:
            break

    log.info(
        "Patient '%s': returning %d ranked paths (top_n=%d, diverse).",
        patient_node_id, len(diverse), top_n,
    )
    return diverse


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Retrieve ranked evidence paths for a patient.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--patient", required=True,
                   help="Patient node ID, e.g. 'patient:row_0014'")
    p.add_argument("--graph", default=str(DEFAULT_GRAPH),
                   help="Path to the anchored graph pickle")
    p.add_argument("--hop", type=int, default=DEFAULT_HOP,
                   help="Maximum path length in hops")
    p.add_argument("--top-n", type=int, default=DEFAULT_TOP_N,
                   help="Number of ranked paths to return")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                   help="Embedding weight (0=pure evidence, 1=pure embedding)")
    p.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES,
                   help="Cap on raw paths before scoring")
    p.add_argument("--max-per-relation", type=int, default=DEFAULT_MAX_PER_RELATION,
                   help="Diversity cap: max paths per first-edge relation")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph  # noqa: PLC0415

    try:
        G = load_saved_graph(args.graph)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    try:
        paths = retrieve_paths(
            G,
            patient_node_id=args.patient,
            hop=args.hop,
            top_n=args.top_n,
            alpha=args.alpha,
            max_candidates=args.max_candidates,
            max_per_relation=args.max_per_relation,
        )
    except KeyError as exc:
        log.error("%s", exc)
        return 1

    if not paths:
        log.info("No paths returned.")
        return 0

    print(f"\n{'='*70}")
    print(f"Top-{len(paths)} ranked paths for {args.patient}")
    print(f"{'='*70}")
    for rank, rp in enumerate(paths, 1):
        print(f"\n[{rank}] score={rp.score:.4f}  "
              f"(emb={rp.embedding_score:.4f}, evid={rp.evidence_score:.4f})")
        print(f"    {rp.path_text}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
