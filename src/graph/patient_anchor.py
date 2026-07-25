"""
src/graph/patient_anchor.py
─────────────────────────────────────────────────────────────────────────────
Milestone 2 — Patient-anchored subgraph (§8.2).

Reads a patient CSV (OASIS/Kaggle stand-in or synthetic fallback), maps each
patient's clinical attributes onto matching PrimeKG node types, injects
`Patient` nodes + `has_phenotype` / `has_biomarker` edges into the merged AD
subgraph, then checks path-length from each Patient node to the AD anchor.

Mapping philosophy (per §4 PROJECT_CONTEXT.md):
  - Only link attributes with a clean, unambiguous KG match.
  - Where no match exists, store the attribute on the node but do NOT add an
    edge.  Precision over coverage — forced fake links corrupt the evidence
    trail.

Public API
──────────
load_patient_csv(csv_path)                      -> pd.DataFrame
build_pheno_catalogue(G)                        -> dict[str, int]
anchor_patient(G, row, catalogue, patient_id)   -> PatientAnchorResult
anchor_all_patients(G, df, ...)                 -> list[PatientAnchorResult]

Runnable as a script
────────────────────
    python -m src.graph.patient_anchor \\
        [--patients PATH] [--graph PATH] [--out PATH]

Exit-code 0 on success.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import networkx as nx
import pandas as pd

from src.graph.load_primekg import load_saved_graph, save_graph, _find_ad_node

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("patient_anchor")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATIENTS_CSV = REPO_ROOT / "data" / "patients" / "alzheimer_synthetic.csv"
REAL_PATIENTS_CSV = REPO_ROOT / "data" / "patients" / "alzheimer.csv"
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_merged.gpickle"
FALLBACK_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph.gpickle"
DEFAULT_OUT = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"

REQUIRED_COLUMNS = {"Group", "M/F", "Age", "EDUC", "SES", "MMSE", "CDR",
                    "eTIV", "nWBV", "ASF"}

# PrimeKG node types that can receive patient links
LINKABLE_NODE_TYPES = {"effect/phenotype", "disease"}

# ── MMSE severity bucket → candidate phenotype names (ordered: try most
#    specific first, fall back to broader term)
#
# Candidate names are matched exactly against the merged graph's node names
# (see `_first_match`). The mild tiers previously listed only
# "cognitive impairment", which does NOT exist as a node in the merged
# PrimeKG+DALK graph — so every CDR=0.5 / MMSE 24–26 patient silently received
# no link, inflating the no-evidence rate. "cognitive disorder" is the
# graph's actual node for this concept (node_type=disease, well-connected);
# it is listed first, with "cognitive impairment" kept as a fallback in case a
# future graph build uses that spelling.
_MILD_COGNITIVE = ["cognitive disorder", "cognitive impairment"]

MMSE_BUCKETS: list[tuple[range, list[str]]] = [
    (range(0, 10),  ["dementia (disease)"] + _MILD_COGNITIVE),
    (range(10, 18), ["dementia (disease)"] + _MILD_COGNITIVE),
    (range(18, 24), ["dementia (disease)"] + _MILD_COGNITIVE),
    (range(24, 27), _MILD_COGNITIVE),
    # 27–30: normal — no link added
]

# CDR value → candidate phenotype names
CDR_MAP: dict[float, list[str]] = {
    0.5: _MILD_COGNITIVE,
    1.0: ["dementia (disease)"] + _MILD_COGNITIVE,
    2.0: ["dementia (disease)"] + _MILD_COGNITIVE,
    3.0: ["dementia (disease)"] + _MILD_COGNITIVE,
    # 0.0: no link
}

# nWBV threshold → candidate phenotype names
NWBV_THRESHOLD = 0.70
NWBV_LOW_NAMES = ["cerebral cortical atrophy", "hippocampal atrophy"]

# Patient node-ID prefix
PATIENT_PREFIX = "patient:"


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class PatientAnchorResult:
    """Result of anchoring one patient into the knowledge graph."""
    patient_id: str
    node_id: str                          # graph node key, e.g. "patient:row_0"
    matched_attrs: dict[str, int] = field(default_factory=dict)
    # {column_name: graph_node_index_or_id}
    unmatched_attrs: list[str] = field(default_factory=list)
    # columns kept in node attributes but not linked
    ad_path_length: Optional[int] = None   # None = no path found

    @property
    def patient_node_id(self) -> str:
        """Alias for node_id — the full graph node key (e.g. 'patient:row_0000')."""
        return self.node_id


# ── Internal helpers ──────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    return str(text).lower().strip()


def _first_match(
    catalogue: dict[str, int | str],
    candidates: list[str],
) -> Optional[int | str]:
    """
    Return the catalogue node for the first candidate name that exists.
    Requires an exact match (ignoring case/whitespace) to prevent
    spurious substring matching to unrelated complex syndromes.
    """
    for name in candidates:
        norm = _normalise(name)
        if norm in catalogue:
            return catalogue[norm]

    return None


def _mmse_to_candidates(mmse: float) -> list[str]:
    """Map an MMSE score to a list of candidate phenotype names (most→least specific)."""
    for score_range, names in MMSE_BUCKETS:
        if int(mmse) in score_range:
            return names
    return []   # normal range (27-30) → no link


def _cdr_to_candidates(cdr: float) -> list[str]:
    """Map a CDR score to candidate phenotype names."""
    # Round to nearest 0.5 to handle float noise
    rounded = round(cdr * 2) / 2
    return CDR_MAP.get(rounded, [])


# ── Public API ────────────────────────────────────────────────────────────────

def load_patient_csv(
    csv_path: str | Path = DEFAULT_PATIENTS_CSV,
) -> pd.DataFrame:
    """
    Load a patient CSV file and return a validated DataFrame.

    Accepts the real OASIS/Kaggle CSV or the bundled synthetic fallback.
    Resolves the real file path automatically if csv_path is the default and
    the real file exists at data/patients/alzheimer.csv.

    Parameters
    ----------
    csv_path : path to the patient CSV

    Returns
    -------
    pd.DataFrame with columns normalised and NaN-containing rows flagged.

    Raises
    ------
    FileNotFoundError  if the file is not found.
    ValueError         if required columns are missing.
    """
    csv_path = Path(csv_path)

    # Auto-prefer real file over synthetic if caller used the default
    if csv_path == DEFAULT_PATIENTS_CSV and REAL_PATIENTS_CSV.exists():
        csv_path = REAL_PATIENTS_CSV
        log.info("Real patient CSV found — using %s", csv_path)
    elif not csv_path.exists():
        raise FileNotFoundError(
            f"Patient CSV not found: {csv_path}\n"
            "Place the OASIS CSV at data/patients/alzheimer.csv, or use the "
            "bundled synthetic: data/patients/alzheimer_synthetic.csv"
        )

    df = pd.read_csv(csv_path, dtype=str)

    # Strip whitespace from all string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Check required columns
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Patient CSV is missing required columns: {missing_cols}\n"
            f"Found: {list(df.columns)}"
        )

    # Coerce numerics
    for col in ["Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    is_synthetic = (csv_path == DEFAULT_PATIENTS_CSV)
    log.info(
        "Loaded %d patient records from %s (synthetic fallback: %s)",
        len(df), csv_path.name, is_synthetic,
    )
    return df


def build_pheno_catalogue(G: nx.MultiDiGraph) -> dict[str, int | str]:
    """
    Scan the graph once and return a {normalised_name: node_id} lookup
    for all nodes whose node_type is in LINKABLE_NODE_TYPES.

    Called once per session and reused for all patients (O(V) scan).

    Parameters
    ----------
    G : the merged AD subgraph

    Returns
    -------
    dict mapping lowercase node_name → graph node key
    """
    catalogue: dict[str, int | str] = {}
    for node_key, data in G.nodes(data=True):
        if data.get("node_type", "") in LINKABLE_NODE_TYPES:
            name = _normalise(data.get("node_name", ""))
            if name:
                catalogue[name] = node_key

    log.info("Phenotype catalogue: %d entries.", len(catalogue))
    return catalogue


def anchor_patient(
    G: nx.MultiDiGraph,
    row: pd.Series,
    catalogue: dict[str, int | str],
    patient_id: str,
) -> PatientAnchorResult:
    """
    Inject a single patient's node + evidence-backed edges into G.

    Mapping rules applied (in order):
      1. MMSE score → effect/phenotype link
      2. CDR score  → effect/phenotype link (independent of MMSE)
      3. nWBV < threshold → "brain atrophy" phenotype link
      (Unmapped: M/F, EDUC, SES, eTIV, ASF, Age — stored as node attrs only)

    All patient-derived edges carry:
      source_type="patient_derived", source_id=patient_id,
      evidence_strength="weak"

    Idempotent: each of the (at most 3) edges this function can create uses a
    deterministic key ("derived:MMSE" / "derived:CDR" / "derived:nWBV"), so
    calling this twice for the same patient on the same graph overwrites
    rather than duplicates — this matters because callers routinely load an
    already-anchored graph and anchor the same patients into it again.

    Parameters
    ----------
    G          : the graph to mutate in-place
    row        : one row from the patient DataFrame (pd.Series)
    catalogue  : output of build_pheno_catalogue(G)
    patient_id : unique string identifier for this patient

    Returns
    -------
    PatientAnchorResult
    """
    node_id = f"{PATIENT_PREFIX}{patient_id}"

    # ── Add Patient node ──────────────────────────────────────────────────────
    G.add_node(
        node_id,
        node_id=node_id,
        node_type="patient",
        node_name=f"Patient {patient_id}",
        node_source="OASIS",
        # Raw clinical attributes stored on the node:
        group=str(row.get("Group", "")),
        age=_safe_val(row, "Age"),
        sex=str(row.get("M/F", "")),
        educ=_safe_val(row, "EDUC"),
        ses=_safe_val(row, "SES"),
        mmse=_safe_val(row, "MMSE"),
        cdr=_safe_val(row, "CDR"),
        etiv=_safe_val(row, "eTIV"),
        nwbv=_safe_val(row, "nWBV"),
        asf=_safe_val(row, "ASF"),
    )

    matched: dict[str, int | str] = {}
    unmatched: list[str] = []

    # ── Mapping 1: MMSE ───────────────────────────────────────────────────────
    mmse = _safe_val(row, "MMSE")
    if mmse is not None and not pd.isna(mmse):
        candidates = _mmse_to_candidates(float(mmse))
        target = _first_match(catalogue, candidates)
        if target is not None:
            G.add_edge(
                node_id, target, key="derived:MMSE",
                relation="has_phenotype",
                display_relation="has phenotype",
                source_type="patient_derived",
                source_id=patient_id,
                evidence_strength="weak",
                derived_from="MMSE",
                raw_value=float(mmse),
            )
            matched["MMSE"] = target
        else:
            if candidates:   # candidates existed but none found in graph
                unmatched.append("MMSE")
            # else: MMSE in normal range — intentionally no link
    else:
        unmatched.append("MMSE")

    # ── Mapping 2: CDR ────────────────────────────────────────────────────────
    cdr = _safe_val(row, "CDR")
    if cdr is not None and not pd.isna(cdr):
        candidates = _cdr_to_candidates(float(cdr))
        target = _first_match(catalogue, candidates)
        if target is not None:
            G.add_edge(
                node_id, target, key="derived:CDR",
                relation="has_phenotype",
                display_relation="has phenotype",
                source_type="patient_derived",
                source_id=patient_id,
                evidence_strength="weak",
                derived_from="CDR",
                raw_value=float(cdr),
            )
            matched["CDR"] = target
        elif candidates:
            unmatched.append("CDR")
    else:
        unmatched.append("CDR")

    # ── Mapping 3: nWBV ───────────────────────────────────────────────────────
    nwbv = _safe_val(row, "nWBV")
    if nwbv is not None and not pd.isna(nwbv) and float(nwbv) < NWBV_THRESHOLD:
        target = _first_match(catalogue, NWBV_LOW_NAMES)
        if target is not None:
            G.add_edge(
                node_id, target, key="derived:nWBV",
                relation="has_biomarker",
                display_relation="has biomarker",
                source_type="patient_derived",
                source_id=patient_id,
                evidence_strength="weak",
                derived_from="nWBV",
                raw_value=float(nwbv),
            )
            matched["nWBV"] = target
        else:
            unmatched.append("nWBV")
    # nWBV ≥ threshold → no structural brain-atrophy link warranted

    # ── Unmapped columns (stored on node but not linked) ──────────────────────
    for col in ["M/F", "EDUC", "SES", "eTIV", "ASF", "Age"]:
        if col not in matched:
            unmatched.append(col)

    # ── Path check to AD anchor ───────────────────────────────────────────────
    ad_node = _find_ad_node(G)
    ad_path = None
    if ad_node is not None:
        try:
            ud = G.to_undirected(as_view=True)
            ad_path = nx.shortest_path_length(ud, node_id, ad_node)
        except nx.NetworkXNoPath:
            ad_path = None  # valid outcome — log, don't raise
        except nx.NodeNotFound:
            ad_path = None

    log.debug(
        "Patient %s: matched %d attrs %s; AD path=%s",
        patient_id, len(matched), list(matched.keys()),
        ad_path if ad_path is not None else "None (no path)",
    )

    return PatientAnchorResult(
        patient_id=patient_id,
        node_id=node_id,
        matched_attrs=matched,
        unmatched_attrs=list(dict.fromkeys(unmatched)),  # deduplicate, preserve order
        ad_path_length=ad_path,
    )


def _safe_val(row: pd.Series, col: str):
    """Return row[col] or None if missing/NaN."""
    val = row.get(col, None)
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def anchor_all_patients(
    G: nx.MultiDiGraph,
    df: pd.DataFrame,
    id_prefix: str = "row",
) -> list[PatientAnchorResult]:
    """
    Anchor every row in df into G and return a list of PatientAnchorResults.

    Patient IDs are assigned as "{id_prefix}_{i}" where i is the DataFrame
    row index.  If the real OASIS data has a Subject-ID column it can be
    passed via id_prefix logic (future extension).

    Parameters
    ----------
    G         : the merged AD subgraph (mutated in-place)
    df        : patient DataFrame from load_patient_csv()
    id_prefix : prefix for auto-generated patient IDs

    Returns
    -------
    list[PatientAnchorResult]
    """
    catalogue = build_pheno_catalogue(G)
    results: list[PatientAnchorResult] = []

    for i, (_, row) in enumerate(df.iterrows()):
        pid = f"{id_prefix}_{i:04d}"
        result = anchor_patient(G, row, catalogue, pid)
        results.append(result)

    _print_summary(results, df)
    return results


def anchor_patient_record(
    G: nx.MultiDiGraph,
    record,            # PatientRecord from src.data.patient_io
    catalogue: dict,
) -> PatientAnchorResult:
    """
    Anchor a single ``PatientRecord`` into G.

    Converts the record to a pd.Series via ``patient_io.to_series()`` and
    delegates to ``anchor_patient()``.  This keeps the existing anchoring
    logic untouched while supporting the new unified data layer.

    Parameters
    ----------
    G         : the merged AD subgraph (mutated in-place)
    record    : a PatientRecord (from src.data.patient_io)
    catalogue : output of build_pheno_catalogue(G)

    Returns
    -------
    PatientAnchorResult
    """
    from src.data.patient_io import to_series  # noqa: PLC0415 — avoid circular at module level
    row = to_series(record)
    return anchor_patient(G, row, catalogue, record.patient_id)


def anchor_all_records(
    G: nx.MultiDiGraph,
    records,           # list[PatientRecord]
) -> list[PatientAnchorResult]:
    """
    Anchor a list of ``PatientRecord`` objects into G.

    Preferred entry-point for ``src/main.py``; works with all three datasets.

    Parameters
    ----------
    G       : the merged AD subgraph (mutated in-place)
    records : list of PatientRecord from load_dataset()

    Returns
    -------
    list[PatientAnchorResult]
    """
    catalogue = build_pheno_catalogue(G)
    results: list[PatientAnchorResult] = []
    for record in records:
        result = anchor_patient_record(G, record, catalogue)
        results.append(result)

    log.info(
        "Anchored %d PatientRecords; %d reached AD node.",
        len(results),
        sum(1 for r in results if r.ad_path_length is not None),
    )
    return results


def _print_summary(
    results: list[PatientAnchorResult],
    df: pd.DataFrame,
) -> None:
    """Print a human-readable mapping coverage and path-reachability summary."""
    n = len(results)
    if n == 0:
        log.info("No patients to summarise.")
        return

    reachable = sum(1 for r in results if r.ad_path_length is not None)
    paths = [r.ad_path_length for r in results if r.ad_path_length is not None]
    median_path = sorted(paths)[len(paths) // 2] if paths else None

    log.info(
        "Summary: %d patients anchored; AD reachable from %d (%.1f%%); "
        "median path length %s",
        n, reachable, 100.0 * reachable / n,
        median_path if median_path is not None else "N/A",
    )

    # Per-column mapping coverage
    all_cols = ["MMSE", "CDR", "nWBV", "Age", "M/F", "EDUC", "SES", "eTIV", "ASF"]
    cov_parts = []
    for col in all_cols:
        linked = sum(1 for r in results if col in r.matched_attrs)
        pct = 100.0 * linked / n
        cov_parts.append(f"{col} {pct:.0f}%")
    log.info("Mapping coverage: %s", ", ".join(cov_parts))


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anchor patient records into the AD knowledge graph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--patients",
        default=str(DEFAULT_PATIENTS_CSV),
        help="Path to patient CSV (real OASIS or synthetic fallback)",
    )
    p.add_argument(
        "--graph",
        default=str(DEFAULT_GRAPH),
        help="Path to merged AD subgraph pickle (from load_ad_kg)",
    )
    p.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output path for the anchored graph pickle",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write the output pickle",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        # Load graph — prefer merged, fall back to base AD subgraph
        graph_path = Path(args.graph)
        if not graph_path.exists() and FALLBACK_GRAPH.exists():
            log.warning(
                "Merged subgraph not found; falling back to %s", FALLBACK_GRAPH
            )
            graph_path = FALLBACK_GRAPH

        G = load_saved_graph(graph_path)
        df = load_patient_csv(args.patients)
        results = anchor_all_patients(G, df)

        if not args.no_save:
            save_graph(G, args.out)

    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
