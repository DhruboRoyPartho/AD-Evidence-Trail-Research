"""
tests/graph/test_patient_anchor.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.graph.patient_anchor.

All tests use synthetic in-memory fixtures — no real KG pickle or real
patient CSV is required.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from src.graph.patient_anchor import (
    PatientAnchorResult,
    _cdr_to_candidates,
    _first_match,
    _mmse_to_candidates,
    _normalise,
    _safe_val,
    anchor_all_patients,
    anchor_patient,
    build_pheno_catalogue,
    load_patient_csv,
    NWBV_THRESHOLD,
    PATIENT_PREFIX,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

REQUIRED_COLS = ["Group", "M/F", "Age", "EDUC", "SES", "MMSE", "CDR",
                 "eTIV", "nWBV", "ASF"]


def _patient_row(**overrides) -> pd.Series:
    """Return a default healthy patient row with optional overrides."""
    defaults = {
        "Group": "Nondemented", "M/F": "M", "Age": 70.0,
        "EDUC": 14.0, "SES": 2.0, "MMSE": 29.0, "CDR": 0.0,
        "eTIV": 1500.0, "nWBV": 0.75, "ASF": 1.1,
    }
    defaults.update(overrides)
    return pd.Series(defaults)


def _synthetic_csv(tmp_path: Path, rows: list[dict] | None = None) -> Path:
    """Write a minimal patient CSV to a temp file."""
    if rows is None:
        rows = [
            {"Group": "Demented", "M/F": "F", "Age": 80, "EDUC": 12,
             "SES": 3, "MMSE": 10, "CDR": 1.0, "eTIV": 1400,
             "nWBV": 0.65, "ASF": 1.1},
            {"Group": "Nondemented", "M/F": "M", "Age": 65, "EDUC": 16,
             "SES": 1, "MMSE": 29, "CDR": 0.0, "eTIV": 1600,
             "nWBV": 0.80, "ASF": 1.0},
        ]
    df = pd.DataFrame(rows)
    path = tmp_path / "patients.csv"
    df.to_csv(path, index=False)
    return path


def _base_graph_with_phenotypes() -> nx.MultiDiGraph:
    """
    A small graph with:
      - node 0: "Alzheimer's disease" (disease)
      - node 1: "Dementia" (effect/phenotype)
      - node 2: "Mild cognitive impairment" (effect/phenotype)
      - node 3: "Brain atrophy" (effect/phenotype)
      - node 4: "Memory impairment" (effect/phenotype)
      - node 5: "APOE" gene (not phenotype — should not appear in catalogue)
    Edges connect phenotypes to the AD node so path checks succeed.
    """
    G = nx.MultiDiGraph()
    G.add_node(0, node_id="MESH:D000544", node_type="disease",
               node_name="Alzheimer's disease", node_source="MONDO")
    G.add_node(1, node_id="HP:001", node_type="effect/phenotype",
               node_name="dementia (disease)", node_source="HPO")
    G.add_node(2, node_id="HP:002", node_type="effect/phenotype",
               node_name="cognitive impairment", node_source="HPO")
    G.add_node(3, node_id="HP:003", node_type="effect/phenotype",
               node_name="cerebral cortical atrophy", node_source="HPO")
    G.add_node(4, node_id="HP:004", node_type="effect/phenotype",
               node_name="Memory impairment", node_source="HPO")
    G.add_node(5, node_id="GENE1", node_type="gene/protein",
               node_name="APOE", node_source="NCBI")

    # Phenotype → AD edges (so patients anchored to phenotypes can reach AD)
    for phenotype_node in [1, 2, 3, 4]:
        G.add_edge(phenotype_node, 0,
                   relation="associated_with",
                   display_relation="associated with",
                   source_type="curated_db",
                   source_id="PrimeKG",
                   evidence_strength="strong")
    return G


# ── Tests: load_patient_csv ────────────────────────────────────────────────────

class TestLoadPatientCsv:
    def test_loads_valid_csv(self, tmp_path):
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_returns_all_required_columns(self, tmp_path):
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        for col in REQUIRED_COLS:
            assert col in df.columns, f"Missing column: {col}"

    def test_coerces_numeric_columns(self, tmp_path):
        """MMSE, CDR, etc. should be numeric (float), not strings."""
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        for col in ["Age", "MMSE", "CDR", "nWBV"]:
            assert pd.api.types.is_numeric_dtype(df[col]), (
                f"Column {col} should be numeric"
            )

    def test_raises_on_missing_required_columns(self, tmp_path):
        """Missing required column → ValueError."""
        df = pd.DataFrame([{"Group": "Demented", "M/F": "F"}])  # incomplete
        path = tmp_path / "bad.csv"
        df.to_csv(path, index=False)
        with pytest.raises(ValueError, match="missing required columns"):
            load_patient_csv(path)

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_patient_csv(tmp_path / "nonexistent.csv")

    def test_strips_whitespace(self, tmp_path):
        rows = [{col: "  val  " if col in ("Group", "M/F") else 0
                 for col in REQUIRED_COLS}]
        df_raw = pd.DataFrame(rows)
        path = tmp_path / "ws.csv"
        df_raw.to_csv(path, index=False)
        df = load_patient_csv(path)
        assert df["Group"].iloc[0] == "val"

    def test_loads_bundled_synthetic_csv(self):
        """The bundled alzheimer_synthetic.csv shipped with M2 is valid."""
        from src.graph.patient_anchor import DEFAULT_PATIENTS_CSV
        if DEFAULT_PATIENTS_CSV.exists():
            df = load_patient_csv(DEFAULT_PATIENTS_CSV)
            assert len(df) > 0
            for col in REQUIRED_COLS:
                assert col in df.columns


# ── Tests: _mmse_to_candidates ────────────────────────────────────────────────

class TestMmseToCandidates:
    @pytest.mark.parametrize("mmse,expected_first", [
        (5,  "dementia (disease)"),
        (15, "dementia (disease)"),
        (20, "dementia (disease)"),
        (25, "cognitive disorder"),   # mild tier: real graph node (was the
                                      # absent "cognitive impairment")
        (29, None),   # normal — empty list
        (30, None),
    ])
    def test_buckets(self, mmse, expected_first):
        candidates = _mmse_to_candidates(mmse)
        if expected_first is None:
            assert candidates == [], f"MMSE {mmse} should produce no candidates"
        else:
            assert candidates[0] == expected_first, (
                f"MMSE {mmse}: expected '{expected_first}', got '{candidates[0]}'"
            )

    def test_all_scores_produce_list(self):
        for score in range(0, 31):
            result = _mmse_to_candidates(score)
            assert isinstance(result, list)

    def test_mild_tier_targets_real_graph_node(self):
        """Round 8 regression: the mild MMSE/CDR tier must offer
        'cognitive disorder' (a node that exists in the merged graph) rather
        than only 'cognitive impairment' (which does not), so mild patients
        actually receive an evidence link instead of silently getting none."""
        assert "cognitive disorder" in _mmse_to_candidates(25)
        assert "cognitive disorder" in _cdr_to_candidates(0.5)
        # 'cognitive impairment' may remain as a defensive fallback, but must
        # never be the sole (and therefore unmatchable) candidate.
        assert _mmse_to_candidates(25)[0] == "cognitive disorder"
        assert _cdr_to_candidates(0.5)[0] == "cognitive disorder"


# ── Tests: _cdr_to_candidates ─────────────────────────────────────────────────

class TestCdrToCandidates:
    @pytest.mark.parametrize("cdr,expect_nonempty", [
        (0.0, False),
        (0.5, True),
        (1.0, True),
        (2.0, True),
        (3.0, True),
    ])
    def test_cdr_values(self, cdr, expect_nonempty):
        result = _cdr_to_candidates(cdr)
        if expect_nonempty:
            assert len(result) > 0
        else:
            assert result == []

    def test_float_noise_handled(self):
        """0.4999... should round to 0.5 and still return candidates."""
        result = _cdr_to_candidates(0.4999)
        assert len(result) > 0


# ── Tests: build_pheno_catalogue ──────────────────────────────────────────────

class TestBuildPhenoCatalogue:
    def test_contains_phenotype_nodes(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        assert "dementia (disease)" in cat
        assert "cognitive impairment" in cat
        assert "cerebral cortical atrophy" in cat

    def test_excludes_non_phenotype_nodes(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        # APOE is gene/protein — should not be in catalogue
        assert "apoe" not in cat

    def test_catalogue_values_are_node_keys(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        for name, node_key in cat.items():
            assert node_key in G.nodes, (
                f"Catalogue entry '{name}' → {node_key} not in graph"
            )

    def test_empty_graph_returns_empty_catalogue(self):
        G = nx.MultiDiGraph()
        assert build_pheno_catalogue(G) == {}

    def test_case_insensitive_keys(self):
        G = nx.MultiDiGraph()
        G.add_node(99, node_id="X", node_type="effect/phenotype",
                   node_name="MEMORY IMPAIRMENT", node_source="HPO")
        cat = build_pheno_catalogue(G)
        assert "memory impairment" in cat


# ── Tests: _first_match ───────────────────────────────────────────────────────

class TestFirstMatch:
    def test_exact_match(self):
        cat = {"dementia (disease)": 1, "cerebral cortical atrophy": 3}
        assert _first_match(cat, ["dementia (disease)"]) == 1

    def test_first_of_multiple_candidates(self):
        cat = {"cognitive impairment": 2, "dementia (disease)": 1}
        # First candidate "dementia (disease)" should be returned
        assert _first_match(cat, ["dementia (disease)", "cognitive impairment"]) == 1

    def test_returns_none_when_no_match(self):
        cat = {"dementia": 1}
        assert _first_match(cat, ["totally unrelated term"]) is None

    def test_substring_fallback(self):
        cat = {"cognitive impairment disorder": 7}
        # Substring fallback was removed, so this should return None
        result = _first_match(cat, ["cognitive impairment"])
        assert result is None

    def test_empty_candidates(self):
        cat = {"dementia": 1}
        assert _first_match(cat, []) is None


# ── Tests: anchor_patient ─────────────────────────────────────────────────────

class TestAnchorPatient:
    def test_patient_node_added_to_graph(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=15.0, CDR=1.0, nWBV=0.65)
        result = anchor_patient(G, row, cat, "P001")
        assert result.node_id in G.nodes

    def test_patient_node_has_required_attributes(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row()
        result = anchor_patient(G, row, cat, "P002")
        node_data = G.nodes[result.node_id]
        for attr in ["node_id", "node_type", "node_name", "node_source",
                     "group", "age", "sex", "mmse", "cdr"]:
            assert attr in node_data, f"Missing node attribute: {attr}"

    def test_patient_node_type_is_patient(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row()
        result = anchor_patient(G, row, cat, "P003")
        assert G.nodes[result.node_id]["node_type"] == "patient"

    def test_demented_patient_gets_phenotype_edges(self):
        """A severely demented patient (MMSE=5) must get at least one edge."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=5.0, CDR=2.0)
        result = anchor_patient(G, row, cat, "P004")
        assert len(result.matched_attrs) >= 1

    def test_healthy_patient_no_mmse_edge(self):
        """MMSE=29 (normal) should NOT produce an MMSE-derived edge."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=29.0, CDR=0.0, nWBV=0.80)
        result = anchor_patient(G, row, cat, "P005")
        assert "MMSE" not in result.matched_attrs

    def test_low_nwbv_gets_brain_atrophy_edge(self):
        """nWBV < threshold should link to 'Brain atrophy' phenotype."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(nWBV=NWBV_THRESHOLD - 0.05)
        result = anchor_patient(G, row, cat, "P006")
        assert "nWBV" in result.matched_attrs

    def test_normal_nwbv_no_atrophy_edge(self):
        """nWBV ≥ threshold → no brain atrophy link."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(nWBV=NWBV_THRESHOLD + 0.05)
        result = anchor_patient(G, row, cat, "P007")
        assert "nWBV" not in result.matched_attrs

    def test_all_patient_edges_have_required_attributes(self):
        """Every patient-derived edge must carry the four provenance fields."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0, nWBV=0.64)
        result = anchor_patient(G, row, cat, "P008")
        required = {"relation", "source_type", "source_id", "evidence_strength"}
        pid_node = result.node_id
        for _, _, data in G.out_edges(pid_node, data=True):
            missing = required - set(data.keys())
            assert not missing, f"Edge missing: {missing}"

    def test_patient_edges_have_patient_derived_source_type(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0)
        result = anchor_patient(G, row, cat, "P009")
        for _, _, data in G.out_edges(result.node_id, data=True):
            assert data["source_type"] == "patient_derived"
            assert data["evidence_strength"] == "weak"

    def test_patient_edges_have_patient_id_as_source_id(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0)
        result = anchor_patient(G, row, cat, "P010")
        for _, _, data in G.out_edges(result.node_id, data=True):
            assert data["source_id"] == "P010"

    def test_unlinked_columns_in_unmatched_attrs(self):
        """M/F, EDUC, SES, eTIV, ASF must appear in unmatched_attrs."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row()
        result = anchor_patient(G, row, cat, "P011")
        for col in ["M/F", "EDUC", "SES", "eTIV", "ASF"]:
            assert col in result.unmatched_attrs, (
                f"'{col}' should be in unmatched_attrs (no KG match)"
            )

    def test_result_dataclass_fields_populated(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0)
        result = anchor_patient(G, row, cat, "P012")
        assert isinstance(result, PatientAnchorResult)
        assert result.patient_id == "P012"
        assert result.node_id == f"{PATIENT_PREFIX}P012"
        assert isinstance(result.matched_attrs, dict)
        assert isinstance(result.unmatched_attrs, list)

    def test_nan_mmse_handled_gracefully(self):
        """NaN MMSE should not raise; column goes to unmatched."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        import math
        row = _patient_row(MMSE=float("nan"), CDR=float("nan"))
        result = anchor_patient(G, row, cat, "P013")
        assert result.patient_id == "P013"


# ── Tests: idempotent re-anchoring (Round 7 fix) ──────────────────────────────
#
# main.py / run_final.py both load an already-anchored graph pickle and then
# call anchor_all_records() on the same patients again every run. Before the
# Round 7 fix, anchor_patient()'s G.add_edge() calls had no explicit `key`,
# so a MultiDiGraph happily added a second, third, ... parallel edge each
# time — silently duplicating every patient's evidence on every run.

class TestAnchorPatientIdempotent:
    def test_second_anchor_call_does_not_duplicate_edges(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0, nWBV=0.64)

        result1 = anchor_patient(G, row, cat, "P014")
        degree_after_first = G.out_degree(result1.node_id)

        result2 = anchor_patient(G, row, cat, "P014")
        degree_after_second = G.out_degree(result2.node_id)

        assert degree_after_second == degree_after_first

    def test_third_anchor_call_still_does_not_duplicate(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0, nWBV=0.64)

        anchor_patient(G, row, cat, "P015")
        anchor_patient(G, row, cat, "P015")
        result3 = anchor_patient(G, row, cat, "P015")

        assert G.out_degree(result3.node_id) == len(result3.matched_attrs)

    def test_repeated_anchoring_uses_deterministic_edge_keys(self):
        """Each derived-field edge has a stable key so re-anchoring overwrites it."""
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0, nWBV=0.64)
        result = anchor_patient(G, row, cat, "P016")

        keys = {k for _, _, k in G.out_edges(result.node_id, keys=True)}
        expected = {f"derived:{field}" for field in result.matched_attrs}
        assert keys == expected

    def test_anchor_all_records_is_idempotent_across_repeated_calls(self):
        """Mirrors what run_final.py actually does: load a graph, then
        anchor the same PatientRecords into it more than once."""
        from src.graph.patient_anchor import anchor_all_records
        from src.data.patient_io import PatientRecord

        G = _base_graph_with_phenotypes()
        records = [
            PatientRecord(
                patient_id="row_0000", dataset="alzheimer",
                group="Demented", sex="M", age=76.0, educ=12.0, ses=2.0,
                mmse=10.0, cdr=1.0, etiv=1500.0, nwbv=0.64, asf=1.1,
            )
        ]

        anchor_all_records(G, records)
        degree_after_first = G.out_degree("patient:row_0000")

        anchor_all_records(G, records)
        degree_after_second = G.out_degree("patient:row_0000")

        assert degree_after_second == degree_after_first


# ── Tests: AD path check ──────────────────────────────────────────────────────

class TestAdPathCheck:
    def test_demented_patient_has_path_to_ad(self):
        """
        Graph: Patient → Dementia → AD (path length 2).
        anchor_patient should report ad_path_length ≤ 4.
        """
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=10.0, CDR=1.0)   # → "Dementia" → AD
        result = anchor_patient(G, row, cat, "PATH001")
        assert result.ad_path_length is not None
        assert result.ad_path_length <= 4

    def test_isolated_patient_reports_none_not_exception(self):
        """
        A patient anchored to zero KG nodes has no path to AD.
        Must return None, not raise.
        """
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        # MMSE=29 (normal), CDR=0, nWBV=0.80 → no edges added
        row = _patient_row(MMSE=29.0, CDR=0.0, nWBV=0.80)
        result = anchor_patient(G, row, cat, "PATH002")
        assert result.ad_path_length is None

    def test_path_is_integer_when_found(self):
        G = _base_graph_with_phenotypes()
        cat = build_pheno_catalogue(G)
        row = _patient_row(MMSE=5.0, CDR=2.0)
        result = anchor_patient(G, row, cat, "PATH003")
        if result.ad_path_length is not None:
            assert isinstance(result.ad_path_length, int)


# ── Tests: anchor_all_patients ─────────────────────────────────────────────────

class TestAnchorAllPatients:
    def test_returns_one_result_per_row(self, tmp_path):
        G = _base_graph_with_phenotypes()
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        results = anchor_all_patients(G, df)
        assert len(results) == len(df)

    def test_all_patient_nodes_in_graph(self, tmp_path):
        G = _base_graph_with_phenotypes()
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        results = anchor_all_patients(G, df)
        for r in results:
            assert r.node_id in G.nodes

    def test_no_duplicate_patient_nodes(self, tmp_path):
        """Each patient should have a unique node_id."""
        G = _base_graph_with_phenotypes()
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        results = anchor_all_patients(G, df)
        node_ids = [r.node_id for r in results]
        assert len(node_ids) == len(set(node_ids))

    def test_returns_list_of_results(self, tmp_path):
        G = _base_graph_with_phenotypes()
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        results = anchor_all_patients(G, df)
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, PatientAnchorResult)

    def test_empty_dataframe_returns_empty_list(self):
        G = _base_graph_with_phenotypes()
        empty_df = pd.DataFrame(columns=REQUIRED_COLS)
        results = anchor_all_patients(G, empty_df)
        assert results == []

    def test_all_results_have_graph_node(self, tmp_path):
        """Every PatientAnchorResult.node_id must actually be in the graph."""
        G = _base_graph_with_phenotypes()
        path = _synthetic_csv(tmp_path)
        df = load_patient_csv(path)
        results = anchor_all_patients(G, df)
        for r in results:
            assert r.node_id in G

    def test_bundled_synthetic_csv_anchors_without_error(self):
        """End-to-end: bundled CSV + synthetic graph → no exception."""
        from src.graph.patient_anchor import DEFAULT_PATIENTS_CSV
        if not DEFAULT_PATIENTS_CSV.exists():
            pytest.skip("Bundled synthetic CSV not found")
        G = _base_graph_with_phenotypes()
        df = load_patient_csv(DEFAULT_PATIENTS_CSV)
        results = anchor_all_patients(G, df)
        assert len(results) == len(df)
