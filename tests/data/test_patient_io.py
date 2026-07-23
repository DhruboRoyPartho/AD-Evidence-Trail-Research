"""
tests/data/test_patient_io.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for src.data.patient_io — the unified patient data layer.

All tests use real CSV files from data/patients/ (skipped if absent) or
small in-memory fixtures.  No Ollama, no graph, no network calls.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from src.data.patient_io import (
    PatientRecord,
    label_for,
    load_dataset,
    to_series,
    VALID_DATASETS,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _write_csv(rows: list[dict], fieldnames: list[str]) -> Path:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    )
    writer = csv.DictWriter(tmp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    tmp.close()
    return Path(tmp.name)


@pytest.fixture
def alzheimer_csv(tmp_path) -> Path:
    rows = [
        {"Group": "Demented",    "M/F": "M", "Age": "72", "EDUC": "12",
         "SES": "2", "MMSE": "22", "CDR": "1", "eTIV": "1500", "nWBV": "0.68", "ASF": "1.1"},
        {"Group": "Nondemented", "M/F": "F", "Age": "65", "EDUC": "16",
         "SES": "1", "MMSE": "29", "CDR": "0", "eTIV": "1300", "nWBV": "0.74", "ASF": "1.2"},
        {"Group": "Converted",   "M/F": "M", "Age": "73", "EDUC": "12",
         "SES": "3", "MMSE": "26", "CDR": "0.5", "eTIV": "1584", "nWBV": "0.72", "ASF": "1.0"},
    ]
    p = tmp_path / "alzheimer.csv"
    p.write_text(
        "Group,M/F,Age,EDUC,SES,MMSE,CDR,eTIV,nWBV,ASF\n"
        + "\n".join(",".join(str(r[f]) for f in ["Group","M/F","Age","EDUC","SES","MMSE","CDR","eTIV","nWBV","ASF"])
                   for r in rows)
    )
    return p


@pytest.fixture
def oasis_cross_csv(tmp_path) -> Path:
    p = tmp_path / "oasis_cross-sectional.csv"
    p.write_text(
        "ID,M/F,Hand,Age,Educ,SES,MMSE,CDR,eTIV,nWBV,ASF,Delay\n"
        "OAS1_0001_MR1,F,R,74,2,3,29,0,1344,0.743,1.306,N/A\n"
        "OAS1_0002_MR1,F,R,55,4,1,29,0,1147,0.81,1.531,N/A\n"
    )
    return p


@pytest.fixture
def oasis_long_csv(tmp_path) -> Path:
    p = tmp_path / "oasis_longitudinal.csv"
    p.write_text(
        "Subject ID,MRI ID,Group,Visit,MR Delay,M/F,Hand,Age,EDUC,SES,MMSE,CDR,eTIV,nWBV,ASF\n"
        "OAS2_0001,OAS2_0001_MR1,Nondemented,1,0,M,R,87,14,2,27,0,1987,0.696,0.883\n"
        "OAS2_0001,OAS2_0001_MR2,Nondemented,2,457,M,R,88,14,2,30,0,2004,0.681,0.876\n"
        "OAS2_0002,OAS2_0002_MR1,Demented,1,0,F,R,75,12,3,23,1,1500,0.68,1.1\n"
    )
    return p


# ── PatientRecord tests ───────────────────────────────────────────────────────

class TestPatientRecord:
    def test_is_dataclass(self):
        r = PatientRecord(
            patient_id="row_0000", dataset="alzheimer",
            group="Demented", sex="M", age=72.0,
            educ=12.0, ses=2.0, mmse=22.0, cdr=1.0,
            etiv=1500.0, nwbv=0.68, asf=1.1,
        )
        assert r.patient_id == "row_0000"
        assert r.dataset == "alzheimer"

    def test_extra_defaults_to_empty_dict(self):
        r = PatientRecord(
            patient_id="x", dataset="alzheimer",
            group=None, sex=None, age=None,
            educ=None, ses=None, mmse=None, cdr=None,
            etiv=None, nwbv=None, asf=None,
        )
        assert r.extra == {}

    def test_extra_stores_arbitrary_fields(self):
        r = PatientRecord(
            patient_id="x", dataset="oasis_cross",
            group=None, sex="F", age=65.0,
            educ=None, ses=None, mmse=29.0, cdr=0.0,
            etiv=None, nwbv=None, asf=None,
            extra={"Hand": "R", "Delay": "N/A"},
        )
        assert r.extra["Hand"] == "R"


# ── label_for tests ───────────────────────────────────────────────────────────

class TestLabelFor:
    def test_demented_returns_one(self):
        r = PatientRecord(
            patient_id="x", dataset="alzheimer", group="Demented",
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=None, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 1

    def test_nondemented_returns_zero(self):
        r = PatientRecord(
            patient_id="x", dataset="alzheimer", group="Nondemented",
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=None, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 0

    def test_converted_returns_zero(self):
        """Converted patients are not classified as Demented."""
        r = PatientRecord(
            patient_id="x", dataset="alzheimer", group="Converted",
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=None, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 0

    def test_no_group_cdr_ge_1_returns_one(self):
        """When group=None, CDR >= 1.0 → label=1."""
        r = PatientRecord(
            patient_id="x", dataset="oasis_cross", group=None,
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=1.0, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 1

    def test_no_group_cdr_zero_returns_zero(self):
        r = PatientRecord(
            patient_id="x", dataset="oasis_cross", group=None,
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=0.0, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 0

    def test_no_group_no_cdr_returns_zero(self):
        r = PatientRecord(
            patient_id="x", dataset="oasis_cross", group=None,
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=None, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 0

    def test_case_insensitive_demented(self):
        r = PatientRecord(
            patient_id="x", dataset="alzheimer", group="demented",
            sex=None, age=None, educ=None, ses=None,
            mmse=None, cdr=None, etiv=None, nwbv=None, asf=None,
        )
        assert label_for(r) == 1


# ── to_series tests ───────────────────────────────────────────────────────────

class TestToSeries:
    def test_returns_series(self):
        import pandas as pd
        r = PatientRecord(
            patient_id="row_0000", dataset="alzheimer",
            group="Demented", sex="M", age=72.0,
            educ=12.0, ses=2.0, mmse=22.0, cdr=1.0,
            etiv=1500.0, nwbv=0.68, asf=1.1,
        )
        s = to_series(r)
        assert isinstance(s, pd.Series)

    def test_mmse_cdr_nwbv_present(self):
        import pandas as pd
        r = PatientRecord(
            patient_id="row_0000", dataset="alzheimer",
            group="Demented", sex="M", age=72.0,
            educ=12.0, ses=2.0, mmse=22.0, cdr=1.0,
            etiv=1500.0, nwbv=0.68, asf=1.1,
        )
        s = to_series(r)
        assert s["MMSE"] == pytest.approx(22.0)
        assert s["CDR"]  == pytest.approx(1.0)
        assert s["nWBV"] == pytest.approx(0.68)

    def test_required_columns_present(self):
        import pandas as pd
        r = PatientRecord(
            patient_id="x", dataset="alzheimer", group=None, sex=None,
            age=None, educ=None, ses=None, mmse=None, cdr=None,
            etiv=None, nwbv=None, asf=None,
        )
        s = to_series(r)
        for col in ["Group", "M/F", "Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]:
            assert col in s.index, f"Column '{col}' missing from to_series output"


# ── load_dataset tests ────────────────────────────────────────────────────────

class TestLoadDataset:
    def test_invalid_name_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("not_a_real_dataset")

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset("alzheimer", data_dir=tmp_path)

    def test_alzheimer_returns_list_of_records(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        assert isinstance(records, list)
        assert all(isinstance(r, PatientRecord) for r in records)

    def test_alzheimer_record_count(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        assert len(records) == 3

    def test_alzheimer_patient_ids_are_row_prefixed(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        assert records[0].patient_id == "row_0000"
        assert records[2].patient_id == "row_0002"

    def test_alzheimer_dataset_field(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        assert all(r.dataset == "alzheimer" for r in records)

    def test_alzheimer_group_parsed(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        groups = [r.group for r in records]
        assert "Demented" in groups
        assert "Nondemented" in groups
        assert "Converted" in groups

    def test_alzheimer_mmse_is_float(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", data_dir=tmp_path)
        for r in records:
            assert r.mmse is None or isinstance(r.mmse, float)

    def test_oasis_cross_no_group_field(self, oasis_cross_csv, tmp_path):
        records = load_dataset("oasis_cross", data_dir=tmp_path)
        assert all(r.group is None for r in records)

    def test_oasis_cross_patient_id_is_oasis_id(self, oasis_cross_csv, tmp_path):
        records = load_dataset("oasis_cross", data_dir=tmp_path)
        assert records[0].patient_id == "OAS1_0001_MR1"

    def test_oasis_cross_educ_mapped(self, oasis_cross_csv, tmp_path):
        records = load_dataset("oasis_cross", data_dir=tmp_path)
        assert records[0].educ == pytest.approx(2.0)

    def test_oasis_long_visit_in_patient_id(self, oasis_long_csv, tmp_path):
        records = load_dataset("oasis_long", data_dir=tmp_path)
        pids = [r.patient_id for r in records]
        assert any("_v1" in pid for pid in pids)
        assert any("_v2" in pid for pid in pids)

    def test_oasis_long_group_present(self, oasis_long_csv, tmp_path):
        records = load_dataset("oasis_long", data_dir=tmp_path)
        groups = {r.group for r in records}
        assert "Demented" in groups
        assert "Nondemented" in groups

    def test_max_records_caps_result(self, alzheimer_csv, tmp_path):
        records = load_dataset("alzheimer", max_records=2, data_dir=tmp_path)
        assert len(records) == 2

    def test_valid_datasets_list(self):
        assert "alzheimer" in VALID_DATASETS
        assert "oasis_cross" in VALID_DATASETS
        assert "oasis_long" in VALID_DATASETS


# ── Malformed-data robustness regression (data/patients/bad_test/) ───────────
#
# docs/VERIFICATION_REPORT.md's Round 1 "Robustness Check" manually fed a CSV
# with a missing/blank Group value and reported a native KeyError. That
# fixture (data/patients/bad_test/alzheimer.csv) was never wired into the
# automated suite. Re-testing it here shows the *current* loader does not
# raise at all: `_load_alzheimer` reads fields via `row.get(...)`, so a
# missing or blank Group value degrades to `group=None` and `label_for()`
# falls back to the CDR threshold rather than crashing. That is arguably
# better behavior than a bare KeyError, but it means the Round 1 report's
# specific claim no longer matches the code — recorded honestly as a
# "Round 6" finding in VERIFICATION_REPORT.md rather than silently updated.

class TestMalformedCsvRobustness:
    """Regression test for the data/patients/bad_test/ fixture."""

    BAD_TEST_DIR = Path(__file__).resolve().parents[2] / "data" / "patients" / "bad_test"

    @pytest.mark.skipif(
        not (BAD_TEST_DIR / "alzheimer.csv").exists(),
        reason="data/patients/bad_test/alzheimer.csv fixture not present",
    )
    def test_loads_without_raising(self):
        records = load_dataset("alzheimer", data_dir=self.BAD_TEST_DIR)
        assert len(records) == 2

    @pytest.mark.skipif(
        not (BAD_TEST_DIR / "alzheimer.csv").exists(),
        reason="data/patients/bad_test/alzheimer.csv fixture not present",
    )
    def test_blank_group_value_becomes_none(self):
        records = load_dataset("alzheimer", data_dir=self.BAD_TEST_DIR)
        assert records[1].group is None

    @pytest.mark.skipif(
        not (BAD_TEST_DIR / "alzheimer.csv").exists(),
        reason="data/patients/bad_test/alzheimer.csv fixture not present",
    )
    def test_blank_group_label_falls_back_to_cdr(self):
        records = load_dataset("alzheimer", data_dir=self.BAD_TEST_DIR)
        # Second row: Group="" -> None, CDR=0 -> label falls back to 0.
        assert label_for(records[1]) == 0
