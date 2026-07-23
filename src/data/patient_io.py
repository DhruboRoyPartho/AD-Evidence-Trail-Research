"""
src/data/patient_io.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 — Unified patient data layer (§6.2).

Loads all three patient CSV files behind a single ``PatientRecord``
representation so the rest of the pipeline (anchoring, retrieval, claims,
composition) never needs to know which source file a patient came from.

Dataset identifiers
───────────────────
``alzheimer``   → data/patients/alzheimer.csv
                  (brsdincer/alzheimer-features, OASIS cross-sectional)
``oasis_cross`` → data/patients/oasis_cross-sectional.csv  (OASIS-1)
``oasis_long``  → data/patients/oasis_longitudinal.csv     (OASIS-2)

Schema differences handled here
────────────────────────────────
• ``alzheimer.csv``      : Group, M/F, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
• ``oasis_cross``        : ID, M/F, Hand, Age, Educ, SES, MMSE, CDR, eTIV, nWBV, ASF, Delay
                           — No Group column → group=None; label derived from CDR.
• ``oasis_longitudinal`` : Subject ID, MRI ID, Group, Visit, MR Delay, M/F, Hand,
                           Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
                           — Multi-visit; each row → separate PatientRecord.
                           patient_id = ``<SubjectID>_v<Visit>``

Public API
──────────
PatientRecord                          — dataclass
load_dataset(name, max_records)        → list[PatientRecord]
to_series(record)                      → pd.Series   (for patient_anchor compat)
label_for(record)                      → int   (1=Demented, 0 otherwise)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("patient_io")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "patients"

DATASET_FILES: dict[str, str] = {
    "alzheimer":   "alzheimer.csv",
    "oasis_cross": "oasis_cross-sectional.csv",
    "oasis_long":  "oasis_longitudinal.csv",
}

VALID_DATASETS = list(DATASET_FILES.keys())


# ── PatientRecord ─────────────────────────────────────────────────────────────

@dataclass
class PatientRecord:
    """
    Unified patient representation across all three source datasets.

    Fields that cannot be derived from a given dataset are set to None.
    Dataset-specific extras (Hand, Visit, MR Delay, etc.) land in ``extra``.
    """
    patient_id: str           # stable unique string ID
    dataset: str              # "alzheimer" | "oasis_cross" | "oasis_long"
    group: str | None         # "Demented" / "Nondemented" / "Converted" / None
    sex: str | None           # "M" / "F" / None
    age: float | None
    educ: float | None
    ses: float | None
    mmse: float | None
    cdr: float | None
    etiv: float | None
    nwbv: float | None
    asf: float | None
    extra: dict[str, Any] = field(default_factory=dict)


# ── Label derivation ──────────────────────────────────────────────────────────

def label_for(record: PatientRecord) -> int:
    """
    Return a binary diagnostic label (1 = Demented, 0 = Nondemented/Unknown).

    Priority:
      1. ``group == "Demented"``          → 1
      2. No group but ``CDR >= 1.0``      → 1  (used for oasis_cross)
      3. Everything else                  → 0
    """
    if record.group is not None:
        return 1 if record.group.strip().lower() == "demented" else 0
    # Fallback: use CDR threshold for datasets without a Group column
    if record.cdr is not None and record.cdr >= 1.0:
        return 1
    return 0


# ── Compatibility shim for patient_anchor.py ──────────────────────────────────

def to_series(record: PatientRecord) -> pd.Series:
    """
    Convert a ``PatientRecord`` into a ``pd.Series`` shaped like the
    alzheimer.csv schema so that ``patient_anchor.anchor_patient()`` can
    consume it without modification.
    """
    return pd.Series({
        "Group":  record.group or "",
        "M/F":    record.sex or "",
        "Age":    record.age,
        "EDUC":   record.educ,
        "SES":    record.ses,
        "MMSE":   record.mmse,
        "CDR":    record.cdr,
        "eTIV":   record.etiv,
        "nWBV":   record.nwbv,
        "ASF":    record.asf,
        **record.extra,
    })


# ── Private helpers ───────────────────────────────────────────────────────────

def _safe_float(val: Any) -> float | None:
    """Convert a value to float, returning None on failure."""
    try:
        f = float(val)
        import math
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _safe_str(val: Any) -> str | None:
    """Convert a value to stripped string, returning None for empties."""
    if val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() not in {"nan", "n/a", ""} else None


# ── Dataset-specific loaders ──────────────────────────────────────────────────

def _load_alzheimer(path: Path, max_records: int | None) -> list[PatientRecord]:
    """
    Load alzheimer.csv (brsdincer/alzheimer-features, OASIS cross-sectional).

    Schema: Group, M/F, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
    Row index used as patient_id: ``row_NNNN``
    """
    df = pd.read_csv(path, dtype=str)
    if max_records is not None:
        df = df.head(max_records)

    records: list[PatientRecord] = []
    for i, row in df.iterrows():
        records.append(PatientRecord(
            patient_id=f"row_{i:04d}",
            dataset="alzheimer",
            group=_safe_str(row.get("Group")),
            sex=_safe_str(row.get("M/F")),
            age=_safe_float(row.get("Age")),
            educ=_safe_float(row.get("EDUC")),
            ses=_safe_float(row.get("SES")),
            mmse=_safe_float(row.get("MMSE")),
            cdr=_safe_float(row.get("CDR")),
            etiv=_safe_float(row.get("eTIV")),
            nwbv=_safe_float(row.get("nWBV")),
            asf=_safe_float(row.get("ASF")),
        ))
    log.info("Loaded %d records from alzheimer.csv", len(records))
    return records


def _load_oasis_cross(path: Path, max_records: int | None) -> list[PatientRecord]:
    """
    Load oasis_cross-sectional.csv (OASIS-1).

    Schema: ID, M/F, Hand, Age, Educ, SES, MMSE, CDR, eTIV, nWBV, ASF, Delay
    Note: No 'Group' column — group=None; label derived from CDR.
    patient_id = ID column value.
    """
    df = pd.read_csv(path, dtype=str)
    if max_records is not None:
        df = df.head(max_records)

    records: list[PatientRecord] = []
    for _, row in df.iterrows():
        pid = _safe_str(row.get("ID")) or f"oasis1_{_}"
        records.append(PatientRecord(
            patient_id=pid,
            dataset="oasis_cross",
            group=None,          # no Group column in OASIS-1
            sex=_safe_str(row.get("M/F")),
            age=_safe_float(row.get("Age")),
            educ=_safe_float(row.get("Educ")),
            ses=_safe_float(row.get("SES")),
            mmse=_safe_float(row.get("MMSE")),
            cdr=_safe_float(row.get("CDR")),
            etiv=_safe_float(row.get("eTIV")),
            nwbv=_safe_float(row.get("nWBV")),
            asf=_safe_float(row.get("ASF")),
            extra={
                k: _safe_str(row.get(k))
                for k in ["Hand", "Delay"]
                if row.get(k) is not None
            },
        ))
    log.info("Loaded %d records from oasis_cross-sectional.csv", len(records))
    return records


def _load_oasis_long(path: Path, max_records: int | None) -> list[PatientRecord]:
    """
    Load oasis_longitudinal.csv (OASIS-2).

    Schema: Subject ID, MRI ID, Group, Visit, MR Delay, M/F, Hand,
            Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
    Each row is a separate visit → treated as a separate PatientRecord.
    patient_id = ``<SubjectID>_v<Visit>``
    """
    df = pd.read_csv(path, dtype=str)
    if max_records is not None:
        df = df.head(max_records)

    records: list[PatientRecord] = []
    for _, row in df.iterrows():
        subject_id = _safe_str(row.get("Subject ID")) or f"subj_{_}"
        visit = _safe_str(row.get("Visit")) or "1"
        pid = f"{subject_id}_v{visit}"
        records.append(PatientRecord(
            patient_id=pid,
            dataset="oasis_long",
            group=_safe_str(row.get("Group")),
            sex=_safe_str(row.get("M/F")),
            age=_safe_float(row.get("Age")),
            educ=_safe_float(row.get("EDUC")),
            ses=_safe_float(row.get("SES")),
            mmse=_safe_float(row.get("MMSE")),
            cdr=_safe_float(row.get("CDR")),
            etiv=_safe_float(row.get("eTIV")),
            nwbv=_safe_float(row.get("nWBV")),
            asf=_safe_float(row.get("ASF")),
            extra={
                k: _safe_str(row.get(k))
                for k in ["MRI ID", "Hand", "MR Delay"]
                if row.get(k) is not None
            },
        ))
    log.info("Loaded %d records from oasis_longitudinal.csv", len(records))
    return records


# ── Public API ────────────────────────────────────────────────────────────────

def load_dataset(
    name: str,
    max_records: int | None = None,
    data_dir: Path | None = None,
) -> list[PatientRecord]:
    """
    Load one of the three patient datasets by name.

    Parameters
    ----------
    name        : "alzheimer" | "oasis_cross" | "oasis_long"
    max_records : optional cap on the number of records returned (for
                  CPU-budget runs); None = all records
    data_dir    : override the default data/patients/ directory

    Returns
    -------
    list[PatientRecord]

    Raises
    ------
    ValueError          if ``name`` is not a known dataset identifier
    FileNotFoundError   if the CSV file does not exist
    """
    if name not in DATASET_FILES:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Choose from: {VALID_DATASETS}"
        )

    base = data_dir or DATA_DIR
    path = base / DATASET_FILES[name]

    if not path.exists():
        raise FileNotFoundError(
            f"Patient dataset not found: {path}\n"
            f"Run setup.sh or place the CSV manually in data/patients/."
        )

    loaders = {
        "alzheimer":   _load_alzheimer,
        "oasis_cross": _load_oasis_cross,
        "oasis_long":  _load_oasis_long,
    }
    return loaders[name](path, max_records)
