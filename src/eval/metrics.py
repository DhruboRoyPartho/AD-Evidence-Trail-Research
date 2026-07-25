"""
src/eval/metrics.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 — Evaluation metrics (§9).

Pure-Python / sklearn metric computations.  No LLM calls anywhere in this
module.  All functions accept plain Python types or dataclass instances from
earlier milestones so they can be tested fully offline.

Public API
──────────
MetricsTable                                     — dataclass
groundedness_score(verified)                     -> float
hallucination_rate(verified)                     -> float
coverage(verified, claims)                       -> float
auroc(labels, scores)                            -> float | None
sensitivity_specificity(labels, preds)           -> tuple[float, float]
bootstrap_ci(values, n_boot, seed, alpha)        -> tuple[float, float] | None
compute_metrics_table(results, patient_labels)   -> MetricsTable
print_metrics_table(table)                       -> None
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("metrics")

# Confidence label → continuous score for AUROC
CONFIDENCE_TO_SCORE: dict[str, float] = {
    "high":   1.0,
    "medium": 0.5,
    "low":    0.0,
}

# Minimum sample size for AUROC / sensitivity / specificity to be reported.
# Below this threshold the metrics have no statistical meaning and are
MIN_AUROC_N: int = 10


# ── Data structure ────────────────────────────────────────────────────────────

@dataclass
class MetricsTable:
    """
    Aggregated evaluation metrics for one baseline condition over N patients.

    ``auroc``, ``sensitivity``, and ``specificity`` are ``None`` when fewer
    than two unique diagnosis labels are present OR when n < MIN_AUROC_N
    (too few samples for meaningful ROC computation).

    ``mean_semantic_groundedness`` uses the condition-agnostic entity-matching
    score from ``entity_grounded_score()`` and is valid for all three
    conditions including llm_only.
    """
    condition: str
    n_patients: int
    mean_groundedness: float
    mean_hallucination_rate: float
    mean_coverage: float
    mean_no_evidence_rate: float
    mean_semantic_groundedness: float
    auroc: float | None
    sensitivity: float | None
    specificity: float | None
    groundedness_ci: tuple[float, float] | None = None
    auroc_ci: tuple[float, float] | None = None
    # AUROC of the deterministic MMSE/nWBV risk score (see
    # ``deterministic_risk_score``). Reported alongside the LLM-derived AUROC
    # so the two can be compared directly: the deterministic score never sees
    # the label (CDR/Group), so its AUROC is identical in label-visible and
    # label-withheld modes, isolating how much genuine diagnostic signal the
    # small LLM leaves unused.
    auroc_deterministic: float | None = None
    auroc_deterministic_ci: tuple[float, float] | None = None


# ── Per-patient metrics ───────────────────────────────────────────────────────

def groundedness_score(verified) -> float:
    """
    Fraction of sentences whose claim_ids all resolve to real retrieved claims.

    Delegates directly to `VerifiedExplanation.groundedness_score`.

    Returns
    -------
    float in [0.0, 1.0]
    """
    return float(verified.groundedness_score)


def hallucination_rate(verified) -> float:
    """
    Fraction of sentences that failed verification (1 − groundedness_score).

    Returns
    -------
    float in [0.0, 1.0]
    """
    return 1.0 - groundedness_score(verified)


def coverage(verified, claims) -> float:
    """
    Fraction of retrieved claims that were actually cited in passing sentences.

    coverage = |{claim_ids cited in passing sentences}| / |claims|

    A claim counts as cited if it appears in at least one passing sentence.
    Returns 0.0 when `claims` is empty.

    Parameters
    ----------
    verified : VerifiedExplanation from verify_claims()
    claims   : list[Claim] — the full retrieved set

    Returns
    -------
    float in [0.0, 1.0]
    """
    if not claims:
        return 0.0

    valid_ids = {c.claim_id for c in claims}
    cited: set[str] = set()
    for verdict in verified.verdicts:
        if verdict.passed:
            cited.update(verdict.claim_ids)

    cited_and_valid = cited & valid_ids
    return len(cited_and_valid) / len(valid_ids)


# ── Deterministic diagnostic risk score ───────────────────────────────────────

# Weights are fixed a priori from clinical reasoning, NOT tuned on the
# evaluation labels: MMSE is a validated cognitive screen and the dominant
# dementia indicator, so it carries most of the weight; nWBV (a single-timepoint
# structural measure) is a lighter secondary cue. Neither is the diagnostic
# label (Group) nor its clinical proxy (CDR), so this score is leakage-free and
# is, by construction, identical in label-visible and label-withheld modes.
_MMSE_WEIGHT: float = 0.75
_NWBV_WEIGHT: float = 0.25
_NWBV_HIGH: float = 0.80   # nWBV at/above this contributes no atrophy risk
_NWBV_LOW: float = 0.60    # nWBV at/below this contributes maximal atrophy risk


def deterministic_risk_score(
    mmse: float | None,
    nwbv: float | None,
) -> float:
    """
    Compute a transparent, deterministic Alzheimer's risk score in [0, 1] from a
    patient's MMSE and nWBV — the two non-label clinical fields retained even in
    label-withheld ("strict") mode.

    This is the auditable counterpart to the LLM's self-reported ``risk_score``:
    it uses a fixed, documented formula rather than a stochastic model call, so
    its diagnostic AUROC does not depend on prompt quality or model temperature
    and cannot silently collapse to a constant. Because it never reads CDR/Group,
    its value is identical whether or not those fields are withheld.

    Mapping (each sub-score is a monotone, clipped linear ramp):
      - MMSE 30 → 0.0 risk, MMSE 0 → 1.0 risk       (lower MMSE = higher risk)
      - nWBV ≥ 0.80 → 0.0 risk, nWBV ≤ 0.60 → 1.0   (lower volume = higher risk)
    Missing fields are dropped and the remaining weight renormalised; if both are
    missing the score defaults to 0.5 (maximally uninformative).

    Parameters
    ----------
    mmse : Mini-Mental State Examination score (0–30), or None
    nwbv : normalized whole-brain volume, or None

    Returns
    -------
    float in [0.0, 1.0]
    """
    parts: list[float] = []
    weights: list[float] = []

    if mmse is not None:
        mmse_risk = min(max((30.0 - float(mmse)) / 30.0, 0.0), 1.0)
        parts.append(mmse_risk)
        weights.append(_MMSE_WEIGHT)

    if nwbv is not None:
        span = _NWBV_HIGH - _NWBV_LOW
        nwbv_risk = min(max((_NWBV_HIGH - float(nwbv)) / span, 0.0), 1.0)
        parts.append(nwbv_risk)
        weights.append(_NWBV_WEIGHT)

    if not parts:
        return 0.5

    return round(sum(p * w for p, w in zip(parts, weights)) / sum(weights), 4)


# ── Population-level metrics ──────────────────────────────────────────────────

def auroc(labels: list[int], scores: list[float]) -> float | None:
    """
    Compute ROC-AUC score.

    Parameters
    ----------
    labels : binary ground-truth labels (0 / 1)
    scores : continuous predicted scores (higher = more likely positive)

    Returns
    -------
    float in [0.0, 1.0], or None if fewer than 2 unique labels are present
    (sklearn raises in that case — we return None instead).
    """
    if len(labels) < 2 or len(set(labels)) < 2:
        log.warning(
            "auroc: fewer than 2 unique labels in sample (%s unique) — returning None.",
            len(set(labels)),
        )
        return None

    try:
        from sklearn.metrics import roc_auc_score  # noqa: PLC0415
        return float(roc_auc_score(labels, scores))
    except Exception as exc:
        log.warning("auroc: sklearn error — %s", exc)
        return None


def sensitivity_specificity(
    labels: list[int],
    preds: list[int],
) -> tuple[float, float]:
    """
    Compute sensitivity (recall for the positive class) and specificity
    (recall for the negative class) from binary predictions.

    Parameters
    ----------
    labels : ground-truth binary labels (0 / 1)
    preds  : predicted binary labels (0 / 1)

    Returns
    -------
    (sensitivity, specificity) — each in [0.0, 1.0]; returns (0.0, 0.0)
    when no positive or negative examples exist.
    """
    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
    tn = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 0)
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return sens, spec


def bootstrap_ci(
    values: list[float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """
    Percentile bootstrap confidence interval for the mean of `values`.

    Appropriate for the modest sample sizes (n~50) used in this project's
    evaluation — gives an honest sense of uncertainty around a mean rather
    than reporting a single point estimate as if it were exact.

    Parameters
    ----------
    values : per-patient metric values (e.g. groundedness_score per patient)
    n_boot : number of bootstrap resamples
    seed   : RNG seed, for reproducibility across runs
    alpha  : significance level (0.05 -> 95% CI)

    Returns
    -------
    (lower, upper) bound of the (1-alpha) CI, or None if `values` is empty
    or has fewer than 2 elements (a CI is not meaningful on a single point).
    """
    import numpy as np

    n = len(values)
    if n < 2:
        return None

    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = sample.mean()

    lo = float(np.percentile(boot_means, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return (lo, hi)


# ── Aggregate over a patient cohort ──────────────────────────────────────────

def compute_metrics_table(
    results,                         # list[BaselineResult]
    patient_labels: dict[str, int],  # patient_id -> 0 (healthy) or 1 (demented)
) -> MetricsTable:
    """
    Aggregate per-patient `BaselineResult` objects into a `MetricsTable`.

    Parameters
    ----------
    results        : list of BaselineResult (all same condition)
    patient_labels : mapping from patient_id to binary diagnosis label
                     (1 = Demented, 0 = Nondemented / Converted)

    Returns
    -------
    MetricsTable
    """
    if not results:
        return MetricsTable(
            condition="unknown",
            n_patients=0,
            mean_groundedness=0.0,
            mean_hallucination_rate=0.0,
            mean_coverage=0.0,
            mean_no_evidence_rate=0.0,
            mean_semantic_groundedness=0.0,
            auroc=None,
            sensitivity=None,
            specificity=None,
        )

    condition = results[0].condition
    n = len(results)

    mean_g = sum(r.groundedness_score for r in results) / n
    mean_h = sum(r.hallucination_rate for r in results) / n
    mean_c = sum(r.coverage for r in results) / n
    
    # Measure fraction of patients with 0 candidate claims. 
    # (In BaselineResult, n_candidate_claims tells us the pool size)
    mean_no_ev = sum(1 for r in results if getattr(r, "n_candidate_claims", len(r.claims)) == 0) / n

    mean_sem_g = sum(
        getattr(r, "semantic_groundedness", 0.0) for r in results
    ) / n

    groundedness_ci = bootstrap_ci([r.groundedness_score for r in results])

    # Suppress AUROC / sensitivity / specificity when n is too small.
    # n < MIN_AUROC_N means the metric has no statistical meaning.
    auroc_ci = None
    auroc_deterministic = None
    auroc_deterministic_ci = None
    if n < MIN_AUROC_N:
        log.warning(
            "MetricsTable[%s]: n=%d < MIN_AUROC_N=%d — "
            "AUROC/sensitivity/specificity suppressed (insufficient sample).",
            results[0].condition, n, MIN_AUROC_N,
        )
        auc, sens, spec = None, None, None
    else:
        # Build parallel label / score arrays for AUROC
        valid_pairs = [
            (patient_labels[r.patient_id],
             r.predicted_risk_score,
             r.predicted_diagnosis)
            for r in results
            if r.patient_id in patient_labels
        ]

        if valid_pairs:
            lbls, scores, diags = zip(*valid_pairs)
            lbls, scores, diags = list(lbls), list(scores), list(diags)
            auc = auroc(lbls, scores)

            # Predict 1 if model explicitly said "positive", else 0
            preds = [1 if d == "positive" else 0 for d in diags]
            sens, spec = sensitivity_specificity(lbls, preds)
            # Convert to None when AUROC is None (degenerate sample)
            if auc is None:
                sens, spec = None, None
            else:
                auroc_ci = _bootstrap_auroc_ci(lbls, scores)

            # Parallel AUROC from the deterministic MMSE/nWBV risk score.
            det_scores = [
                r.deterministic_risk_score
                for r in results
                if r.patient_id in patient_labels
            ]
            auroc_deterministic = auroc(lbls, det_scores)
            if auroc_deterministic is not None:
                auroc_deterministic_ci = _bootstrap_auroc_ci(lbls, det_scores)
        else:
            auc, sens, spec = None, None, None

    log.info(
        "MetricsTable[%s]: n=%d  g=%.3f  h=%.3f  sem_g=%.3f  cov=%.3f  "
        "auroc=%s  auroc_det=%s  sens=%s  spec=%s",
        condition, n, mean_g, mean_h, mean_sem_g, mean_c,
        f"{auc:.3f}" if auc is not None else "N/A",
        f"{auroc_deterministic:.3f}" if auroc_deterministic is not None else "N/A",
        f"{sens:.3f}" if sens is not None else "N/A",
        f"{spec:.3f}" if spec is not None else "N/A",
    )

    return MetricsTable(
        condition=condition,
        n_patients=n,
        mean_groundedness=mean_g,
        mean_hallucination_rate=mean_h,
        mean_coverage=mean_c,
        mean_no_evidence_rate=mean_no_ev,
        mean_semantic_groundedness=mean_sem_g,
        auroc=auc,
        sensitivity=sens,
        specificity=spec,
        groundedness_ci=groundedness_ci,
        auroc_ci=auroc_ci,
        auroc_deterministic=auroc_deterministic,
        auroc_deterministic_ci=auroc_deterministic_ci,
    )


def _bootstrap_auroc_ci(
    labels: list[int],
    scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """
    Paired bootstrap CI for AUROC: resample (label, score) pairs together
    (not independently) so the label/score correspondence is preserved,
    recompute AUROC on each resample, and take the percentile interval.

    Returns None if fewer than MIN_AUROC_N pairs, or if a resample can't
    produce 2 unique labels often enough to form a stable interval.
    """
    import numpy as np

    n = len(labels)
    if n < MIN_AUROC_N:
        return None

    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    lbls = np.asarray(labels)
    scrs = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)

    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        l_sample, s_sample = lbls[idx], scrs[idx]
        if len(set(l_sample.tolist())) < 2:
            continue
        try:
            boot_aucs.append(roc_auc_score(l_sample, s_sample))
        except ValueError:
            continue

    if len(boot_aucs) < n_boot // 4:
        # Too many degenerate resamples (label imbalance) for a stable CI.
        return None

    lo = float(np.percentile(boot_aucs, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_aucs, 100 * (1 - alpha / 2)))
    return (lo, hi)


# ── Reporting ─────────────────────────────────────────────────────────────────

def _fmt_ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "N/A"


def print_metrics_table(table: MetricsTable) -> None:
    """Pretty-print a MetricsTable to stdout."""
    def _fmt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  Metrics — condition: {table.condition}")
    print(f"  Patients evaluated : {table.n_patients}")
    print(sep)
    print(f"  Groundedness (cit) : {_fmt(table.mean_groundedness)}  95% CI {_fmt_ci(table.groundedness_ci)}")
    print(f"  Groundedness (ent) : {_fmt(table.mean_semantic_groundedness)}")
    print(f"  Hallucination rate : {_fmt(table.mean_hallucination_rate)}")
    print(f"  No-evidence rate   : {_fmt(table.mean_no_evidence_rate)}")
    print(f"  Coverage           : {_fmt(table.mean_coverage)}")
    print(f"  AUROC              : {_fmt(table.auroc)}  95% CI {_fmt_ci(table.auroc_ci)}")
    print(f"  Sensitivity        : {_fmt(table.sensitivity)}")
    print(f"  Specificity        : {_fmt(table.specificity)}")
    print(sep)
