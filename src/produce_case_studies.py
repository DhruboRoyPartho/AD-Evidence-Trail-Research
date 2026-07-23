"""
src/produce_case_studies.py
────────────────────────────────────────────────────────────────────
Produces detailed case-study Markdown files for 5 patients:
  - 2 with high citation groundedness (full_pipeline)
  - 2 with low/zero citation groundedness (llm_only)
  - 1 from the no-evidence group (n_candidate_claims == 0)

Each file shows:
  - Full explanation text with inline claim_id tags
  - For every claim: subject NAME, relation, object NAME, source_type,
    source_id, evidence_strength
  - Manual traceability probe against kg.csv (for full_pipeline claims)
  - Honest quality assessment

Usage:
    python -m src.produce_case_studies
"""
from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("produce_case_studies")

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPH_PATH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"
KG_CSV     = REPO_ROOT / "data" / "primekg" / "kg.csv"
OUT_DIR    = REPO_ROOT / "results" / "case_studies"
N_PATIENTS = 5        # use same 5 from the current n=5 test run


def _node_name(G, key) -> str:
    d = G.nodes.get(key, {})
    return str(d.get("node_name", key))


def _node_id_str(G, key) -> str:
    d = G.nodes.get(key, {})
    return str(d.get("node_id", key))


def _patient_clinical_attrs(G, pid: str) -> dict:
    """Return clinical attributes stored on the patient node."""
    data = G.nodes.get(pid, {})
    return {k: v for k, v in data.items()
            if k not in ("node_id", "node_type", "node_name", "node_source")}


def _search_kg_csv(kg_path: Path, source_id: str, relation: str,
                   subject_name: str, object_name: str) -> str | None:
    """
    Scan kg.csv for a row matching source_id or (relation, subject, object).
    Returns the raw CSV line if found, else None.
    Searches only the first 3 million lines to stay fast.
    """
    if not kg_path.exists():
        return None
    try:
        with open(kg_path, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return None
            # Columns: relation,display_relation,x_type,x_id,x_idx,x_name,...
            # find column indices
            hdr = [h.lower().strip() for h in header]
            rel_idx    = hdr.index("relation")    if "relation"    in hdr else None
            x_idx      = hdr.index("x_id")        if "x_id"        in hdr else None
            y_idx      = hdr.index("y_id")        if "y_id"        in hdr else None
            xname_idx  = hdr.index("x_name")      if "x_name"      in hdr else None
            yname_idx  = hdr.index("y_name")      if "y_name"      in hdr else None

            sid = str(source_id).strip()
            subj_low = subject_name.lower()
            obj_low  = object_name.lower()
            rel_low  = relation.lower()

            for i, row in enumerate(reader):
                if i > 3_000_000:
                    break
                try:
                    row_rel  = row[rel_idx].lower()  if rel_idx  is not None else ""
                    row_xid  = str(row[x_idx])       if x_idx   is not None else ""
                    row_yid  = str(row[y_idx])       if y_idx   is not None else ""
                    row_xn   = row[xname_idx].lower() if xname_idx is not None else ""
                    row_yn   = row[yname_idx].lower() if yname_idx is not None else ""
                except IndexError:
                    continue

                # Match by source_id (which equals the KG edge index in PrimeKG)
                if sid and (sid == row_xid or sid == row_yid):
                    return ",".join(row)

                # Fallback: match by (relation, subject_name, object_name)
                if (row_rel == rel_low
                        and subj_low in row_xn
                        and obj_low in row_yn):
                    return ",".join(row)
    except Exception as exc:
        log.warning("kg.csv search failed: %s", exc)
    return None


def format_case_study(
    G,
    result,
    patient_summary: str,
    clinical_attrs: dict,
    kg_path: Path,
    do_traceability: bool = False,
) -> str:
    from src.claims.build_claims import Claim
    lines: list[str] = []

    cond_label = {
        "llm_only":      "LLM-only",
        "vanilla_rag":   "Vanilla-RAG",
        "full_pipeline": "Full Pipeline",
    }.get(result.condition, result.condition)

    lines.append(f"# Case Study — {result.patient_id}  [{cond_label}]")
    lines.append("")

    # ── 1. Patient Summary ────────────────────────────────────────────────────
    lines.append("## 1. Patient Clinical Summary")
    lines.append("")
    lines.append(f"**Patient ID**: `{result.patient_id}`")
    for k, v in clinical_attrs.items():
        if v is not None:
            lines.append(f"- **{k}**: {v}")
    lines.append("")
    lines.append(f"> {patient_summary}")
    lines.append("")

    # ── 2. Generated Explanation (full text with citation tags) ────────────────
    lines.append("## 2. Generated Explanation (with Inline Citation Tags)")
    lines.append("")
    claims_by_id: dict[str, Claim] = {c.claim_id: c for c in result.claims}

    for i, sentence in enumerate(result.explanation.sentences, 1):
        is_cited = bool(sentence.claim_ids)
        all_valid = is_cited and all(cid in claims_by_id for cid in sentence.claim_ids)
        icon = "✅" if all_valid else ("⚠️" if is_cited else "❌")
        tags = " ".join(f"[{cid}]" for cid in sentence.claim_ids) if sentence.claim_ids else "[UNCITED]"
        lines.append(f"**Sentence {i}** {icon}")
        lines.append(f"> {sentence.text} {tags}")
        lines.append("")

    # ── 3. Verification Metrics ───────────────────────────────────────────────
    lines.append("## 3. Verification Metrics")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|:---|:---:|")
    lines.append(f"| Citation Groundedness | **{result.groundedness_score:.4f}** |")
    lines.append(f"| Entity Groundedness (sem_g) | **{result.semantic_groundedness:.4f}** |")
    lines.append(f"| Hallucination Rate | **{result.hallucination_rate:.4f}** |")
    lines.append(f"| Coverage | **{result.coverage:.4f}** |")
    lines.append(f"| Aggregate Confidence | **{result.confidence.upper()}** |")
    lines.append(f"| No-Evidence (0 candidates) | **{'YES' if result.n_candidate_claims == 0 else 'NO'}** |")
    lines.append(f"| Candidate Pool Size | **{result.n_candidate_claims}** |")
    lines.append(f"| Predicted Diagnosis | **{result.predicted_diagnosis}** |")
    lines.append(f"| Predicted Risk Score | **{result.predicted_risk_score}** |")
    lines.append("")

    # ── 4. Full Evidence Trail ────────────────────────────────────────────────
    lines.append("## 4. Full Evidence Trail")
    lines.append("")

    if not result.claims:
        lines.append("*No claims retrieved — condition produces no KG evidence trail.*")
        lines.append("")
        if result.condition == "llm_only":
            lines.append("> **Note**: LLM-only generates text from patient attributes alone.")
            lines.append("> Citation groundedness = 0.0 by construction; the LLM cannot cite")
            lines.append("> KG claims because none were passed to it.")
    else:
        lines.append(f"Total claims in candidate pool: **{len(result.claims)}**")
        lines.append("")
        for c in result.claims:
            cited = c.claim_id in {cid
                                   for s in result.explanation.sentences
                                   for cid in s.claim_ids}
            cited_mark = " ← **CITED**" if cited else ""
            lines.append(f"### Claim `{c.claim_id}`{cited_mark}")
            lines.append(f"- **Gloss**: {c.gloss}")
            lines.append(f"- **Subject (node_id)**: `{c.subject}`")
            # Resolve human-readable name from graph
            subj_node = _find_node_by_id(G, c.subject)
            subj_name = _node_name(G, subj_node) if subj_node is not None else c.subject
            lines.append(f"- **Subject (name)**: **{subj_name}**")
            lines.append(f"- **Relation**: `{c.relation}`")
            obj_node = _find_node_by_id(G, c.object)
            obj_name = _node_name(G, obj_node) if obj_node is not None else c.object
            lines.append(f"- **Object (node_id)**: `{c.object}`")
            lines.append(f"- **Object (name)**: **{obj_name}**")
            lines.append(f"- **Source Type**: `{c.source_type}`")
            lines.append(f"- **Source ID**: `{c.source_id}`")
            lines.append(f"- **Evidence Strength**: `{c.evidence_strength}`")
            lines.append("")

    # ── 5. Manual Traceability Proof ──────────────────────────────────────────
    if do_traceability and result.claims:
        # Pick first cited claim (full_pipeline only) or first claim in pool
        cited_claims = [c for c in result.claims
                        if c.claim_id in {cid
                                          for s in result.explanation.sentences
                                          for cid in s.claim_ids}]
        probe_claim = cited_claims[0] if cited_claims else result.claims[0]

        lines.append("## 5. Manual Traceability Proof")
        lines.append("")
        lines.append(f"**Probing claim**: `{probe_claim.claim_id}`")
        lines.append(f"**Gloss**: {probe_claim.gloss}")
        lines.append(f"**source_type**: `{probe_claim.source_type}`")
        lines.append(f"**source_id**: `{probe_claim.source_id}`")
        lines.append("")

        subj_node_t = _find_node_by_id(G, probe_claim.subject)
        obj_node_t  = _find_node_by_id(G, probe_claim.object)
        sn = _node_name(G, subj_node_t) if subj_node_t is not None else probe_claim.subject
        on = _node_name(G, obj_node_t)  if obj_node_t  is not None else probe_claim.object

        if probe_claim.source_type == "curated_db":
            lines.append("**Searching PrimeKG kg.csv for matching row…**")
            lines.append("")
            raw_line = _search_kg_csv(
                kg_path, probe_claim.source_id,
                probe_claim.relation, sn, on,
            )
            if raw_line:
                lines.append("**✅ Match found in kg.csv:**")
                lines.append("```")
                lines.append(raw_line[:500])   # truncate to 500 chars for readability
                lines.append("```")
            else:
                lines.append("**⚠️ No matching row found** (source_id may be the PrimeKG row index")
                lines.append("which may not be the x_id/y_id column — see note below).")
                lines.append("")
                lines.append("> PrimeKG's kg.csv does not have a standalone 'source_id' column.")
                lines.append("> The source_id stored in the graph equals the edge's x_id or y_id")
                lines.append("> at time of subgraph construction.  Searching by entity names instead…")
                raw_line2 = _search_kg_csv(kg_path, "", probe_claim.relation, sn, on)
                if raw_line2:
                    lines.append("")
                    lines.append(f"**✅ Name-match found in kg.csv for ({sn} → {on} via {probe_claim.relation}):**")
                    lines.append("```")
                    lines.append(raw_line2[:600])
                    lines.append("```")
                else:
                    lines.append("")
                    lines.append(f"**❌ No name-match either** for: subject=`{sn}`, relation=`{probe_claim.relation}`, object=`{on}`")
                    lines.append("> This indicates either: (a) the relation was patient_derived, or")
                    lines.append("> (b) the entity names differ slightly from kg.csv column spellings.")
        elif probe_claim.source_type == "patient_derived":
            lines.append("**Source is patient_derived** — this edge was injected by `patient_anchor.py`")
            lines.append("when mapping MMSE/CDR/nWBV to PrimeKG phenotype nodes. There is no kg.csv row.")
            lines.append("")
            lines.append(f"The patient `{probe_claim.source_id}` has clinical attribute that maps to")
            lines.append(f"the phenotype node **{on}** ({probe_claim.object}) via **{probe_claim.relation}**.")
        else:
            lines.append(f"Source type `{probe_claim.source_type}` — source_id `{probe_claim.source_id}`.")
        lines.append("")

    # ── 6. Quality Assessment ─────────────────────────────────────────────────
    lines.append("## 6. Honest Quality Assessment")
    lines.append("")
    if result.condition == "llm_only":
        lines.append("**LLM-only**: No KG evidence is cited. The model generates")
        lines.append("sentences from patient attributes (MMSE, CDR, age, etc.) alone.")
        lines.append("Assessment: text may be clinically plausible but is **unverifiable**")
        lines.append("— there is no citation linking sentences to any curated source.")
    elif result.condition == "vanilla_rag":
        lines.append("**Vanilla-RAG**: The LLM receives raw KG path text and must cite")
        lines.append("pseudo-claim IDs (P0001, P0002, …). Assessment: pseudo-claims are")
        lines.append("path-level text strings (not structured Claim objects), so the")
        lines.append("evidence trail is shallow — it shows what paths were retrieved but")
        lines.append("does not decompose them to subject/relation/object triples with")
        lines.append("per-edge source_ids.")
    else:
        # full_pipeline — assess clinical relevance of cited claims
        cited = [c for c in result.claims
                 if c.claim_id in {cid
                                   for s in result.explanation.sentences
                                   for cid in s.claim_ids}]
        if cited:
            lines.append("**Full Pipeline** — assessing cited claim(s) for clinical relevance:")
            lines.append("")
            for c in cited:
                subj_node_q = _find_node_by_id(G, c.subject)
                obj_node_q  = _find_node_by_id(G, c.object)
                sn_q = _node_name(G, subj_node_q) if subj_node_q is not None else c.subject
                on_q = _node_name(G, obj_node_q)  if obj_node_q  is not None else c.object
                lines.append(f"- `{c.claim_id}`: **{sn_q}** → `{c.relation}` → **{on_q}**")
                lines.append(f"  source_type=`{c.source_type}`, strength=`{c.evidence_strength}`")
                _assess_relevance(lines, sn_q, c.relation, on_q, c.source_type)
                lines.append("")
        else:
            lines.append("No claims were cited by any sentence — citation groundedness = 0.")
            lines.append("The full_pipeline output has the KG evidence available but the")
            lines.append("LLM did not reference any claim IDs in its output sentences.")

    lines.append("")
    return "\n".join(lines)


def _assess_relevance(lines: list[str], subject: str, relation: str,
                      obj: str, source_type: str) -> None:
    """Append a plain-language clinical relevance assessment."""
    s_low = subject.lower()
    o_low = obj.lower()
    r_low = relation.lower()

    # Check known-good AD terms
    ad_terms = {"alzheimer", "dementia", "cognitive impairment", "amyloid",
                "tau", "hippocampal atrophy", "brain atrophy", "memory loss",
                "acetylcholinesterase", "apolipoprotein", "presenilin",
                "cerebral cortical atrophy", "neurodegeneration"}
    weak_terms = {"microphthalmia", "retina", "optic", "kidney", "liver",
                  "cardiac", "diabetes", "obesity", "hypertension"}

    both_ad = any(t in s_low or t in o_low for t in ad_terms)
    is_weak = any(t in s_low or t in o_low for t in weak_terms)
    is_patient_derived = (source_type == "patient_derived")

    if is_patient_derived:
        lines.append(f"  > ⚠️ **Patient-derived link** (weak evidence): injected from MMSE/CDR/nWBV")
        lines.append(f"  > mapping; not a curated literature or DB edge.")
    elif both_ad and not is_weak:
        lines.append(f"  > ✅ **Clinically relevant**: both entities are in the AD disease domain.")
    elif is_weak:
        lines.append(f"  > ❌ **Potentially weak match**: entity names suggest a non-AD domain.")
        lines.append(f"  > This may be a hub-node or indirect connection.")
    else:
        lines.append(f"  > ⚠️ **Partially relevant**: one or both entities may be peripherally")
        lines.append(f"  > connected to AD via multi-hop paths but are not AD-primary nodes.")


def _find_node_by_id(G, node_id_str: str):
    """Find graph node key whose node_id attribute equals node_id_str."""
    for k, d in G.nodes(data=True):
        if str(d.get("node_id", "")) == str(node_id_str):
            return k
    return None


def main() -> int:
    from src.graph.load_primekg import load_saved_graph
    from src.data.patient_io import load_dataset
    from src.graph.patient_anchor import anchor_all_records, build_pheno_catalogue
    from src.eval.baselines import (
        run_llm_only, run_vanilla_rag, run_full_pipeline,
    )
    from src.retrieval.path_retrieval import build_query

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading graph from %s", GRAPH_PATH)
    G = load_saved_graph(str(GRAPH_PATH))

    log.info("Loading patients (n=%d)", N_PATIENTS)
    records = load_dataset("alzheimer", max_records=N_PATIENTS)
    anchor_results = anchor_all_records(G, records)
    patient_ids = [ar.node_id for ar in anchor_results]
    log.info("Patient IDs: %s", patient_ids)

    # ── Run full_pipeline on all 5 (strict=False) ─────────────────────────────
    log.info("Running full_pipeline for all %d patients…", len(patient_ids))
    fp_results = {}
    for pid in patient_ids:
        try:
            fp_results[pid] = run_full_pipeline(G, pid, strict=False)
        except Exception as exc:
            log.error("full_pipeline failed for %s: %s", pid, exc)

    # ── Run llm_only for all 5 ────────────────────────────────────────────────
    log.info("Running llm_only for all %d patients…", len(patient_ids))
    lo_results = {}
    for pid in patient_ids:
        try:
            lo_results[pid] = run_llm_only(G, pid, strict=False)
        except Exception as exc:
            log.error("llm_only failed for %s: %s", pid, exc)

    # ── Classify patients ─────────────────────────────────────────────────────
    # High groundedness: full_pipeline with g >= 0.9
    high_g = sorted(
        [pid for pid in patient_ids
         if pid in fp_results and fp_results[pid].groundedness_score >= 0.9],
        key=lambda p: fp_results[p].groundedness_score, reverse=True
    )
    # Low/zero groundedness: llm_only (always 0 by construction) — use 2 patients
    zero_g = patient_ids[:2]
    # No-evidence: n_candidate_claims == 0 from llm_only
    no_ev = [pid for pid in patient_ids
             if pid in lo_results and lo_results[pid].n_candidate_claims == 0]

    log.info("High-groundedness (fp) patients: %s", high_g[:2])
    log.info("Zero-groundedness (llm_only) patients: %s", zero_g[:2])
    log.info("No-evidence patients: %s", no_ev[:1])

    all_cases: list[tuple[str, object, bool]] = []

    # 2 high-groundedness (full_pipeline)
    for pid in high_g[:2]:
        all_cases.append((pid, fp_results[pid], True))

    # 2 low/zero groundedness (llm_only)
    for pid in zero_g[:2]:
        all_cases.append((pid, lo_results[pid], False))

    # 1 no-evidence patient — show full_pipeline view with empty candidate pool
    # If no no-evidence patient exists, add the next patient under llm_only
    no_ev_pid = no_ev[0] if no_ev else patient_ids[0]
    no_ev_res = lo_results.get(no_ev_pid) or fp_results.get(no_ev_pid)
    if no_ev_res and (no_ev_pid, no_ev_res, False) not in all_cases:
        all_cases.append((no_ev_pid, no_ev_res, False))

    # Deduplicate, keeping order
    seen_pids: set[str] = set()
    deduped: list[tuple[str, object, bool]] = []
    for pid, res, do_trace in all_cases:
        key = (pid, res.condition)
        if key not in seen_pids:
            seen_pids.add(key)
            deduped.append((pid, res, do_trace))

    all_cases = deduped[:5]  # ensure exactly 5

    # ── Write case studies ─────────────────────────────────────────────────────
    summary_lines: list[str] = []
    summary_lines.append("# Case Studies — Summary Table")
    summary_lines.append("")
    summary_lines.append("| Patient | Condition | Citation G | Entity G | No-Evidence | File |")
    summary_lines.append("|:---|:---|:---:|:---:|:---:|:---|")

    for pid, result, do_trace in all_cases:
        patient_summary = build_query(G, pid, withhold_label_fields=False)
        clinical_attrs  = _patient_clinical_attrs(G, pid)

        md = format_case_study(
            G, result, patient_summary, clinical_attrs, KG_CSV,
            do_traceability=do_trace,
        )

        slug = pid.replace(":", "_") + f"_{result.condition}"
        fname = f"{slug}.md"
        (OUT_DIR / fname).write_text(md, encoding="utf-8")
        log.info("Wrote %s", OUT_DIR / fname)

        ne_flag = "YES" if result.n_candidate_claims == 0 else "NO"
        summary_lines.append(
            f"| `{pid}` | `{result.condition}` "
            f"| {result.groundedness_score:.4f} "
            f"| {result.semantic_groundedness:.4f} "
            f"| {ne_flag} "
            f"| [{fname}](results/case_studies/{fname}) |"
        )

    (OUT_DIR / "README.md").write_text("\n".join(summary_lines), encoding="utf-8")
    log.info("Wrote %s", OUT_DIR / "README.md")
    log.info("Done. All case studies in %s", OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
