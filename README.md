# AD Evidence Trail

**Auditable, claim-grounded explanations for patient-level Alzheimer's disease diagnosis, built on a knowledge-graph-constrained LLM pipeline.**

> A research prototype — not a clinical tool. Every explanation this pipeline produces is a research artifact, evaluated and reported with its actual limitations below, not a diagnostic recommendation.

---

## Research contribution

Free-text LLM explanations of a patient's Alzheimer's risk are fluent but not verifiable: nothing stops the model from asserting something plausible-sounding that isn't actually supported by any source. This project builds a pipeline where that isn't possible by construction, via three properties:

1. **Patient-anchored subgraphs** — each patient's MMSE/CDR/nWBV/age attributes are linked into PrimeKG (a curated biomedical knowledge graph) as first-class graph nodes, not just queried against a population-level graph.
2. **Claim-level provenance before generation** — every fact the LLM is allowed to state is materialized as a deterministic, source-cited `Claim` object *before* the LLM runs. The LLM composes from that fixed set; it cannot introduce a fact that isn't already a tagged claim.
3. **Deterministic verification, not a trained classifier** — hallucination checking is a plain Python set-membership lookup (`claim_id ∈ retrieved_claims`), not an ML model. Cheap, exact, and itself auditable.

The pipeline is compared against an `llm_only` baseline (no graph) and a `vanilla_rag` baseline (retrieved graph text, no claim structure) across a 3-condition baseline ladder, under both a label-visible and a label-withheld ("strict") prompt mode. Results, including where the approach falls short, are in [Results](#results) below.

## Architecture

```
PrimeKG + DALK AD-literature KG  →  NetworkX MultiDiGraph (every edge: relation, source_type, source_id, evidence_strength)
                                              │
Patient CSV (OASIS-derived)  →  Patient nodes anchored into the graph
                                              │
                                   Hop-limited path retrieval (embedding + evidence-strength ranked)
                                              │
                                   Deterministic Claim objects (templated gloss, one per retrieved edge)
                                              │
                              medgemma:4b (Ollama, temperature=0) — composes ONLY from the claim set,
                              every sentence tagged with the claim_id(s) it's based on
                                              │
                              Verification pass — every claim_id checked against the retrieved set;
                              unverifiable sentences flagged, groundedness_score computed
                                              │
                              Confidence aggregation + evaluation (baseline ladder, metrics, figures)
```

Full component-level specification: [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md).

## Setup

- **Python:** 3.10+, plain `venv` (no conda, no notebooks)
- **Disk/RAM:** ~2GB disk (PrimeKG + patient data), ~8GB RAM recommended
- **Ollama:** required, for the local `medgemma:4b` model

```bash
# 1. Clone and enter the repo
git clone <repo_url> && cd ad-evidence-trail2

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate

# 3. Dependencies
pip install -r requirements.txt

# 4. Ollama model (run `ollama serve` first if it isn't already running)
ollama pull medgemma:4b

# 5. Download PrimeKG/DALK raw data (~35 min, ~1.5GB download)
./setup.sh

# 6. Build the graph: PrimeKG AD subgraph -> merge in DALK's literature KG
#    (with hub-node pruning, both for PrimeKG and for DALK's own hub entities) -> anchor patients
python -m src.graph.load_primekg
python -m src.graph.load_ad_kg
python -m src.graph.patient_anchor
```

`data/patients/{alzheimer.csv, oasis_cross-sectional.csv, oasis_longitudinal.csv}` are already included — no manual download needed for patient data. Step 6 produces `data/primekg/ad_subgraph_anchored.gpickle`, the file every command below reads by default; re-run it (all three commands) any time you want to rebuild from scratch.

## Running it

**Single patient, full pipeline:**
```bash
python -m src.main --dataset alzheimer --patient-id row_0000 --condition full
```

**Full dataset, all three baseline conditions, CPU-budget capped:**
```bash
python -m src.main --dataset alzheimer --patient-id all --condition all \
    --max-patients 10 --output-dir results/run_alzheimer_full
```

**The canonical, reproducible evaluation** (what every number in this README comes from — 50 patients × 3 conditions × 2 label modes, ~2-3 hours on a CPU-only laptop):
```bash
python -m src.run_final
```
This is deterministic (temperature=0, deterministic retrieval): re-running it reproduces `results/final/metrics.csv` exactly. It checkpoints progress after every completed patient to `results/final/.checkpoint.pkl`, so if it's interrupted, resume without redoing finished patients:
```bash
python -m src.run_final --resume
```

## Output structure

```
results/final/
├── metrics.csv               # one row per (patient, condition): both label-visible and strict metrics
├── metrics_summary.md        # aggregated headline table, both modes, with 95% bootstrap CIs
├── figures/
│   ├── groundedness_comparison.png   # citation/entity groundedness, hallucination, coverage — by condition
│   ├── auroc_leakage.png             # the label-leakage finding: AUROC with vs. without CDR/Group visible
│   ├── diagnostic_roc.png            # ROC curve, label-visible mode
│   └── evidence_trail_<patient_id>.png  # one patient's claim → KG path → source, drawn as a graph
└── case_studies/              # 5 full-pipeline case studies with inline citations and full evidence trails
```

## Results

Cohort: n=50 patients (`alzheimer.csv`), model `medgemma:4b`, graph = PrimeKG + DALK AD-literature KG (genuinely merged — see [Limitations](#limitations) for the audit history behind that qualifier), reproduced by `python -m src.run_final`. 95% CIs are 2000-resample percentile bootstrap (see `bootstrap_ci()` in `src/eval/metrics.py`) — at this cohort size they are fairly wide, so read differences of a few points as directional, not precise.

### Label-Visible Mode

`AUROC (LLM)` uses the risk score the model emits; `AUROC (det)` uses a deterministic MMSE/nWBV formula that never reads the label, so it is identical in both modes.

| Condition | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.420 | 0.982 | [0.955, 1.000] | 0.790 |
| Vanilla-RAG | 0.560 | [0.43, 0.69] | 0.220 | 0.440 | 0.525 | 0.420 | 0.873 | [0.766, 0.954] | 0.790 |
| **Full Pipeline** | **0.580** | [0.44, 0.72] | **0.520** | 0.420 | 0.309 | 0.420 | 0.919 | [0.832, 0.979] | 0.790 |

### Label-Withheld Mode (Strict — CDR genuinely excluded from retrieval, not just from the prompt summary)

| Condition | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.620 | 0.635 | [0.458, 0.798] | 0.790 |
| Vanilla-RAG | 0.350 | [0.23, 0.49] | 0.120 | 0.650 | 0.310 | 0.620 | 0.738 | [0.602, 0.866] | 0.790 |
| **Full Pipeline** | **0.380** | [0.24, 0.52] | 0.280 | 0.620 | 0.160 | 0.620 | 0.700 | [0.542, 0.845] | 0.790 |

![Groundedness, hallucination and coverage by condition](results/final/figures/groundedness_comparison.png)

![AUROC: LLM (visible vs. withheld) vs. deterministic MMSE/nWBV](results/final/figures/auroc_leakage.png)

**What this supports:** the full pipeline is the only condition that produces a citation structure at all (`llm_only` is 0.0 by construction) and beats Vanilla-RAG on both citation and entity groundedness; on the 29 patients with any evidence, its citation groundedness is a perfect 1.00 and its entity groundedness 0.90. **What it doesn't support:** the LLM's visible-mode AUROC (0.92–0.98) looks strong but is substantially inflated by CDR leakage — with CDR genuinely withheld the LLM's AUROC drops to 0.64–0.74. It does *not* collapse to chance; an earlier round reported exactly 0.50, which turned out to be a prompt-template bug (a constant `risk_score: 0.85` copied for every patient), not a real absence of signal. The diagnostic number the system can actually defend is the **deterministic** MMSE/nWBV AUROC of 0.79, which never touches the label and so is identical in both modes — higher than what the small LLM extracts from the same fields on its own. See [Limitations](#limitations) for the full picture.

## Limitations

Reported directly rather than smoothed over — see [docs/VERIFICATION_REPORT.md](docs/VERIFICATION_REPORT.md) for the full eight-round audit history these were found and fixed across, including three rounds (6, 7, 8) that found real defects in a version of this pipeline that earlier rounds had already signed off as complete:

- **The LLM's own diagnostic accuracy is partly label-dependent, and modest once the label is withheld.** The visible-mode LLM AUROC (0.92–0.98) is substantially inflated by leakage of the label-correlated CDR field; with CDR genuinely withheld it drops to 0.64–0.74. Do not read the visible-mode LLM AUROC as evidence of real diagnostic capability. The defensible diagnostic number is the deterministic MMSE/nWBV AUROC (0.79), which never reads the label.
- **An earlier reported strict-mode AUROC of exactly 0.50 was a bug, not a finding.** Every prompt template carried a literal `"risk_score": 0.85` example that the small model copied verbatim for all patients once CDR was removed, forcing a constant score (AUROC 0.50 by construction). Fixed in Round 8 (anchor removed, MMSE/nWBV scoring rubric added); strict-mode LLM AUROC recovered to 0.64–0.74.
- **A prior version of "strict mode" only redacted the prompt's one-sentence summary, not the retrieved claims/context block** — a patient's exact CDR score could still reach the LLM through a claim like `(value: 0.5)` even when the summary said nothing about it. This was found and fixed (`retrieve_paths(..., strict=True)` now excludes the CDR-derived graph edge from traversal entirely, not just from display); the table above reflects the corrected, genuinely-ablated version.
- **No-evidence rate: 42% (visible) / 62% (strict).** Down from 64%/68% before the Round-8 node-mapping fix, which corrected a defect where the most common patient severity tier (CDR = 0.5 / mild) mapped only to `cognitive impairment` — a node *absent* from the merged graph — and so silently received no evidence link. This remains a genuine coverage limitation: even corrected, PrimeKG+DALK's vocabulary still doesn't map cleanly onto OASIS-style tabular attributes for a large minority of this cohort.
- **Entity-level groundedness** uses exact-substring matching with no synonym/paraphrase support, which likely undercounts true semantic alignment somewhat uniformly across conditions — the relative comparison between conditions is more trustworthy than the absolute values.
- **`medgemma:4b`'s risk-score output shows low diversity** (e.g. `0.85` recurring across many patients at temperature=0) — traced to the model anchoring on a literal example value in the prompt's few-shot schema rather than computing a patient-specific score.
- **n=50, single tabular source.** Adequate to move past a smoke-test sample size, but still modest for strong statistical claims — hence the bootstrap CIs above.
- Patient data is an OASIS-derived tabular stand-in, not multi-omics or longitudinal EHR data; ROSMAP/ADNI remain a future upgrade path pending data-use approval.
- No prospective clinician evaluation of explanation quality has been conducted.

## Testing

```bash
# Fast offline suite (no Ollama needed — LLM calls are mocked)
pytest tests/ -m "not slow" -v

# Full suite including slow integration tests
pytest tests/ -v
```

## References

- Chandak, Huang & Zitnik (2023). *Building a knowledge graph to enable precision medicine.* Scientific Data. (PrimeKG)
- Li et al. (2024). *DALK: Dynamic Co-Augmentation of LLMs and KG to Answer Alzheimer's Disease Questions with Scientific Literature.* Findings of ACL: EMNLP 2024.
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.

---

Full technical/architectural specification: [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) · Full audit trail (eight rounds, including defects found in versions of the pipeline earlier rounds had already signed off as complete): [docs/VERIFICATION_REPORT.md](docs/VERIFICATION_REPORT.md) · Full research report with discussion: [docs/RESEARCH_PROPOSAL_UPDATED.docx](docs/RESEARCH_PROPOSAL_UPDATED.docx)
