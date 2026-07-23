```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 4: Implementation

## 4.1 Software Architecture

The implementation is organised into eight Python packages under `src/`, each corresponding to one stage of the pipeline described in Chapter 3, plus a `data/` layer that unifies the three patient CSV formats behind one representation and an `eval/` layer that implements the baseline ladder and evaluation metrics. Figure 4.1 shows how these modules import and call one another; the direction of every arrow is a real `import` or function-call dependency in the codebase, not a schematic simplification.

![Figure 4.1 — Software module interaction diagram, showing the actual import/call dependency between every package in src/.](../figures/fig_module_interaction.png)

The codebase totals approximately 5,700 lines of Python across 23 source files, plus a matching test suite (Section 4.6) of 376 automated tests. No Jupyter notebooks are used anywhere in the pipeline; every stage is runnable and testable as a plain script or module, in line with the project's environment constraints (Table 4.1).

**Table 4.1 — Software and hardware requirements**

| Requirement | Specification |
|------------------|-----------------------------------------------|
| Language | Python 3.10+ |
| Environment isolation | Plain `venv` (no conda, no Docker) |
| Graph library | `networkx` >= 3.3 (in-memory `MultiDiGraph`, no graph database) |
| Data handling | `pandas` >= 2.2, `numpy` >= 1.26 |
| Embedding model | `sentence-transformers` >= 2.7, model `all-MiniLM-L6-v2` |
| LLM runtime | `ollama` >= 0.2 (Python client), model `medgemma:4b` served locally |
| Evaluation | `scikit-learn` >= 1.5, `matplotlib` >= 3.8 |
| Hardware | Single laptop, no dedicated GPU required |
| Disk | ~ 2 GB (PrimeKG + DALK + patient data + working graph pickles) |
| RAM | ~ 8 GB recommended |

## 4.2 Dataset and Preprocessing

### 4.2.1 Knowledge-Graph Sources

PrimeKG is distributed as two CSV files (`kg.csv`, `nodes.csv`) totalling roughly 937 MB, downloaded directly from its Harvard Dataverse release. DALK's AD-literature knowledge graph is obtained by cloning its public GitHub repository, which provides both a pre-extracted triple file (`KG4LLM/Alzheimers/train.txt`) and a set of per-year JSON files of literature-extracted triples (`LLM4KG/extracted/*.json`, years 2011–2020). Table 4.2 gives the exact statistics of the graph at each construction stage, matching Figure 3.2.

**Table 4.2 — Knowledge-graph construction statistics**

| Stage | Nodes | Edges | Notes |
|----------------------|------------:|---------------:|-----------------------------|
| Raw PrimeKG | 129,375 | 8,100,498 | `kg.csv` + `nodes.csv` |
| 2-hop AD ego-graph, allowlisted + hub-pruned (> 500) | 5,435 | 20,988 | `ad_subgraph.gpickle` |
| DALK triples, deduplicated | — | 196,294 unique | From 302,634 raw (train.txt + extracted JSON) |
| Merged graph (pre-prune) | 21,643 | 217,282 | +16,208 new nodes, 24,447 bridged onto PrimeKG |
| Merged graph, hub-pruned (> 100) | 21,289 | 63,068 | 354 hub nodes removed |
| Final patient-anchored graph | 21,662 | 63,257 | 10,116 curated_db / 52,952 literature / 189 patient_derived edges |

### 4.2.2 Patient Data

Three OASIS-derived tabular datasets are supported behind a single internal `PatientRecord` representation, so the rest of the pipeline never needs to know which source file a given patient came from (Table 4.3). The evaluation reported in Chapter 5 uses `alzheimer.csv` throughout, for consistency with this project's own audit history (Chapter 5, Section 5.7), which specifically re-validated results on this dataset across seven rounds.

**Table 4.3 — Patient dataset summary**

| Dataset | Rows | Schema highlights | Role |
|---------------------------------|--------:|--------------------------|-----------------------|
| `alzheimer.csv` | 373 | Group, M/F, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF | Primary evaluation cohort (n = 50 sampled) |
| `oasis_cross-sectional.csv` | 436 | ID, M/F, Hand, Age, Educ, SES, MMSE, CDR, eTIV, nWBV, ASF, Delay | No `Group` column — label derived from CDR >= 1.0 |
| `oasis_longitudinal.csv` | 373 | Subject ID, MRI ID, Group, Visit, MR Delay, ... | Multiple visits per subject; each visit treated as one record |

Field mapping onto the knowledge graph follows the precision-over-coverage principle stated in Chapter 3, Section 3.3: MMSE, CDR, and nWBV map onto phenotype/biomarker nodes when a reasonable match exists; age, sex, education, socioeconomic status, intracranial volume, and the atlas scaling factor are retained on the patient node as attributes but are not forced into artificial graph edges.

## 4.3 Patient Anchoring

`src/graph/patient_anchor.py` implements the mapping described in Chapter 3, Section 3.3. Two implementation details are worth recording because both were the subject of defects found during this project's audit process (Chapter 5, Section 5.7):

- **Idempotent edge keys.** Each of the (at most three) patient-derived edges a patient can receive is added with an explicit, deterministic `MultiDiGraph` edge key (`"derived:MMSE"`, `"derived:CDR"`, `"derived:nWBV"`). Re-anchoring the same patient into an already-anchored graph — which happens on every pipeline invocation, since the entry points load a pre-anchored graph file and then anchor the requested cohort again at runtime — therefore overwrites rather than duplicates.
- **Phenotype catalogue matching.** A catalogue of candidate phenotype/biomarker node names is built once per graph load, and each patient's MMSE/CDR/nWBV value is mapped to the first matching catalogue entry via a fixed lookup table (`_mmse_to_candidates`, `_cdr_to_candidates`), not a fuzzy or learned similarity match — keeping the anchoring step fully deterministic and auditable.

## 4.4 Retrieval, Claims, and Composition

`src/retrieval/path_retrieval.py`, `src/claims/build_claims.py`, and `src/composition/compose_explanation.py` implement Section 3.4–3.6 respectively. The retrieval hyperparameters used throughout the evaluation are listed in Table 4.4; none were tuned against the evaluation cohort itself (they were fixed at their documented default values before the n = 50 evaluation was run), which avoids a form of evaluation leakage distinct from the label-leakage issue discussed in Chapter 5.

**Table 4.4 — Retrieval hyperparameters**

| Hyperparameter | Value | Description |
|-------------------------|----------:|----------------------------------------------|
| `hop` | 4 | Maximum path length from the patient node |
| `top_n` | 10 | Maximum ranked paths returned per patient |
| `alpha` | 0.7 | Embedding-similarity weight in the composite score (Section 3.4) |
| `max_candidates` | 500 | Cap on raw candidate paths before scoring |
| `max_per_relation` | 2 | Diversity-filter cap per first-hop relation type |
| LLM temperature | 0 | Deterministic composition, for reproducibility |

## 4.5 Verification, Confidence, and Reporting

`src/verification/verify_claims.py` implements the deterministic verification pass and confidence aggregation (Section 3.7). `src/eval/baselines.py` implements the three-condition baseline ladder (LLM-only, Vanilla-RAG, Full Pipeline), `src/eval/metrics.py` implements groundedness/AUROC/bootstrap-CI computation, and `src/eval/figures.py` and `src/eval/reporting.py` generate the comparison figures and case-study reports consumed in Chapter 5. `src/run_final.py` is the single canonical entry point that runs the entire baseline ladder across the full evaluation cohort, under both label-visible and label-withheld modes, and writes every artefact Chapter 5 reports directly — no number in Chapter 5 was computed by hand or outside this pipeline.

A checkpointing mechanism (`results/final/.checkpoint.pkl`) persists progress after every fully-evaluated patient, so that a crash partway through the roughly two-to-three-hour full-cohort run does not require restarting from the first patient — a practical necessity discovered when a first attempt at this evaluation crashed from memory pressure partway through (Chapter 5, Section 5.7, Round 7).

## 4.6 Testing Strategy

Every module has a corresponding test file under `tests/`, mirroring the `src/` structure. As of the final evaluated version of the pipeline, the fast (non-LLM) test suite comprises 376 tests, all passing, covering:

- Deterministic components (claim construction, verification, metrics, bootstrap confidence intervals) with synthetic fixtures and zero LLM calls;
- Graph construction and patient anchoring, including a dedicated regression test class for the idempotent-anchoring fix (Section 4.3) and a fabricated-claim-ID acceptance test that is the single most important test in the suite, since it directly exercises the hallucination-firewall property (Chapter 1, Section 1.6) that this project's entire contribution depends on;
- Retrieval behaviour under both label-visible and label-withheld (strict) modes, including a dedicated fixture with an independent CDR-derived edge and an independent MMSE-derived edge, to confirm that strict mode removes reachability to the former while leaving the latter intact;
- A malformed-data regression test, using a deliberately corrupted patient CSV fixture, confirming the pipeline degrades gracefully (a missing field falls back to a documented default) rather than crashing or silently fabricating a value.

Slow, LLM-dependent integration tests are marked separately (`pytest -m slow`) and mock the Ollama call, so the full test suite can be run offline in under fifteen seconds; only the final full-cohort evaluation run (Chapter 5) requires a live Ollama server and the `medgemma:4b` model.
