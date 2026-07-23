# Project Context: Auditable Evidence-Trail Explanations for Patient-Level Alzheimer's Disease Diagnosis

> **Purpose of this document:** This is the full technical context for an AI coding agent (e.g. Claude Code) to build this research project end-to-end. It contains the research framing, hard scope constraints, data schemas, component specifications, and a milestone checklist. Read this entire document before writing any code. When a decision isn't covered here, prefer the simplest option that keeps the project runnable on a single laptop with no dedicated GPU.

---

## 1. Project Snapshot

| | |
|---|---|
| **Title** | Auditable Evidence-Trail Explanations for Patient-Level Alzheimer's Disease Diagnosis |
| **Research area** | Retrieval-Augmented Generation (RAG) over biomedical knowledge graphs with grounded evidence |
| **Core idea** | Given one patient's genetic/proteomic/clinical attributes, generate a natural-language explanation of their Alzheimer's likelihood in which every factual sentence is traceable to a specific, cited knowledge-graph edge — not free-text LLM prose |
| **Target hardware** | Student laptop, no dedicated GPU assumed |
| **Environment** | Plain Python + `venv` only — no conda, no Jupyter notebooks |
| **LLM** | `medgemma:4b` via Ollama, running locally (see §5) |
| **Budget** | $0 — every dataset, model, and tool must be free/open |
| **Deliverable** | A working local pipeline + evaluation results (groundedness, hallucination rate, diagnostic accuracy) + a handful of case-study write-ups |

---

## 2. Background (condensed)

Alzheimer's disease (AD) diagnosis draws on heterogeneous evidence: literature, genetic/proteomic markers, drug data, and individual patient records. LLMs can synthesize this fluently but hallucinate; knowledge graphs (KGs) are structured and source-traceable but can't generate natural language on their own. Prior work (DALK, EMNLP 2024) combines an AD-specific literature KG with an LLM for general question-answering, and other systems (PRISM-ML, GNNRAI, population-level multi-modal AD studies) target drug repurposing or population-level hypothesis generation. **None of them produce a patient-specific, claim-level auditable explanation** — i.e., an explanation where a reader can click through every sentence to the exact graph edge and source that justifies it. That gap is what this project builds.

## 3. Research Contribution (what makes this novel — keep these properties intact)

1. **Patient-anchored subgraphs**: an individual's specific attributes are linked into a general biomedical KG, not just queried against a population-level graph.
2. **Claim-level provenance before generation**: every fact the LLM is allowed to state is materialized as a deterministic, source-cited object *before* the LLM runs — the LLM cannot introduce a fact that isn't already a tagged claim.
3. **A verification pass, not a verification model**: hallucination checking is a deterministic lookup (does this claim_id map to a real retrieved edge?), not a trained classifier. This is cheaper, faster, and itself auditable.

If an implementation choice would erode any of these three properties (e.g., letting the LLM free-generate facts, or skipping the verification pass "for now"), stop and flag it rather than silently proceeding — it would undermine the entire research contribution.

---

## 4. Explicit Scope Rules for the Agent

**Do:**
- Use plain Python scripts/modules only, isolated with a standard `venv` (`python3 -m venv .venv`). Do not use conda/Anaconda/Miniconda, and do not use Jupyter notebooks for any pipeline logic or exploration.
- Reuse existing open resources (PrimeKG, DALK's KG) instead of building a knowledge graph from raw literature.
- Keep the graph in memory (NetworkX). Do not stand up a graph database.
- Keep every LLM call local via Ollama (`medgemma:4b`). Do not require a paid API key for the pipeline to run end-to-end.
- Use the small, free patient-level tabular dataset (§6) as the default patient data source.
- Implement verification as plain Python string/ID matching against the retrieved subgraph — no ML model.
- Keep each pipeline stage as an independent, testable Python module with a clear input/output contract (§8) so it can be unit-tested in isolation.

**Do not:**
- Do not attempt to build a custom literature-extraction pipeline — that time sink is explicitly out of scope.
- Do not deploy Neo4j, a vector database, or any external service — everything should run with `python main.py` on a laptop.
- Do not wait on or require ROSMAP/ADNI access to get a working pipeline — those are optional upgrades, never a blocker.
- Do not train any new model (embedding model, verifier, classifier). Use pre-trained/off-the-shelf components only.
- Do not present any output as clinically validated or deployment-ready. Every explanation the system produces should be treated as a research prototype output.
- Do not let the LLM compose an explanation from a free-form prompt without the claim-tagging constraint — even in early prototyping, keep the tagging contract in place, or the groundedness metric becomes meaningless.

---

## 5. Tech Stack & Environment

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.10+ | |
| Graph | `networkx` | In-memory; PrimeKG loads in a few seconds |
| Data handling | `pandas`, `numpy` | |
| Embeddings (retrieval ranking) | `sentence-transformers` with `all-MiniLM-L6-v2` | Small and CPU-friendly; swap to a biomedical model (e.g. PubMedBERT-based) later only if retrieval quality demands it — don't default to a heavy model on laptop CPU |
| LLM | Ollama, model `medgemma:4b` | Local REST API at `http://localhost:11434`; also usable via the `ollama` Python package |
| LLM role | Constrained composition + (optionally) LLM-only baseline | See §8, component 5 |

**Environment:** plain Python only — no conda, no notebooks. Use a standard `venv` for isolation.

**Install:**
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull medgemma:4b
```

All pipeline code runs as plain `.py` scripts/modules invoked from the command line (e.g. `python -m src.graph.load_primekg`). Do not introduce Jupyter notebooks, conda environments, or any notebook-based exploration — every step should be runnable and testable as a script.

**Calling the local model (composition step), example shape:**
```python
import ollama
response = ollama.chat(
    model="medgemma:4b",
    messages=[{"role": "user", "content": prompt}],
    format="json",  # request structured output where the schema requires it
)
```

Reuse `setup.sh` and `requirements.txt` from the earlier project setup for PrimeKG / DALK-KG / Kaggle data download; add `ollama pull medgemma:4b` as an additional setup step if not already present.

---

## 6. Data Sources & Schemas

| Resource | Role | Access |
|---|---|---|
| PrimeKG | Core biomedical KG (genes, proteins, drugs, diseases, phenotypes) | Free direct download, Harvard Dataverse (`kg.csv`) |
| DALK AD-literature KG | Alzheimer's-specific literature-derived KG | `github.com/David-Li0406/DALK` |
| Kaggle/OASIS tabular data | Patient-level stand-in — **already downloaded**: `data/patients/alzheimer.csv`, `data/patients/oasis_cross-sectional.csv`, `data/patients/oasis_longitudinal.csv` | Local files, no further download needed |
| ADQA benchmark | Existing AD Q&A test set, released with DALK | For quantitative comparison |
| ROSMAP / ADNI | Optional upgrade path to real multi-omics/longitudinal data | Free but requires a data-use application — not a blocker |

### 6.1 PrimeKG schema (as distributed)
```
nodes: node_index, node_id, node_type, node_name, node_source
edges: relation, display_relation, x_index (source node_index), y_index (target node_index)
```

### 6.2 Patient stand-in schemas (three real files now in `data/patients/` — verify against actual CSV headers, but expect the following)

**`alzheimer.csv`** (brsdincer/alzheimer-features, OASIS cross-sectional derived):
```
Group (Demented / Nondemented / Converted), M/F, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
```

**`oasis_cross-sectional.csv`** (OASIS-1):
```
ID, M/F, Hand, Age, Educ, SES, MMSE, CDR, eTIV, nWBV, ASF, Delay
```

**`oasis_longitudinal.csv`** (OASIS-2, repeated visits per subject):
```
Subject ID, MRI ID, Group, Visit, MR Delay, M/F, Hand, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
```

Load all three behind one common internal `PatientRecord` representation (shared field names) so the rest of the pipeline (retrieval, claims, composition) doesn't need to know which source file a patient came from. `oasis_longitudinal.csv` gives multiple visits per subject — treat each visit as a separate `PatientRecord` unless a component specifically needs the trajectory (none do in v1).

Map whichever fields exist (e.g., MMSE, CDR, Age) onto matching PrimeKG node types (phenotype/biomarker-like nodes) where a reasonable match exists. Where no clean match exists, keep the attribute in the patient record but don't force a graph link — precision over coverage.

### 6.3 Claim object schema (the core data structure — see §8.4)
```python
from dataclasses import dataclass

@dataclass
class Claim:
    claim_id: str            # unique, stable ID, e.g. "C0001"
    subject: str              # node_id of the patient-specific entity
    relation: str              # edge relation type
    object: str                # node_id of the connected entity (e.g. a gene, pathway, disease)
    source_type: str           # "curated_db" | "literature" | "patient_derived"
    source_id: str              # e.g. a PMID, DB accession, or "patient_record"
    evidence_strength: str      # e.g. "strong" | "moderate" | "weak" — see §8.4 for tiering rule
    gloss: str                  # deterministic templated natural-language rendering of the triple
```

---

## 7. Repository Structure

```
ad-evidence-trail/
├── data/
│   ├── primekg/                # kg.csv and related files
│   ├── dalk/                   # cloned DALK repo (AD-literature KG + ADQA benchmark)
│   └── patients/                # Kaggle/OASIS tabular stand-in data
├── src/
│   ├── graph/
│   │   ├── load_primekg.py      # load + filter to AD-relevant subgraph
│   │   ├── load_ad_kg.py         # load/merge DALK's AD-KG
│   │   └── patient_anchor.py     # instantiate patient nodes and link into the KG
│   ├── retrieval/
│   │   └── path_retrieval.py     # hop-limited, ranked evidence path retrieval
│   ├── claims/
│   │   └── build_claims.py        # deterministic Claim object construction + templated gloss
│   ├── composition/
│   │   └── compose_explanation.py # constrained LLM call (medgemma:4b via Ollama)
│   ├── verification/
│   │   └── verify_claims.py        # deterministic claim_id -> retrieved-edge check
│   └── eval/
│       ├── baselines.py            # LLM-only, vanilla-RAG conditions
│       └── metrics.py               # groundedness, hallucination rate, AUROC, etc.
├── results/                       # metric outputs, case studies
├── tests/                         # unit tests per module, mirroring src/ structure
├── requirements.txt
└── setup.sh
```

---

## 8. Component Specifications

Each component should be independently testable. Contracts below are the minimum interface — implementation details are the agent's judgment call as long as the contract holds.

### 8.1 Knowledge layer (`src/graph/load_primekg.py`, `load_ad_kg.py`)
- **Input:** raw PrimeKG `kg.csv`, DALK KG files.
- **Output:** a single `networkx.MultiDiGraph` where every edge has attributes `{relation, source_type, source_id, evidence_strength}`.
- **Acceptance check:** filtering the graph to nodes within 2 hops of the "Alzheimer's disease" node returns a non-trivial connected subgraph (hundreds–thousands of nodes, not the whole graph and not empty).

### 8.2 Patient-anchored subgraph (`src/graph/patient_anchor.py`)
- **Input:** one row of patient tabular data + the graph from 8.1.
- **Output:** the same graph with additional `Patient` nodes and edges connecting the patient to matched entities (biomarkers, phenotypes) already present in the KG.
- **Acceptance check:** for a given patient, at least one path of length ≤4 exists from a `Patient` node to the AD disease node (if zero, that's a valid and informative result too — log it, don't force a fake link).

### 8.3 Path retrieval and ranking (`src/retrieval/path_retrieval.py`)
- **Input:** the patient-anchored graph, a patient ID, a hop limit (default 4).
- **Output:** a ranked list of candidate paths (as lists of edges), scored by embedding similarity (`all-MiniLM-L6-v2` over node/edge text) + evidence-strength weighting, capped to a diverse top-N (avoid returning 5 near-duplicate paths).
- **Acceptance check:** for a synthetic test patient with a known strong link (e.g. an APOE variant), the top-ranked path surfaces that link.

### 8.4 Structured evidence object (`src/claims/build_claims.py`)
- **Input:** the ranked paths from 8.3.
- **Output:** a list of `Claim` objects (schema in §6.3), one per retrieved edge, with a **templated, deterministic gloss** (e.g. `"{subject_name} is linked to {object_name} via {relation} [source: {source_id}]"`) — never LLM-generated at this stage.
- **Evidence-strength tiering rule (simple default, adjust if needed):** `curated_db` source → "strong"; `literature` source → "moderate"; anything derived only from an embedding-similarity match with no direct source → "weak".
- **Acceptance check:** every `Claim.gloss` is fully derivable from its own fields with no external lookup — this is what makes it deterministic.

### 8.5 Constrained LLM composition (`src/composition/compose_explanation.py`)
- **Input:** the patient's `Claim` list.
- **Output:** a natural-language explanation where every factual sentence is immediately followed by (or tagged with) the `claim_id` it's based on.
- **Mechanism:** prompt `medgemma:4b` via Ollama with the claim list and an explicit instruction that it may only assert content present in the provided claims, each sentence tagged `[claim_id]`; request structured/JSON output (`format="json"` in the Ollama call) with a schema like `{"sentences": [{"text": ..., "claim_ids": [...]}]}` so tagging is enforced structurally rather than hoped for.
- **Acceptance check:** parse the model's output and confirm every sentence object has at least one non-empty `claim_ids` entry; if not, that's a failure of this component, not something to paper over downstream.

### 8.6 Verification pass (`src/verification/verify_claims.py`)
- **Input:** the composed explanation (8.5) + the original `Claim` list (8.4).
- **Output:** the explanation with any sentence whose `claim_ids` don't all resolve to real, retrieved claims flagged or stripped, plus a `groundedness_score` (fraction of sentences that passed).
- **Acceptance check:** deliberately inject one fabricated `claim_id` into a test explanation and confirm this component catches it — this is the test that matters most, since it's the hallucination firewall.

### 8.7 Confidence aggregation and interface (lightweight for v1)
- **Input:** verified explanation + per-claim evidence strength.
- **Output:** an overall confidence label (e.g. simple majority/weighted rule over "strong"/"moderate"/"weak" claims used) and a simple rendering — a printed CLI summary or a written text/JSON report file is fine for v1; no notebook and no full UI needed unless time allows.

### 8.8 Feedback loop
- Out of scope for v1. Note as future work (§12 of the research proposal) rather than building it now.

---

## 9. Evaluation Plan

**Baseline ladder** (implement all three so the comparison is meaningful):
1. LLM-only: `medgemma:4b` answers directly from the patient's raw attributes, no graph, no claims.
2. Vanilla RAG: retrieve relevant literature text chunks (no graph structure) and generate freely.
3. Full pipeline: sections 8.1–8.7 above.

**Metrics:**

| Axis | Metric | Method |
|---|---|---|
| Groundedness | % of sentences that pass the verification pass | Automatic (8.6) + a small human-audited sample |
| Diagnostic accuracy | AUROC, sensitivity, specificity | Against the patient dataset's diagnosis labels |
| Hallucination rate | Unsupported-claim rate | Compared across the 3 baseline-ladder conditions |
| Robustness | Performance with missing attributes; performance on atypical cases | Ablate patient attributes; oversample atypical cases in the qualitative review |
| Component ablations | Change in groundedness when a component is removed | Drop verification pass, or drop patient-anchoring, and re-measure |

Use the ADQA benchmark (from DALK) for an additional, independent quantitative comparison point where applicable.

---

## 10. Results, Reporting & Execution Interface

This section exists because a pipeline that only prints text to the terminal does not read as a research project. Everything below is required output, not optional polish.

### 13.1 Single, flexible CLI entrypoint
Provide one command-line entrypoint (e.g. `python -m src.main`) that accepts flags rather than requiring code edits to run different experiments:
```
python -m src.main \
  --dataset alzheimer|oasis_cross|oasis_long \
  --patient-id <id or "all">        \
  --condition full|llm_only|vanilla_rag|all \
  --hop-limit 4                      \
  --output-dir results/run_<name>
```
- `--patient-id all` runs the full dataset (or a configurable sample size for speed on CPU).
- `--condition all` runs the full baseline ladder and writes comparison output automatically.
- Every run writes to its own `--output-dir` so multiple experiments don't overwrite each other.
- No interactive prompts required to run it — it should work non-interactively for scripting/batch runs.

### 13.2 Required output artifacts (per run)
```
results/run_<name>/
├── metrics.csv              # one row per (patient, condition): groundedness, hallucination_rate, etc.
├── metrics_summary.md        # aggregated table across conditions — this is the "headline results" table
├── figures/
│   ├── hallucination_by_condition.png   # bar chart, matplotlib
│   ├── diagnostic_roc.png                # ROC curve for diagnostic accuracy
│   └── evidence_trail_<patient_id>.png   # diagram: patient -> claim -> KG path -> source, for one example patient
└── case_studies/
    ├── case_<patient_id>_1.md   # atypical/ambiguous case, full evidence trail shown inline
    └── ...                       # 3-5 total
```
Use `matplotlib` only for plots — no new heavy dependency for this. The evidence-trail diagram can be a simple `networkx` + `matplotlib` node-link drawing of the retrieved subgraph for one patient with claim_ids labeled on edges; it does not need to be elaborate, it needs to make the auditability property visible at a glance.

### 13.3 Project documentation file
Write a `README.md` at the repo root (separate from `PROJECT_CONTEXT.md`, which stays as the build spec) containing:
- One-paragraph project summary and the research contribution (§3)
- Setup instructions (venv, `pip install`, `ollama pull medgemma:4b`)
- Exact example commands for: a single-patient run, a full-dataset run, and a baseline-ladder comparison run
- Where to find the results (points at §10.2's output structure)
- A short "Results" section summarizing the headline numbers once M6 has been run, with the key figures embedded

### 13.4 Acceptance check for this section
Running the CLI once with `--condition all --patient-id all` on `alzheimer.csv` alone should be sufficient to produce a complete `results/run_.../` folder as specified above, with no manual post-processing steps.

---

## 11. Milestone Checklist (map directly to repo structure in §7)

- [ ] **M1 — Graph assembly:** PrimeKG + DALK KG loaded into a single NetworkX graph; AD-relevant subgraph explorable (§8.1).
- [ ] **M2 — Patient data mapped:** all three patient datasets loaded behind a common `PatientRecord` representation and anchored into the graph (§8.2, §6.2).
- [ ] **M3 — Retrieval working:** ranked path retrieval returns sensible, diverse paths for a test patient (§8.3).
- [ ] **M4 — Claims layer:** deterministic `Claim` objects with glosses generated from retrieved paths (§8.4).
- [ ] **M5 — Composition + verification:** `medgemma:4b` produces tagged explanations; verification pass catches injected fake claim_ids (§8.5–8.6).
- [ ] **M6 — Baseline ladder + metrics:** all three conditions run end-to-end across all three patient datasets and the ADQA benchmark; `metrics.csv`/`metrics_summary.md` populated (§9, §10.2).
- [ ] **M7 — Case studies:** 3–5 atypical/ambiguous patient cases written up qualitatively with full evidence trails (§10.2).
- [ ] **M8 — CLI & README:** the flexible CLI (§10.1) runs non-interactively end-to-end; `README.md` written (§10.3).
- [ ] **M9 — Write-up:** results folded back into the research proposal document.

---

## 12. Definition of Done for v1 (MVP)

The MVP is complete when:
1. `python -m src.main --condition all --patient-id all --dataset alzheimer` runs end-to-end with no manual steps and produces the full `results/run_.../` structure in §10.2.
2. The verification pass has been demonstrated to catch at least one deliberately injected unsupported claim.
3. The three-condition baseline ladder has been run and produces `metrics_summary.md` with real numbers (even if sample size is small).
4. At least one figure exists that visually shows the evidence trail for a real patient (claim → path → source).
5. `README.md` exists and lets a new reader set up and run the project without reading `PROJECT_CONTEXT.md` first.

---

## 13. Known Risks & Mitigations

| Risk | Mitigation |
|---|---|
| `medgemma:4b` doesn't reliably follow the claim-tagging JSON schema | Fall back to a simpler tagging format (inline `[claim_id]` markers in plain text) and parse with regex rather than requiring strict JSON if needed |
| Patient stand-in data doesn't map cleanly onto PrimeKG node types | Keep unmapped attributes in the patient record but don't force artificial graph links; report mapping coverage as a metric, not a hidden failure |
| Retrieval surfaces too many near-duplicate paths | Add a simple diversity filter (e.g. cap paths per relation type) before ranking |
| Running everything on CPU is slow | Keep subgraphs small (2–4 hop filtering), batch LLM calls, cache retrieval results per patient, and default `--patient-id` sample runs to a small N rather than the full dataset during development |

---

## 14. References

- Chandak, Huang & Zitnik (2023). *Building a knowledge graph to enable precision medicine.* Scientific Data. (PrimeKG)
- Li et al. (2024). *DALK: Dynamic Co-Augmentation of LLMs and KG to Answer Alzheimer's Disease Questions with Scientific Literature.* Findings of ACL: EMNLP 2024.
- PRISM-ML (2025). *Integrating explainable AI with multiomics systems biology and EHR data mining for personalized drug repurposing in Alzheimer's disease.* Briefings in Bioinformatics.
- GNNRAI (2025). *An explainable graph neural network approach for effectively integrating multi-omics with prior knowledge to identify biomarkers.* npj Systems Biology and Applications.

---

*This document is the single source of truth for scope and architecture. If a requirement here conflicts with something faster/easier, prefer this document — the constraints exist because they preserve the property that makes this project a research contribution (auditable, patient-level, claim-grounded explanation) rather than a generic KG-LLM demo.*
