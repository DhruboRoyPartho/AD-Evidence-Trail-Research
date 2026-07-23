```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 2: Literature Review

## 2.1 Existing Research

### 2.1.1 PrimeKG

PrimeKG [1] is a general-purpose precision-medicine knowledge graph that integrates 20 biomedical resources (genes, proteins, drugs, diseases, phenotypes, pathways) into a single structured graph of roughly 129,000 nodes and 8.1 million edges. It is not itself a diagnostic-reasoning system; it is a data resource. This project uses PrimeKG as the core knowledge layer (Chapter 4, Section 4.2) rather than as a competing approach, and its scale is precisely what makes hub-degree pruning (Section 3.3) necessary once any downstream retrieval algorithm has to traverse it.

### 2.1.2 DALK

DALK (Dynamic Co-Augmentation of LLMs and Knowledge Graphs) [3] constructs an Alzheimer's-specific knowledge graph from scientific literature (via named-entity and relation extraction over PubMed abstracts) and uses a self-aware retrieval mechanism to augment LLM question-answering for AD-related queries. DALK operates at the literature question-answering level: it answers general questions about Alzheimer's disease using literature-derived evidence, but it does not anchor any individual patient's data into the graph, and it does not enforce claim-level provenance on its generated answers — the LLM composes freely from retrieved context. This project reuses DALK's literature knowledge graph directly (Section 4.2.2) as one of two data sources merged into the working graph, rather than reimplementing literature extraction from scratch, which the project's scope (Chapter 1, Section 1.7) explicitly excludes as a separate research problem.

### 2.1.3 PRISM-ML

PRISM-ML [4] integrates multi-omics and electronic health record data with a knowledge-graph approach to propose personalised drug-repurposing candidates for Alzheimer's disease, using explainable-AI techniques to justify its recommendations. Its explainability target is drug-target identification for a research/discovery audience, not a patient-facing natural-language diagnostic explanation with sentence-level source citations — a different output modality and a different intended reader.

### 2.1.4 GNNRAI and Related Explainable-GNN Approaches

GNNRAI [5] and similar graph neural network approaches provide feature-level explainability for multi-omics biomarker identification: given a trained GNN's prediction, they highlight which input features or subgraph structures contributed most to it. This is a genuinely different explainability paradigm from the one this project pursues — feature attribution over a trained model's internal representation, rather than natural-language, citation-grounded explanation composed from independently-verifiable claims. Feature attribution also depends on a trained predictive model existing in the first place, which this project deliberately avoids (Chapter 1, Section 1.7) in order to keep the hallucination-detection mechanism a plain deterministic lookup rather than another model to be trusted.

### 2.1.5 General Medical KG-RAG Frameworks

A broader family of systems — Medical Graph RAG, HyKGE, KG-Rank, and similar frameworks — improve medical question-answering accuracy by retrieving structured knowledge-graph context alongside or instead of unstructured text. These systems target general medical QA (e.g., licensing-exam-style questions, or open clinical queries) rather than the specific problem of explaining one patient's individual diagnostic risk with a fully-traceable evidence trail. Where their retrieval design overlaps with this project's (embedding-similarity ranking over graph paths), their generation step typically remains unconstrained free-text composition, which is the exact gap this project's claim-tagging mechanism (Section 3.4–3.5) is built to close.

## 2.2 Comparative Analysis

Table 2.1 positions this project against the systems reviewed above along the three dimensions this work treats as necessary and jointly absent from prior work: patient-level anchoring, claim-level provenance materialised *before* generation, and a verification mechanism that is deterministic rather than another trained model.

**Table 2.1 — Comparative positioning against related systems**

| System | Patient-level anchoring | Claim-level provenance before generation | Deterministic (non-learned) verification | Primary output |
|--------------|:------------------:|:-------------------:|:---------------------:|-------------------------|
| PrimeKG [1] | — | — | — | Structured KG (data resource, not a reasoning system) |
| DALK [3] | No | No | No | Free-text answers to general AD questions |
| PRISM-ML [4] | Partial (multi-omics/EHR input) | No | No | Ranked drug-repurposing candidates |
| GNNRAI [5] | No (population-level features) | N/A (feature attribution, not text) | N/A | Feature-importance explanation of a GNN prediction |
| General medical KG-RAG (Medical Graph RAG, HyKGE, KG-Rank) | No | No | No | Free-text answers to medical QA queries |
| **This project** | **Yes** | **Yes** | **Yes** | **Patient-specific, claim-tagged explanation with a verified evidence trail** |

## 2.3 Research Gap

No system reviewed above combines all three properties in the "Yes" column of Table 2.1 at once. DALK comes closest in domain (Alzheimer's disease specifically) but stops at population-level literature QA. PRISM-ML and GNNRAI address explainability for a different task (drug repurposing, biomarker attribution) and a different consumer (a researcher, not a patient-facing explanation). General medical KG-RAG frameworks retrieve structured context but still generate freely from it.

The gap this project addresses is therefore specific: **a method for anchoring an individual patient's own attributes into a general biomedical knowledge graph, converting the graph evidence connected to that patient into deterministic, source-cited claim objects before any language model runs, constraining the language model to compose only from that claim set with explicit per-sentence citations, and verifying every citation with a deterministic, non-learned pass.** Chapter 3 describes how each of these four steps is implemented, and Chapter 5 reports what happens when this design is evaluated honestly — including the respects in which it partially succeeds and the respects in which its current data sources limit it.
