```{=latex}
\clearpage
\pagenumbering{arabic}
\setcounter{page}{1}
```

# Chapter 1: Introduction

## 1.1 Background

Alzheimer's disease (AD) diagnosis draws on evidence that spans very different scales and formats: molecular markers such as genes and proteins, pharmacological data on drug targets and interactions, and clinical measurements taken directly from a patient — cognitive test scores, imaging-derived brain-volume metrics, and a clinician's severity rating. Large language models (LLMs) are increasingly proposed as a way to synthesise this heterogeneous evidence into a readable explanation of a patient's likely condition. Their fluency is genuine, but so is their tendency to hallucinate: an LLM asked to explain a diagnosis will produce a plausible-sounding paragraph whether or not any specific sentence in it is actually supported by real data. In a diagnostic context this is not a cosmetic flaw. A clinician reading a fluent, well-structured explanation has no reliable way to tell which sentences are grounded in the patient's actual data and which are invented, short of independently re-deriving every claim by hand.

Knowledge graphs (KGs) offer a complementary strength. A KG such as PrimeKG [1] represents biomedical facts — gene–disease associations, drug targets, phenotype relationships — as structured triples with traceable provenance, and can be queried deterministically rather than generated stochastically. Retrieval-Augmented Generation (RAG) [2] combines the two: retrieve relevant structured or unstructured context, then let an LLM generate from it. This reduces hallucination compared to an ungrounded LLM, but in most RAG systems the generation step is still largely unconstrained — the model is free to paraphrase, combine, or embellish the retrieved material, and nothing stops it from asserting something the retrieved context does not actually say.

DALK [3] applies this RAG pattern specifically to Alzheimer's disease, building a literature-derived knowledge graph and using it to answer general AD-related questions. This is a genuine advance for population-level question answering, but it does not address a different, more clinically pointed question: given *this specific patient's* attributes, what does the evidence say about *their* likelihood of having AD, with every sentence of the answer traceable back to a specific, citable graph edge?

## 1.2 Problem Statement

Two properties are missing from existing KG–LLM systems for Alzheimer's disease, and both are necessary before such a system could be trusted in anything resembling a clinical-support role:

1. **Patient-level grounding.** Existing systems (DALK included) reason over a population-level literature graph. None of them anchor an individual patient's own attributes as first-class entities inside the graph, which means the graph has no direct representation of *this patient*, only of AD as a general topic.
2. **Claim-level, pre-generation provenance.** Even when a RAG system retrieves real graph edges, the generation step typically composes freely from that context. There is no mechanism that forces every asserted fact to correspond to a specific, materialised, source-cited object *before* the LLM ever runs — which means post-hoc fact-checking of the output is the only available safeguard, and post-hoc fact-checking of fluent free text is notoriously unreliable.

This project treats both gaps as the central problem: **build a pipeline that produces a patient-specific, natural-language explanation of Alzheimer's disease risk in which every factual sentence is traceable to a specific, cited knowledge-graph edge, and verify — empirically, not just architecturally — whether that traceability actually holds up under evaluation.**

## 1.3 Motivation

The motivation for this project is not that free-text clinical explanation is impossible to trust, but that trust should not have to be taken on faith. If a system's explanations are genuinely grounded, that groundedness ought to be checkable by a deterministic, auditable process rather than by the reader's confidence in the model's fluency. Three considerations reinforced this direction while the project was carried out:

- A pipeline that produces claim-tagged output creates a natural, cheap verification mechanism: checking whether a cited claim ID resolves to a real retrieved edge is a set-membership lookup, not a machine-learning problem. This is attractive precisely because it does not require trusting another model to police the first one.
- Diagnostic-support systems are exactly the class of application where an unverifiable but confident-sounding explanation is more dangerous than an obviously uncertain one. Making the auditability property *visible* — not just claimed in a paper — was treated as a requirement, not a nice-to-have.
- Over the course of building and evaluating this pipeline, the project's own audit process (Chapter 5, Section 5.7) surfaced defects that would have inflated the reported results had they gone unnoticed — including a case where a knowledge-graph merge step had silently never executed, and another where a "label-withheld" evaluation condition was leaking the very label it was supposed to withhold. Encountering these firsthand reinforced the original motivation: a system's own claims about its properties need to be checked, not assumed, and that principle applies as much to the evaluation code as to the pipeline itself.

## 1.4 Research Objectives

- **O1.** Construct a patient-anchored biomedical knowledge graph by combining PrimeKG with DALK's Alzheimer's-specific literature graph, and anchor individual patients' clinical attributes into it as first-class nodes and edges.
- **O2.** Design and implement a claim-level, source-cited evidence representation that is materialised deterministically, independently of and prior to any language-model call.
- **O3.** Implement a constrained LLM composition step that can only assert claim-tagged content, and a deterministic verification pass that checks every citation against the retrieved evidence set.
- **O4.** Empirically compare the resulting pipeline against an LLM-only baseline and a Vanilla-RAG baseline across a baseline ladder, under both a label-visible and a label-withheld evaluation condition, to test whether the pipeline's apparent diagnostic accuracy depends on grounded reasoning or on a label-correlated field leaking through the prompt.
- **O5.** Subject the implementation and the evaluation code itself to independent adversarial audit, and report the audit's findings — including any defects it uncovers — as part of the research contribution rather than as an implementation footnote.

## 1.5 Research Questions

- **RQ1.** Can a patient's tabular clinical attributes be anchored into a general-purpose biomedical knowledge graph such that a meaningful fraction of patients have a traceable evidence path to Alzheimer's-relevant graph entities?
- **RQ2.** Does constraining an LLM to compose only from pre-materialised, source-cited claims measurably improve citation groundedness compared to an LLM that retrieves free text (Vanilla-RAG) or no external evidence at all (LLM-only)?
- **RQ3.** Is the pipeline's apparent diagnostic accuracy attributable to genuine reasoning over graph evidence, or to a label-correlated clinical field (CDR) being available to the model — and does this differ across the three baseline-ladder conditions?
- **RQ4.** Where does a deterministic, claim-level verification pass — and independent adversarial audit of the whole pipeline — actually catch problems that a less rigorously verified system would have reported as positive results?

## 1.6 Contributions

This project makes the following contributions:

1. A working, end-to-end implementation of a **patient-anchored subgraph** construction pipeline that links an individual's MMSE, CDR, and normalised whole-brain-volume (nWBV) attributes into a combined PrimeKG + DALK knowledge graph, with idempotent anchoring (Chapter 4, Section 4.3) so that repeated pipeline invocations do not silently duplicate evidence.
2. A **claim-level provenance layer** (Chapter 3, Section 3.4) that renders every piece of retrievable evidence as a deterministic, source-cited `Claim` object with a templated natural-language gloss, generated with zero LLM calls, before any language generation occurs.
3. A **constrained composition and deterministic verification** mechanism (Chapter 3, Section 3.5–3.6) that ties every asserted sentence to a claim ID and checks that ID against the retrieved evidence set using plain set membership — a hallucination firewall that does not itself depend on a trained model.
4. An **empirical evaluation across a three-condition baseline ladder** (Chapter 5) under both label-visible and label-withheld prompting, including a statistically-grounded (paired-bootstrap) check of which observed differences between conditions are actually distinguishable from sampling noise at n = 50 — a step frequently skipped in similarly-scoped student research projects.
5. A documented, **eight-round independent audit trail** (Chapter 5, Section 5.7) of the pipeline and its own evaluation code, reported in full rather than selectively, including three rounds in which defects were found in a version of the pipeline that an earlier round had already signed off as complete — among them a prompt-template artefact that had made a headline diagnostic number a degenerate constant, and a node-mapping bug that had suppressed evidence for the most common patient severity tier.

## 1.7 Scope

This project is explicitly scoped as a research prototype, not a clinical tool, and several boundaries were set deliberately:

- The patient data source is OASIS-derived tabular data (`alzheimer.csv`, cross-sectional and longitudinal OASIS releases) — a free, openly accessible stand-in for real multi-omics or longitudinal EHR data. ROSMAP/ADNI-style richer datasets are noted as a future upgrade path (Chapter 6), not attempted here, since they require a data-use application outside this project's timeline.
- The entire pipeline runs on a single laptop with no dedicated GPU, using free and openly licensed tools: PrimeKG (Harvard Dataverse), DALK's public repository, NetworkX for in-memory graph storage, and `medgemma:4b` served locally through Ollama.
- No new model — embedding model, verifier, or classifier — is trained anywhere in this pipeline. Verification is a deterministic lookup by design (Section 1.3), and retrieval ranking uses an off-the-shelf sentence-embedding model (`all-MiniLM-L6-v2`) rather than a fine-tuned one.
- No prospective clinical evaluation, and no claim of diagnostic validity, is made anywhere in this report. Where the evaluation in Chapter 5 shows the pipeline's diagnostic-accuracy numbers collapsing under a genuinely label-withheld condition, that finding is reported as a limitation of the current system, not smoothed over.

## 1.8 Organisation of the Report

Chapter 2 reviews the systems this project builds on and departs from, and states the specific gap this work addresses. Chapter 3 describes the methodology: the mathematical formulation of path scoring, the claim and verification data structures, and the design rationale behind the label-withholding mechanism. Chapter 4 describes the implementation — the software architecture, the knowledge-graph construction pipeline, and the testing strategy (387 automated tests). Chapter 5 presents the experimental results, including the statistically-checked comparison between conditions and the full account of the eight-round audit process. Chapter 6 concludes and outlines future work. References and appendices follow.
