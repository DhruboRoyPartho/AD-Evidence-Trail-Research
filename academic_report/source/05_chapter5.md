```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 5: Experimental Results and Discussion

## 5.1 Evaluation Design

The pipeline is evaluated against two baselines across a three-condition ladder — **LLM-only** (no graph, no claims), **Vanilla-RAG** (retrieved path text converted to numbered pseudo-claims, no deterministic `Claim` structure), and **Full Pipeline** (the complete architecture of Chapter 3) — on a cohort of 50 patients drawn from `alzheimer.csv`. Every condition is run under two prompt modes: **label-visible**, in which the patient's CDR and Group fields are shown to the model, and **label-withheld ("strict")**, in which they are excluded — from both the prompt summary and, after the fix described in Section 5.7 (Round 7), the retrieved-evidence channel itself. Figure 5.1 shows this design as implemented; every number in this chapter was produced by a single command (`python -m src.run_final`), which is deterministic under `temperature=0` and reproduces the same `metrics.csv` on repeated invocation.

![Figure 5.1 — Baseline-ladder evaluation workflow: three conditions × two prompt modes, evaluated on the same 50-patient cohort.](../figures/fig_evaluation_workflow.png)

## 5.2 Headline Results

Tables 5.1 and 5.2 report the aggregated metrics under label-visible and label-withheld prompting respectively. All confidence intervals are 95% percentile bootstrap intervals over 2,000 resamples (Section 3.8).

**Table 5.1 — Baseline-ladder results, label-visible mode (n = 50)**

| Condition | Citation Grounded. | 95% CI | Entity Grounded. | Halluc. | Coverage | No-Evidence | AUROC | 95% CI |
|---------------|---------------:|-----------|---------------:|------------:|--------------:|--------------:|----------:|------------|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.640 | 0.933 | [0.870, 0.985] |
| Vanilla-RAG | 0.340 | [0.21, 0.47] | 0.060 | 0.660 | 0.310 | 0.640 | 0.655 | [0.527, 0.777] |
| **Full Pipeline** | **0.360** | [0.22, 0.50] | **0.330** | 0.640 | 0.191 | 0.640 | 0.850 | [0.764, 0.932] |

**Table 5.2 — Baseline-ladder results, label-withheld (strict) mode (n = 50)**

| Condition | Citation Grounded. | 95% CI | Entity Grounded. | Halluc. | Coverage | No-Evidence | AUROC | 95% CI |
|---------------|---------------:|-----------|---------------:|------------:|--------------:|--------------:|----------:|------------|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.680 | 0.500 | [0.500, 0.500] |
| Vanilla-RAG | 0.310 | [0.18, 0.45] | 0.030 | 0.690 | 0.285 | 0.680 | 0.608 | [0.470, 0.738] |
| **Full Pipeline** | **0.320** | [0.20, 0.46] | 0.220 | 0.680 | 0.123 | 0.680 | 0.500 | [0.500, 0.500] |

Figures 5.2 and 5.3 present the same numbers visually.

![Figure 5.2 — Citation groundedness, entity groundedness, hallucination rate, and coverage by condition (label-visible mode), with 95% bootstrap-CI error bars.](../figures/fig5_2_groundedness_comparison.png)

![Figure 5.3 — Diagnostic AUROC, label-visible versus label-withheld prompting, with 95% bootstrap-CI error bars and the random-guess baseline marked.](../figures/fig5_3_auroc_leakage.png)

## 5.3 The Central Finding: Diagnostic Accuracy Is Largely Label-Dependent

LLM-only's visible-mode AUROC (0.933) and Full Pipeline's (0.850) both look like meaningful diagnostic performance at first glance. Once the CDR field is genuinely excluded — from the prompt *and* the retrieved-evidence channel — both collapse to 0.500, indistinguishable from random guessing. Inspecting the raw predictions makes the mechanism unambiguous rather than merely statistical: under strict prompting, both LLM-only and Full Pipeline predict `risk_score = 0.85` for **every one of the 50 patients**, and predict diagnosis `"positive"` for every patient as well. This is not noisy near-chance behaviour; it is a constant, non-varying output. The model appears to anchor on a literal example value present in the prompt's own few-shot JSON schema rather than computing a patient-specific score once the one field it was relying on is removed.

Vanilla-RAG's AUROC moves more modestly (0.655 → 0.608) rather than collapsing outright. Examining its predictions shows why this should not be over-read as evidence of independent reasoning: Vanilla-RAG also predicts `"positive"` for all 50 patients in *both* modes — its diagnosis field never varies — and its entire AUROC signal comes from a `risk_score` field with only two or three distinct values across the whole cohort (0.85 / 0.95 in strict mode). Cross-tabulating this coarse score against the true label shows a real but weak association (of patients scored 0.95 in strict mode, 9 of 16 were actually positive, versus 11 of 34 scored 0.85) — a genuine signal, but a low-resolution one that should not be characterised as robust diagnostic discrimination.

**This is the project's central empirical finding, and it is reported as a limitation of the current system rather than a caveat appended after the fact:** none of the three conditions, as currently implemented, demonstrates diagnostic accuracy that survives removal of a label-correlated input field.

## 5.4 Groundedness Conditional on Evidence Availability

The headline groundedness numbers (Table 5.1: 0.36 citation, 0.33 entity for Full Pipeline) are lower in absolute terms than the pipeline's design would suggest, and the reason is almost entirely a *coverage* problem rather than a *citation-quality* problem. Of the 50 evaluated patients, 32 (64%) had zero candidate claims retrieved at all under label-visible prompting — for these patients, groundedness is mechanically 0 by construction, since there is nothing to cite. Table 5.4 recomputes groundedness restricted to the 18 patients for whom the knowledge graph supplied any evidence.

**Table 5.4 — Groundedness conditional on evidence availability (label-visible mode)**

| Condition | n (evidence available) | Citation groundedness | Entity groundedness |
|---------------|-----------------:|-------------------:|-------------------:|
| Vanilla-RAG | 18 | 0.944 | 0.167 |
| **Full Pipeline** | 18 | **1.000** | **0.917** |

When the pipeline actually has evidence to work with, Full Pipeline's citation discipline is effectively perfect, and its entity-level factual alignment (0.917) is more than five times Vanilla-RAG's (0.167) on the same 18 patients. This result is not visible in the headline table, which blends it with the 64% of patients contributing a hard zero, and is presented here explicitly because it is the clearest demonstration of the claim-level provenance contribution (Chapter 1, Section 1.6) — the bottleneck in this evaluation is graph coverage of the patient population, not the quality of citation behaviour once evidence exists.

## 5.5 Statistical Significance of the Headline Comparison

Table 5.1 shows Full Pipeline's citation groundedness (0.360) numerically exceeding Vanilla-RAG's (0.340). Because both conditions are evaluated on the *same* 50 patients, the appropriate test is a paired bootstrap on the per-patient difference (Section 3.8), not a comparison of the two conditions' marginal confidence intervals (which can overlap while still masking a real paired effect, or fail to overlap while the paired difference is noise — marginal CIs are simply the wrong tool here). Table 5.3 reports this check, applied directly to the evaluation data in `results/final/metrics.csv`.

**Table 5.3 — Paired-bootstrap significance check, Full Pipeline − Vanilla-RAG (2,000 resamples, seed = 42)**

| Metric | Mode | Mean difference | 95% CI of difference | Distinguishable from zero? |
|-------------------|------------|-----------------:|-----------------|:------------------------:|
| Citation groundedness | Visible | +0.020 | [0.000, 0.050] | **No** |
| Citation groundedness | Strict | +0.010 | [0.000, 0.030] | **No** |
| Entity groundedness | Visible | +0.270 | [0.160, 0.380] | **Yes** |
| Entity groundedness | Strict | +0.190 | [0.080, 0.310] | **Yes** |

This is reported plainly because it changes what can honestly be claimed: **the citation-groundedness advantage of Full Pipeline over Vanilla-RAG, taken at face value in Table 5.1, is not statistically distinguishable from sampling noise at n = 50.** The entity-groundedness advantage, by contrast, is real and substantial under the same test. A report that quoted only the point estimates in Table 5.1 without this check would be technically accurate but would overstate what the citation-groundedness numbers actually support — which is exactly the kind of gap between "the numbers are correct" and "the claim built on them is correct" that this project's audit process (Section 5.7) was designed to catch, applied here to the report's own prose rather than to the pipeline's code.

## 5.6 Qualitative Evidence Trail

Figure 5.4 shows one representative evidence trail: patient `row_0025`'s retrieved path connects the patient node through a chain of curated and literature-sourced edges to `dementia (disease)`, with each edge labelled by its claim ID. Every edge in this diagram corresponds to a `Claim` object with a resolvable, human-readable gloss (Chapter 3, Section 3.5) — reading the diagram and reading the underlying `Claim` list are equivalent, which is the auditability property this project set out to build (Chapter 1, Section 1.2) made visible at a glance.

![Figure 5.4 — Representative evidence-trail diagram for patient row_0025: patient → claim → knowledge-graph path → source, with claim IDs on every edge.](../figures/fig5_4_evidence_trail.png)

## 5.7 Independent Audit Process

The pipeline and its evaluation code were subjected to seven rounds of independent adversarial audit before the results above were accepted as final. This process is reported in full, including the rounds in which real defects were found in a version of the pipeline an earlier round had already signed off as complete, because the alternative — reporting only the final, clean numbers — would misrepresent how those numbers were actually arrived at. Table 5.5 summarises all seven rounds; the complete technical detail for each is maintained in the project's own verification report.

**Table 5.5 — Summary of the seven independent audit rounds**

| Round | Focus | Key finding |
|----------:|---------------------|-------------------------------------------------|
| 1 | Structural check: fresh-environment run, data/LLM-call authenticity, mocking search | Passed structurally; flagged for deeper metric-level scrutiny |
| 2 | Metric computation and graph density | Groundedness measured citation-tag presence, not factual accuracy; Vanilla-RAG's scoring silently filtered failing sentences before scoring; the "2-hop" PrimeKG subgraph was ~ 50% of all PrimeKG edges; n = 3 evaluation had no statistical power |
| 3 | Remediation of Round 2 | Entity-groundedness metric added; Vanilla-RAG filtering leak removed; hub pruning + relation allowlist reduced the subgraph from 4.09M to 20,988 edges; evaluation rescaled to n = 50 |
| 4 | Diagnostic-metric independence | Diagnostic scores were derived from the same aggregation function as citation groundedness, structurally disadvantaging LLM-only |
| 5 | Remediation and final findings (at the time) | Diagnostic prediction decoupled into an independent structured field; a stricter run revealed diagnostic accuracy collapses once CDR is withheld; 42% no-evidence rate documented |
| 6 | Independent validation, requested explicitly rather than re-confirming Round 5 | Found that `results/final/` had silently regressed to an n = 5 run (a hardcoded debugging constant left in place); fixed and re-ran at n = 50 with checkpointing and bootstrap CIs added |
| 7 | Independent validation of Round 6's own conclusions | Found that the DALK literature graph had **never actually been merged** into the evaluation graph despite being described as such throughout; found that "strict mode" **only redacted the prompt summary**, not the retrieved-claims channel, so CDR could still leak through; both fixed, plus two further defects (non-idempotent patient anchoring; a 10-fold graph-density increase from the DALK merge that made retrieval combinatorially slow) found while implementing the first two fixes |

Two observations about this table are worth stating directly. First, Rounds 6 and 7 were not a matter of tightening an already-correct evaluation — they found that the *previous* round's own "final" results were built on a graph that did not contain what it claimed to contain, and on a strict-mode ablation that did not actually withhold what it claimed to withhold. Second, every number reported in Section 5.2–5.6 above is from the *post-Round-7* run; no number in this chapter predates the corrections that round made.

## 5.8 Strengths, Weaknesses, and Limitations

**Strengths.** The claim-level provenance mechanism works as designed: when evidence exists, Full Pipeline's citation and entity groundedness are both close to their theoretical maximum (Section 5.4), and every cited claim is traceable to a specific graph edge with a deterministically-generated gloss (Section 5.6). The verification pass reliably catches fabricated claim IDs (confirmed by a dedicated acceptance test, Chapter 4, Section 4.6) without requiring a trained model to do so. The evaluation methodology itself — paired-bootstrap significance testing (Section 5.5), a genuinely ablated label-withholding condition (Section 5.7, Round 7), and a fully reproducible single-command evaluation run — is more statistically careful than is typical for a project of this scope.

**Weaknesses and limitations.**

- **Coverage.** 64% (visible) to 68% (strict) of the evaluated cohort produced no candidate graph evidence at all. Even with PrimeKG and DALK genuinely combined, the resulting graph's disease-, gene-, and literature-centric vocabulary does not map cleanly onto OASIS-style tabular clinical attributes for a majority of patients.
- **Diagnostic accuracy is not currently trustworthy.** As established in Section 5.3, the pipeline's apparent diagnostic performance is substantially a function of a label-correlated field being visible to the model, not of graph-grounded reasoning.
- **The model's structured-output diversity is low.** Under strict prompting, `medgemma:4b` frequently collapses to a single, constant risk score across all patients, suggesting it is anchoring on the prompt's own few-shot example value rather than reasoning from the (admittedly reduced) input it retains.
- **Entity groundedness relies on exact-substring matching**, with no synonym or paraphrase tolerance, which likely undercounts true semantic alignment for both RAG conditions to some degree.
- **Not all headline comparisons are statistically supported.** As shown in Section 5.5, the citation-groundedness gap between Full Pipeline and Vanilla-RAG — while numerically present in every reported run — does not clear a paired-bootstrap significance check at this sample size, and should not be presented as a robust finding on its own.
- **Sample size.** n = 50, drawn from a single tabular dataset, is adequate to move past a smoke-test scale but remains modest; the width of the confidence intervals throughout this chapter should be read as a direct consequence of this, not as a formatting choice.

These limitations are stated here, rather than in a shorter, softer form in Chapter 6, because a report whose limitations section undersells what its own results actually show would replicate exactly the failure mode — an explanation more confident than its evidence supports — that this entire project set out to prevent.
