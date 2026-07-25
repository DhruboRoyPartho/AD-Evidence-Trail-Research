```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 5: Experimental Results and Discussion

## 5.1 Evaluation Design

The pipeline is evaluated against two baselines across a three-condition ladder — **LLM-only** (no graph, no claims), **Vanilla-RAG** (retrieved path text converted to numbered pseudo-claims, no deterministic `Claim` structure), and **Full Pipeline** (the complete architecture of Chapter 3) — on a cohort of 50 patients drawn from `alzheimer.csv`. Every condition is run under two prompt modes: **label-visible**, in which the patient's CDR and Group fields are shown to the model, and **label-withheld ("strict")**, in which they are excluded — from both the prompt summary and, after the fix described in Section 5.7 (Round 7), the retrieved-evidence channel itself. Figure 5.1 shows this design as implemented; every number in this chapter was produced by a single command (`python -m src.run_final`), which is deterministic under `temperature=0` and reproduces the same `metrics.csv` on repeated invocation.

![Figure 5.1 — Baseline-ladder evaluation workflow: three conditions × two prompt modes, evaluated on the same 50-patient cohort.](../figures/fig_evaluation_workflow.png)

## 5.2 Headline Results

Tables 5.1 and 5.2 report the aggregated metrics under label-visible and label-withheld prompting respectively. All confidence intervals are 95% percentile bootstrap intervals over 2,000 resamples (Section 3.8).

Two AUROC columns are reported. **AUROC (LLM)** uses the risk score the language model emits in its own JSON output; **AUROC (det)** uses a deterministic risk score computed from the patient's MMSE and nWBV by a fixed clinical formula (Chapter 3, Section 3.7), independent of any model call and of the label. The deterministic score never reads CDR or Group, so its AUROC is by construction identical in both prompt modes.

**Table 5.1 — Baseline-ladder results, label-visible mode (n = 50)**

| Condition | Citation Grounded. | 95% CI | Entity Grounded. | Halluc. | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) |
|---------------|---------------:|-----------|---------------:|------------:|--------------:|--------------:|----------:|------------|----------:|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.420 | 0.982 | [0.955, 1.000] | 0.790 |
| Vanilla-RAG | 0.560 | [0.43, 0.69] | 0.220 | 0.440 | 0.525 | 0.420 | 0.873 | [0.766, 0.954] | 0.790 |
| **Full Pipeline** | **0.580** | [0.44, 0.72] | **0.520** | 0.420 | 0.309 | 0.420 | 0.919 | [0.832, 0.979] | 0.790 |

**Table 5.2 — Baseline-ladder results, label-withheld (strict) mode (n = 50)**

| Condition | Citation Grounded. | 95% CI | Entity Grounded. | Halluc. | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) |
|---------------|---------------:|-----------|---------------:|------------:|--------------:|--------------:|----------:|------------|----------:|
| LLM-only | 0.000 | — | 0.000 | 1.000 | 0.000 | 0.620 | 0.635 | [0.458, 0.798] | 0.790 |
| Vanilla-RAG | 0.350 | [0.23, 0.49] | 0.120 | 0.650 | 0.310 | 0.620 | 0.738 | [0.602, 0.866] | 0.790 |
| **Full Pipeline** | **0.380** | [0.24, 0.52] | 0.280 | 0.620 | 0.160 | 0.620 | 0.700 | [0.542, 0.845] | 0.790 |

Figures 5.2 and 5.3 present the same numbers visually.

![Figure 5.2 — Citation groundedness, entity groundedness, hallucination rate, and coverage by condition (label-visible mode), with 95% bootstrap-CI error bars.](../figures/fig5_2_groundedness_comparison.png)

![Figure 5.3 — Diagnostic AUROC, label-visible versus label-withheld prompting, with 95% bootstrap-CI error bars and the random-guess baseline marked.](../figures/fig5_3_auroc_leakage.png)

## 5.3 The Central Finding: Diagnostic Accuracy Is Partly Label-Dependent, but a Deterministic Reading of Non-Label Fields Is Robust

The diagnostic results in Tables 5.1–5.2 separate into two distinct stories, and telling them apart is the central empirical contribution of this chapter. Figure 5.3 plots all three side by side.

**The LLM's own risk score is inflated by label leakage in visible mode.** Under label-visible prompting the LLM-based AUROC is very high across the ladder (LLM-only 0.982, Vanilla-RAG 0.873, Full Pipeline 0.919). This is not primarily diagnostic skill: the CDR field visible in the prompt is, in this dataset, an almost perfect proxy for the Group label the AUROC is scored against (CDR alone separates the classes at AUROC 0.97), and the model is effectively reading the answer. When CDR and Group are genuinely withheld — from the prompt summary *and* the retrieved-evidence channel (Section 5.7, Round 7) — every LLM AUROC drops substantially: LLM-only to 0.635, Vanilla-RAG to 0.738, Full Pipeline to 0.700. The size of that drop is the size of the leakage.

**Crucially, the strict-mode AUROC no longer collapses to chance.** An earlier version of this evaluation reported all three strict-mode LLM AUROCs at exactly 0.500 and interpreted this as "diagnostic accuracy is *entirely* label-dependent." That interpretation was wrong, and the reason it was wrong is instructive: every prompt template carried a literal `"risk_score": 0.85` value in its JSON schema example, and once the label-correlated field was removed the small model stopped computing a patient-specific score and simply copied that constant for all 50 patients. A constant score is AUROC 0.500 by definition — the number was a degenerate artefact of a prompt-engineering bug, not evidence that no signal existed. Removing the constant anchor and instructing the model to reason from the (retained, non-label) MMSE and nWBV fields (Section 5.7, Round 8) recovers genuinely varying predictions and lifts strict-mode AUROC to the 0.64–0.74 range. The model does retain real, if modest, diagnostic signal once it is actually asked to use it.

**A deterministic reading of the same non-label fields is stronger still, and is invariant to label withholding.** The deterministic MMSE/nWBV risk score achieves AUROC 0.790 in *both* prompt modes and for all three conditions (it depends only on patient attributes, never on the label or the model, so it cannot leak and cannot vary between modes). This is the cleanest available estimate of how much genuine, non-circular diagnostic signal the retained clinical fields carry: substantially above chance, below the leaked visible-mode LLM numbers, and — importantly — higher than what the 4B model extracts from the same fields on its own (0.64–0.74 strict). The gap between the deterministic 0.790 and the LLM's strict 0.64–0.74 quantifies how much diagnostic signal the small model leaves unused when it is asked to emit the score itself.

**The honest summary is therefore three-part**, and is reported as a characterisation of the system rather than a single headline: (i) the LLM's visible-mode diagnostic numbers are substantially inflated by CDR leakage and should not be quoted as diagnostic performance; (ii) once the label is withheld the LLM still shows real above-chance signal (0.64–0.74), not the chance-level collapse an earlier, buggy run suggested; and (iii) a deterministic, auditable reading of the non-label clinical fields is both stronger and leakage-proof (0.790), which is the diagnostic number this system can defend.

## 5.4 Groundedness Conditional on Evidence Availability

The headline groundedness numbers (Table 5.1: 0.58 citation, 0.52 entity for Full Pipeline) are still lower in absolute terms than the pipeline's design would suggest, and the reason is almost entirely a *coverage* problem rather than a *citation-quality* problem. Of the 50 evaluated patients, 21 (42%) had zero candidate claims retrieved at all under label-visible prompting — for these patients, groundedness is mechanically 0 by construction, since there is nothing to cite. (This no-evidence rate was 64% before the node-mapping fix of Section 5.7, Round 8, which corrected a defect that had silently prevented the most common patient severity tier from linking into the graph at all.) Table 5.4 recomputes groundedness restricted to the 29 patients for whom the knowledge graph supplied any evidence.

**Table 5.4 — Groundedness conditional on evidence availability (label-visible mode)**

| Condition | n (evidence available) | Citation groundedness | Entity groundedness |
|---------------|-----------------:|-------------------:|-------------------:|
| Vanilla-RAG | 29 | 0.966 | 0.379 |
| **Full Pipeline** | 29 | **1.000** | **0.897** |

When the pipeline actually has evidence to work with, Full Pipeline's citation discipline is perfect (1.000), and its entity-level factual alignment (0.897) is more than twice Vanilla-RAG's (0.379) on the same 29 patients. This result is partly masked in the headline table, which blends it with the 42% of patients contributing a hard zero, and is presented here explicitly because it is the clearest demonstration of the claim-level provenance contribution (Chapter 1, Section 1.6) — the residual bottleneck in this evaluation is graph coverage of the patient population, not the quality of citation behaviour once evidence exists.

## 5.5 Statistical Significance of the Headline Comparison

Table 5.1 shows Full Pipeline's citation groundedness (0.580) numerically exceeding Vanilla-RAG's (0.560). Because both conditions are evaluated on the *same* 50 patients, the appropriate test is a paired bootstrap on the per-patient difference (Section 3.8), not a comparison of the two conditions' marginal confidence intervals (which can overlap while still masking a real paired effect, or fail to overlap while the paired difference is noise — marginal CIs are simply the wrong tool here). Table 5.3 reports this check, applied directly to the evaluation data in `results/final/metrics.csv`.

**Table 5.3 — Paired-bootstrap significance check, Full Pipeline − Vanilla-RAG (2,000 resamples, seed = 42)**

| Metric | Mode | Mean difference | 95% CI of difference | Distinguishable from zero? |
|-------------------|------------|-----------------:|-----------------|:------------------------:|
| Citation groundedness | Visible | +0.020 | [0.000, 0.050] | **No** |
| Citation groundedness | Strict | +0.030 | [0.000, 0.070] | **No** |
| Entity groundedness | Visible | +0.300 | [0.180, 0.410] | **Yes** |
| Entity groundedness | Strict | +0.160 | [0.050, 0.270] | **Yes** |

This is reported plainly because it changes what can honestly be claimed: **the citation-groundedness advantage of Full Pipeline over Vanilla-RAG, taken at face value in Table 5.1, is not statistically distinguishable from sampling noise at n = 50.** The entity-groundedness advantage, by contrast, is real and substantial under the same test. A report that quoted only the point estimates in Table 5.1 without this check would be technically accurate but would overstate what the citation-groundedness numbers actually support — which is exactly the kind of gap between "the numbers are correct" and "the claim built on them is correct" that this project's audit process (Section 5.7) was designed to catch, applied here to the report's own prose rather than to the pipeline's code.

## 5.6 Qualitative Evidence Trail

Figure 5.4 shows one representative evidence trail: patient `row_0035` (a CDR = 0.5 "Converted" case, MMSE 27, nWBV 0.70) is linked by eight claims through `cerebral cortical atrophy` and `cognitive disorder` onward into literature-sourced neighbours such as `frontotemporal dementia` and `amnestic disorder`, with each edge labelled by its claim ID. The `cognitive disorder` link (C0006) is itself a product of the Round-8 node-mapping fix (Section 5.7): before that fix this mild-tier patient linked to nothing and would have contributed a hard zero to the groundedness average. Every edge in the diagram corresponds to a `Claim` object with a resolvable, human-readable gloss (Chapter 3, Section 3.5) — reading the diagram and reading the underlying `Claim` list are equivalent, which is the auditability property this project set out to build (Chapter 1, Section 1.2) made visible at a glance.

![Figure 5.4 — Representative evidence-trail diagram for patient row_0035: patient → claim → knowledge-graph path → source, with claim IDs on every edge.](../figures/fig5_4_evidence_trail.png)

## 5.7 Independent Audit Process

The pipeline and its evaluation code were subjected to eight rounds of independent adversarial audit before the results above were accepted as final. This process is reported in full, including the rounds in which real defects were found in a version of the pipeline an earlier round had already signed off as complete, because the alternative — reporting only the final, clean numbers — would misrepresent how those numbers were actually arrived at. Table 5.5 summarises all eight rounds; the complete technical detail for each is maintained in the project's own verification report.

**Table 5.5 — Summary of the eight independent audit rounds**

| Round | Focus | Key finding |
|----------:|---------------------|---------------------------------------------------|
| 1 | Structural check: fresh-environment run, data/LLM-call authenticity, mocking search | Passed structurally; flagged for deeper metric-level scrutiny |
| 2 | Metric computation and graph density | Groundedness measured citation-tag presence, not factual accuracy; Vanilla-RAG's scoring silently filtered failing sentences before scoring; the "2-hop" PrimeKG subgraph was ~ 50% of all PrimeKG edges; n = 3 evaluation had no statistical power |
| 3 | Remediation of Round 2 | Entity-groundedness metric added; Vanilla-RAG filtering leak removed; hub pruning + relation allowlist reduced the subgraph from 4.09M to 20,988 edges; evaluation rescaled to n = 50 |
| 4 | Diagnostic-metric independence | Diagnostic scores were derived from the same aggregation function as citation groundedness, structurally disadvantaging LLM-only |
| 5 | Remediation and final findings (at the time) | Diagnostic prediction decoupled into an independent structured field; a stricter run revealed diagnostic accuracy drops sharply once CDR is withheld; 42% no-evidence rate documented |
| 6 | Independent validation, requested explicitly rather than re-confirming Round 5 | Found that `results/final/` had silently regressed to an n = 5 run (a hardcoded debugging constant left in place); fixed and re-ran at n = 50 with checkpointing and bootstrap CIs added |
| 7 | Independent validation of Round 6's own conclusions | Found that the DALK literature graph had **never actually been merged** into the evaluation graph despite being described as such throughout; found that "strict mode" **only redacted the prompt summary**, not the retrieved-claims channel, so CDR could still leak through; both fixed, plus two further defects (non-idempotent patient anchoring; a 10-fold graph-density increase from the DALK merge that made retrieval combinatorially slow) found while implementing the first two fixes |
| 8 | Root-cause analysis of the strict-mode AUROC = 0.500 result and the high no-evidence rate | Found the AUROC collapse was a **prompt-engineering artefact**: a literal `"risk_score": 0.85` example in every prompt template was copied verbatim for all patients once CDR was withheld, forcing a constant score (AUROC 0.500 by construction), not a genuine absence of signal. Found a second defect: the most common patient severity tier (CDR = 0.5 / mild) mapped only to `cognitive impairment`, a node **absent from the merged graph**, so those patients silently received no evidence link. Fixed both (removed the anchor and added an MMSE/nWBV scoring rubric; remapped the mild tier to the real `cognitive disorder` node) and added a leakage-proof deterministic MMSE/nWBV AUROC as an auditable diagnostic baseline. Strict-mode LLM AUROC recovered from 0.500 to 0.64–0.74; visible-mode no-evidence rate fell from 64% to 42% |

Two observations about this table are worth stating directly. First, Rounds 6 through 8 were not a matter of tightening an already-correct evaluation — each found that the *previous* round's own "final" results were built on a graph that did not contain what it claimed to contain, on a strict-mode ablation that did not actually withhold what it claimed to withhold, or on a diagnostic number that was a degenerate artefact of a prompt bug rather than a real measurement. Second, every number reported in Section 5.2–5.6 above is from the *post-Round-8* run; no number in this chapter predates the corrections that round made.

## 5.8 Strengths, Weaknesses, and Limitations

**Strengths.** The claim-level provenance mechanism works as designed: when evidence exists, Full Pipeline's citation groundedness is perfect and its entity groundedness is high (Section 5.4), and every cited claim is traceable to a specific graph edge with a deterministically-generated gloss (Section 5.6). The verification pass reliably catches fabricated claim IDs (confirmed by a dedicated acceptance test, Chapter 4, Section 4.6) without requiring a trained model to do so. On the diagnostic side, the deterministic MMSE/nWBV risk score provides a leakage-proof AUROC of 0.790 that is invariant to label withholding (Section 5.3) — an auditable diagnostic baseline that does not depend on a stochastic model call. The evaluation methodology itself — paired-bootstrap significance testing (Section 5.5), a genuinely ablated label-withholding condition (Section 5.7, Round 7), a leakage-proof deterministic diagnostic baseline (Round 8), and a fully reproducible single-command evaluation run — is more statistically careful than is typical for a project of this scope.

**Weaknesses and limitations.**

- **Coverage.** 42% (visible) to 62% (strict) of the evaluated cohort produced no candidate graph evidence at all. This is a substantial improvement over the pre-Round-8 figures (64% / 68%), but even with PrimeKG and DALK genuinely combined and the mild-tier mapping corrected, the resulting graph's disease-, gene-, and literature-centric vocabulary still does not map cleanly onto OASIS-style tabular clinical attributes for a large minority of patients.
- **The LLM's own diagnostic accuracy remains modest and partly label-dependent.** As established in Section 5.3, the LLM's high visible-mode AUROC is substantially inflated by CDR leakage; its genuine, label-withheld performance (0.64–0.74) is real but modest, and is exceeded by the simple deterministic MMSE/nWBV score (0.790). The pipeline's defensible diagnostic signal comes from the deterministic reading of clinical fields, not from the language model's own risk estimate.
- **The small model is a coarse risk quantiser.** Even after the constant-output bug was fixed (Round 8), `medgemma:4b` maps the continuous MMSE/nWBV signal onto only a handful of discrete risk values, which is why its strict-mode AUROC (0.64–0.74) falls short of the deterministic score (0.790) computed from the very same fields.
- **Entity groundedness relies on exact-substring matching**, with no synonym or paraphrase tolerance, which likely undercounts true semantic alignment for both RAG conditions to some degree.
- **Not all headline comparisons are statistically supported.** As shown in Section 5.5, the citation-groundedness gap between Full Pipeline and Vanilla-RAG — while numerically present in every reported run — does not clear a paired-bootstrap significance check at this sample size, and should not be presented as a robust finding on its own. (The entity-groundedness gap does clear it.)
- **Sample size.** n = 50, drawn from a single tabular dataset, is adequate to move past a smoke-test scale but remains modest; the width of the confidence intervals throughout this chapter should be read as a direct consequence of this, not as a formatting choice.

These limitations are stated here, rather than in a shorter, softer form in Chapter 6, because a report whose limitations section undersells what its own results actually show would replicate exactly the failure mode — an explanation more confident than its evidence supports — that this entire project set out to prevent.
