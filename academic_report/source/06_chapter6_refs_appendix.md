```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 6: Conclusion and Future Work

## 6.1 Summary

This project set out to answer whether a knowledge-graph-grounded LLM pipeline could produce a patient-specific Alzheimer's disease explanation in which every factual sentence is traceable to a cited graph edge, and whether that traceability — and the pipeline's apparent diagnostic usefulness — would survive honest, statistically-careful scrutiny rather than only architectural inspection. The implemented pipeline anchors individual patients into a genuinely combined PrimeKG + DALK knowledge graph, materialises retrieved evidence as deterministic `Claim` objects before any language generation occurs, constrains a locally-hosted LLM to compose only from that claim set with per-sentence citations, and verifies every citation with a plain, non-learned set-membership check.

The evaluation in Chapter 5 supports the core claim-level provenance contribution directly: when the knowledge graph supplies any evidence at all, the Full Pipeline condition achieves perfect citation groundedness (1.00) and substantially higher entity-level factual alignment (0.90) than a Vanilla-RAG baseline (0.38) on the same 29 patients, and this entity-groundedness advantage is confirmed by a paired-bootstrap significance check, not just a point estimate. The evaluation equally does not support two claims a less careful report might have made: that the pipeline's citation-groundedness edge over Vanilla-RAG is a distinguishable finding at n = 50 (it is not, by the same statistical test), and that the language model's *own* headline diagnostic numbers reflect genuine reasoning over patient evidence (they do not — the LLM's high label-visible AUROC of 0.92–0.98 is substantially inflated by leakage of the label-correlated CDR field, dropping to 0.64–0.74 once that field is genuinely withheld). What the evaluation *does* support diagnostically is narrower and honest: a deterministic reading of the non-label MMSE/nWBV fields achieves an AUROC of 0.79 that is invariant to label withholding, and this — not the language model's self-reported score — is the diagnostic signal the system can legitimately claim.

A substantial part of this project's actual contribution turned out to be procedural rather than architectural: the eight-round audit process (Chapter 5, Section 5.7) repeatedly found that an earlier round's "final, verified" results rested on defects that had gone unnoticed — a knowledge-graph merge that had silently never executed, and a label-withholding condition that had not actually withheld the label from every channel the model could see it through. Reporting this process in full, including the rounds that overturned an earlier round's own conclusions, is treated here as part of the research contribution rather than as a footnote, in keeping with the transparency objective stated in Chapter 1.

## 6.2 Answers to the Research Questions

- **RQ1** (patient-level anchoring): Yes, but only partially in coverage — 373 patients were successfully anchored into the combined graph, but only 32–36% of the n = 50 evaluation cohort had any traceable evidence path to Alzheimer's-relevant entities within the hop limit used.
- **RQ2** (claim-constrained composition vs. free retrieval): Entity-level groundedness improves substantially and significantly; citation-level groundedness improves numerically but is not statistically distinguishable from Vanilla-RAG at this sample size.
- **RQ3** (label dependence of diagnostic accuracy): The pipeline's apparent diagnostic accuracy is substantially attributable to a label-correlated field (CDR), not to independent graph-grounded reasoning, and this holds for both LLM-only and Full Pipeline once the field is genuinely excluded.
- **RQ4** (value of deterministic verification and independent audit): The verification pass reliably catches fabricated claim IDs by construction, and the independent audit process caught two defects — an unmerged knowledge graph and an incomplete label-withholding mechanism — that would otherwise have materially misrepresented the reported findings.

## 6.3 Future Work

- **Richer patient data.** Extending the patient-anchoring step to ROSMAP or ADNI-style multi-omics and longitudinal data, subject to the relevant data-use agreements, would test whether the current coverage limitation (Section 5.8) is a property of OASIS-style tabular data specifically or of the graph-matching approach more generally.
- **Softer semantic matching.** Replacing exact-substring entity matching with an embedding-based or synonym-aware matcher would likely reduce the entity-groundedness undercount noted in Section 5.8, at the cost of introducing a second model whose own behaviour would need auditing.
- **A larger, less output-degenerate LLM.** The risk-score collapse observed under strict prompting (Section 5.3) is a property of `medgemma:4b`'s zero-shot behaviour specifically; repeating the strict-mode evaluation with a larger model would clarify whether the diagnostic-accuracy collapse is a property of this pipeline design or of this specific model's capacity.
- **Tighter coupling between the claims layer and the diagnostic-prediction field.** Vanilla-RAG's modestly more stable AUROC under strict conditions (Section 5.3) suggests unstructured retrieved text may currently carry residual signal that the Full Pipeline's constrained composition does not route into its diagnosis field; investigating why is a concrete, scoped next step rather than a vague one.
- **A sixth evaluation round on a larger cohort.** Increasing n beyond 50 (time permitting, since each additional patient costs real LLM-inference time on CPU-only hardware) would narrow the bootstrap confidence intervals reported throughout Chapter 5 and could resolve whether the citation-groundedness gap in Section 5.5 is a real effect that this sample size was simply too small to detect.

## 6.4 Closing Remark

The single result this project would ask a reader to take away is not a number from Table 5.1, but the relationship between Table 5.1 and Table 5.3: a system can be internally consistent, fully reproducible, and still produce a headline comparison that does not survive a basic significance check — and the only way to know which is which is to run the check, not to trust the architecture that produced the numbers.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# References

[1] S. Chandak, K. Huang, and M. Zitnik, "Building a knowledge graph to enable precision medicine," *Scientific Data*, vol. 10, no. 67, 2023.

[2] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. 34th Conf. Neural Information Processing Systems (NeurIPS)*, 2020.

[3] D. Li, S. Yang, K. Song, X. Tang, C. Zhao, W. Xue, H. Peng, and J. Wang, "DALK: Dynamic co-augmentation of LLMs and KG to answer Alzheimer's disease questions with scientific literature," in *Findings of the Association for Computational Linguistics: EMNLP 2024*, 2024.

[4] "PRISM-ML: Integrating explainable AI with multiomics systems biology and EHR data mining for personalized drug repurposing in Alzheimer's disease," *Briefings in Bioinformatics*, 2025.

[5] "GNNRAI: An explainable graph neural network approach for effectively integrating multi-omics with prior knowledge to identify biomarkers," *npj Systems Biology and Applications*, 2025.

[6] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. 2019 Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2019.

[7] A. Hagberg, P. Swart, and D. Chult, "Exploring network structure, dynamics, and function using NetworkX," in *Proc. 7th Python in Science Conference (SciPy)*, 2008.

[8] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[9] D. S. Marcus, T. H. Wang, J. Parker, J. G. Csernansky, J. C. Morris, and R. L. Buckner, "Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle-aged, nondemented, and demented older adults," *Journal of Cognitive Neuroscience*, vol. 19, no. 9, pp. 1498–1507, 2007.

[10] Ollama, "Ollama: Get up and running with large language models locally," Ollama Inc., 2024. [Online]. Available: https://ollama.com

[11] Google DeepMind, "MedGemma model card," Google, 2025. [Online]. Available: https://ollama.com/library/medgemma

[12] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.

[13] W. McKinney, "Data structures for statistical computing in Python," in *Proc. 9th Python in Science Conference (SciPy)*, 2010.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix A: Repository and Reproducibility

The complete source code, test suite, and evaluation artefacts for this project are organised as follows (relative to the project root):

```
src/graph/            Knowledge-graph loading, DALK merge, patient anchoring
src/retrieval/         Path retrieval and ranking
src/claims/             Deterministic Claim construction
src/composition/        Constrained LLM composition (Ollama / medgemma:4b)
src/verification/       Deterministic verification pass
src/eval/               Baseline ladder, metrics, figures, reporting
src/main.py             Single-patient / small-cohort CLI entry point
src/run_final.py        Canonical full-cohort evaluation entry point
tests/                  376 automated tests, mirroring the src/ structure
results/final/          metrics.csv, metrics_summary.md, figures, case studies
docs/VERIFICATION_REPORT.md   Full eight-round audit history
docs/PROJECT_CONTEXT.md        Original build specification
```

The full evaluation is reproduced by:

```bash
python -m src.run_final                 # n = 50, all conditions, both modes
pytest tests/ -m "not slow" -v          # 376 fast tests, no LLM required
```

# Appendix B: Confidence and Groundedness Metric Source Code Reference

The bootstrap confidence-interval routine (Section 3.8) and the deterministic verification logic (Section 3.7) referenced throughout Chapter 5 are implemented in `src/eval/metrics.py` (`bootstrap_ci`, `compute_metrics_table`) and `src/verification/verify_claims.py` (`verify_claims`, `entity_grounded_score`) respectively. Both are covered by dedicated unit tests with no external dependencies, listed in `tests/eval/test_metrics.py` and `tests/verification/test_verify_claims.py`.

# Appendix C: Ethical and Data-Use Statement

All datasets used in this project (PrimeKG, DALK's literature knowledge graph, and the OASIS-derived tabular patient data) are publicly and freely available for research use under their respective terms. No real-world patient-identifiable information is processed by this pipeline: the OASIS-derived data used here is de-identified tabular data distributed for research purposes. This project does not make, and explicitly disclaims, any clinical diagnostic claim; every explanation the pipeline produces is a research artefact evaluated under the limitations stated in Chapter 5, Section 5.8, not a validated clinical output.
