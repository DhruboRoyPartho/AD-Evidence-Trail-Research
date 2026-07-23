# Final Evaluated Metrics Summary

Cohort: **n=50** patients, dataset=`alzheimer`, model=`medgemma:4b`. Every condition is evaluated under both a label-visible prompt (CDR/Group fields shown) and a label-withheld 'strict' prompt (CDR/Group withheld) — see §7.4 / §10.2 of the research report for why this split matters.

95% CI columns are percentile bootstrap confidence intervals (2000 resamples, seed=42; see `bootstrap_ci()` in `src/eval/metrics.py`) and should be read alongside the point estimate, not in place of it.

### Label-Visible Mode

| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC | 95% CI | Sensitivity | Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LLM-only** | 50 | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 | 0.0000 | 0.6400 | 0.9333 | [0.870, 0.985] | 1.0000 | 0.9667 |
| **Vanilla-RAG** | 50 | 0.3400 | [0.210, 0.470] | 0.0600 | 0.6600 | 0.3100 | 0.6400 | 0.6550 | [0.527, 0.777] | 1.0000 | 0.0000 |
| **Full Pipeline** | 50 | 0.3600 | [0.220, 0.500] | 0.3300 | 0.6400 | 0.1907 | 0.6400 | 0.8500 | [0.764, 0.932] | 1.0000 | 0.7000 |

### Label-Withheld Mode (Strict)

| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC | 95% CI | Sensitivity | Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LLM-only** | 50 | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 | 0.0000 | 0.6800 | 0.5000 | [0.500, 0.500] | 1.0000 | 0.0000 |
| **Vanilla-RAG** | 50 | 0.3100 | [0.180, 0.450] | 0.0300 | 0.6900 | 0.2850 | 0.6800 | 0.6083 | [0.470, 0.738] | 1.0000 | 0.0000 |
| **Full Pipeline** | 50 | 0.3200 | [0.200, 0.460] | 0.2200 | 0.6800 | 0.1229 | 0.6800 | 0.5000 | [0.500, 0.500] | 1.0000 | 0.0000 |
