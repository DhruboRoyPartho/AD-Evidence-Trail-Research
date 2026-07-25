# Final Evaluated Metrics Summary

Cohort: **n=50** patients, dataset=`alzheimer`, model=`medgemma:4b`. Every condition is evaluated under both a label-visible prompt (CDR/Group fields shown) and a label-withheld 'strict' prompt (CDR/Group withheld) — see §7.4 / §10.2 of the research report for why this split matters.

95% CI columns are percentile bootstrap confidence intervals (2000 resamples, seed=42; see `bootstrap_ci()` in `src/eval/metrics.py`) and should be read alongside the point estimate, not in place of it.

### Label-Visible Mode

| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) | Sensitivity | Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LLM-only** | 50 | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 | 0.0000 | 0.4200 | 0.9825 | [0.955, 1.000] | 0.7900 | 0.1500 | 1.0000 |
| **Vanilla-RAG** | 50 | 0.5600 | [0.430, 0.690] | 0.2200 | 0.4400 | 0.5250 | 0.4200 | 0.8733 | [0.766, 0.954] | 0.7900 | 0.4000 | 1.0000 |
| **Full Pipeline** | 50 | 0.5800 | [0.440, 0.720] | 0.5200 | 0.4200 | 0.3088 | 0.4200 | 0.9192 | [0.832, 0.979] | 0.7900 | 0.5500 | 0.9667 |

### Label-Withheld Mode (Strict)

| Condition | N | Grounded (cit) | 95% CI | Grounded (ent) | Hallucination | Coverage | No-Evidence | AUROC (LLM) | 95% CI | AUROC (det) | Sensitivity | Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LLM-only** | 50 | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 | 0.0000 | 0.6200 | 0.6350 | [0.458, 0.798] | 0.7900 | 0.0000 | 1.0000 |
| **Vanilla-RAG** | 50 | 0.3500 | [0.230, 0.490] | 0.1200 | 0.6500 | 0.3100 | 0.6200 | 0.7383 | [0.602, 0.866] | 0.7900 | 0.4500 | 0.9667 |
| **Full Pipeline** | 50 | 0.3800 | [0.240, 0.520] | 0.2800 | 0.6200 | 0.1604 | 0.6200 | 0.7000 | [0.542, 0.845] | 0.7900 | 0.3000 | 0.9667 |
