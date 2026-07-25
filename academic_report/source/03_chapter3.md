```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Chapter 3: Methodology

## 3.1 Overview

The pipeline is organised as eight sequential components: a knowledge layer, a patient-anchoring step, a path-retrieval and ranking step, a claim-construction step, a constrained composition step, a verification step, a confidence-aggregation step, and an evaluation layer. Figure 3.1 shows how these components connect end to end; the sections below describe the design rationale and mathematical formulation of each stage in turn.

![Figure 3.1 — End-to-end system architecture, from raw data sources through to evaluated, bootstrap-CI-backed results.](../figures/fig_system_architecture.png)

## 3.2 Knowledge Layer

The knowledge layer combines two independent sources into a single `networkx.MultiDiGraph`, in which every edge carries four provenance attributes: `relation`, `source_type`, `source_id`, and `evidence_strength`.

**PrimeKG.** From the full PrimeKG graph (129,375 nodes, 8,100,498 edges), a 2-hop ego-graph is extracted around the Alzheimer's disease anchor node. A dense biomedical graph of this size is dominated by hub nodes — generic entities connected to an implausibly large fraction of the rest of the graph — so two further filters are applied before the ego-graph is accepted:

- a **relation allowlist**, restricting traversal to a fixed set of AD-relevant relation types (e.g. `disease_phenotype_positive`, `disease_disease`, `has_biomarker`), and
- a **hub-degree threshold**, removing any node whose undirected degree in the *full* PrimeKG graph exceeds 500.

This reduces the AD-relevant PrimeKG subgraph from what would otherwise be roughly half of the entire PrimeKG graph (a failure mode this project's own audit process caught and corrected — see Chapter 5, Section 5.7, Round 3) down to a focused 5,435-node, 20,988-edge subgraph.

**DALK merge.** DALK's literature-derived AD knowledge graph — 149,520 triples from its `train.txt` release plus 153,114 triples extracted from ten years (2011–2020) of per-article JSON extractions, 196,294 unique after deduplication — is merged into the PrimeKG subgraph. Entities are bridged onto existing PrimeKG nodes where a MESH identifier or normalised name match exists (24,447 bridge edges), and added as new literature-only nodes otherwise. Because this roughly ten-folds the edge count, the same hub-degree pruning principle is re-applied to the *combined* graph (threshold 100), removing 354 additional hub nodes that would otherwise make path enumeration (Section 3.3) combinatorially expensive. Figure 3.2 shows this construction pipeline end to end, with the exact node/edge counts at every stage.

![Figure 3.2 — Knowledge-graph construction pipeline: PrimeKG extraction, DALK merge, hub pruning, and patient anchoring, with exact node/edge counts at each stage.](../figures/fig_graph_construction.png)

## 3.3 Patient-Anchored Subgraph

A patient's clinical attributes are converted into first-class graph structure rather than left as external metadata. Three attributes are mapped onto existing phenotype nodes in the graph, when a reasonable target exists:

- **MMSE** (Mini-Mental State Examination) score, mapped through a lookup table of MMSE-range-to-phenotype candidates;
- **CDR** (Clinical Dementia Rating), mapped through an analogous CDR-range-to-phenotype lookup;
- **nWBV** (normalised whole-brain volume), linked to a "brain atrophy"-type biomarker node when below a fixed threshold.

Each mapped attribute becomes a directed edge from the patient node to the matched phenotype/biomarker node, carrying `source_type="patient_derived"`, `evidence_strength="weak"`, and the raw attribute value. Where no clean match exists for an attribute (age, sex, education, socioeconomic status, intracranial volume, atlas scaling factor), the value is retained on the patient node itself but no edge is forced — precision is prioritised over coverage, and the consequence of that choice (a substantial no-evidence rate for many patients) is reported honestly in Chapter 5 rather than concealed by a looser matching rule.

Each of these edges is added using a stable, deterministic edge key (`"derived:MMSE"`, `"derived:CDR"`, `"derived:nWBV"`) rather than an auto-assigned one. This detail matters more than it might appear: because the pipeline's entry points load an already-anchored graph and then anchor the same patients into it again at runtime, an edge key that is not deterministic causes every repeated invocation to silently add a duplicate parallel edge. This was found and fixed during this project (Chapter 5, Section 5.7, Round 7); it is stated here as a design requirement precisely because it was not obvious at the outset.

## 3.4 Path Retrieval and Ranking

Given a patient node, a hop limit $h$ (default 4), and a candidate cap $M$ (default 500), the retrieval step enumerates simple paths from the patient node outward, converts each to a natural-language path text, and ranks them by a composite score.

**Enumeration.** Paths are expanded level-by-level: at depth 1, all direct neighbours of the patient node form length-2 paths; at depth $k$, every surviving length-$k$ path is extended by each of its endpoint's unvisited neighbours. This guarantees that when the candidate cap $M$ is reached, every path shorter than the current depth has already been included — truncation is proximity-ordered, not arbitrary. (An earlier implementation enumerated paths independently per reachable target using `networkx.all_simple_paths`, which re-explored the same shared graph structure once per target; after the DALK merge increased graph density roughly ten-fold, this became combinatorially slow — sometimes not returning within several minutes for a single patient. The level-by-level formulation above was adopted specifically to fix this, and is verified to return the identical *set* of paths — see Chapter 5, Section 5.7, Round 7.)

**Scoring.** Each candidate path $p$ is scored as a convex combination of semantic relevance and curated-evidence weight:

$$
\text{score}(p) = \alpha \cdot \cos\!\big(\mathbf{e}_q,\ \mathbf{e}_p\big) \;+\; (1-\alpha)\cdot \overline{w}(p)
$$

where $\mathbf{e}_q$ and $\mathbf{e}_p$ are sentence-embedding vectors (from `all-MiniLM-L6-v2`) of the patient query text and the path's natural-language rendering respectively, $\cos(\cdot,\cdot)$ is cosine similarity, $\alpha \in [0,1]$ is a tunable weight (default 0.7), and $\overline{w}(p)$ is the mean evidence weight along the path's edges, with

$$
w(\text{edge}) =
\begin{cases}
1.0 & \text{evidence\_strength} = \text{strong} \\
0.67 & \text{evidence\_strength} = \text{moderate} \\
0.33 & \text{evidence\_strength} = \text{weak}
\end{cases}
$$

**Diversity filter.** After sorting candidate paths by score in descending order, a cap is applied on how many surviving paths may share the same first-hop relation type, to avoid returning several near-duplicate paths that differ only in a downstream hop.

**Label-withholding (strict mode).** When the pipeline is run in "strict" mode, the patient's CDR-derived edge (identified by its `derived_from="CDR"` attribute) is excluded from the traversal graph entirely, via a `networkx.restricted_view`, before enumeration begins — not filtered out afterward. This is what makes strict mode a genuine ablation of the retrieved-evidence channel and not only of the prompt's one-sentence patient summary; the distinction is discussed at length in Chapter 5, Section 5.7 (Round 7), because an earlier version of this mechanism only redacted the summary sentence and left the claims/context block unaffected. Figure 3.3 shows the retrieval algorithm as implemented, including this branch.

![Figure 3.3 — Path retrieval algorithm flowchart, including the strict-mode traversal restriction.](../figures/fig_retrieval_flowchart.png)

## 3.5 Structured Evidence: The Claim Object

Every edge on a retrieved path is converted into a `Claim` object — the deterministic, source-cited unit of evidence the rest of the pipeline is built around:

```
Claim(
    claim_id: str,            # e.g. "C0001"
    subject: str,              # source node identifier
    relation: str,              # edge relation type
    object: str,                # target node identifier
    source_type: str,           # "curated_db" | "literature" | "patient_derived"
    source_id: str,             # e.g. "PrimeKG", "DALK:train.txt", or the patient id
    evidence_strength: str,     # "strong" | "moderate" | "weak"
    gloss: str,                 # deterministic templated rendering, e.g.
                                 # "{subject_name} is linked to {object_name}
                                 #  via {relation} [source: {source_id}]"
)
```

The evidence-strength tiering rule (Table 3.1) is deliberately simple and fully derivable from the edge's own `source_type` field — no external lookup or model call is involved in assigning it.

**Table 3.1 — Evidence-strength tiering rule**

| `source_type` | `evidence_strength` | Rationale |
|------------------------|--------------------------|--------------------------------------|
| `curated_db` (PrimeKG) | strong | Curated, peer-reviewed database entry |
| `literature` (DALK) | moderate | Literature-extracted, not database-curated |
| `patient_derived` | weak | Derived from a single patient's tabular attribute via a fixed lookup rule |

The `gloss` field is generated entirely by string templating (Section 3.5) — never by the LLM — which is what makes a `Claim` object's textual content fully auditable: reading the four structured fields is sufficient to reconstruct exactly what the gloss says, with no hidden generative step in between.

## 3.6 Constrained Composition

The locally-hosted LLM (`medgemma:4b`, served through Ollama at `temperature=0`) receives the patient's claim set and is instructed to compose a short explanation using *only* the content of those claims, with every sentence tagged to the claim ID(s) it relies on. The response is requested and parsed as structured JSON:

```
{
  "sentences": [
    {"text": "<sentence>", "claim_ids": ["C0001", "C0002"]},
    ...
  ],
  "diagnosis": "positive" | "negative",
  "risk_score": <float in [0, 1]>
}
```

Enforcing the claim-ID tagging structurally, rather than hoping the model follows a natural-language instruction, is what makes the downstream verification step (Section 3.7) meaningful: a sentence with no `claim_ids` field, or an empty one, is a first-class, easily detected failure mode rather than something that has to be inferred from prose.

## 3.7 Deterministic Verification

The verification pass is the pipeline's hallucination firewall, and its defining property is that it involves no machine-learning model whatsoever. For each composed sentence, the pass checks two conditions: that its `claim_ids` list is non-empty, and that every ID in that list resolves to a claim actually present in the retrieved set for that patient. A sentence fails if either condition is violated. Figure 3.4 shows this logic as a flowchart, and Table 3.2 defines the resulting metrics precisely.

![Figure 3.4 — Deterministic verification pass: every citation checked as plain set membership, no learned model involved.](../figures/fig_verification_flowchart.png)

**Table 3.2 — Groundedness and verification metric definitions**

| Metric | Definition |
|---------------------|----------------------------------------------------|
| Citation groundedness | Fraction of sentences whose `claim_ids` are non-empty and fully resolve to the retrieved claim set |
| Entity groundedness | Condition-agnostic check: fraction of sentences whose text contains both the subject and object entity names of at least one candidate-pool claim, regardless of citation format |
| Hallucination rate | $1 - \text{citation groundedness}$ |
| Coverage | Fraction of the *retrieved* claim pool that is actually cited by at least one passing sentence |
| No-evidence rate | Fraction of patients for whom the candidate claim pool was empty (zero retrievable evidence) |

Formally, with $n$ sentences in a composed explanation and $\mathbb{1}[\cdot]$ the indicator function:

$$
\text{groundedness\_score} = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}\!\left[\, c_i \neq \varnothing \ \wedge\ c_i \subseteq V \,\right]
$$

where $c_i$ is the set of claim IDs cited by sentence $i$ and $V$ is the set of valid (retrieved) claim IDs for that patient.

Cited claims that pass verification are further rolled up into a coarse confidence label (high / medium / low) via the mean `evidence_strength` weight (Section 3.4) of the claims actually cited — a lightweight aggregation step, not a separate model.

### 3.7.1 Deterministic Diagnostic Risk Score

The diagnostic prediction is reported through two independent channels, and keeping them separate is essential to interpreting Chapter 5. The first is the **language model's self-reported `risk_score`**, emitted as a field of its JSON output. The second is a **deterministic risk score** computed directly from the patient's clinical measurements by a fixed formula, with no model call involved. The motivation for the second channel mirrors the motivation for deterministic verification: a diagnostic number that matters should not depend on the internal state of a stochastic 4B model, and should be reproducible and auditable by inspection.

The deterministic score uses only MMSE and nWBV — the two clinically informative fields that are retained even under label-withheld ("strict") prompting, and that are neither the diagnostic label (Group) nor its near-perfect clinical proxy (CDR). Each field is mapped to a sub-risk in $[0,1]$ by a monotone, clipped linear ramp, and the two are combined with fixed weights:

$$
r = w_{\text{M}}\cdot\operatorname{clip}\!\Big(\tfrac{30 - \text{MMSE}}{30}\Big) \;+\; w_{\text{N}}\cdot\operatorname{clip}\!\Big(\tfrac{0.80 - \text{nWBV}}{0.80 - 0.60}\Big)
$$

with $w_{\text{M}} = 0.75$, $w_{\text{N}} = 0.25$, and $\operatorname{clip}(\cdot)$ restricting each ramp to $[0,1]$ (a missing field is dropped and the remaining weight renormalised). The weights are fixed *a priori* from clinical reasoning — MMSE is a validated cognitive screen and the dominant dementia indicator, so it carries most of the weight — and are deliberately **not** tuned against the evaluation labels, which would constitute overfitting. Because the score never reads CDR or Group, it cannot leak the label and its value is identical whether or not those fields are withheld; Chapter 5, Section 5.3 uses this property to separate genuine diagnostic signal from label leakage.

## 3.8 Statistical Evaluation Methodology

Because the evaluation cohort in this project is modest (n = 50, Section 4.4), point estimates alone would overstate the precision of any comparison between conditions. Two statistical devices are used throughout Chapter 5:

**Percentile bootstrap confidence intervals.** For a per-patient metric $x_1, \dots, x_n$, $B$ bootstrap resamples are drawn with replacement, each resample's mean computed, and the 2.5th and 97.5th percentiles of the resulting distribution reported as a 95% confidence interval:

$$
\widehat{\mu}^{(b)} = \frac{1}{n}\sum_{i=1}^{n} x_{\sigma_b(i)}, \qquad b = 1, \dots, B
$$

where $\sigma_b(i)$ is drawn uniformly with replacement from $\{1, \dots, n\}$; this project uses $B = 2000$ with a fixed random seed (42) for reproducibility.

**Paired-bootstrap significance check.** To determine whether an apparent difference between two conditions evaluated on the *same* patients (e.g. Full Pipeline vs. Vanilla-RAG citation groundedness) is distinguishable from sampling noise, the per-patient paired differences $d_i = x_i^{\text{(FP)}} - x_i^{\text{(VR)}}$ are bootstrapped directly, and the resulting 95% interval on the mean difference is checked for whether it excludes zero. This is a stronger, more appropriate test than comparing the two conditions' marginal confidence intervals for overlap, which can mask a real paired effect. Chapter 5, Section 5.5 reports the result of applying this check to the headline comparison in this project and finds that it changes which claims are actually supported.

**Diagnostic accuracy.** The Area Under the Receiver Operating Characteristic curve (AUROC), sensitivity, and specificity are computed from each patient's `predicted_risk_score` and `predicted_diagnosis` fields (Section 3.6) against the OASIS-derived binary diagnosis label. AUROC is suppressed and reported as not applicable when the cohort size falls below a fixed minimum ($n < 10$) or when all patients share the same label, since neither configuration produces a statistically meaningful ROC curve.

## 3.9 Design Rationale Summary

Three design choices recur throughout this chapter and are worth stating explicitly as the properties this project treats as non-negotiable, because relaxing any one of them would have made the central research contribution (Chapter 1, Section 1.6) hollow:

1. Claims are materialised **before** the LLM is invoked, never derived from its output.
2. Verification is a **deterministic lookup**, never a trained classifier standing in for one.
3. Every reported empirical claim in Chapter 5 is checked against **what the data actually supports**, including via the paired-bootstrap test above, rather than reported as a point estimate alone.
