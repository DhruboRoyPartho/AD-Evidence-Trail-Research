# Case Study: `patient:row_0036`

## Patient Summary
> Patient with Converted diagnosis, age 80, MMSE 29.0, CDR 0.0, nWBV 0.7

## Generated Explanation
**[1]** Patient row_0036 has cerebral cortical atrophy via has_biomarker (value: 0.693) [source: row_0036] ✅
  *Cites: C0001*

**[2]** Adult-onset autosomal dominant demyelinating leukodystrophy is linked to Babinski sign via disease_phenotype_positive [source: PrimeKG] ✅
  *Cites: C0002, C0003*

## Verification Metrics
- **Groundedness Score**: 1.000
- **Hallucination Rate**: 0.000
- **Aggregate Confidence**: HIGH
- **Coverage**: 0.600

## Evidence Trail
### Claim `C0001`
**Gloss**: Patient row_0036 is linked to Cerebral cortical atrophy via has_biomarker (value: 0.693) [source: row_0036]
- **Subject**: `patient:row_0036`
- **Relation**: `has_biomarker`
- **Object**: `2120`
- **Source type**: patient_derived
- **Source ID**: row_0036
- **Evidence strength**: weak

### Claim `C0002`
**Gloss**: Cerebral cortical atrophy is linked to adult-onset autosomal dominant demyelinating leukodystrophy via disease_phenotype_positive [source: PrimeKG]
- **Subject**: `2120`
- **Relation**: `disease_phenotype_positive`
- **Object**: `8215`
- **Source type**: curated_db
- **Source ID**: PrimeKG
- **Evidence strength**: strong

### Claim `C0003`
**Gloss**: adult-onset autosomal dominant demyelinating leukodystrophy is linked to Babinski sign via disease_phenotype_positive [source: PrimeKG]
- **Subject**: `8215`
- **Relation**: `disease_phenotype_positive`
- **Object**: `3487`
- **Source type**: curated_db
- **Source ID**: PrimeKG
- **Evidence strength**: strong
