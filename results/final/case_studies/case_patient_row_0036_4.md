# Case Study: `patient:row_0036`

## Patient Summary
> Patient with Converted diagnosis, age 80, MMSE 29.0, CDR 0.0, nWBV 0.7

## Generated Explanation
**[1]** Patient row_0036 has hippocampal atrophy via has_biomarker (value: 0.693) [source: row_0036] ✅
  *Cites: C0001*

**[2]** Hippocampal atrophy is linked to Alzheimer disease via disease_phenotype_positive [source: PrimeKG] ✅
  *Cites: C0002*

## Verification Metrics
- **Groundedness Score**: 1.000
- **Hallucination Rate**: 0.000
- **Aggregate Confidence**: MEDIUM
- **Coverage**: 0.500

## Evidence Trail
### Claim `C0001`
**Gloss**: Patient row_0036 is linked to Hippocampal atrophy via has_biomarker (value: 0.693) [source: row_0036]
- **Subject**: `patient:row_0036`
- **Relation**: `has_biomarker`
- **Object**: `410170`
- **Source type**: patient_derived
- **Source ID**: row_0036
- **Evidence strength**: weak

### Claim `C0002`
**Gloss**: Hippocampal atrophy is linked to Alzheimer disease via disease_phenotype_positive [source: PrimeKG]
- **Subject**: `410170`
- **Relation**: `disease_phenotype_positive`
- **Object**: `11913_7088_11743_12153_7089_11194_12321_15140_4975_11561_11647_11777_12344_12609_12630_12631_14265_10422_14036_14316_100088`
- **Source type**: curated_db
- **Source ID**: PrimeKG
- **Evidence strength**: strong
