# Case Study: `patient:row_0037`

## Patient Summary
> Patient with Converted diagnosis, age 82, MMSE 28.0, CDR 0.5, nWBV 0.7

## Generated Explanation
**[1]** Patient row_0037 has cerebral cortical atrophy via has_biomarker (value: 0.677) [source: row_0037] ✅
  *Cites: C0001*

**[2]** Patient row_0037 is linked to cognitive disorder via has_phenotype (value: 0.5) [source: row_0037] ✅
  *Cites: C0006*

## Verification Metrics
- **Groundedness Score**: 1.000
- **Hallucination Rate**: 0.000
- **Aggregate Confidence**: LOW
- **Coverage**: 0.250

## Evidence Trail
### Claim `C0001`
**Gloss**: Patient row_0037 is linked to Cerebral cortical atrophy via has_biomarker (value: 0.677) [source: row_0037]
- **Subject**: `patient:row_0037`
- **Relation**: `has_biomarker`
- **Object**: `2120`
- **Source type**: patient_derived
- **Source ID**: row_0037
- **Evidence strength**: weak

### Claim `C0006`
**Gloss**: Patient row_0037 is linked to cognitive disorder via has_phenotype (value: 0.5) [source: row_0037]
- **Subject**: `patient:row_0037`
- **Relation**: `has_phenotype`
- **Object**: `2039`
- **Source type**: patient_derived
- **Source ID**: row_0037
- **Evidence strength**: weak
