# OMIX Exosome Rejuvenation results

The OMIX study includes RNA measurements from several tissues per macaque.
We kept samples from the same animal together when evaluating the age
prediction model. Each macaque was the unit of analysis when comparing
tissue responses across treatment groups.

Tissue RNA predicted chronological age. The estimated differences between
older macaques given senescence-resistant human mesenchymal progenitor
cells (SRCs) and those given vehicle were too uncertain to establish
transcriptomic rejuvenation. A separate mouse experiment tested SRC-derived
exosomes. Their role in the macaque response remains unresolved.

[Original study](https://doi.org/10.1016/j.cell.2025.05.021) ·
[Study design](docs/study_design.md) · [Methods](docs/reproducibility.md#data-profiles) ·
[Analysis provenance](#analysis-provenance)

## 1. Transcriptomic Aging Signal

**How accurately did tissue RNA predict age in held-out controls?**

The clock predicted age with a **mean absolute error of 3.47 years**.
Predictions compressed the age range. Each additional year of chronological
age corresponded to an average increase of 0.49 years in predicted age.

We trained and evaluated a Ridge regression model on 1,499 tissue samples
from 44 controls in `OMIX007580`. Including treated animals, we obtained
predictions for 2,058 samples from 60 animals after excluding one sample
with an unresolved animal identifier.

| Measure in held-out controls | Estimate |
| --- | ---: |
| Mean absolute error | 3.47 years |
| Root mean squared error | 3.99 years |
| Pearson correlation | 0.83 |
| Spearman rank correlation | 0.87 |
| Calibration slope (predicted age against chronological age) | 0.49 |

We averaged absolute and squared errors within each animal, then gave
animals equal weight in both error measures. Correlations and the calibration
slope use each animal’s mean predicted age across tissues.

**Internal validation.** Nested cross-validation kept animals together
during model selection and evaluation. Across the original five folds and
three alternative partitions, all 20 outer fits excluded treated animals
from training and had no animal overlap between training and validation.
Every fit selected the weakest penalty tested (α = 0.0001). Whether a
weaker penalty would improve prediction remains unknown. The anonymous
RNA features support prediction but cannot identify genes or pathways.

[Clock metrics](docs/evidence/2026-09-26/clock_metrics_primates.csv) ·
[Fold audit](docs/evidence/2026-09-26/clock_fit_audit_primates.csv)

## 2. Tissue Treatment Contrasts

**Did older macaques given SRCs have lower transcriptomic age than those given vehicle?**

None of the 39 tissue comparisons met the prespecified threshold after
Bonferroni correction. Across tissues, the estimated SRC–vehicle difference was
**+0.46 years** (95% confidence interval [CI] −0.76 to 1.61). The interval
includes both lower and higher transcriptomic age in the SRC group.

Age deviation (`delta_age`) is predicted age minus chronological age.
A negative difference means that the first group had a lower mean age
deviation than the second.

**Primary tissue comparisons.** Seven SRC–vehicle estimates were negative
and 32 were positive. Pointwise 95% CIs excluded zero for hippocampus and
pancreas in the positive direction and for `Trachea_4` in the negative
direction. Only hippocampus had an unadjusted permutation p-value below 0.05.

![Age prediction and eight selected SRC versus vehicle estimates with pointwise 95% bootstrap intervals](docs/assets/clock_tissue_contrasts.svg)

Panel A shows how we calculated age deviation. Panel B shows the four
tissues in each direction with the largest absolute estimate relative to
the width of its CI. This selection serves only to display the results.
The [full tissue table](docs/evidence/2026-09-26/rejuvenation_by_tissue.csv)
includes animal counts and adjusted p-values for all 39 tissues.

**Secondary summary across tissues.** We first averaged age deviations
across each animal’s available tissues. Each group contributed eight animals.
WTCs are wild-type human mesenchymal progenitor cells.

| Contrast | Mean difference (years) | Pointwise 95% bootstrap CI | Unadjusted permutation p-value |
| --- | ---: | ---: | ---: |
| SRC minus vehicle | +0.46 | −0.76 to 1.61 | 0.476 |
| WTC minus vehicle | +0.73 | −0.51 to 1.86 | 0.313 |
| SRC minus WTC | −0.27 | −1.17 to 0.59 | 0.617 |

We resampled animals for the bootstrap and permuted treatment labels
within sex. The intervals describe individual contrasts and hold the
clock predictions fixed. They do not capture all uncertainty from model
selection and training.

[Across-tissue estimates](docs/evidence/2026-09-26/global_rejuvenation_summary.csv) ·
[Study arm labels](docs/group_label_crosswalk.md)

## 3. Plasma State and Linkage

**Which plasma protein differences appeared in both sexes?**

For **61.9% of 2,706 protein accessions**, the SRC–vehicle difference
had the same sign in females and males. For 384 accessions, abundance
differed at least 1.5-fold in the same direction in both sexes.

The 32 columns of `OMIX007581` form eight blocks of four highly correlated
profiles, one block per sex and study arm. The public records do not specify
which columns represent independent animals. The block differences are
descriptive. Shared processing could also produce agreement between sexes.

### Differences between blocks

Within each sex we compared mean log₂ abundance between study arms.
For each contrast we considered the accessions included in the original
column-level analysis. Eligible accessions had at least two observed values
in each of the four blocks compared. Complete accessions had all 16 values.

| Contrast | Eligible accessions | Same sign (eligible) | Complete accessions | Same sign (complete) |
| --- | ---: | ---: | ---: | ---: |
| SRC minus vehicle | 2,706 | 61.9% | 2,068 | 64.9% |
| WTC minus vehicle | 2,909 | 42.7% | 2,358 | 43.0% |
| SRC minus WTC | 2,643 | 63.5% | 2,027 | 66.3% |

The [group-label crosswalk](docs/group_label_crosswalk.md) explains how
we mapped `GES`, `WT`, and `V` to SRC, WTC, and vehicle using several public
sources. These group assignments cannot identify individual animals across
assays. The original normalization of the plasma matrix remains unverified.

[Contrast summary](docs/evidence/2026-12-22/plasma_block_contrast_summary.csv)

### Examples of consistent differences

The following five proteins had the largest consistent SRC–vehicle
differences under the selection rule below. Values are differences in
mean log₂ abundance for females (F) and males (M).

| Protein | Accession | SRC − vehicle, F / M | WTC − vehicle, F / M | Annotated location |
|---|---|---:|---:|---|
| FCN3 | A0A2K5V473 | +3.87 / +2.34 | +0.03 / −0.34 | Secreted |
| ANO10 | A0A2K5VZ73 | −1.65 / −1.56 | −0.44 / +0.06 | Membrane |
| USO1 | A0A2K5WJK0 | −1.51 / −1.45 | −0.14 / +1.28 | Cytosol, Golgi |
| C1QA | A0A2K5WJV6 | +1.44 / +1.45 | −0.03 / −0.57 | Secreted |
| ANGPTL3 | A0A2K5UDC5 | +1.43 / +1.80 | +0.44 / −0.51 | Secreted |

We ranked 999 eligible accessions by the smaller of the two absolute
sex-specific differences. The rule, set before ranking, required data in all
32 columns, a gene symbol unique to one accession, and agreement in direction.
It excluded hemoglobin, red-cell, platelet, keratin and immunoglobulin proteins
and used no p-values.

Selecting large differences can exaggerate their magnitude. The UniProt
locations of ANO10 and USO1 raise the possibility that handling or protein
identification contributed to their signals. All five proteins require
independent validation before use as biomarkers.

[Example proteins](docs/evidence/2026-12-22/plasma_block_example_proteins.csv) ·
[Selection rule](src/plasma_block_evidence.py)

### Plasma age profile

The first principal component explained 50.4% of the variance in 50
selected proteins among young and vehicle controls. Applying the same
component to all groups, we found opposite directions for the age contrast
in females and males. The scores did not consistently separate age groups.

| Difference between block means (score units) | Females | Males |
| --- | ---: | ---: |
| SRC minus vehicle | −3.63 | −0.03 |
| Older vehicle controls minus young controls | +10.0 | −7.7 |

[Reference fit](docs/evidence/2026-09-26/plasma_age_axis_summary.csv) ·
[Scores by block](docs/evidence/2026-12-22/plasma_age_axis_by_block.csv)

### Sensitivity to the choice of independent unit

The number of proteins below the statistical threshold depended strongly
on whether we treated columns or blocks as independent. The public records
cannot verify either assumption, and the block test has very little power.
Neither analysis establishes differences between animals.

Counts show accessions below a 5% false discovery rate (FDR) threshold
after Benjamini–Hochberg correction within each contrast, out of all
accessions tested. The primary analysis reports only descriptive differences.

| Contrast | Independent columns | Independent blocks |
| --- | ---: | ---: |
| SRC minus vehicle | 1,333 of 3,047 | 0 of 2,706 |
| WTC minus vehicle | 489 of 3,166 | 0 of 2,909 |
| SRC minus WTC | 1,398 of 3,037 | 0 of 2,643 |

<details>
<summary>Evidence for the block structure</summary>

After centering each of 1,862 proteins with complete data, the mean
correlation between profiles was 0.81 within blocks and −0.10 across sexes
in the same arm. The median share of variation attributable to the
group-by-sex interaction was 42%, compared with 7% within blocks.

Missing values also clustered. Across all 3,608 released rows, the mean
Jaccard similarity between sets of missing proteins was 0.49 within blocks
and 0.29 across sexes in the same arm. Within blocks, correlations between
hemoglobin subunits (−0.48) and between fibrinogen chains (−0.02 to 0.24)
were below the 95th percentile across protein pairs (0.36).

Shared processing, pooling, repeated measurements and biological similarity
could all contribute. The paper reports six to eight monkeys per group for
blood analyses. That count cannot identify the specimens behind each column.

[Replicate diagnostics](docs/evidence/2026-12-22/plasma_replicate_structure.csv)

</details>

<details>
<summary>Models, assumptions and checks for the two sensitivity analyses</summary>

**Independent columns.** The original analysis treated eight columns per arm
as separate animals. Each protein needed at least three measurements per
arm. We fitted ordinary least squares models of log₂ abundance with group
and sex terms and HC3 robust standard errors. With complete data, the model
had 13 residual degrees of freedom. Only one sex was represented for 4, 13
and 4 accessions, respectively, in the order shown above. Those fits omitted
the sex term.

For the 2,068 complete SRC–vehicle comparisons, the fitted contrast agreed
to rounding with the average of the two sex-specific differences. With
missing data the estimates differed by up to 0.49 log₂ units. Of the 1,333
accessions below the FDR threshold, 1,292 met the block coverage rule and
95% of those agreed in direction across sexes. Disagreement can inflate the
model’s error estimate. All 250 accessions checked by bootstrap retained
their direction when columns were resampled within blocks. This measures
stability to resampling columns and cannot establish agreement among animals.

The corresponding difference in median plasma scores was −1.69 units
(95% CI −4.20 to 0.56, permutation p = 0.068). The permutation held the
component fixed even though vehicle columns helped fit and orient it.
Shared processing could induce dependence even if every column came
from a different animal.

**Independent blocks.** The second analysis used the female and male
differences as two independent observations of a common effect. A one-sample
t-test with one degree of freedom assumes normally distributed differences
with a common mean and variance. One block per sex and arm cannot verify
these assumptions. Sex-specific responses can reduce power, while shared
processing can inflate false positives. Zero discoveries cannot rule out
a treatment effect.

[Original column analysis](docs/evidence/2026-09-26/plasma_primary_contrast_summary.json) ·
[Comparison of assumptions](docs/evidence/2026-12-22/plasma_block_contrast_summary.csv)

</details>

## 4. Linked Mediation

**Can we test whether plasma proteins mediate the tissue response to SRCs?**

Sample names suggested 24 possible matches among 32 plasma columns.
**None was confirmed.** Without confirmed matches, we could not estimate
the correlation between plasma scores and tissue age deviation or test
mediation (`PLASMA_BULK_ANIMAL_LINKAGE_MISSING`). The mediation model
was also disabled in the full run (`CONFIG_DISABLED`).

Records linking acquisition runs to specimens and specimens to animals
would clarify the plasma replicate structure. A verified animal key and
enough matched animals would then allow us to assess whether mediation can
be estimated. A causal interpretation would still require the assumptions
in the [inference framework](docs/inference_framework.md).

[Linkage audit](docs/evidence/2026-09-26/linkage_qc_report.csv) ·
[Correlation status](docs/evidence/2026-09-26/plasma_age_axis_delta_age_correlation.csv) ·
[Eligibility for mediation](docs/evidence/2026-09-26/estimability_report.csv) ·
[Mediation status](docs/evidence/2026-09-26/mediation_summary.csv)

## 5. Cross-Species Exosome Alignment

**Did macaques given SRCs and mice given SRC-derived exosomes respond in
the same direction?**

The estimates agreed in direction for kidney and skeletal muscle and
differed for liver. **Overall agreement was uncertain.** The three pairs
represent comparable organs, with differences in anatomical sampling.
We excluded whole mouse brain versus macaque hippocampus from the primary
comparison.

We compared each intervention with its own vehicle group using age
deviation in macaques and predicted age in mice (`OMIX009283`). We
standardized the differences using Hedges’ g and gave each organ pair
equal weight. The bootstrap kept each macaque’s tissues together. Mouse
samples were resampled within tissue, arm and sex because animal identities
across mouse tissues were unconfirmed.

| Measure across three pairs | Estimate | 95% bootstrap CI | Permutation p-value |
| --- | ---: | ---: | ---: |
| Direction cosine (C) | 0.73 | −0.89 to 0.99 | 0.285 |
| Relative response magnitude (R) | 2.56 | 0.55 to 5.51 | — |
| Aligned response coefficient (C × R) | 1.87 | −2.01 to 3.09 | 0.061 |

The cosine measures how closely the two response profiles point in the
same direction. R compares their magnitudes (mouse relative to macaque).
The intervals for the cosine and the aligned coefficient both include zero.
Neither measure estimates the fraction of a macaque response attributable
to exosomes.

[Organ pairs](docs/evidence/2026-09-26/cross_species_response_alignment_by_tissue.csv) ·
[Response profile](docs/evidence/2026-09-26/cross_species_response_alignment_summary.csv) ·
[Causal attribution](docs/evidence/2026-09-26/exosome_fraction_summary.csv)

## 6. Orthogonal Validation

**Can we check the tissue RNA findings against other macaque measurements?**

We could not compare RNA and DNA methylation estimates of age. The
Mammal40 dataset (`OMIX007582`) lacks a key connecting Sentrix identifiers
to biological samples, tissue, group, sex and age. The workflow recorded
`OMIX007582_SENTRIX_SAMPLE_SHEET_MISSING`.

The single-cell RNA dataset `OMIX009284` covers peripheral blood
mononuclear cells. It could support a separate study of immune cell states,
but cannot resolve exosome attribution across tissues.

[Concordance status](docs/evidence/2026-09-26/multimodal_concordance_summary.csv) ·
[Methylation audit](docs/OMIX007582_sample_map_audit.md) ·
[Single-cell data audit](docs/OMIX009284_audit.md)

## Analysis provenance

The [full analysis of 26 September 2026](docs/evidence/2026-09-26/README.md)
used the corrected tissue RNA input. Its [manifest](docs/evidence/2026-09-26/manifest.json)
records the inputs, settings, software versions and file checksums.

The [plasma update of 22 December 2026](docs/evidence/2026-12-22/README.md)
revisited the same plasma matrix and reused the original protein estimates
and age scores. It supplies the block descriptions, example proteins and
sensitivity comparison in Section 3. The other analyses were unchanged.
The original column-level results remain a sensitivity analysis.

[Plasma manifest](docs/evidence/2026-12-22/manifest.json) ·
[Source data audit](docs/data_refresh.md) ·
[Reproducibility guide](docs/reproducibility.md#validation)

## Biological priorities

| Open question | What it requires |
| --- | --- |
| Do the plasma protein differences replicate? | Clarify the original normalization and replicate structure, then assess the differences in an independent cohort. |
| Can plasma and tissue measurements be compared within animals? | Obtain a verified specimen-to-animal key and check overlap across study arms. |
| Which genes or pathways might explain the tissue patterns? | Recover verified macaque RNA feature identities before comparing liver, kidney and muscle responses. |
| Do SRC-derived exosomes reproduce the tissue response in primates? | A primate experiment comparing SRC-derived exosomes with matched controls would test this directly. |
| Can the additional exosome datasets support treatment comparisons? | Verify preparation labels separately for `OMIX009654` and `OMIX009655` before assigning groups. |
