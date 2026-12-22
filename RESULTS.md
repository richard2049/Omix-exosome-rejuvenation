# Results: What the Public OMIX Data Currently Support

These results come from the corrected September 2026 full-profile run, except
the block-level plasma results in Section 3. Those come from a [December 2026
analysis](docs/evidence/2026-12-22/README.md) of the same plasma matrix. The
[September evidence snapshot](docs/evidence/2026-09-26/README.md) contains the
aggregate tables and run provenance. The [source audit](docs/data_refresh.md)
documents how public records were reconciled.

## Executive Interpretation

The controls-only clock tracked chronological age in held-out animals. The
SRC-versus-vehicle estimate was slightly older-like and uncertain. None of
the 39 tissues met the prespecified family-wise threshold.

The plasma samples form eight blocks of strongly correlated profiles, so plasma
differences are reported at block level as descriptive results. The macaque SRC
and mouse SRC-exosome responses showed some directional agreement, with wide
uncertainty that suggests treating them as exploratory. The available data
leave mediation, cargo transfer, and the fraction attributable to exosomes
unresolved.

## 1. Transcriptomic Aging Signal

The Ridge transcriptomic clock was trained only on untreated reference groups
and evaluated by nested, animal-grouped cross-fitting. The reference set
contains 1,499 tissue samples from 44 animals; predictions cover 2,058 samples
from 60 animals after one unresolved sample alias is excluded.

| Metric | Corrected full-profile value | Interpretation |
|---|---:|---|
| Animal-balanced MAE | 3.47 years | Mean absolute error after giving each held-out control animal equal weight |
| Animal-balanced RMSE | 3.99 years | Error with greater weight on large deviations |
| Pearson correlation | 0.83 | Positive linear age association |
| Spearman correlation | 0.87 | Strong rank-order age association |
| Calibration slope | 0.49 | Substantial compression of predictions toward the mean age |

Across the historical and three frozen diagnostic partitions, all 20 outer
fits had zero animal overlap and zero treated samples in training. Every fold
selected the weakest prespecified Ridge penalty (`alpha = 0.0001`). This
supports use of the model as an age-associated predictive reference, while the
boundary selection and calibration compression remain important limitations.
It does not, by itself, prove biological rejuvenation or establish causal
treatment effects.

Evidence from the [clock metrics](docs/evidence/2026-09-26/clock_metrics_primates.csv)
and [fold audit](docs/evidence/2026-09-26/clock_fit_audit_primates.csv).

## 2. Tissue Treatment Contrasts

The tissue analysis estimates animal-level treated-versus-control differences
in cross-fitted `delta_age`. The global contrasts are uncertain:

| Contrast | Mean effect (years) | 95% pointwise bootstrap CI | Permutation p-value |
|---|---:|---:|---:|
| SRC minus vehicle | +0.46 | -0.76 to 1.61 | 0.476 |
| WTC minus vehicle | +0.73 | -0.51 to 1.86 | 0.313 |
| SRC minus WTC | -0.27 | -1.17 to 0.59 | 0.617 |

Among 39 primary tissue contrasts, seven point younger-like and 32 older-like.
Pointwise intervals exclude zero for hippocampus and pancreas in the older-like
direction and `Trachea_4` in the younger-like direction. Only hippocampus has a
nominal permutation `p < 0.05`, and no tissue passes the prespecified primary
family-wise correction. These are prioritization signals, not confirmed
tissue-specific rejuvenation or aging effects.

The table reports the numbers of control and treated animals for each tissue.
For follow-up, `signal_to_uncertainty` divides the effect magnitude by the
confidence interval width.

Evidence from the [global contrasts](docs/evidence/2026-09-26/global_rejuvenation_summary.csv)
and [tissue contrasts](docs/evidence/2026-09-26/rejuvenation_by_tissue.csv).

## 3. Plasma State and Linkage

The naming rule produces 24 candidate aliases among 32 plasma samples, but none
is an author-confirmed cross-modal identity. The corrected run therefore has
zero high-confidence overlapping animals and withholds plasma-to-tissue
correlation. If the plasma columns are repeated measurements, a one-to-one
match between columns and animals may not exist. A map from columns to
specimens and animals, with acquisition records, would settle both questions.
Until then, a conservative approach reporting plasma results at block level
remains the most reasonable decision.

**Replicate structure.** The 32 plasma columns form eight blocks of four, one
per sex and group. After centering each protein, profiles within a block
correlate at 0.81 on average (1,862 proteins with complete data), against -0.10
for the same group in the other sex. The median share of a protein's variation
is 42% between blocks, beyond what group and sex explain, and 7% within blocks.
Within blocks, the two hemoglobin subunits (r = -0.48) and the three fibrinogen
chains (r = -0.02 to 0.24) show no unusually strong positive association: every
value is below 0.36, the 95th percentile of all protein pairs. Columns of the
same block also tend to lack values for the same proteins: across all 3,608
released rows, the mean Jaccard similarity of their missing-value sets is 0.49,
against 0.29 for the same group in the other sex. These observations establish
the block pattern, not its cause. Shared processing, pooling, repeated
measurement, and biological similarity all remain possible. The released files
do not say how the columns were produced, and the original article reports six
to eight monkeys per group for its blood analyses. The current analysis
therefore uses the block as its unit of description.

**Protein differences (primary result).** For each protein, the difference
between block means is reported separately in females and males. For `GES - V`
(SRC minus vehicle), 2,706 of the 3,047 protein accessions analyzed in
September had at least two values in every block, a pragmatic coverage rule,
and 2,068 had complete data. The female and male differences pointed the same
way for 61.9% of the 2,706 and 64.9% of the 2,068. For 384 accessions, both
sexes changed at least 1.5-fold in the same direction. For `WT - V` (WTC minus
vehicle), the sexes agreed in direction for 42.7% of 2,909 accessions. These
are descriptions of the released matrix. Agreement between sexes can also arise
from processing shared by both blocks of a group, and animal-level uncertainty
cannot be estimated from the released records.

Five proteins illustrate the largest consistent `GES - V` differences:

| Protein | Accession | `GES - V`, female / male (log2) | `WT - V`, female / male (log2) | Annotated location |
|---|---|---:|---:|---|
| FCN3 | A0A2K5V473 | +3.87 / +2.34 | +0.03 / -0.34 | Secreted |
| ANO10 | A0A2K5VZ73 | -1.65 / -1.56 | -0.44 / +0.06 | Membrane |
| USO1 | A0A2K5WJK0 | -1.51 / -1.45 | -0.14 / +1.28 | Cytosol, Golgi |
| C1QA | A0A2K5WJV6 | +1.44 / +1.45 | -0.03 / -0.57 | Secreted |
| ANGPTL3 | A0A2K5UDC5 | +1.43 / +1.80 | +0.44 / -0.51 | Secreted |

They were selected by a rule fixed before the ranking was inspected and without
using p-values: complete data in all 32 columns, a gene symbol assigned to one
accession, the same direction in both sexes, and no hemoglobin, red-cell,
platelet, keratin, or immunoglobulin protein. The 999 eligible accessions were
ranked by the smaller of their two sex-specific differences. Choosing the
largest differences tends to overstate their size. Locations are UniProt
annotations. ANO10 and USO1 are not classical secreted proteins, so sample
handling or protein identification may explain their signal. All five are
candidates for follow-up, not validated biomarkers.

The September sample-level analysis is kept as a documented sensitivity
analysis and is described after the age-state axis. The original
normalization of OMIX007581 is still unverified
(`SOURCE_VERIFICATION_PENDING`).

**Age-state axis.** The reference-trained plasma PC1 explains 50.4% of the
variance of the selected reference proteins. Using the September scores
without refitting, the SRC-minus-vehicle shift between block means was -3.63
axis units in females and -0.03 in males. The old-vehicle-minus-young
difference was +10.0 in females and -7.7 in males, so this fitted axis does
not separate old from young consistently. The shifts are descriptive and are
not tested.

**Sensitivity analysis 1: columns as independent animals.** The September run
analyzed the same three contrasts with each of the 32 columns treated as a
separate animal. Each protein was fitted by ordinary least squares on log2
abundance, with treatment group and sex as terms (4, 13, and 4 accessions
across the three contrasts had one sex only and no sex term),
heteroskedasticity-robust (HC3) standard errors, and Benjamini–Hochberg
correction within each contrast. A protein needed at least three observed
values per group. This analysis is retained because it answers a specific
question: what would the evidence be if every column were an independent
animal? Its p-values are valid only under that assumption.

The sample-level effect estimates the average of the female and male
differences. On the 2,068 `GES - V` accessions with complete data, the two
values agree to rounding; with missing values they can differ by up to 0.49
log2 units. The sample-level analysis adds a measure of uncertainty based on
variation among columns. Of the 1,333 `GES - V` accessions below FDR 0.05,
1,292 met the block coverage rule, and 95% of those changed in the same
direction in both sexes. The sample-level model favors such proteins by
construction, because disagreement between sexes enlarges its error term. Its
direction-stability check, in which all 250 tested accessions kept their sign,
resampled columns within blocks. It therefore measured how stable the estimate
is to resampling columns, not whether animals agree.

The sample-level counts overstate the evidence if the columns are actually
repeats. They could become the appropriate basis for inference only if the
depositors confirm that each column is a separate animal, and shared
processing within blocks would then still need to be modeled. The September
age-axis estimate (`-1.69`; 95% CI `-4.20` to `0.56`; `p = 0.068`) carries
the same condition. Its permutation test also held the axis fixed, although
vehicle columns helped fit and orient it.

**Sensitivity analysis 2: blocks as independent units.** This calculation
treats the female and male differences as two independent measurements of
one treatment effect and tests their mean on one degree of freedom, with
Benjamini–Hochberg correction over the same September accessions. It answers
a different question: would the differences stand out if the blocks were the
independent units? Its p-values are valid only if the two differences are
independent and normal with a common mean and variance, which one block per
sex and group cannot verify. A true sex-specific response makes the test
less sensitive. A technical shift shared by both sexes of a group makes it
reject too often. No accession passed correction in any contrast. With one
degree of freedom, that result is not evidence that treatment had no effect.

| | Primary: descriptive block differences | Sensitivity 1: columns independent | Sensitivity 2: blocks independent |
|---|---|---|---|
| Question | What differs in the released matrix, by sex? | What if every column were an animal? | What if every block were an independent unit? |
| Condition for valid p-values | No p-values reported | Independent columns | Independent, comparable sex differences |
| Units per group | 2 blocks, described | 8 | 2 |
| Degrees of freedom for error | None | 13 with complete data | 1 |
| `GES - V` below FDR 0.05 | Not tested | 1,333 of 3,047 | 0 of 2,706 |
| `WT - V` below FDR 0.05 | Not tested | 489 of 3,166 | 0 of 2,909 |
| `GES - WT` below FDR 0.05 | Not tested | 1,398 of 3,037 | 0 of 2,643 |

The two sensitivity analyses give very different counts because they assume
different independent units, and the block test has very little power. The
released records cannot say which assumption holds, so neither supports a
significance claim.

Block-level evidence from the [contrast summary](docs/evidence/2026-12-22/plasma_block_contrast_summary.csv),
[replicate structure](docs/evidence/2026-12-22/plasma_replicate_structure.csv),
[example proteins](docs/evidence/2026-12-22/plasma_block_example_proteins.csv), and
[age axis by block](docs/evidence/2026-12-22/plasma_age_axis_by_block.csv).

September evidence from the [linkage audit](docs/evidence/2026-09-26/linkage_qc_report.csv),
[plasma axis summary](docs/evidence/2026-09-26/plasma_age_axis_summary.csv),
[correlation status](docs/evidence/2026-09-26/plasma_age_axis_delta_age_correlation.csv),
and [primary protein contrast summary](docs/evidence/2026-09-26/plasma_primary_contrast_summary.json).

## 4. Linked Mediation

The [linkage check](docs/evidence/2026-09-26/estimability_report.csv) reports
zero confirmed animal links and records `PLASMA_BULK_ANIMAL_LINKAGE_MISSING`.
The [mediation output](docs/evidence/2026-09-26/mediation_summary.csv) records
`CONFIG_DISABLED`, the default setting used for the full run.

Earlier estimates based on sample names are retained in the repository history.
A validated animal key would let the workflow assess whether mediation is
estimable. A causal interpretation would still require the assumptions in
the [inference framework](docs/inference_framework.md).

## 5. Cross-Species Exosome Alignment

The primary response profile compares three organ-compatible pairs—kidney,
liver, and skeletal muscle—and excludes whole mouse brain versus macaque
hippocampus from the primary summary. Kidney and muscle point in the same
direction across species. Liver points in opposite directions.

| Component | Estimate | Uncertainty / test |
|---|---:|---|
| Direction cosine (C) | 0.73 | 95% bootstrap CI -0.89 to 0.99; permutation `p = 0.285` |
| Relative response magnitude (R) | 2.56 | 95% bootstrap CI 0.55 to 5.51 |
| Aligned response coefficient (A = C × R) | 1.87 | 95% bootstrap CI -2.01 to 3.09; permutation `p = 0.061` |

The direction and alignment intervals both cross zero. The comparison
generates a hypothesis about shared responses across the three tissues.

Evidence from the [response profile](docs/evidence/2026-09-26/cross_species_response_alignment_summary.csv),
[three tissue pairs](docs/evidence/2026-09-26/cross_species_response_alignment_by_tissue.csv),
and [causal attribution status](docs/evidence/2026-09-26/exosome_fraction_summary.csv).

## 6. Orthogonal Validation

Methylation validation requires a map from the Mammal40 matrix's technical
Sentrix identifiers to biological sample, tissue, group, sex, and age.
The map is unavailable, so the workflow records
`OMIX007582_SENTRIX_SAMPLE_SHEET_MISSING`.

`OMIX009284` is auditable as PBMC single-cell RNA data, but its PBMC-only scope
does not resolve cross-tissue exosome attribution. It remains a candidate for a
separate immune-cell-state analysis.

See the [concordance status](docs/evidence/2026-09-26/multimodal_concordance_summary.csv),
[Mammal40 sample-map audit](docs/OMIX007582_sample_map_audit.md), and
[PBMC dataset audit](docs/OMIX009284_audit.md).

## Biological priorities

The corrected observations favor three specific follow-up questions:

1. Can the strongest plasma protein changes be reproduced in an independent
   cohort, once the replicate structure and upstream normalization of the
   plasma matrix are clarified?
2. Once macaque feature identities are recovered, do SRC-responsive genes and
   pathways explain the discordant liver and aligned kidney/muscle responses?
3. Does a directly matched SRC-Exo experiment in primates reproduce the
   cross-species response profile, and can a validated animal key support
   plasma-to-tissue association?

Treatment contrasts for OMIX009654 and OMIX009655 require verified preparation
labels. The [source audit](docs/data_refresh.md) lists the missing feature
identities, preparation labels, and animal-level links.
