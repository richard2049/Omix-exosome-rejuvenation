# OMIX Exosome Rejuvenation

**A multi-omics reanalysis of aging signals after cell therapy in macaques,
with a comparison to a mouse exosome experiment.**

[![Technical integrity on main](https://github.com/richard2049/Omix-exosome-rejuvenation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/richard2049/Omix-exosome-rejuvenation/actions/workflows/ci.yml)

## Research Question

Is transcriptomic age lower in older macaques treated with senescence-resistant
cells (SRCs) than in those given vehicle alone? Could circulating exosomes
help explain any difference?

Using public OMIX data, we predicted age from tissue RNA and compared treatment
groups at the animal level. **The clock tracked chronological age, but the
treatment estimates were too uncertain to establish transcriptomic rejuvenation.**
The role of exosomes in macaques remains unresolved.

### Start Here

- [Scientific results](RESULTS.md) and [follow-up questions](RESULTS.md#biological-priorities)
- [Study design](docs/study_design.md) and [inference framework](docs/inference_framework.md)
- [Environment, execution, and tests](docs/reproducibility.md)

## Evidence at a Glance

| Question | Finding |
|---|---|
| [How well did RNA predict age?](RESULTS.md#1-transcriptomic-aging-signal) | **Observed.** In held-out controls, mean absolute error was 3.47 years with equal weight per animal. Predictions compressed the age range. |
| [Did SRC treatment shift transcriptomic age?](RESULTS.md#2-tissue-treatment-contrasts) | **Observed, uncertain.** Across tissues, mean age deviation was 0.46 years higher with SRCs than with vehicle (95% CI −0.76 to 1.61). No tissue passed correction for multiple testing. |
| [Did plasma proteins differ by treatment?](RESULTS.md#3-plasma-state-and-linkage) | **Exploratory.** SRC–vehicle differences had the same sign in both sexes for 61.9% of 2,706 protein accessions. Without knowing which columns represent distinct animals, we cannot estimate animal-level uncertainty. |
| [Did responses agree across species?](RESULTS.md#5-cross-species-exosome-alignment) | **Exploratory.** Kidney and skeletal muscle showed similar directions of response to SRCs in macaques and SRC-derived exosomes in mice. Liver responses differed in direction. Overall alignment was uncertain. |

**Observed** results are direct estimates from the study data. **Exploratory**
findings guide follow-up studies. The [inference framework](docs/inference_framework.md#evidence-states)
reserves **Supported** for claims with corroborating evidence, and
no current mechanism-facing claim meets that threshold.

![Clock validation and eight selected tissue contrasts. Pointwise intervals exclude zero for hippocampus, pancreas and trachea.](docs/assets/clock_tissue_contrasts.svg)

*Figure 1. (A) Training and validation sets shared no animals. (B) Negative
values indicate lower age deviation with SRCs than with vehicle. The plot
shows the four tissues in each direction with the largest absolute difference
relative to the width of the 95% confidence interval.*

[Tissue contrasts](docs/evidence/2026-09-26/rejuvenation_by_tissue.csv) ·
[Full-run evidence](docs/evidence/2026-09-26/README.md) ·
[Plasma block analysis](docs/evidence/2026-12-22/README.md)

## Data and Workflow

The [dataset guide](docs/datasets.md) lists the OMIX accessions. The
[group-label crosswalk](docs/group_label_crosswalk.md) explains how the
deposited labels correspond to the study arms.

![Analysis paths for macaque RNA, plasma proteins, DNA methylation and the mouse exosome experiment](docs/assets/multimodal_evidence_architecture.png)

*Figure 2. Solid arrows show analyses that could proceed. Dashed arrows mark
comparisons that require additional sample records. The separate plasma
analysis describes eight blocks of four columns each, grouped by sex and
study arm.*

## Evidence and Claim Boundaries

**Not estimable.** Plasma–tissue associations and mediation require enough
confirmed animal matches. Methylation validation requires a key linking
Mammal40 assay identifiers to biological samples. Neither key is available.

**Not established.** Attributing a macaque response to exosomes would require
direct evidence of exposure or cargo transfer linked to outcomes. Even with
matched animals, mediation would require additional causal assumptions.
Anonymous macaque RNA features also prevent gene and pathway identification.

[Data linkage](docs/data_linkage.md) · [Scientific limitations](docs/scientific_limitations.md)

![Animal-linkage and mediation estimability guardrail](docs/assets/estimability_guardrail.png)

*Figure 3. Sample names suggested 24 possible plasma–tissue matches. None
could be confirmed. The 32 plasma columns may include repeated measurements.*

## Reproduce the Analysis

The public demo checks that the software runs on synthetic example data and
produces the expected output tables.

```bash
conda env create -f environment.yml
conda activate srsc
python -m src.run_pipeline --profile demo --safe
python -m src.demo_validation
```

Recomputing the reported analyses requires the full profile and matching input
files. Use a separate checkout to keep demo and full outputs apart.

```bash
python -m src.run_pipeline --profile full --data-root /path/to/omix-data
python -m src.report_figures
```

The [reproducibility guide](docs/reproducibility.md#validation) explains how
to verify inputs, run tests, and compare estimates with the archived results.
It also covers the separate step for [rebuilding the plasma block tables](docs/reproducibility.md#rebuild-the-plasma-block-evidence).

## Repository and Documentation

| Path | Purpose |
|---|---|
| `src/` | Analysis, audit, attribution, and reporting modules |
| `tests/` | Automated scientific guardrails and smoke tests |
| `data/PROCESSED/` | Synthetic inputs for the demo. [Generation and source data](docs/datasets.md#demo-inputs-and-redistribution) |
| `results/`, `figures/` | Analysis tables, run reports, and figures |
| `docs/` | Study context, evidence rules, dataset audits, reproducibility, and output reference |

[Documentation index](docs/README.md) · [Output and figure reference](docs/outputs.md)
· [GitHub Issues](https://github.com/richard2049/Omix-exosome-rejuvenation/issues)

## Citation and License

Cite the software using [CITATION.cff](CITATION.cff) and the
[commit or release you used](docs/release.md). The source code is distributed
under the [MIT License](LICENSE).
