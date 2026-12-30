# Curated README Figures

The [README](../../README.md) uses a static SVG for Figure 1 and two report
PNGs for Figures 2 and 3. All three use the reviewed
[full-profile results](../evidence/2026-09-26/README.md).

## Figure 1

[Clock and tissue contrasts](clock_tissue_contrasts.svg) presents the same
eight tissues as the original report PNG. Panel A uses the
[clock metrics](../evidence/2026-09-26/clock_metrics_primates.csv). Panel B
uses the [tissue contrasts](../evidence/2026-09-26/rejuvenation_by_tissue.csv).
Among estimable primary SRC versus vehicle comparisons, the figure shows
the four largest values of `abs(mean_effect) / (ci_high - ci_low)` in each
direction. This ranking only selects tissues for display. The rows appear
in descending order of mean effect.

The report command does not overwrite the SVG. When updating it, check the
row selection against [the report function](../../src/report_figures.py)
and verify each point and interval against the unrounded table values.
The horizontal scale is 72 SVG units per year, with zero at x = 458.

## Report PNGs

| Figure | Source tables | Scientific boundary |
|---|---|---|
| `aging_rejuvenation_signal.png` | `clock_metrics_primates.csv`; `rejuvenation_by_tissue.csv` | Shows grouped clock validation and uncertainty-aware tissue prioritization; it does not establish tissue-specific rejuvenation |
| `multimodal_evidence_architecture.png` | `rejuvenation_by_tissue.csv`; `linkage_qc_report.csv`; `estimability_report.csv`; `exosome_alignment_summary.csv`; `cross_species_response_alignment_summary.csv`; `multimodal_concordance_summary.csv` | Shows modality-specific analysis paths, estimability gates, and current evidence status; it is not a pooled concordance estimate |
| `estimability_guardrail.png` | `linkage_qc_report.csv`; `estimability_report.csv`; `mediation_summary.csv` | Shows whether mediation may be estimated and how failure is reported; gate passage does not establish causality |

Regenerate the report and the three PNGs with the following command.

```bash
python -m src.report_figures --portfolio-assets-dir docs/assets
```

Use reviewed full-profile tables and check
`figures/report/report_figure_manifest.csv` before keeping the regenerated
PNGs. The report is generated after the pipeline finalizes its run inventory.
The historical `src.refresh_readme_figures` utility applies to the earlier
61-animal baseline.
