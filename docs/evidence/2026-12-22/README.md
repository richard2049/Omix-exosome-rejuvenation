# December 2026 plasma block evidence

These aggregate tables support the plasma section of the
[scientific results](../../../RESULTS.md). They come from a focused analysis of
the released `OMIX007581` matrix, not from a new full-profile run. All other
results still come from the [September snapshot](../2026-09-26/README.md), which
is unchanged. Its protein summary lists five proteins that an earlier version of
RESULTS discussed; the example table below replaces them.

| Evidence | Table |
|---|---|
| Female and male block differences, with both sensitivity analyses, one row per contrast | [Contrast summary](plasma_block_contrast_summary.csv) |
| Column correlation, variance shares, shared missingness, and marker pairs | [Replicate structure](plasma_replicate_structure.csv) |
| Five illustrative proteins chosen by the fixed rule in `rank_example_proteins` | [Example proteins](plasma_block_example_proteins.csv) |
| September age-axis scores summarized by sex, without refitting | [Age axis by block](plasma_age_axis_by_block.csv) |

The block differences are descriptive. How released columns relate to animals is
undocumented, so animal-level uncertainty is not estimable. Columns beginning
`sample_level_` assume independent columns; columns beginning `block_test_`
assume independent blocks. Neither supports a significance claim. In the
example table, `F` and `M` are the female and male blocks and values are log2
differences.

## Rebuild and verify

The sample-level and axis inputs are the archived September tables, which stay
with the run. A new full-profile run writes both, together with the per-protein
`plasma_block_contrasts.csv`.

```bash
python -m src.plasma_block_evidence \
  --plasma-csv /path/to/OMIX007581-01.csv \
  --sample-level results/plasma_biomarkers.csv \
  --axis-scores results/plasma_age_axis_scores.csv \
  --output-dir /path/to/output
```

The [manifest](manifest.json) records settings, software versions, and the
SHA-256 and size of each input and output. Source hashes are computed with LF
line endings.
