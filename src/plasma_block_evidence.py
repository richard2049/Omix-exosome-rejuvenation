"""Build the public OMIX007581 plasma block evidence tables from an existing run.

Usage::

    python -m src.plasma_block_evidence --plasma-csv OMIX007581-01.csv
        --sample-level results/plasma_biomarkers.csv
        --axis-scores results/plasma_age_axis_scores.csv
        --output-dir OUTPUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

from . import plasma_blocks, reason_codes, run_pipeline
from .plasma_blocks import (
    BLOCK_SIZE,
    DEFAULT_CONTRASTS,
    MIN_OBSERVED_PER_BLOCK,
    attach_sample_level,
    compute_block_contrasts,
    describe_replicate_structure,
    summarize_axis_by_block,
)
from .run_pipeline import (
    build_plasma_metadata_from_columns,
    clean_plasma_matrix,
    load_plasma_proteomics_csv,
)

FOLD_THRESHOLD = 1.5
MIN_COVERAGE = 0.5
# Hemoglobin subunits, red-cell proteins and platelet granule proteins.
HANDLING_ACCESSIONS = frozenset(
    {
        "P21767",
        "P68223",
        "A0A2K5UCT8",
        "A0A2K5X7W4",
        "A0A2K5WZX3",
        "A0A2K5UN69",
        "A0A2K5WMT6",
        "A0A2K5VRI0",
        "A0A7N9DCM6",
        "A0A7N9D5L6",
        "G7P5K7",
    }
)
HANDLING_SYMBOL_PREFIXES = ("KRT", "IGH", "IGK", "IGL", "HBA", "HBB")


def rank_example_proteins(table: pd.DataFrame, *, contrast: str = "GES_vs_V") -> pd.DataFrame:
    """Rank illustrative proteins by a fixed rule that uses no p-value.

    Eligible: complete in every released column, a gene symbol carried by one
    released accession, the same direction in both sexes, and not a hemoglobin,
    red-cell, platelet, keratin or immunoglobulin protein. Rank by the smaller
    of the two absolute sex-specific differences.
    """
    handling = table["feature_id"].isin(HANDLING_ACCESSIONS) | table["gene_name"].str.upper().str.startswith(
        HANDLING_SYMBOL_PREFIXES
    )
    eligible = (
        table["contrast"].eq(contrast)
        & table["complete_all_columns"]
        & table["gene_symbol_unique_in_release"]
        & table["same_direction"]
        & ~handling
    )
    ranked = table.loc[eligible].sort_values("smaller_abs_difference", ascending=False, kind="stable").copy()
    ranked["example_rank"] = np.arange(1, len(ranked) + 1)
    return ranked.reset_index(drop=True)


def summarize_contrasts(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the block table and both sensitivity analyses, one row per contrast."""
    rows = []
    for contrast, sub in table.groupby("contrast", sort=False):
        family = sub.loc[sub["in_block_test_family"]]
        covered = family.loc[family["available"]]
        complete = covered.loc[covered["complete_blocks"]]
        partial = covered.loc[~covered["complete_blocks"]]
        large = covered["same_direction"] & covered["smaller_abs_difference"].ge(np.log2(FOLD_THRESHOLD))
        significant = covered.loc[covered["sample_level_fdr_significant"]]
        gap = (covered["mean_difference"] - covered["sample_level_log2_fold_change"]).abs()
        rows.append(
            {
                "contrast": contrast,
                "is_primary": bool(sub["is_primary"].iloc[0]),
                "n_accessions": len(family),
                "n_coverage_rule": len(covered),
                "share_same_direction_coverage_rule": covered["same_direction"].mean(),
                "n_complete": len(complete),
                "share_same_direction_complete": complete["same_direction"].mean(),
                "n_same_direction_1_5_fold_both_sexes": int(large.sum()),
                "sample_level_n_fdr_below_0_05": int(family["sample_level_fdr_significant"].sum()),
                "sample_level_n_without_sex_term": int(family["sample_level_covariates_used"].eq("none").sum()),
                "sample_level_n_fdr_in_coverage_rule": len(significant),
                "sample_level_share_fdr_same_direction": significant["same_direction"].mean(),
                "max_abs_effect_gap_complete": gap.loc[complete.index].max(),
                "max_abs_effect_gap_incomplete": gap.loc[partial.index].max(),
                "block_test_n_tested": int(covered["block_test_available"].sum()),
                "block_test_n_fdr_below_0_05": int(covered["block_q_value"].lt(0.05).sum()),
                "block_test_min_q_value": covered["block_q_value"].min(),
            }
        )
    return pd.DataFrame(rows)


def _file_record(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _source_record(path: Path) -> dict[str, str]:
    """Hash source text with LF endings so the value is the same on every checkout."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return {"path": f"src/{path.name}", "sha256_lf": hashlib.sha256(data).hexdigest()}


def build_evidence(
    plasma_csv: Path, sample_level_csv: Path, axis_scores_csv: Path, output_dir: Path, *, n_examples: int = 5
) -> pd.DataFrame:
    """Write the aggregate plasma block tables and their manifest."""
    released, annotations = load_plasma_proteomics_csv(plasma_csv, return_annotations=True)
    meta = build_plasma_metadata_from_columns(list(released.columns))
    filtered = clean_plasma_matrix(
        released, min_feature_non_nan_frac=MIN_COVERAGE, min_sample_non_nan_frac=MIN_COVERAGE
    )
    block = compute_block_contrasts(filtered, meta, feature_annotations=annotations)
    table = attach_sample_level(block, pd.read_csv(sample_level_csv, keep_default_na=False, na_values=[""]))
    summary = summarize_contrasts(table)

    ranked = rank_example_proteins(table)
    chosen = ranked.head(int(n_examples)).set_index("feature_id")["example_rank"]
    examples = table.loc[
        table["feature_id"].isin(chosen.index) & table["contrast"].isin(["GES_vs_V", "WT_vs_V"]),
        ["feature_id", "gene_name", "contrast", "difference_F", "difference_M", "mean_difference"],
    ].copy()
    examples.insert(0, "example_rank", examples["feature_id"].map(chosen))
    examples["n_eligible"] = len(ranked)
    examples = examples.sort_values(["example_rank", "contrast"])

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "plasma_block_contrast_summary.csv": summary,
        "plasma_block_example_proteins.csv": examples,
        "plasma_replicate_structure.csv": describe_replicate_structure(released, filtered, meta),
        "plasma_age_axis_by_block.csv": summarize_axis_by_block(pd.read_csv(axis_scores_csv)),
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / name, index=False, lineterminator="\n")
    manifest = {
        "analysis": "OMIX007581 plasma block description with two conditional sensitivity analyses",
        "command": [
            "python", "-m", "src.plasma_block_evidence",
            "--plasma-csv", f"<data-root>/{plasma_csv.name}",
            "--sample-level", f"<results>/{sample_level_csv.name}",
            "--axis-scores", f"<results>/{axis_scores_csv.name}",
            "--output-dir", "<output-dir>",
        ],
        "settings": {
            "min_feature_and_column_coverage": MIN_COVERAGE,
            "block_size": BLOCK_SIZE,
            "min_observed_per_block": MIN_OBSERVED_PER_BLOCK,
            "fold_threshold": FOLD_THRESHOLD,
            "contrasts": [list(contrast) for contrast in DEFAULT_CONTRASTS],
            "n_examples": int(n_examples),
        },
        "inputs": [_file_record(path) for path in (plasma_csv, sample_level_csv, axis_scores_csv)],
        "source_files": [
            _source_record(Path(module))
            for module in (__file__, plasma_blocks.__file__, reason_codes.__file__, run_pipeline.__file__)
        ],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "outputs": [_file_record(output_dir / name) for name in outputs],
    }
    (output_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the public plasma block evidence tables.")
    parser.add_argument("--plasma-csv", type=Path, required=True, help="Released OMIX007581-01.csv.")
    parser.add_argument("--sample-level", type=Path, required=True, help="plasma_biomarkers.csv from a run.")
    parser.add_argument("--axis-scores", type=Path, required=True, help="plasma_age_axis_scores.csv from a run.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = build_evidence(args.plasma_csv, args.sample_level, args.axis_scores, args.output_dir)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
