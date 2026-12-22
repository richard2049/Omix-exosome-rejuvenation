"""Block-level description of the OMIX007581 plasma proteomics matrix.

The 32 released columns form eight sex-by-group blocks of four strongly
correlated profiles, and the release does not say how columns relate to
animals. The primary output is therefore descriptive: the female and the male
difference between block means. Animal-level uncertainty is not estimable.

The one-degree-of-freedom block test is a conditional sensitivity. Its
p-values are calibrated only if the two sex-specific differences are
independent and normal with a common mean and variance, which one block per
sex and group cannot verify. A technical shift shared by both sexes of a group
makes it reject too often.
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .reason_codes import (
    AUTHOR_KEY_NOT_REQUIRED,
    AUTHOR_KEY_PLASMA_RUN_MAP,
    INSUFFICIENT_GROUP_SAMPLE_SIZE,
    NO_ESTIMABLE_FEATURES,
    PLASMA_REPLICATE_STRUCTURE_UNRESOLVED,
)

DEFAULT_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("GES_vs_V", "GES", "V"),
    ("WT_vs_V", "WT", "V"),
    ("GES_vs_WT", "GES", "WT"),
)
CONTRAST_METHOD = "sex_specific_block_mean_difference_log2_abundance"
STRUCTURE_METHOD = "plasma_replicate_structure_diagnostic"
AXIS_METHOD = "fixed_plasma_age_axis_score_block_mean_difference"
DESCRIPTIVE_UNIT = "sex_by_group_block"
BLOCK_TEST_ASSUMPTION = "independent_normal_sex_differences_with_common_mean_and_variance"
DESCRIPTIVE_REASON = "Descriptive block differences; animal-level uncertainty is not estimable."
BLOCK_SIZE = 4
MIN_OBSERVED_PER_BLOCK = 2
BLOCK_DF = 1
T_CRITICAL = float(stats.t.ppf(0.975, BLOCK_DF))

# P21767 has no gene name in the deposit; UniProt names it HBA_MACFA.
MARKER_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("HBA~HBB", "P21767", "P68223"),
    ("FGA~FGB", "P68109", "A0A7N9IB48"),
    ("FGA~FGG", "P68109", "A0A2K5TY00"),
    ("FGB~FGG", "A0A7N9IB48", "A0A2K5TY00"),
)

SAMPLE_LEVEL_COLUMNS = {
    "log2_fold_change": "sample_level_log2_fold_change",
    "p_value": "sample_level_p_value",
    "q_value": "sample_level_q_value",
    "fdr_significant": "sample_level_fdr_significant",
    "covariates_used": "sample_level_covariates_used",
}


def _as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype("string").str.strip().str.lower().isin(["true", "1"]).astype(bool)


def _prepare(expr: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return log2 abundances and metadata aligned to the matrix columns."""
    missing = {"sample_id", "group", "sex"} - set(meta.columns)
    if missing:
        raise ValueError(f"Plasma metadata missing required columns: {sorted(missing)}")
    if expr.empty or meta.empty:
        raise ValueError("Plasma expression matrix and metadata must be non-empty.")
    if expr.index.has_duplicates:
        raise ValueError("Plasma feature identifiers must be unique; use protein accessions.")
    samples = expr.columns.astype(str)
    if samples.has_duplicates:
        raise ValueError("Plasma matrix column names must be unique.")
    clean = meta[["sample_id", "group", "sex"]].copy()
    clean["sample_id"] = clean["sample_id"].astype(str).str.strip()
    if clean["sample_id"].duplicated().any():
        raise ValueError("Plasma sample_id values must be unique.")
    unmatched = sorted(set(samples) ^ set(clean["sample_id"]))
    if unmatched:
        raise ValueError(f"Plasma matrix and metadata samples do not match one to one: {unmatched[:5]}")
    clean["group"] = clean["group"].astype(str).str.strip()
    clean["sex"] = clean["sex"].astype("string").str.strip().str.upper()
    clean = clean.set_index("sample_id").loc[list(samples)]

    values = expr.apply(pd.to_numeric, errors="coerce").astype(float)
    if (values.isna() & expr.notna()).to_numpy().any():
        raise ValueError("Plasma matrix contains non-numeric abundance values.")
    observed = values.to_numpy()[values.notna().to_numpy()]
    if observed.size == 0:
        raise ValueError("Plasma matrix contains no observed abundance values.")
    if not np.isfinite(observed).all():
        raise ValueError("Plasma matrix contains infinite abundance values.")
    if (observed <= 0).any():
        raise ValueError("Log2 plasma contrasts require strictly positive finite abundances.")
    values.columns = samples
    return np.log2(values), clean


def _block_samples(meta: pd.DataFrame, group: str, sex: str, block_size: int) -> list[str]:
    samples = meta.index[meta["group"].eq(group) & meta["sex"].eq(sex)].tolist()
    if len(samples) != int(block_size):
        raise ValueError(f"Block {sex}/{group} has {len(samples)} samples; expected {block_size}.")
    return samples


def compute_block_contrasts(
    plasma_expr: pd.DataFrame,
    plasma_meta: pd.DataFrame,
    *,
    feature_annotations: Optional[pd.DataFrame] = None,
    contrasts: Sequence[tuple[str, str, str]] = DEFAULT_CONTRASTS,
    primary_contrast: str = "GES_vs_V",
    block_size: int = BLOCK_SIZE,
    min_observed_per_block: int = MIN_OBSERVED_PER_BLOCK,
) -> pd.DataFrame:
    """Describe sex-specific block differences and attach the conditional block test.

    ``available`` marks rows that meet the coverage rule, so the descriptive
    differences exist. ``estimable`` refers to animal-level inference and is
    always false. ``block_test_available`` marks rows where the conditional
    calculation can be made; it does not mean its assumptions hold.

    ``feature_annotations`` should cover the whole release, because a gene
    symbol counts as unique only if no other released accession carries it.
    """
    log2, meta = _prepare(plasma_expr, plasma_meta)
    feature_ids = log2.index.astype(str)
    gene = pd.Series("", index=feature_ids)
    unique_symbol = pd.Series(False, index=feature_ids)
    if feature_annotations is not None and not feature_annotations.empty:
        symbols = feature_annotations.set_index(feature_annotations["feature_id"].astype(str))["gene_name"]
        symbols = symbols.astype("string").fillna("").str.strip().replace("--", "")
        if symbols.index.has_duplicates:
            raise ValueError("Plasma feature annotation IDs must be unique.")
        unique = symbols.ne("") & ~symbols.duplicated(keep=False)
        gene = symbols.reindex(feature_ids).fillna("")
        unique_symbol = unique.reindex(feature_ids).fillna(False)
    complete_all = log2.notna().all(axis=1)

    frames: list[pd.DataFrame] = []
    for name, group_a, group_b in contrasts:
        pair = meta.loc[meta["group"].isin([group_a, group_b])]
        sexes = sorted(pair["sex"].dropna().unique().tolist())
        if len(sexes) != 2 or pair["sex"].isna().any():
            raise ValueError(f"Contrast {name} requires exactly two observed sexes; found {sexes}.")
        effects: list[pd.Series] = []
        support: list[pd.Series] = []
        for sex in sexes:
            block_a = log2[_block_samples(meta, group_a, sex, block_size)]
            block_b = log2[_block_samples(meta, group_b, sex, block_size)]
            effects.append(block_a.mean(axis=1) - block_b.mean(axis=1))
            support.extend([block_a.notna().sum(axis=1), block_b.notna().sum(axis=1)])
        counts = pd.concat(support, axis=1)
        min_observed = counts.min(axis=1)
        available = min_observed.ge(int(min_observed_per_block))
        first, second = (effect.where(available) for effect in effects)
        mean_difference = (first + second) / 2.0
        # Two differences: SD = |d1 - d2| / sqrt(2), so SE = SD / sqrt(2).
        standard_error = (first - second).abs() / 2.0
        testable = available & standard_error.gt(0)
        t_value = (mean_difference / standard_error).where(testable)
        p_value = pd.Series(2.0 * stats.t.sf(t_value.abs(), BLOCK_DF), index=log2.index).where(testable)
        frame = pd.DataFrame(
            {
                "feature_id": feature_ids,
                "gene_name": gene.to_numpy(dtype=object),
                "contrast": name,
                "group_a": group_a,
                "group_b": group_b,
                "is_primary": name == primary_contrast,
                f"difference_{sexes[0]}": first.to_numpy(),
                f"difference_{sexes[1]}": second.to_numpy(),
                "mean_difference": mean_difference.to_numpy(),
                "same_direction": (available & (np.sign(first) * np.sign(second)).eq(1)).to_numpy(),
                "smaller_abs_difference": np.minimum(first.abs(), second.abs()).to_numpy(),
                "min_observed_per_block": min_observed.to_numpy(),
                "complete_blocks": min_observed.eq(int(block_size)).to_numpy(),
                "complete_all_columns": complete_all.to_numpy(),
                "gene_symbol_unique_in_release": unique_symbol.to_numpy(dtype=bool),
                "descriptive_unit": DESCRIPTIVE_UNIT,
                "method": CONTRAST_METHOD,
                "claim_class": "observed_association",
                "evidence_level": available.astype(int).to_numpy(),
                "n_used": counts.sum(axis=1).to_numpy(),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "available": available.to_numpy(),
                "estimable": False,
                "block_test_available": testable.to_numpy(),
                "block_test_assumption": BLOCK_TEST_ASSUMPTION,
                "block_se": standard_error.to_numpy(),
                "block_t": t_value.to_numpy(),
                "block_df": BLOCK_DF,
                "block_p_value": p_value.to_numpy(),
                "block_ci_low": (mean_difference - T_CRITICAL * standard_error).where(testable).to_numpy(),
                "block_ci_high": (mean_difference + T_CRITICAL * standard_error).where(testable).to_numpy(),
            }
        )
        frame["reason_code"] = np.where(
            frame["available"], PLASMA_REPLICATE_STRUCTURE_UNRESOLVED, INSUFFICIENT_GROUP_SAMPLE_SIZE
        )
        frame["reason"] = np.where(
            frame["available"],
            DESCRIPTIVE_REASON,
            f"Fewer than {int(min_observed_per_block)} observed values in at least one block.",
        )
        frame["missing_author_key"] = np.where(
            frame["available"], AUTHOR_KEY_PLASMA_RUN_MAP, AUTHOR_KEY_NOT_REQUIRED
        )
        frames.append(frame)
    return adjust_block_p_values(pd.concat(frames, ignore_index=True))


def adjust_block_p_values(table: pd.DataFrame, family: Iterable[bool] | None = None) -> pd.DataFrame:
    """Benjamini-Hochberg within contrast over testable rows of the given family."""
    out = table.reset_index(drop=True).copy()
    in_family = pd.Series(True, index=out.index) if family is None else pd.Series(list(family))
    if len(in_family) != len(out) or in_family.isna().any():
        raise ValueError("The multiplicity family must give one true or false value per row.")
    out["in_block_test_family"] = in_family.astype(bool).to_numpy()
    out["block_q_value"] = np.nan
    tested = out["in_block_test_family"] & out["block_test_available"]
    for _, rows in out.loc[tested].groupby("contrast", sort=False):
        out.loc[rows.index, "block_q_value"] = multipletests(rows["block_p_value"], method="fdr_bh")[1]
    return out


def attach_sample_level(block: pd.DataFrame, sample_level: pd.DataFrame) -> pd.DataFrame:
    """Put the sample-level sensitivity beside each row and share its test family."""
    keys = ["contrast", "feature_id"]
    sample = sample_level[[*keys, *SAMPLE_LEVEL_COLUMNS]].rename(columns=SAMPLE_LEVEL_COLUMNS)
    merged = block.merge(sample, on=keys, how="left", validate="one_to_one", indicator="_source")
    in_family = merged.pop("_source").eq("both")
    if int(in_family.sum()) != len(sample):
        raise ValueError("Some sample-level rows have no block-level row.")
    merged["sample_level_fdr_significant"] = _as_bool(merged["sample_level_fdr_significant"]).to_numpy()
    return adjust_block_p_values(merged, in_family)


def summarize_axis_by_block(
    scores: pd.DataFrame,
    *,
    score_col: str = "plasma_age_axis_score",
    treated: str = "GES",
    control: str = "V",
    young: str = "Y",
    block_size: int = BLOCK_SIZE,
) -> pd.DataFrame:
    """Describe shifts of already fitted plasma age-axis scores by sex, without a test."""
    missing = {score_col, "sample_id", "group", "sex"} - set(scores.columns)
    if missing:
        raise ValueError(f"Axis scores missing required columns: {sorted(missing)}")
    if scores["sample_id"].astype(str).str.strip().duplicated().any():
        raise ValueError("Axis score sample_id values must be unique.")
    frame = scores[[score_col, "group", "sex"]].reset_index(drop=True)
    frame[score_col] = pd.to_numeric(frame[score_col], errors="coerce")
    if not np.isfinite(frame[score_col].to_numpy(dtype=float)).all():
        raise ValueError("Axis scores must be finite.")
    frame["group"] = frame["group"].astype(str).str.strip()
    frame["sex"] = frame["sex"].astype("string").str.strip().str.upper()
    sexes = sorted(frame["sex"].dropna().unique().tolist())
    if len(sexes) != 2:
        raise ValueError(f"Axis summary requires exactly two observed sexes; found {sexes}.")
    rows = []
    for sex in sexes:
        means = {
            group: float(frame.loc[_block_samples(frame, group, sex, block_size), score_col].mean())
            for group in (treated, control, young)
        }
        rows.append(
            {
                "sex": sex,
                "treated_block_mean": means[treated],
                "control_block_mean": means[control],
                "young_block_mean": means[young],
                "treated_minus_control": means[treated] - means[control],
                "control_minus_young": means[control] - means[young],
                "n_used": 3 * int(block_size),
            }
        )
    out = pd.DataFrame(rows)
    out["descriptive_unit"] = DESCRIPTIVE_UNIT
    return _descriptive_fields(out, AXIS_METHOD, DESCRIPTIVE_REASON)


def _descriptive_fields(frame: pd.DataFrame, method: str, reason: str) -> pd.DataFrame:
    out = frame.copy()
    if "available" not in out.columns:
        out["available"] = True
    out["estimable"] = False
    described = out["available"]
    out["reason"] = np.where(
        described, reason, "Not computed: this matrix lacks the values that the metric compares."
    )
    out["reason_code"] = np.where(described, PLASMA_REPLICATE_STRUCTURE_UNRESOLVED, NO_ESTIMABLE_FEATURES)
    out["missing_author_key"] = np.where(described, AUTHOR_KEY_PLASMA_RUN_MAP, AUTHOR_KEY_NOT_REQUIRED)
    out["method"] = method
    out["ci_low"] = np.nan
    out["ci_high"] = np.nan
    out["evidence_level"] = described.astype(int)
    return out


def _shared_missingness(matrix: pd.DataFrame, group: pd.Series, sex: pd.Series) -> tuple[float, float]:
    """Mean Jaccard similarity of missing-value sets: same block, same group/other sex."""
    missing = matrix.isna()
    within, across = [], []
    for a, b in combinations(matrix.columns, 2):
        if group[a] != group[b]:
            continue
        union = int((missing[a] | missing[b]).sum())
        value = float((missing[a] & missing[b]).sum() / union) if union else np.nan
        (within if sex[a] == sex[b] else across).append(value)
    return tuple(
        float(np.nanmean(values)) if np.isfinite(values).any() else np.nan for values in (within, across)
    )


def describe_replicate_structure(
    released: pd.DataFrame,
    filtered: pd.DataFrame,
    plasma_meta: pd.DataFrame,
    *,
    block_size: int = BLOCK_SIZE,
) -> pd.DataFrame:
    """Describe how strongly columns of the same sex-by-group block resemble each other.

    The table establishes a pattern, not its cause: shared processing, pooling,
    repeated measurement and biology can all produce it.
    """
    log2, meta = _prepare(filtered, plasma_meta)
    group, sex = meta["group"], meta["sex"]
    groups, sexes = sorted(group.unique()), sorted(sex.dropna().unique())
    if len(sexes) != 2 or sex.isna().any():
        raise ValueError(f"The structure diagnostic requires exactly two observed sexes; found {sexes}.")
    blocks = [_block_samples(meta, g, s, block_size) for g in groups for s in sexes]
    order = [sample for block in blocks for sample in block]
    complete = log2.loc[log2.notna().all(axis=1), order]
    if len(complete) < 3:
        raise ValueError("Too few proteins with complete data for the structure diagnostic.")
    data = complete.to_numpy()
    grand = data.mean(axis=1, keepdims=True)

    centered = np.corrcoef((data - grand).T)
    within_r, across_r = [], []
    for i, j in combinations(range(len(order)), 2):
        a, b = order[i], order[j]
        if group[a] == group[b]:
            (within_r if sex[a] == sex[b] else across_r).append(centered[i, j])

    def level_means(labels: np.ndarray) -> np.ndarray:
        out = np.empty_like(data)
        for label in np.unique(labels):
            mask = labels == label
            out[:, mask] = data[:, mask].mean(axis=1, keepdims=True)
        return out

    by_group = level_means(group[order].to_numpy(dtype=str))
    by_sex = level_means(sex[order].to_numpy(dtype=str))
    by_block = level_means(np.repeat(np.arange(len(blocks)), block_size))
    total = ((data - grand) ** 2).sum(axis=1)
    varying = total > 0
    residual = data - by_block
    parts = {
        "group": by_group - grand,
        "sex": by_sex - grand,
        "group_by_sex": by_block - by_group - by_sex + grand,
        "within_block": residual,
    }

    n_complete = int(len(complete))
    rows: list[dict[str, object]] = [
        {"section": "column_correlation", "metric": "within_block_mean_r", "value": np.mean(within_r)},
        {"section": "column_correlation", "metric": "same_group_other_sex_mean_r", "value": np.mean(across_r)},
    ]
    rows += [
        {
            "section": "variance_share",
            "metric": f"{name}_median_share",
            "value": np.median((part[varying] ** 2).sum(axis=1) / total[varying]),
        }
        for name, part in parts.items()
    ]
    for row in rows:
        row.update(scope="proteins_with_complete_data", n_used=n_complete)

    for scope, matrix in (("all_released_rows", released), ("after_coverage_filter", filtered)):
        values = _shared_missingness(matrix.rename(columns=str)[order], group, sex)
        for metric, value in zip(("within_block_mean_jaccard", "same_group_other_sex_mean_jaccard"), values):
            rows.append(
                {"section": "shared_missingness", "metric": metric, "scope": scope, "value": value, "n_used": len(matrix)}
            )

    norm = np.sqrt((residual**2).sum(axis=1))
    usable = norm > 1e-12
    unit = residual[usable] / norm[usable, None]
    pair_r = unit @ unit.T
    position = {str(feature): i for i, feature in enumerate(complete.index[usable])}
    background = pair_r[np.triu_indices_from(pair_r, k=1)]
    marker_values = {
        f"{label}_r": float(pair_r[position[a], position[b]]) if a in position and b in position else np.nan
        for label, a, b in MARKER_PAIRS
    }
    if background.size:
        marker_values["all_pairs_median_r"] = float(np.median(background))
        marker_values["all_pairs_p95_r"] = float(np.percentile(background, 95))
    rows += [
        {
            "section": "within_block_protein_pairs",
            "metric": metric,
            "scope": "proteins_with_complete_data",
            "value": value,
            "n_used": n_complete,
        }
        for metric, value in marker_values.items()
    ]
    out = pd.DataFrame(rows)[["section", "metric", "scope", "value", "n_used"]]
    out["available"] = out["value"].notna()
    return _descriptive_fields(
        out, STRUCTURE_METHOD, "Describes the replicate structure; does not establish its cause."
    )
