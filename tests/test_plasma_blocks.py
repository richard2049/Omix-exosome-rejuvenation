"""Tests for the plasma block description and its conditional sensitivity analyses."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.plasma_block_evidence import rank_example_proteins
from src.plasma_blocks import (
    adjust_block_p_values,
    attach_sample_level,
    compute_block_contrasts,
    describe_replicate_structure,
    summarize_axis_by_block,
)
from src.reason_codes import (
    AUTHOR_KEY_NOT_REQUIRED,
    AUTHOR_KEY_PLASMA_RUN_MAP,
    INSUFFICIENT_GROUP_SAMPLE_SIZE,
    PLASMA_REPLICATE_STRUCTURE_UNRESOLVED,
)
from src.rejuvenation import compute_plasma_protein_contrasts
from src.run_pipeline import _save_plasma_block_table

GROUPS = ["Y", "V", "WT", "GES"]
PRIMARY = [("GES_vs_V", "GES", "V")]


def _meta() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"sample_id": f"{sex}{group}_{i}", "group": group, "sex": sex}
            for group in GROUPS
            for sex in "FM"
            for i in range(1, 5)
        ]
    )


def _blocks(n: int, seed: int, *, block_sd: float = 0.5, within_sd: float = 0.05, shared_sd: float = 0.0) -> pd.DataFrame:
    """No treatment effect; ``shared_sd`` adds a technical shift common to both sexes of a group."""
    rng = np.random.default_rng(seed)
    shared = np.repeat(rng.normal(0.0, shared_sd, size=(n, 4)), 2, axis=1)
    level = shared + rng.normal(0.0, block_sd, size=(n, 8))
    log2 = np.repeat(level, 4, axis=1) + rng.normal(0.0, within_sd, size=(n, 32))
    return pd.DataFrame(2.0**log2, index=[f"P{i:05d}" for i in range(n)], columns=_meta()["sample_id"])


def test_descriptive_differences_and_conditional_test_match_hand_calculation():
    meta = _meta()
    log2 = pd.Series(0.0, index=meta["sample_id"])
    log2[[f"FGES_{i}" for i in range(1, 5)]] = [1.0, 1.2, 0.8, 1.0]
    log2[[f"MGES_{i}" for i in range(1, 5)]] = [0.5, 0.7, 0.6, 0.6]
    log2[[f"MV_{i}" for i in range(1, 5)]] = [0.2, 0.2, 0.1, 0.3]
    expr = pd.DataFrame([2.0 ** log2.to_numpy()], index=["P1"], columns=meta["sample_id"])
    row = compute_block_contrasts(expr, meta, contrasts=PRIMARY).iloc[0]

    assert row["difference_F"] == pytest.approx(1.0)
    assert row["difference_M"] == pytest.approx(0.4)
    assert row["mean_difference"] == pytest.approx(0.7)
    assert bool(row["same_direction"])
    assert row["block_se"] == pytest.approx(0.3)
    assert row["block_p_value"] == pytest.approx(2 * stats.t.sf(0.7 / 0.3, 1))
    assert bool(row["available"]) and bool(row["block_test_available"])
    assert not bool(row["estimable"])
    assert row["reason_code"] == PLASMA_REPLICATE_STRUCTURE_UNRESOLVED
    assert row["missing_author_key"] == AUTHOR_KEY_PLASMA_RUN_MAP


def test_mean_difference_matches_the_sample_level_effect_on_complete_data():
    expr, meta = _blocks(40, seed=3), _meta()
    block = compute_block_contrasts(expr, meta).set_index(["contrast", "feature_id"])
    sample = compute_plasma_protein_contrasts(expr, meta, n_bootstrap=0).set_index(["contrast", "feature_id"])
    joined = block.join(sample[["log2_fold_change"]], how="inner")
    assert len(joined) == 120
    np.testing.assert_allclose(joined["mean_difference"], joined["log2_fold_change"], atol=1e-10)


def test_repeated_columns_inflate_the_sample_level_test():
    expr, meta = _blocks(2000, seed=11), _meta()
    sample = compute_plasma_protein_contrasts(expr, meta, contrasts=PRIMARY, n_bootstrap=0)
    block = compute_block_contrasts(expr, meta, contrasts=PRIMARY)
    assert (sample["p_value"] < 0.05).mean() > 0.5
    assert 0.03 < (block["block_p_value"] < 0.05).mean() < 0.07


def test_shift_shared_by_both_sexes_inflates_the_block_test():
    """The block test is conditional: it fails when a group's blocks share a technical shift."""
    expr, meta = _blocks(5000, seed=13, shared_sd=1.0), _meta()
    block = compute_block_contrasts(expr, meta, contrasts=PRIMARY)
    assert (block["block_p_value"] < 0.05).mean() > 0.10


def test_young_values_do_not_change_old_group_contrasts():
    expr, meta = _blocks(25, seed=5), _meta()
    changed = expr.copy()
    young = meta.loc[meta["group"].eq("Y"), "sample_id"]
    changed.loc[:, young] = changed.loc[:, young] * 7.0
    pd.testing.assert_frame_equal(compute_block_contrasts(expr, meta), compute_block_contrasts(changed, meta))


def test_blocks_come_from_metadata_not_from_column_order():
    expr, meta = _blocks(25, seed=8), _meta()
    pd.testing.assert_frame_equal(
        compute_block_contrasts(expr, meta),
        compute_block_contrasts(expr.sample(frac=1, axis=1, random_state=1), meta.sample(frac=1, random_state=2)),
    )


def test_sparse_block_is_unavailable_and_not_imputed():
    expr, meta = _blocks(3, seed=2), _meta()
    expr.loc["P00000", ["FGES_1", "FGES_2", "FGES_3"]] = np.nan
    result = compute_block_contrasts(expr, meta).set_index(["contrast", "feature_id"])
    sparse = result.loc[("GES_vs_V", "P00000")]
    assert not bool(sparse["available"]) and not bool(sparse["block_test_available"])
    assert sparse["reason_code"] == INSUFFICIENT_GROUP_SAMPLE_SIZE
    assert sparse["missing_author_key"] == AUTHOR_KEY_NOT_REQUIRED
    assert sparse["evidence_level"] == 0
    assert sparse[["difference_F", "difference_M", "mean_difference", "block_p_value", "block_q_value"]].isna().all()
    assert bool(result.loc[("WT_vs_V", "P00000"), "available"])


def test_family_restricts_the_multiplicity_correction():
    expr, meta = _blocks(30, seed=4), _meta()
    table = compute_block_contrasts(expr, meta, contrasts=PRIMARY)
    family = [i < 10 for i in range(30)]
    adjusted = adjust_block_p_values(table, family)
    assert adjusted.loc[10:, "block_q_value"].isna().all()
    p = np.sort(adjusted.loc[:9, "block_p_value"].to_numpy())
    expected_min = np.min(p * 10 / np.arange(1, 11))
    assert adjusted.loc[:9, "block_q_value"].min() == pytest.approx(expected_min)


@pytest.mark.parametrize("value, message", [(np.inf, "infinite"), (0.0, "strictly positive"), ("n/a", "non-numeric")])
def test_invalid_abundances_stop_the_analysis(value, message):
    expr = _blocks(3, seed=6).astype(object)
    expr.iloc[0, 0] = value
    with pytest.raises(ValueError, match=message):
        compute_block_contrasts(expr, _meta())


def test_sample_identity_problems_stop_the_analysis():
    expr, meta = _blocks(3, seed=7), _meta()
    with pytest.raises(ValueError, match="one to one"):
        compute_block_contrasts(expr.drop(columns="FGES_4"), meta)
    with pytest.raises(ValueError, match="expected 4"):
        compute_block_contrasts(expr.drop(columns="FGES_4"), meta[meta["sample_id"].ne("FGES_4")])
    with pytest.raises(ValueError, match="column names must be unique"):
        compute_block_contrasts(pd.concat([expr, expr[["FY_1"]]], axis=1), meta)


def _axis_scores() -> pd.DataFrame:
    level = {("Y", "F"): -2.0, ("Y", "M"): -1.0, ("V", "F"): 1.0, ("V", "M"): 0.0,
             ("GES", "F"): -0.5, ("GES", "M"): -1.0, ("WT", "F"): 0.3, ("WT", "M"): 0.2}
    meta = _meta()
    meta["plasma_age_axis_score"] = [level[(g, s)] for g, s in zip(meta["group"], meta["sex"])]
    return meta


def test_axis_summary_reports_shifts_by_sex_without_a_test():
    summary = summarize_axis_by_block(_axis_scores()).set_index("sex")
    assert summary["treated_minus_control"].to_dict() == pytest.approx({"F": -1.5, "M": -1.0})
    assert summary["control_minus_young"].to_dict() == pytest.approx({"F": 3.0, "M": 1.0})
    assert not summary["estimable"].any()
    assert not [c for c in summary.columns if "p_value" in c or "permutation" in c]


def test_axis_summary_rejects_duplicate_samples_and_nonfinite_scores():
    scores = _axis_scores()
    duplicated = scores.copy()
    duplicated.loc[1, "sample_id"] = duplicated.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="unique"):
        summarize_axis_by_block(duplicated)
    scores.loc[0, "plasma_age_axis_score"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize_axis_by_block(scores)


def test_sample_level_rows_define_the_shared_test_family():
    expr, meta = _blocks(20, seed=9), _meta()
    block = compute_block_contrasts(expr, meta)
    sample = compute_plasma_protein_contrasts(expr, meta, n_bootstrap=0)
    kept = sample[sample["feature_id"].ne("P00003")]
    joined = attach_sample_level(block, kept)
    outside = joined["feature_id"].eq("P00003")
    assert joined.loc[outside, ["block_q_value", "sample_level_q_value"]].isna().all().all()
    assert joined.loc[~outside, "block_q_value"].notna().all()
    with pytest.raises(ValueError, match="no block-level row"):
        attach_sample_level(block[block["feature_id"].ne("P00004")], kept)


def test_structure_diagnostic_separates_blocks_from_independent_columns():
    def value(expr: pd.DataFrame, metric: str) -> float:
        return describe_replicate_structure(expr, expr, _meta()).set_index("metric").loc[metric, "value"]

    blocked = _blocks(400, seed=21)
    independent = _blocks(400, seed=22, block_sd=0.0, within_sd=0.5)
    assert value(blocked, "within_block_mean_r") > 0.8
    assert abs(value(independent, "within_block_mean_r")) < 0.1
    # Balanced design under independence: 24 of 31 degrees of freedom lie within blocks.
    assert value(independent, "within_block_median_share") == pytest.approx(24 / 31, abs=0.03)
    assert value(blocked, "within_block_median_share") < 0.05


def test_shared_missingness_compares_the_same_block_with_the_other_sex():
    expr = _blocks(10, seed=23)
    expr.loc["P00000", [f"FGES_{i}" for i in range(1, 5)]] = np.nan
    expr.loc["P00001", "MGES_1"] = np.nan
    table = describe_replicate_structure(expr, expr, _meta())
    observed = table[table["scope"].eq("all_released_rows")].set_index("metric")["value"]
    # Six identical FGES pairs (1) and three MGES pairs sharing nothing (0).
    assert observed["within_block_mean_jaccard"] == pytest.approx(6 / 9)
    assert observed["same_group_other_sex_mean_jaccard"] == 0.0
    marker = table.set_index("metric").loc["HBA~HBB_r"]
    assert not marker["available"]
    assert marker["evidence_level"] == 0 and marker["missing_author_key"] == AUTHOR_KEY_NOT_REQUIRED


def test_example_rule_filters_and_ranks_by_the_smaller_sex_difference():
    meta = _meta()
    shifts = {"big_one_sex": (3.0, 0.2), "both": (1.0, 1.2), "opposite": (2.0, -2.0), "marker": (2.0, 2.0),
              "duplicated": (2.0, 2.0), "incomplete": (2.0, 2.0)}
    expr = pd.DataFrame(1.0, index=list(shifts), columns=meta["sample_id"])
    for name, (female, male) in shifts.items():
        expr.loc[name, [f"FGES_{i}" for i in range(1, 5)]] = 2.0**female
        expr.loc[name, [f"MGES_{i}" for i in range(1, 5)]] = 2.0**male
    expr.loc["incomplete", "FY_1"] = np.nan
    genes = {"big_one_sex": "AAA", "both": "BBB", "opposite": "CCC", "marker": "KRT1", "duplicated": "DUP",
             "incomplete": "EEE", "not_in_filtered_matrix": "DUP"}
    annotations = pd.DataFrame({"feature_id": list(genes), "gene_name": list(genes.values())})
    ranked = rank_example_proteins(compute_block_contrasts(expr, meta, feature_annotations=annotations))
    assert ranked["feature_id"].tolist() == ["both", "big_one_sex"]


def test_unexpected_block_layout_is_written_as_a_structured_stub(tmp_path):
    expr, meta = _blocks(3, seed=24), _meta()
    path = tmp_path / "plasma_block_contrasts.csv"
    _save_plasma_block_table(path, "m", lambda: compute_block_contrasts(expr.drop(columns="FGES_4"), meta))
    row = pd.read_csv(path).iloc[0]
    assert not row["available"] and not row["estimable"]
    assert row["reason_code"] == "SCHEMA_REQUIREMENT_MISSING"
    assert "one to one" in row["reason"]
