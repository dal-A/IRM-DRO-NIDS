"""Recompute fixed-split summaries and check the reported transitions and thresholds."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from inputs import SEEDS

RESULTS = Path(__file__).resolve().parent / "results"


def table(name):
    return pd.read_csv(RESULTS / (name + ".csv"), float_precision="round_trip")


def intervals(source, targets, keys):
    values = table(source)
    actual = pd.concat([table(name) for name in targets], ignore_index=True)
    assert set(values.seed) == set(SEEDS)
    assert not values.duplicated(keys + ["seed"]).any()
    stats = values.groupby(keys, dropna=False).value.agg(["size", "count", "mean", "std"]).reset_index()
    assert stats["size"].eq(5).all()
    stats.loc[stats["count"] != 5, ["mean", "std"]] = np.nan
    half = t.ppf(.975, 4) * stats["std"] / np.sqrt(5)
    stats["lo"], stats["hi"] = stats["mean"] - half, stats["mean"] + half
    merged = actual.merge(stats, on=keys, validate="one_to_one", suffixes=("", "_recomputed"))
    assert len(merged) == len(actual) == len(stats)
    for a, b in [("mean", "mean_recomputed"), ("sd", "std"), ("ci_low", "lo"), ("ci_high", "hi")]:
        np.testing.assert_allclose(merged[a], merged[b], rtol=0, atol=2e-11, equal_nan=True)
    return len(merged)


def transitions():
    data = table("nsl_rare_transitions")
    routes = table("nsl_rare_routing")
    assert len(data) == 90 and len(routes) == 50
    for key in ("group_dro", "irm_dro"):
        observed = data.groupby(["seed", "true_class", key])["count"].sum().unstack()
        expected = routes[routes.model == key].set_index(["seed", "true_class"]).sort_index()
        np.testing.assert_array_equal(observed[["correct_family", "other_attack", "normal"]],
                                      expected[["correct", "other_attack", "normal"]])
        np.testing.assert_array_equal(observed.sum(axis=1), expected.support)


def threshold_check():
    grid = pd.read_csv(RESULTS / "netflow_threshold_grid.csv.gz", float_precision="round_trip")
    raw = table("S31_per_seed_metrics").query("view == 'full_target'")
    keys = ["model", "seed"]
    mid = grid[grid.threshold == .5].set_index(keys).sort_index()
    assert len(mid) == 15
    for _, g in grid.groupby(keys):
        assert g.threshold.is_monotonic_increasing and g.threshold.is_unique
        assert g.detected_attacks.is_monotonic_decreasing and g.false_alarms.is_monotonic_decreasing
    for col, rule in [("alarm_fpr", "metric == 'alarm_fpr'"),
                      ("attack_recall", "metric == 'recall' and class_label == 'Attack'")]:
        ref = raw.query(rule).set_index(keys).sort_index()
        assert ref.index.equals(mid.index)
        np.testing.assert_allclose(mid[col], ref.value, atol=1e-14, rtol=0)


def main():
    nsl = ["model", "scope", "class_label", "metric"]
    external = ["model", "view", "unit", "class_label", "metric"]
    n = intervals("A_per_seed_metrics", ["main_results", "per_class"], nsl)
    n += intervals("C_per_seed_metrics", ["retention_results"], nsl + ["minority_retention"])
    n += intervals("D_per_seed_metrics", ["numeric_shift"], nsl + ["numeric_shift"])
    n += intervals("S30_per_seed_metrics", ["unsw_native", "unsw_native_classes"], external)
    n += intervals("S31_per_seed_metrics", ["netflow_transfer", "netflow_transfer_classes"], external)
    transitions()
    threshold_check()
    print(f"Verified {n} five-seed summaries, rare-class transitions and 15 threshold curves.")


if __name__ == "__main__":
    main()
