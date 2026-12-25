"""Paired five-seed comparisons, rare-class routes and threshold counts."""
import numpy as np
import pandas as pd
from scipy.stats import t
from evaluation import LABELS, classification_metrics
from inputs import SEEDS


def paired(report, yt, out):
    normal = LABELS.index("Normal")
    routes = []
    seed_metrics = []
    for model, seed, pred in report:
        overall, per_class, confusion, _ = classification_metrics(yt, pred)
        metrics = {k: overall[k] for k in ("macro_f1", "accuracy", "weighted_f1")}
        metrics["alarm_fpr"] = overall["alarm_fpr"]
        for label in ("R2L", "U2R"):
            idx = LABELS.index(label)
            counts = confusion[idx]
            correct = int(counts[idx])
            missed = int(counts[normal])
            other = int(counts.sum()) - correct - missed
            routes.append(dict(model=model, seed=seed, true_class=label, correct=correct,
                               normal=missed, other_attack=other, support=int(counts.sum())))
            metrics[f"{label.lower()}_recall"] = per_class.loc[idx, "recall"]
            metrics[f"{label.lower()}_f1"] = per_class.loc[idx, "f1"]
        seed_metrics.append(dict(model=model, seed=seed, **metrics))
    seed_metrics = pd.DataFrame(seed_metrics)
    assert len(seed_metrics) == 25 and seed_metrics.groupby("model").seed.nunique().eq(5).all()
    seed_metrics.to_csv(out / "nsl_seed_metrics.csv", index=False)
    pd.DataFrame(routes).to_csv(out / "nsl_rare_routing.csv", index=False)
    transitions = []
    predictions = {(model, seed): pred for model, seed, pred in report}
    states = ("correct_family", "other_attack", "normal")
    for seed in SEEDS:
        for family in ("R2L", "U2R"):
            true_id = LABELS.index(family)
            mask = yt == true_id
            before, after = (predictions[(name, seed)][mask] for name in ("group_dro", "irm_dro"))
            before, after = (np.select((pred == true_id, pred == normal), (0, 2), default=1)
                             for pred in (before, after))
            matrix = np.bincount(3 * before + after, minlength=9).reshape(3, 3)
            for i, first in enumerate(states):
                for j, second in enumerate(states):
                    transitions.append(dict(seed=seed, true_class=family, group_dro=first,
                                            irm_dro=second, count=int(matrix[i, j])))
    pd.DataFrame(transitions).to_csv(out / "nsl_rare_transitions.csv", index=False)
    metrics = seed_metrics.columns.drop(["model", "seed"])
    values = seed_metrics.set_index(["model", "seed"])[metrics]
    comparisons = [
        ("penalty_fixed_weights", values.loc["irm_only"] - values.loc["uniform_softmax"]),
        ("penalty_adaptive_weights", values.loc["irm_dro"] - values.loc["group_dro"]),
        ("adaptive_without_penalty", values.loc["group_dro"] - values.loc["uniform_softmax"]),
        ("adaptive_with_penalty", values.loc["irm_dro"] - values.loc["irm_only"]),
    ]
    comparisons.append(("interaction", comparisons[1][1] - comparisons[0][1]))
    critical = t.ppf(0.975, 4)
    rows = []
    for name, values in comparisons:
        assert len(values) == 5 and np.isfinite(values).all().all()
        for metric in metrics:
            mean = values[metric].mean()
            sd = values[metric].std(ddof=1)
            half_width = critical * sd / np.sqrt(5)
            rows.append(dict(contrast=name, metric=metric, mean=mean, sd=sd,
                             ci_low=mean - half_width, ci_high=mean + half_width))
    pd.DataFrame(rows).to_csv(out / "nsl_paired_contrasts.csv", index=False)


def thresholds(truth, probabilities, model, seed):
    support = np.bincount(truth, minlength=2)
    # Evaluate the exact count for p(Attack) > threshold at each point of a fixed grid.
    grid = np.linspace(0, 1, 1001)
    thresholds = np.unique(np.r_[-1.0, grid, grid**4, 1 - grid**4, 0.5])
    at_argmax = np.searchsorted(thresholds, 0.5)
    if probabilities.shape != (len(truth), 2):
        raise ValueError("Expected two probability columns")
    count = np.zeros((2, len(thresholds) + 1), dtype=np.int64)
    for start in range(0, len(truth), 250_000):
        stop = start + 250_000
        prob = probabilities[start:stop]
        score = prob[:, 1]
        assert np.isfinite(score).all() and np.all((0 <= score) & (score <= 1))
        # Evaluate p(Attack) > p(Normal) exactly when floats straddle 0.5 by rounding.
        delta = prob[:, 1] - prob[:, 0]
        score = np.clip(0.5 + 0.5 * delta, 0, 1)
        score = np.where((score == 0.5) & (delta > 0), np.nextafter(0.5, 1), score)
        bins = np.searchsorted(thresholds, score, side="left")
        count += np.bincount(bins + truth[start:stop].astype(np.int64) * count.shape[1],
                             minlength=count.size).reshape(count.shape)
    np.testing.assert_array_equal(count.sum(axis=1), support)
    passing = np.cumsum(count[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return pd.DataFrame(dict(model=model, seed=seed, threshold=thresholds,
                             false_alarms=passing[0], detected_attacks=passing[1],
                             alarm_fpr=passing[0] / support[0], attack_recall=passing[1] / support[1]))
