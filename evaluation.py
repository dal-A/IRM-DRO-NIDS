"""Fixed five-class evaluation with explicit undefined rates (S13--S14)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

LABELS = ["DoS", "Normal", "Probe", "R2L", "U2R"]
PROTOCOL = {
    "version": "S13-S16-v1", "class_order": LABELS,
    "confusion_matrix": "rows=true, columns=predicted; raw integer counts",
    "precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
    "f1": "2*TP/(2*TP+FP+FN)", "class_fpr": "FP/(FP+TN), one versus rest",
    "alarm_fpr": "Normal predicted as any attack / total Normal = FN_Normal/support_Normal",
    "undefined": "zero denominator => unavailable; JSON null, CSV NA; numerator/denominator retained",
    "macro": "arithmetic mean of defined class rates; number of defined classes recorded separately",
    "weighted_f1": "support-weighted F1; undefined zero-support classes carry zero weight",
    "row_normalization": "divide by true-class support; zero-support row is unavailable, never a row of zeros",
    "seed_statistics": {"seeds": [42, 21, 87, 123, 2026], "n": 5,
        "sd": "sample SD, ddof=1", "confidence": 0.95,
        "interval": "mean +/- t.ppf(0.975,4)*SD/sqrt(5); no endpoint clipping",
        "undefined_seed_metric": "retain all five seed rows; mean/SD/CI unavailable if any seed metric is undefined",
        "interpretation": "describes run randomness on the fixed split; not population/environment generalization or a significance test"}}


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _ids(values):
    a = np.asarray(values)
    if a.ndim == 1 and not a.size:
        return a.astype(np.int64)
    if a.ndim != 1 or a.dtype.kind not in "iu" or (a < 0).any() or (a >= len(LABELS)).any():
        raise ValueError("Labels must be one-dimensional integer IDs in the fixed five-class order")
    return a


def classification_metrics(y_true, predicted):
    y, pred = _ids(y_true), _ids(predicted)
    if len(y) != len(pred):
        raise ValueError("Truth and prediction lengths differ")
    cm = np.zeros((5, 5), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    total = int(cm.sum())
    rows = []
    for i, label in enumerate(LABELS):
        tp = int(cm[i, i]); support = int(cm[i].sum()); predicted_support = int(cm[:, i].sum())
        fn, fp = support - tp, predicted_support - tp
        tn = total - tp - fn - fp
        row = {"class_id": i, "class_label": label, "support": support,
               "predicted_support": predicted_support, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        for name, num, den in [("precision", tp, tp+fp), ("recall", tp, tp+fn),
                               ("f1", 2*tp, 2*tp+fp+fn), ("fpr", fp, fp+tn)]:
            row.update({name: rate(num, den), name+"_numerator": num,
                        name+"_denominator": den, name+"_available": den > 0})
        rows.append(row)
    overall = {"evaluated_rows": total, "accuracy": rate(int(cm.trace()), total),
               "accuracy_numerator": int(cm.trace()), "accuracy_denominator": total,
               "accuracy_available": total > 0}
    for field in ["precision", "recall", "f1"]:
        defined = [r[field] for r in rows if r[field] is not None]
        overall["macro_"+field] = float(np.mean(defined)) if defined else None
        overall["macro_"+field+"_defined_classes"] = len(defined)
    overall["weighted_f1"] = rate(sum((r["f1"] or 0)*r["support"] for r in rows), total)
    normal = rows[LABELS.index("Normal")]
    overall.update({"r2l_recall": rows[3]["recall"], "u2r_recall": rows[4]["recall"],
                    "alarm_fpr": rate(normal["fn"], normal["support"]),
                    "alarm_fpr_numerator": normal["fn"], "alarm_fpr_denominator": normal["support"],
                    "alarm_fpr_available": normal["support"] > 0})
    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True),
                           out=np.full((5, 5), np.nan), where=cm.sum(axis=1, keepdims=True) > 0)
    return overall, pd.DataFrame(rows), cm, normalized


def save_evaluation(folder, scenario, truth, predicted):
    folder = Path(folder)
    overall, classes, raw, normalized = classification_metrics(truth, predicted)
    classes.to_csv(folder / f"per_class_{scenario}.csv", index=False, na_rep="NA")
    pd.DataFrame(raw, index=LABELS, columns=LABELS).rename_axis("true_class").to_csv(
        folder / f"confusion_counts_{scenario}.csv")
    pd.DataFrame(normalized, index=LABELS, columns=LABELS).rename_axis("true_class").to_csv(
        folder / f"confusion_row_normalized_{scenario}.csv", na_rep="NA")
    (folder / f"overall_{scenario}.json").write_text(json.dumps(overall, indent=2, allow_nan=False), encoding="utf-8")
    return overall
