"""Reproduce the classification experiments from byte-verified public CSV/text inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

import analysis
import inputs
import learner_native
import learner_streamed
import run_experiments as core
import risk_views
import shift
from metrics_native import save_evaluation
from risk_diagnostics import RiskRecorder

ROOT = Path(__file__).resolve().parent
SCHEMA = json.loads((ROOT / "schemas.json").read_text())
CHECKSUMS = json.loads((ROOT / "checksums.json").read_text())
MAIN = ["balanced_logistic", "group_dro", "irm_dro"]
ALL = MAIN + ["irm_only", "uniform_softmax"]


def check_file(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKSUMS[path.name]:
        raise ValueError(f"Input checksum differs for {path.name}")
    return path


def fit(dataset, name, seed, x, y, groups, names, labels, folder):
    folder.mkdir(parents=True, exist_ok=False)
    print(dataset, name, seed, x.shape, folder.name, flush=True)
    if name == "balanced_logistic":
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = core.train_logistic(x.astype(np.float64, copy=False) if dataset == "netflow" else x,
                                        y, seed=seed, solver="lbfgs", max_iter=5000, tol=1e-5)
        np.savez_compressed(folder / "model.npz", coef=model.coef_, intercept=model.intercept_,
                            classes=model.classes_, iterations=model.n_iter_)
        return model
    lam = 0.1 if name in ("irm_only", "irm_dro") else 0.
    adaptive = name in ("group_dro", "irm_dro")
    counts = np.bincount(y, minlength=len(labels)).astype(np.float32)
    cw = len(y) / (len(labels) * np.maximum(counts, 1.0))
    recorder = learner_streamed.StreamedRiskRecorder if dataset == "netflow" else RiskRecorder
    observer = recorder(folder, name, x, y, groups, cw, dict(enumerate(names)), lambda_irm=lam)
    module = {"nsl": core, "unsw": learner_native, "netflow": learner_streamed}[dataset]
    kwargs = {} if dataset == "nsl" else {"class_order": labels}
    model, history = module.group_dro(x, y, groups, seed=seed, lambda_irm=lam,
                                     update_group_weights=adaptive, observer=observer, **kwargs)
    observer.save()
    history.to_csv(folder / "history.csv", index=False)
    np.savez_compressed(folder / "model.npz", coef=model.coef_, classes=np.arange(len(labels)))
    return model


def evaluate_nsl(model, tx, y, ty, test, folder, view):
    z = risk_views.logits(model.coef_, getattr(model, "intercept_", None), tx)
    learn, record, prob, true = risk_views.losses(z, ty)
    pred = prob.argmax(1)
    counts = np.bincount(y, minlength=5).astype(np.float32)
    cw = len(y) / (5 * np.maximum(counts, 1.0))
    group = (test.protocol_type + "|" + test.flag).to_numpy()
    rows = risk_views.grouped(learn, record, true, cw, group, ty, pred)
    pd.DataFrame(rows).to_csv(folder / f"group_risk_{view}.csv", index=False)
    save_evaluation(folder, view, ty, pred, class_order=core.LABELS)
    return pred


def nsl(data, out, seeds, models, retention):
    for filename in ("KDDTrain+.txt", "KDDTest+.txt"):
        check_file(data / filename)
    train, test = inputs.read_official(data)
    report = []
    for seed in seeds:
        for ratio in retention:
            subset = inputs.select_minority(train, seed, ratio)
            x, tx, y, ty, numeric, pre = core.make_features(subset, test)
            x, tx = (a.toarray() if hasattr(a, "toarray") else a for a in (x, tx))
            groups, names = pd.factorize(subset.protocol_type + "|" + subset.flag)
            digest = shift.matrix_digest(tx)
            for name in models:
                if ratio != 1 and name not in MAIN:
                    continue
                folder = out / f"r{round(ratio * 100)}" / f"{name}_{seed}"
                model = fit("nsl", name, seed, x, y, groups, names, core.LABELS, folder)
                pred = evaluate_nsl(model, tx, y, ty, test, folder, "official_test")
                np.savez_compressed(folder / "predictions.npz", truth=ty, predictions=pred)
                if ratio == 1:
                    report.append((name, seed, pred))
                    if name in MAIN:
                        for delta in shift.DELTAS[1:]:
                            shifted = shift.apply_shift(tx, pre.get_feature_names_out(), numeric, delta,
                                                       expected_baseline_sha256=digest)
                            evaluate_nsl(model, shifted, y, ty, test, folder, f"shift_{round(100*delta)}")
    if len(report) == 25:
        analysis.paired(report, ty, out)


def unsw(data, out, seeds, models):
    schema = SCHEMA["unsw"]
    labels = schema["native_class_order"]
    train, test = (pd.read_csv(check_file(data / f"UNSW_NB15_{role}-set.csv"),
                               encoding="utf-8-sig", keep_default_na=False)
                   for role in ("training", "testing"))
    x, tx, _ = inputs.features(train, test, schema["numeric_fields"], schema["categorical_fields"])
    y, ty = (inputs.encode(f.attack_cat, labels) for f in (train, test))
    groups, names = pd.factorize(train.proto.where(train.proto.isin(["tcp", "udp"]), "other"))
    seen = pd.read_csv(ROOT / "data/unsw/seen_test_ids.csv")
    mask = ~test.id.isin(seen.id).to_numpy()
    assert x.shape == (175341, 194) and tx.shape == (82332, 194) and mask.sum() == 73791
    for seed in seeds:
        for name in models:
            folder = out / f"{name}_{seed}"
            model = fit("unsw", name, seed, x, y, groups, names, labels, folder)
            pred = model.predict(tx)
            save_evaluation(folder, "released_test", ty, pred, class_order=labels)
            save_evaluation(folder, "feature_not_seen_in_training", ty[mask], pred[mask], class_order=labels)


def netflow(data, out, seeds, models):
    design = SCHEMA["netflow"]
    labels = design["class_order"]
    source = inputs.reader(check_file(data / "NF-UNSW-NB15-v2.csv"), design)
    y, groups = inputs.truth(source), inputs.groups(source)
    assert np.bincount(y).tolist() == design["source_binary_support_expected"]
    pre = inputs.make_preprocessor(design)
    x = inputs.dense32(pre.fit_transform(inputs.canonical(source, design)))
    del source
    seen = set(inputs.hashes(x))
    target = check_file(data / "NF-CSE-CIC-IDS2018-v2.csv")
    n = design["target_rows_expected"]
    ty, mask = np.empty(n, dtype=np.uint8), np.empty(n, dtype=bool)
    # A single source fit and a disk-backed target matrix shared across all runs.
    tx = np.lib.format.open_memmap(out / "target.npy", mode="w+", dtype="<f4", shape=(n, x.shape[1]))
    step = 150_000
    i = 0
    for frame in inputs.reader(target, design, step):
        z = inputs.dense32(pre.transform(inputs.canonical(frame, design)))
        j = i + len(frame)
        tx[i:j], ty[i:j] = z, inputs.truth(frame)
        mask[i:j] = [h not in seen for h in inputs.hashes(z)]
        i = j
    tx.flush()
    del seen
    assert i == n and mask.sum() == 18875247
    assert np.bincount(ty).tolist() == design["target_binary_support_expected"]
    curves = []
    for seed in seeds:
        for name in models:
            folder = out / f"{name}_{seed}"
            model = fit("netflow", name, seed, x, y, groups, ["tcp", "udp", "other"], labels, folder)
            prob = np.empty((n, 2), dtype=np.float64)
            for i in range(0, n, step):
                prob[i:i+step] = model.predict_proba(tx[i:i+step])
            pred = prob.argmax(1)
            save_evaluation(folder, "full_target", ty, pred, class_order=labels)
            save_evaluation(folder, "input_not_seen_in_source", ty[mask], pred[mask], class_order=labels)
            curves.append(analysis.thresholds(ty, prob, name, seed))
    pd.concat(curves, ignore_index=True).to_csv(out / "netflow_threshold_grid.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["nsl", "unsw", "netflow"])
    parser.add_argument("--data", type=Path, help="Directory containing the two source files")
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    parser.add_argument("--seed", type=int, choices=inputs.SEEDS)
    parser.add_argument("--model", choices=ALL)
    parser.add_argument("--retention", type=float, choices=inputs.RATIOS)
    args = parser.parse_args()
    if args.dataset != "nsl" and (args.retention is not None or args.model in ALL[3:]):
        parser.error("Retention and the fixed-weight ablations apply to NSL-KDD only")
    if args.retention not in (None, 1.) and args.model in ALL[3:]:
        parser.error("Fixed-weight ablations use the full training set")
    data = args.data or ROOT / "data" / args.dataset
    seeds = [args.seed] if args.seed is not None else inputs.SEEDS
    models = [args.model] if args.model else (ALL if args.dataset == "nsl" else MAIN)
    args.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=2):
        if args.dataset == "nsl":
            nsl(data, args.out, seeds, models, [args.retention] if args.retention else inputs.RATIOS)
        else:
            {"unsw": unsw, "netflow": netflow}[args.dataset](data, args.out, seeds, models)


if __name__ == "__main__":
    main()
