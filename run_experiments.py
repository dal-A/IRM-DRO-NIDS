"""NSL-KDD taxonomy, train-only feature transform and linear classifiers."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "data" / "nsl"
DEFAULT_SEED = 42
LOSS_BOUND = 5.0

COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

DOS = {"back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
       "udpstorm", "processtable", "worm", "mailbomb"}
PROBE = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}
R2L = {"guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
       "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
       "httptunnel", "sendmail", "named"}
U2R = {"buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm", "ps"}
LABELS = ["DoS", "Normal", "Probe", "R2L", "U2R"]


def map_label(label: str) -> str:
    base = label.strip().removesuffix(".")
    if base == "normal":
        return "Normal"
    if base in DOS:
        return "DoS"
    if base in PROBE:
        return "Probe"
    if base in R2L:
        return "R2L"
    if base in U2R:
        return "U2R"
    raise ValueError(f"Unmapped attack label: {label!r}")


def make_features(train: pd.DataFrame, test: pd.DataFrame):
    feature_cols = [c for c in COLS if c not in {"label", "difficulty"}]
    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    pre = ColumnTransformer(
        [("num", StandardScaler(), num_cols),
         ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="drop",
    )
    x_train = pre.fit_transform(train[feature_cols]).astype(np.float32)
    x_test = pre.transform(test[feature_cols]).astype(np.float32)
    y_train = pd.Categorical(train["target"], categories=LABELS).codes
    y_test = pd.Categorical(test["target"], categories=LABELS).codes
    return x_train, x_test, y_train, y_test, num_cols, pre


def metrics(y_true: np.ndarray, pred: np.ndarray) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, pred, labels=np.arange(len(LABELS)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "r2l_recall": float(r[LABELS.index("R2L")]),
        "u2r_recall": float(r[LABELS.index("U2R")]),
    }


def train_logistic(x_train, y_train, class_weight="balanced", seed=DEFAULT_SEED, *,
                   solver="saga", max_iter=5000, tol=1e-4):
    model = LogisticRegression(
        max_iter=max_iter, solver=solver, tol=tol, multi_class="multinomial",
        class_weight=class_weight, random_state=seed, n_jobs=-1,
    )
    if solver == "lbfgs":
        # One multinomial task; avoid Windows non-ASCII joblib process temp paths.
        from joblib import parallel_backend
        with parallel_backend("threading"):
            model.fit(x_train, y_train)
    else:
        model.fit(x_train, y_train)
    return model


class SoftmaxModel:
    """Small NumPy linear softmax model with a prediction API."""

    def __init__(self, n_features: int, n_classes: int, seed=DEFAULT_SEED):
        rng = np.random.default_rng(seed)
        self.coef_ = rng.normal(0.0, 0.01, size=(n_classes, n_features + 1))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        augmented = np.concatenate([x, np.ones((len(x), 1))], axis=1)
        logits = augmented @ self.coef_.T
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


def group_dro(x_train, y_train, groups, epochs=8, eta=0.7,
              lambda_irm=0.0, inner_steps=20, observer=None, seed=DEFAULT_SEED, *,
              update_group_weights=True):
    """Train Softmax with optional IRM and multiplicative group-weight updates.

    IRM-only uses lambda_irm=0.1 and update_group_weights=False: q remains
    exactly 1/E before and after each round. Defaults retain Group-DRO's
    existing updates. IRM differentiates Omega (sum over parameter coordinates,
    averaged over groups), not the local coordinate-mean diagnostic below.
    The learner uses raw-CE gradients; the adversary uses floored record risks.
    """
    unique = np.unique(groups)
    weights = np.ones(len(unique), dtype=np.float64) / len(unique)
    class_counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    class_weights = len(y_train) / (len(LABELS) * np.maximum(class_counts, 1.0))
    model = SoftmaxModel(x_train.shape[1], len(LABELS), seed=seed)
    history = []
    first_moment = np.zeros_like(model.coef_)
    second_moment = np.zeros_like(model.coef_)
    adam_step = 0
    for epoch in range(epochs):
        if not update_group_weights:
            weights.fill(1.0 / len(unique))
        for _ in range(inner_steps):
            group_loss, group_gradients = _group_statistics(
                model.coef_, x_train, y_train, groups, unique, class_weights
            )
            mean_gradient = group_gradients.mean(axis=0)
            deviations = group_gradients - mean_gradient
            irm_penalty = np.mean(deviations ** 2)
            penalty_gradient = np.zeros_like(model.coef_)
            if lambda_irm:
                for group_index, group in enumerate(unique):
                    mask = groups == group
                    augmented = np.concatenate(
                        [x_train[mask], np.ones((mask.sum(), 1))], axis=1
                    )
                    logits = augmented @ model.coef_.T
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    direction = deviations[group_index]
                    delta_logits = augmented @ direction.T
                    projected = (probabilities * delta_logits).sum(axis=1, keepdims=True)
                    hessian_vector = probabilities * (delta_logits - projected)
                    sample_weights = class_weights[y_train[mask]]
                    hessian_vector *= (sample_weights / sample_weights.sum())[:, None]
                    penalty_gradient += hessian_vector.T @ augmented
                penalty_gradient *= 2.0 / len(unique)
            gradient = np.tensordot(weights, group_gradients, axes=(0, 0))
            gradient += lambda_irm * penalty_gradient
            gradient += 2e-4 * model.coef_ / model.coef_.size
            adam_step += 1
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
            first_hat = first_moment / (1.0 - 0.9 ** adam_step)
            second_hat = second_moment / (1.0 - 0.999 ** adam_step)
            model.coef_ -= 0.03 * first_hat / (np.sqrt(second_hat) + 1e-8)
        group_loss, _ = _group_statistics(
            model.coef_, x_train, y_train, groups, unique, class_weights
        )
        observer_weights_before = weights.copy() if observer is not None else None
        bounded_loss = np.clip(group_loss / LOSS_BOUND, 0.0, 1.0)
        if update_group_weights:
            weights *= np.exp(eta * (bounded_loss - bounded_loss.mean()))
            weights /= weights.sum()
        else:
            weights.fill(1.0 / len(unique))
        history.append({"epoch": epoch + 1, "worst_group_loss": float(group_loss.max()),
                        "mean_loss": float(group_loss.mean()),
                        **{f"group_weight_{int(g)}": float(w) for g, w in zip(unique, weights)}})
        if observer is not None:
            from risk_diagnostics import emit_snapshot
            emit_snapshot(observer, epoch + 1, model.coef_, unique,
                          observer_weights_before, weights)
    return model, pd.DataFrame(history)


def _group_statistics(coef, x_train, y_train, groups, unique, class_weights):
    """Return probability-floored record risks and raw-CE gradients.

    These are different risk conventions when the probability floor is active.
    See risk_diagnostics.py for the corresponding learning-risk values.
    """
    augmented = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    logits = augmented @ coef.T
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    losses = -np.log(np.clip(probabilities[np.arange(len(y_train)), y_train], 1e-8, 1.0))
    group_losses = []
    group_gradients = []
    for group in unique:
        mask = groups == group
        sample_weights = class_weights[y_train[mask]]
        normalizer = sample_weights.sum()
        delta = probabilities[mask].copy()
        delta[np.arange(mask.sum()), y_train[mask]] -= 1.0
        delta *= (sample_weights / normalizer)[:, None]
        group_losses.append(float(np.sum(sample_weights * losses[mask]) / normalizer))
        group_gradients.append(delta.T @ augmented[mask])
    return np.asarray(group_losses), np.asarray(group_gradients)
