"""S30 explicit class-order adapter; original NSL modules remain unchanged."""
import numpy as np
import pandas as pd
import run_experiments as core
SoftmaxModel=core.SoftmaxModel
_group_statistics=core._group_statistics
DEFAULT_SEED=core.DEFAULT_SEED
LOSS_BOUND=core.LOSS_BOUND

def group_dro(x_train, y_train, groups, epochs=8, eta=0.7, lambda_irm=0.0, inner_steps=20, observer=None, seed=DEFAULT_SEED, *, update_group_weights=True, class_order):
    """Train Softmax with optional IRM and multiplicative group-weight updates.

    IRM-only uses lambda_irm=0.1 and update_group_weights=False: q remains
    exactly 1/E before and after each round. Defaults retain Group-DRO's
    existing updates. IRM differentiates Omega (sum over parameter coordinates,
    averaged over groups), not the local coordinate-mean diagnostic below.
    The learner uses raw-CE gradients; the adversary uses floored record risks.
    """
    unique = np.unique(groups)
    weights = np.ones(len(unique), dtype=np.float64) / len(unique)
    class_counts = np.bincount(y_train, minlength=len(class_order)).astype(np.float32)
    class_weights = len(y_train) / (len(class_order) * np.maximum(class_counts, 1.0))
    model = SoftmaxModel(x_train.shape[1], len(class_order), seed=seed)
    history = []
    first_moment = np.zeros_like(model.coef_)
    second_moment = np.zeros_like(model.coef_)
    adam_step = 0
    for epoch in range(epochs):
        if not update_group_weights:
            weights.fill(1.0 / len(unique))
        for _ in range(inner_steps):
            group_loss, group_gradients = _group_statistics(model.coef_, x_train, y_train, groups, unique, class_weights)
            mean_gradient = group_gradients.mean(axis=0)
            deviations = group_gradients - mean_gradient
            irm_penalty = np.mean(deviations ** 2)
            penalty_gradient = np.zeros_like(model.coef_)
            if lambda_irm:
                for group_index, group in enumerate(unique):
                    mask = groups == group
                    augmented = np.concatenate([x_train[mask], np.ones((mask.sum(), 1))], axis=1)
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
            gradient += 0.0002 * model.coef_ / model.coef_.size
            adam_step += 1
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
            first_hat = first_moment / (1.0 - 0.9 ** adam_step)
            second_hat = second_moment / (1.0 - 0.999 ** adam_step)
            model.coef_ -= 0.03 * first_hat / (np.sqrt(second_hat) + 1e-08)
        group_loss, _ = _group_statistics(model.coef_, x_train, y_train, groups, unique, class_weights)
        observer_weights_before = weights.copy() if observer is not None else None
        bounded_loss = np.clip(group_loss / LOSS_BOUND, 0.0, 1.0)
        if update_group_weights:
            weights *= np.exp(eta * (bounded_loss - bounded_loss.mean()))
            weights /= weights.sum()
        else:
            weights.fill(1.0 / len(unique))
        history.append({'epoch': epoch + 1, 'worst_group_loss': float(group_loss.max()), 'mean_loss': float(group_loss.mean()), **{f'group_weight_{int(g)}': float(w) for g, w in zip(unique, weights)}})
        if observer is not None:
            from risk_diagnostics import emit_snapshot
            emit_snapshot(observer, epoch + 1, model.coef_, unique, observer_weights_before, weights)
    return (model, pd.DataFrame(history))
