"""Prediction-only spatial ablations against an unchanged raw image gallery.

These fixed, parameter-free ablations diagnose one frozen output. They neither
fit a projection nor select a checkpoint, and cannot establish a causal source
of generalization error. Full/raw retrieval remains the model's primary score.
"""

import numpy as np

from fmri_enc.training.metrics import RETRIEVAL_SCORER_VERSION, retrieval_metrics


def _mean_energy_fraction(values):
    fractions = []
    for start in range(0, len(values), 32):
        rows = values[start:start + 32].astype(np.float64)
        means = rows.mean(axis=1)
        global_energy = rows.shape[1] * np.einsum("ij,ij->i", means, means)
        total_energy = np.einsum("ijk,ijk->i", rows, rows)
        fractions.extend(np.divide(global_energy, total_energy,
            out=np.zeros_like(global_energy), where=total_energy > 0).tolist())
    return float(np.mean(fractions))


def spatial_component_report(prediction, target, image_ids, *, reference):
    """Score full, patch-mean-only and centered predictions, never pool targets.

    Inputs have shape (images, spatial patches, feature channels), in the exact
    order used by ordinary retrieval. Retain per-image fractional tie credits;
    no assumption that every Top-1 outcome must be binary is made.
    """
    prediction, target = np.asarray(prediction), np.asarray(target)
    if (prediction.ndim != 3 or prediction.shape != target.shape
            or min(prediction.shape) < 1 or prediction.shape[1] < 2
            or prediction.dtype.kind != "f" or target.dtype.kind != "f"
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("spatial diagnostic needs finite aligned (N,P,D) floating arrays, P>=2")
    image_ids = list(image_ids)
    if len(image_ids) != len(prediction) or len(set(image_ids)) != len(image_ids):
        raise ValueError("spatial diagnostic requires one unique image ID per row")
    n = len(prediction)
    gallery = target.reshape(n, -1)
    full, outcomes = retrieval_metrics(prediction.reshape(n, -1), gallery,
                                      ks=(1, 5), return_per_query=True)
    if full != reference:
        raise ValueError("spatial diagnostic full/raw scores differ from the ordinary scorer")
    baseline_credit = outcomes["forward"]["top1"]
    cases = {"full": {"forward": full["forward"], "outcomes": outcomes["forward"]}}
    patch_mean = prediction.mean(axis=1, keepdims=True)
    # One prediction ablation at a time bounds memory. Do not mutate the source.
    for name in ("spatial_mean_only", "spatial_residual_only"):
        transformed = (np.broadcast_to(patch_mean, prediction.shape)
                       if name == "spatial_mean_only" else prediction - patch_mean)
        metrics, outcomes = retrieval_metrics(transformed.reshape(n, -1), gallery,
                                              ks=(1, 5), return_per_query=True)
        delta = outcomes["forward"]["top1"] - baseline_credit
        cases[name] = {"forward": metrics["forward"], "outcomes": outcomes["forward"],
            "net_top1_credit_vs_full": float(delta.sum()),
            "gained_top1_credit_vs_full": float(np.maximum(delta, 0).sum()),
            "lost_top1_credit_vs_full": float(np.maximum(-delta, 0).sum())}
        del transformed
    return {"scope": "frozen_prediction_spatial_ablations", "diagnostic_only": True,
        "used_for_checkpoint_selection": False, "optimizer_steps": 0,
        "image_ids": image_ids, "gallery_image_ids": image_ids, "n_gallery": n,
        "scorer": RETRIEVAL_SCORER_VERSION, "direction": "brain_to_image",
        "gallery": "unchanged_flattened_raw_image_tokens",
        "prediction_shape": list(prediction.shape),
        "spatial_mean_energy_fraction": {
            "prediction": _mean_energy_fraction(prediction),
            "target": _mean_energy_fraction(target)},
        "cases": cases,
        "limitations": ["Prediction ablations, not a new trained five-task candidate",
                        "No pooled-gallery metric, alpha search or TEST scoring",
                        "Ablation differences do not locate a causal model bottleneck"]}
