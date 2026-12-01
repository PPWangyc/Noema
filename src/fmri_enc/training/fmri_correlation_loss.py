"""Voxelwise correlation across training images, with a bounded variance floor."""

import math

import torch


def fmri_correlation_loss(pred, target, mask=None, *, relative_std_floor=.1,
                          target_variance_floor=1e-8, noise_ceiling=None):
    """Return float32 ``1 - mean(Pearson r)`` over eligible target voxels.

    Inputs share ``(B, V)`` or partial-token ``(B, n, C)`` shape. An optional
    boolean mask has exactly the non-batch shape and excludes padding before
    arithmetic or finite-value checks. Correlations are across the B images,
    never across voxels. Pass the already aligned, mixed continuous targets
    when using paired MixUp; this helper neither samples nor remixes anything.

    Population target variance must exceed ``target_variance_floor`` in the
    original response units. Prediction SD is floored at
    ``relative_std_floor * target SD`` independently for each eligible voxel.
    Above that floor this is ordinary Pearson correlation; below it, including
    constant predictions, the correlation is attenuated and the prediction
    gradient remains finite and nonzero for a varying target. This is an
    auxiliary objective; retain MSE to supervise means and response amplitudes.

    By default no fitted statistics or noise-ceiling weights are used. Passing
    ``noise_ceiling`` opts into negative mean NC-normalized signed r-squared
    instead. That mode counts constant targets as zero in the FULL valid-voxel
    denominator (needed for unbiased target-parent subsampling), uses the
    evaluator's NC floor0.01, and has zero correlation gradient at r=0. Retain
    MSE, particularly for constant predictions. It is a minibatch surrogate,
    not an unbiased estimator of full-dataset correlation.

    A batch smaller
    than two raises; no eligible targets returns a differentiable zero.
    Nonfinite active inputs or float32 variance overflow fail explicitly.
    """
    settings = {}
    for name, value in (("relative_std_floor", relative_std_floor),
                        ("target_variance_floor", target_variance_floor)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite and positive") from exc
        if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be finite and positive")
        settings[name] = number
    relative_std_floor = settings["relative_std_floor"]
    target_variance_floor = settings["target_variance_floor"]

    if (not torch.is_tensor(pred) or not torch.is_tensor(target)
            or not pred.is_floating_point() or not target.is_floating_point()):
        raise ValueError("fMRI prediction and target must be floating tensors")
    if pred.shape != target.shape or pred.ndim not in (2, 3):
        raise ValueError("fMRI prediction and target must share shape (B,V) or (B,n,C)")
    if pred.shape[0] < 2:
        raise ValueError("fMRI correlation requires batch size at least two")
    if pred[0].numel() == 0:
        raise ValueError("fMRI correlation requires a nonempty voxel dimension")
    if pred.device != target.device:
        raise ValueError("fMRI prediction and target must use the same device")
    if mask is not None:
        mask = torch.as_tensor(mask, device=pred.device)
        if mask.dtype != torch.bool or mask.shape != pred.shape[1:]:
            raise ValueError("fMRI mask must be boolean with the non-batch prediction shape")
    if noise_ceiling is not None:
        if (not torch.is_tensor(noise_ceiling) or not noise_ceiling.is_floating_point()
                or noise_ceiling.shape != pred.shape[1:]
                or noise_ceiling.device != pred.device or noise_ceiling.requires_grad):
            raise ValueError("noise_ceiling must be fixed floating weights in target voxel order")

    # Keep centering and all moment calculations outside BF16 autocast.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        predicted = pred.flatten(1).float()
        expected = target.flatten(1).float()
        if mask is not None:
            predicted = predicted[:, mask.flatten()]
            expected = expected[:, mask.flatten()]
        nc = None
        if noise_ceiling is not None:
            nc = noise_ceiling.flatten().float()
            if mask is not None:
                nc = nc[mask.flatten()]
            if not bool(torch.isfinite(nc).all()):
                raise ValueError("noise_ceiling must be finite at active targets")
            nc = nc.clamp_min(.01)
        if not bool(torch.isfinite(predicted).all() & torch.isfinite(expected).all()):
            raise ValueError("fMRI correlation requires finite active prediction and target values")
        if predicted.shape[1] == 0:
            return predicted.sum()
        valid_voxels = predicted.shape[1]

        centered_target = expected - expected.mean(0, keepdim=True)
        target_var = centered_target.square().mean(0)
        if not bool(torch.isfinite(target_var).all()):
            raise ValueError("fMRI target variance must remain finite in float32")
        eligible = target_var > target_variance_floor
        if not bool(eligible.any()):
            # Multiply before reduction: large finite constant inputs cannot
            # overflow a sum and turn the differentiable zero into NaN.
            return (predicted * 0.).sum()
        predicted = predicted[:, eligible]
        centered_target = centered_target[:, eligible]
        target_var = target_var[eligible]
        centered_pred = predicted - predicted.mean(0, keepdim=True)
        pred_var = centered_pred.square().mean(0)
        pred_var_floor = target_var * (relative_std_floor * relative_std_floor)
        if not bool(torch.isfinite(pred_var).all() & torch.isfinite(pred_var_floor).all()
                    & (pred_var_floor > 0).all()):
            raise ValueError("fMRI prediction variance and relative_std_floor must remain finite "
                             "with a positive float32 variance floor")
        # Clamp variance BEFORE sqrt. Clamping sqrt(var) instead produces an
        # undefined 0 * infinity backward path at a constant prediction.
        pred_sd = torch.maximum(pred_var, pred_var_floor).sqrt()
        target_sd = target_var.sqrt()
        correlation = ((centered_pred / pred_sd) * (centered_target / target_sd)).mean(0)
        if nc is not None:
            correlation = correlation.clamp(-1., 1.)
            return -(correlation * correlation.abs() / nc[eligible]).sum() / valid_voxels
        return (1. - correlation.clamp(-1., 1.)).mean()
