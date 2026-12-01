"""Image-decoding objectives in the flat cosine retrieval representation."""

import math

import torch
from torch.nn import functional as F


def compute_image_retrieval_losses(pred, target, image_ids, temperature=0.1, *,
                                  gallery_target=None, mixup_permutation=None,
                                  mixup_coefficients=None):
    """Return unweighted ``cosine`` and forward ``contrastive`` scalar losses.

    ``pred`` and ``target`` share shape ``(B, ...)``; whole images use the same
    flattened cosine representation as the retrieval scorer. ``image_ids`` is a
    length-B sequence of hashable IDs (including strings), or a 1-D tensor.
    All target rows with the query's image ID are positives. The contrastive
    term is minus log probability assigned to their combined mass, so repeats
    never compete as negatives and a one-image batch has zero contrastive loss.
    Predictions remain in their original feature space outside this objective.

    For paired MixUp, ``target`` is the interpolated MSE/cosine target while
    ``gallery_target`` retains the original image rows. The forward MixCo term
    weights log probability of the original and partner image-ID groups by
    ``mixup_coefficients`` and its complement. All three options are required
    together; duplicate IDs still share positive probability mass.
    """
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("retrieval temperature must be finite and positive.")
    if pred.shape != target.shape or pred.ndim < 2:
        raise ValueError("retrieval prediction and target must share shape (batch, ...).")
    batch_size = pred.shape[0]
    if batch_size == 0 or pred[0].numel() == 0:
        raise ValueError("retrieval requires a nonempty batch and feature dimension.")
    if pred.device != target.device:
        raise ValueError("retrieval prediction and target must use the same device.")
    predicted = pred.flatten(1).float()
    expected = target.flatten(1).float()
    if not bool(torch.isfinite(predicted).all() & torch.isfinite(expected).all()):
        raise ValueError("retrieval prediction and target must contain only finite values.")
    mixup_options = (gallery_target, mixup_permutation, mixup_coefficients)
    mixed = any(option is not None for option in mixup_options)
    if mixed:
        from fmri_enc.training.mixup import validate_mixup_parameters
        if any(option is None for option in mixup_options):
            raise ValueError("MixCo requires original gallery, permutation and coefficients together")
        if (not torch.is_tensor(gallery_target) or not gallery_target.is_floating_point()
                or gallery_target.shape != target.shape
                or gallery_target.device != target.device
                or not bool(torch.isfinite(gallery_target).all())):
            raise ValueError("MixCo original gallery must be finite floating data matching target shape/device")
        permutation, coefficients = validate_mixup_parameters(
            mixup_permutation, mixup_coefficients, batch_size, pred.device)

    if torch.is_tensor(image_ids):
        if image_ids.ndim != 1 or len(image_ids) != batch_size:
            raise ValueError("image_ids must have shape (batch,).")
        if not bool(torch.isfinite(image_ids).all()):
            raise ValueError("image_ids must contain finite values.")
        ids = image_ids.to(pred.device)
    else:
        if isinstance(image_ids, (str, bytes)) or image_ids is None:
            raise ValueError("image_ids must be a sequence of one ID per image.")
        values = list(image_ids)
        if len(values) != batch_size:
            raise ValueError("image_ids must have one ID per batch row.")
        vocabulary = {}
        try:
            encoded = [vocabulary.setdefault(value, len(vocabulary)) for value in values]
        except TypeError as exc:
            raise ValueError("image_ids must contain hashable scalar IDs.") from exc
        ids = torch.tensor(encoded, device=pred.device)
    positive = ids[:, None] == ids[None, :]

    # Rescale large finite rows before taking norms, avoiding float32 overflow.
    # Clamping the scale to one keeps the zero-vector gradient finite too.
    predicted = F.normalize(
        predicted / predicted.abs().amax(1, keepdim=True).clamp_min(1), dim=1)
    expected = F.normalize(
        expected / expected.abs().amax(1, keepdim=True).clamp_min(1), dim=1)
    cosine = (1 - (predicted * expected).sum(1)).mean()
    gallery = expected
    if mixed:
        gallery = gallery_target.flatten(1).float()
        if not bool(torch.isfinite(gallery).all()):
            raise ValueError("MixCo original gallery must remain finite in float32")
        gallery = F.normalize(
            gallery / gallery.abs().amax(1, keepdim=True).clamp_min(1), dim=1)
    # Disable outer mixed-precision autocast: temperature-scaled logsumexp
    # and the high-dimensional cosine similarities should stay in float32.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        logits = (predicted @ gallery.T) / temperature
        log_positive = torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=1)
        log_total = torch.logsumexp(logits, dim=1)
        negative_log_probability = log_total - log_positive
        if mixed:
            log_partner = torch.logsumexp(
                logits.masked_fill(~positive[permutation], -torch.inf), dim=1)
            # Each group is nonempty because both IDs index the original
            # gallery. Preserve exact identity/same-ID behavior per query.
            negative_log_probability = torch.where(
                ids == ids[permutation], negative_log_probability,
                coefficients * negative_log_probability
                + (1 - coefficients) * (log_total - log_partner))
        contrastive = negative_log_probability.mean()
    return {"cosine": cosine, "contrastive": contrastive}
