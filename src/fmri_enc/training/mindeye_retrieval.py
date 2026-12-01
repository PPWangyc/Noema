"""Opt-in MindEye-style schedule, paired mixing and retrieval objectives.

The gallery remains raw image features. BiMixCo deliberately corrects the
literal upstream assignment of fixed points and supports repeated image IDs:
own/partner positive masses add, and each retrieval direction is normalized.
"""

from collections.abc import Mapping
import math
from numbers import Integral, Real

import torch
from torch.nn import functional as F

from fmri_enc.training.mixup import (
    MixupContext,
    apply_paired_mixup,
    validate_mixup_parameters,
)


def _finite_number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def resolve_mindeye_schedule(cfg, epoch):
    """Resolve one 1-based training epoch, or None for the legacy objective.

    The first floor(mixup_fraction * num_epochs) epochs use BiMixCo; a fraction
    of one keeps BiMixCo for the entire run. If any SoftCLIP epochs remain,
    they include both cosine temperature endpoints; a single remaining epoch
    uses the end temperature. Initial validation epoch zero is outside this
    training schedule.
    """
    config = cfg.training.get("image_retrieval_loss")
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise ValueError("training.image_retrieval_loss must be a mapping")
    objective = config.get("objective", "forward")
    if objective == "forward":
        return None
    if objective != "mindeye":
        raise ValueError("image_retrieval_loss.objective must be 'forward' or 'mindeye'")
    epochs = cfg.training.num_epochs
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("MindEye retrieval requires a positive integer num_epochs")
    if (isinstance(epoch, bool) or not isinstance(epoch, Integral)
            or not 1 <= epoch <= epochs):
        raise ValueError("MindEye retrieval epoch must be an integer in [1, num_epochs]")
    fraction = _finite_number(config.get("mixup_fraction", .33), "mixup_fraction")
    if not 0 <= fraction <= 1:
        raise ValueError("mixup_fraction must be in [0, 1]")
    beta = _finite_number(config.get("mixco_beta", .15), "mixco_beta", positive=True)
    probability = _finite_number(
        config.get("mixco_selection_probability", .5), "mixco_selection_probability")
    if not 0 <= probability <= 1:
        raise ValueError("mixco_selection_probability must be in [0, 1]")
    mix_temperature = _finite_number(
        config.get("mixco_temperature", .006), "mixco_temperature", positive=True)
    start_temperature = _finite_number(
        config.get("softclip_temperature_start", .004),
        "softclip_temperature_start", positive=True)
    end_temperature = _finite_number(
        config.get("softclip_temperature_end", .0075),
        "softclip_temperature_end", positive=True)
    mix_epochs = math.floor(fraction * epochs)
    if epoch <= mix_epochs:
        phase, temperature = "bimixco", mix_temperature
    else:
        phase = "softclip"
        soft_epochs = epochs - mix_epochs
        position = 1. if soft_epochs == 1 else (epoch - mix_epochs - 1) / (soft_epochs - 1)
        temperature = end_temperature + .5 * (start_temperature - end_temperature) * (
            1 + math.cos(math.pi * position))
    return {
        "phase": phase,
        "temperature": temperature,
        "mixco_beta": beta,
        "mixco_selection_probability": probability,
    }


def apply_mindeye_mixup(batch, rng, options):
    """Mix selected rows using a dedicated NumPy augmentation RNG.

    Call only for eligible decoding tasks with full image-token targets. The
    existing paired helper validates subject homogeneity and retains unmixed
    image targets in MixupContext while mixing the raw regression targets.
    No input batch, tensor, image ID or task mask is mutated.
    """
    if options is None:
        return batch, None
    if options["phase"] == "softclip":
        return batch, None
    if options["phase"] != "bimixco":
        raise ValueError("MindEye mixing phase must be 'bimixco' or 'softclip'")
    beta = _finite_number(options["mixco_beta"], "mixco_beta", positive=True)
    probability = _finite_number(
        options["mixco_selection_probability"], "mixco_selection_probability")
    if not 0 <= probability <= 1:
        raise ValueError("mixco_selection_probability must be in [0, 1]")
    size = len(batch["fmri"])
    if size < 2 or probability == 0:
        return batch, None
    permutation = rng.permutation(size)
    coefficients = rng.beta(beta, beta, size)
    selected = rng.random(size) < probability
    coefficients[~selected] = 1.
    return apply_paired_mixup(batch, permutation, coefficients)


def _encode_image_ids(image_ids, batch_size, device):
    if torch.is_tensor(image_ids):
        if image_ids.ndim != 1 or len(image_ids) != batch_size:
            raise ValueError("image_ids must have shape (batch,)")
        if not bool(torch.isfinite(image_ids).all()):
            raise ValueError("image_ids must contain finite values")
        return image_ids.to(device)
    if image_ids is None or isinstance(image_ids, (str, bytes)):
        raise ValueError("image_ids must contain one hashable ID per batch row")
    values = list(image_ids)
    if len(values) != batch_size:
        raise ValueError("image_ids must contain one ID per batch row")
    vocabulary = {}
    try:
        if any(isinstance(value, Real) and not math.isfinite(value) for value in values):
            raise ValueError("image_ids must contain finite values")
        encoded = [vocabulary.setdefault(value, len(vocabulary)) for value in values]
    except TypeError as exc:
        raise ValueError("image_ids must contain hashable scalar IDs") from exc
    return torch.tensor(encoded, device=device)


def _normalized_rows(value):
    flat = value.flatten(1).float()
    if not bool(torch.isfinite(flat).all()):
        raise ValueError("MindEye retrieval features must remain finite in float32")
    # Rescaling avoids overflow in norms, including large cached feature rows.
    return F.normalize(flat / flat.abs().amax(1, keepdim=True).clamp_min(1), dim=1)


def compute_mindeye_retrieval_loss(prediction, target, image_ids, *, phase,
                                   temperature, mixup=None, modality="dinov3"):
    """Return FP32 bidirectional retrieval loss with prediction gradients.

    Prediction and target share shape (B, P, D), or another (B, ...) feature
    layout, flattened exactly as in the cosine retrieval scorer. For BiMixCo,
    target may be the mixed raw-regression target; mixup.image_targets supplies
    the original gallery. SoftCLIP requires unmixed targets and uses detached
    image-image similarity distributions in both directions.
    """
    temperature = _finite_number(temperature, "retrieval temperature", positive=True)
    if phase not in ("bimixco", "softclip"):
        raise ValueError("MindEye retrieval phase must be 'bimixco' or 'softclip'")
    if (not torch.is_tensor(prediction) or not torch.is_tensor(target)
            or not prediction.is_floating_point() or not target.is_floating_point()
            or prediction.shape != target.shape or prediction.ndim < 2
            or prediction.shape[0] == 0 or prediction.numel() == 0
            or prediction.device != target.device):
        raise ValueError("MindEye prediction and target must share nonempty floating (batch, ...) shape/device")
    batch_size = len(prediction)
    ids = _encode_image_ids(image_ids, batch_size, prediction.device)
    gallery = target
    if mixup is not None:
        if phase == "softclip":
            raise ValueError("SoftCLIP requires unmixed inputs and targets")
        if not isinstance(mixup, MixupContext) or modality not in mixup.image_targets:
            raise ValueError("BiMixCo requires a MixupContext containing the original modality gallery")
        gallery = mixup.image_targets[modality]
        if (not torch.is_tensor(gallery) or not gallery.is_floating_point()
                or gallery.shape != target.shape or gallery.device != target.device):
            raise ValueError("BiMixCo original gallery must match target shape/device")
        permutation, coefficients = validate_mixup_parameters(
            mixup.permutation, mixup.coefficients, batch_size, prediction.device)
    # Disable the caller's AMP context for normalization, similarities and
    # temperature-scaled log probabilities. Target features are fixed teachers.
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        predicted = _normalized_rows(prediction)
        expected = _normalized_rows(gallery.detach())
        logits = (predicted @ expected.T) / temperature
        if phase == "softclip":
            teacher = (expected @ expected.T / temperature).softmax(dim=-1).detach()
            forward = -(teacher * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
            reverse = -(teacher * logits.T.log_softmax(dim=-1)).sum(dim=-1).mean()
        else:
            # Every repeated ID shares its group's mass; repeats are never
            # labeled as negatives. Adding the two groups preserves fixed
            # points and same-ID partners, unlike upstream index assignment.
            positive = (ids[:, None] == ids[None, :]).float()
            positive = positive / positive.sum(dim=-1, keepdim=True)
            if mixup is not None:
                weight = coefficients[:, None]
                positive = weight * positive + (1 - weight) * positive[permutation]
            forward = -(positive * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
            column_mass = positive.sum(dim=0)
            # Reverse queries need their own normalized positive distribution.
            # A gallery row with zero incoming weight has no positive target;
            # omit it from that direction's mean instead of inventing a label.
            active = column_mass > 0
            reverse_positive = positive.T / column_mass[:, None].clamp_min(
                torch.finfo(torch.float32).tiny)
            reverse_rows = -(reverse_positive * logits.T.log_softmax(dim=-1)).sum(dim=-1)
            reverse = reverse_rows[active].mean()
        return .5 * (forward + reverse)
