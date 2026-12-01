"""Aligned train-only MixUp for the four continuous core task templates.

Input/target interpolation follows https://arxiv.org/abs/1710.09412.
Original image targets are retained for the forward MixCo objective used in
MindEye, https://arxiv.org/abs/2305.18274, section 2.1. Caption tokens and task
masks are never mixed. This augmentation does not add model parameters.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import torch

MIXUP_TASKS = ("enc_image", "dec_image", "xreg", "xreg_image")


@dataclass(frozen=True)
class MixupContext:
    permutation: torch.Tensor                 # (B,), original partner row
    coefficients: torch.Tensor                # (B,), original row's weight
    image_targets: dict[str, torch.Tensor]     # unmixed raw (B, P, D) galleries


def resolve_mixup_config(config):
    """Validate opt-in settings; absent settings never enable augmentation.

    Optional ``tasks`` restricts mixing to the listed continuous templates;
    omitting it keeps every eligible template (the legacy behavior).
    """
    if config is None:
        config = {}
    if not isinstance(config, Mapping) or set(config) - {"alpha", "probability", "tasks"}:
        raise ValueError("training.mixup accepts only alpha, probability and tasks")
    try:
        alpha = float(config.get("alpha", .15))
        probability = float(config.get("probability", 0.))
    except (TypeError, ValueError) as exc:
        raise ValueError("mixup alpha and probability must be finite numbers") from exc
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("mixup alpha must be finite and positive")
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("mixup probability must be finite and in [0, 1]")
    resolved = {"alpha": alpha, "probability": probability}
    if "tasks" in config:
        tasks = config["tasks"]
        if (isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence) or not tasks
                or len(set(tasks)) != len(tasks) or not set(tasks) <= set(MIXUP_TASKS)):
            raise ValueError(f"training.mixup.tasks must uniquely list templates from {MIXUP_TASKS}")
        resolved["tasks"] = tuple(str(task) for task in tasks)
    return resolved


def validate_mixup_parameters(permutation, coefficients, batch_size, device):
    """Validate one common row permutation and weight vector before mixing."""
    permutation = torch.as_tensor(permutation, device=device)
    coefficients = torch.as_tensor(coefficients, device=device)
    if (permutation.ndim != 1 or len(permutation) != batch_size
            or permutation.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64,
                                          torch.uint8)
            or not torch.equal(permutation.long().sort().values,
                               torch.arange(batch_size, device=device))):
        raise ValueError("mixup permutation must permute every batch row exactly once")
    if (coefficients.ndim != 1 or len(coefficients) != batch_size
            or coefficients.is_complex() or not bool(torch.isfinite(coefficients).all())
            or not bool(((coefficients >= 0) & (coefficients <= 1)).all())):
        raise ValueError("mixup coefficients must be a finite (batch,) vector in [0, 1]")
    return permutation.long(), coefficients.float()


def apply_paired_mixup(batch, permutation, coefficients):
    """Return a new aligned batch and original-image gallery metadata.

    Every continuous input and target uses the same row interpolation; token
    and voxel coordinates stay fixed. The original batch/tensors are not
    mutated, and all metadata (including original image IDs) is retained.
    """
    brain = batch["fmri"]
    if not torch.is_tensor(brain) or brain.ndim != 2 or len(brain) == 0:
        raise ValueError("mixup fmri must have nonempty shape (batch, voxels)")
    batch_size = len(brain)
    permutation, coefficients = validate_mixup_parameters(
        permutation, coefficients, batch_size, brain.device)
    if "subject_idx" in batch:
        subjects = torch.as_tensor(batch["subject_idx"], device=brain.device).reshape(-1)
        if subjects.numel() not in (1, batch_size) or not bool((subjects == subjects[0]).all()):
            raise ValueError("mixup requires a subject-homogeneous batch")

    def mix(value):
        if (not torch.is_tensor(value) or not value.is_floating_point()
                or value.ndim < 2 or len(value) != batch_size or value.device != brain.device
                or not bool(torch.isfinite(value).all())):
            raise ValueError("mixup continuous tensors must be finite floating (batch, ...) arrays on one device")
        weight = coefficients.to(value.dtype).reshape(batch_size, *([1] * (value.ndim - 1)))
        return weight * value + (1 - weight) * value[permutation]

    result = dict(batch)
    result["fmri"] = mix(brain)
    result["modalities"] = {}
    image_targets = {}
    for name, fields in batch["modalities"].items():
        mixed_fields = dict(fields)
        image_targets[name] = fields["tokens"]
        mixed_fields["tokens"] = mix(fields["tokens"])
        if fields.get("cls") is not None:
            mixed_fields["cls"] = mix(fields["cls"])
        result["modalities"][name] = mixed_fields
    return result, MixupContext(permutation, coefficients, image_targets)


def _eligible_core_split(batch, split, task_tag):
    tasks = {"task:enc_image", "task:dec_image", "task:xreg", "task:xreg_image"}
    if task_tag not in tasks or not isinstance(split, Mapping):
        return False
    enc, dec = split.get("enc", []), split.get("dec", [])
    pieces = enc + dec
    images = set(batch["modalities"])
    if (not enc or not dec or any(name not in images | {"fmri"} for name, _ in pieces)
            or any(idx is not None for name, idx in pieces if name in images)):
        return False
    enc_names, dec_names = {name for name, _ in enc}, {name for name, _ in dec}
    if len(enc_names) != len(enc) or len(dec_names) != len(dec):
        return False
    if task_tag == "task:enc_image":
        return enc_names == images and dec_names == {"fmri"} and dec[0][1] is None
    if task_tag == "task:dec_image":
        return enc_names == {"fmri"} and enc[0][1] is None and dec_names == images
    expected_enc = {"fmri"} | (images if task_tag == "task:xreg_image" else set())
    return (enc_names == expected_enc and dec_names == {"fmri"}
            and all(idx is not None for name, idx in pieces if name == "fmri"))


def maybe_mixup_batch(batch, split, task_tag, rng, *, alpha, probability, tasks=None):
    """Mix only declared continuous core templates; opt-outs consume no RNG.

    Pass an augmentation-specific generator, never the task/masking generator.
    The split is inspected without resolving or changing any target query.
    ``tasks`` (from ``resolve_mixup_config``) opts further templates out.
    """
    if (probability == 0 or (tasks is not None and task_tag.removeprefix("task:") not in tasks)
            or not _eligible_core_split(batch, split, task_tag) or len(batch["fmri"]) < 2):
        return batch, None
    if probability < 1 and rng.random() >= probability:
        return batch, None
    size = len(batch["fmri"])
    return apply_paired_mixup(batch, rng.permutation(size), rng.beta(alpha, alpha, size))
