"""TRAIN-only removal of image tokens from sampled joint encoder plans.

Unlike value dropout, a hidden patch contributes neither content nor a position
to shared attention. Retained tokens keep their native positions and values;
the original batch, fMRI source, decoder queries and supervision are read-only.
One subset is shared by all examples in the batch, as in the existing plan API.
"""

from collections.abc import Mapping
import copy
import hashlib
import math
import numbers

import numpy as np
import torch


def _options(options):
    required = {"tasks", "image_modality", "probability", "keep_fraction"}
    if not isinstance(options, Mapping) or set(options) != required:
        raise ValueError("token_masking requires exactly tasks, image_modality, "
                         "probability and keep_fraction")
    if options["tasks"] != ["xreg_image"]:
        raise ValueError("token_masking.tasks currently supports only [xreg_image]")
    if options["image_modality"] != "dinov3":
        raise ValueError("token_masking.image_modality currently supports only dinov3")
    for key in ("probability", "keep_fraction"):
        value = options[key]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or not 0 <= value <= 1
                or (key == "keep_fraction" and value == 0)):
            raise ValueError("token_masking probability must be in [0,1] and "
                             "keep_fraction in (0,1]; whole image omission is unsupported")
    return {"tasks": ["xreg_image"], "image_modality": "dinov3",
            "probability": float(options["probability"]),
            "keep_fraction": float(options["keep_fraction"])}


def resolve_token_masking(cfg):
    options = cfg.training.get("token_masking")
    if options is None:
        return None
    resolved = _options(options)
    if resolved["probability"] == 0 or resolved["keep_fraction"] == 1:
        return None  # Explicit disabled controls preserve the original path/RNG.
    masking = cfg.model.get("masking", {})
    if (masking.get("scheme") != "task_mixture"
            or cfg.model.get("split", {}).get("fixed") is not None):
        raise ValueError("token_masking requires task_mixture without a fixed split")
    weights = masking.get("task_weights", {})
    weight = weights.get("xreg_image", 1.) if isinstance(weights, Mapping) else None
    if (isinstance(weight, (bool, np.bool_)) or not isinstance(weight, numbers.Real)
            or not np.isfinite(weight) or weight <= 0):
        raise ValueError("token_masking requires active xreg_image task weight")
    fmri = cfg.model.get("fmri", {})
    if (cfg.training.get("input_dropout") is not None
            or cfg.model.get("image_input_dropout", 0)
            or fmri.get("linear_residual_groups", 0)
            or fmri.get("native_shared_linear")
            or cfg.model.get("mindeye2_retrieval_adapter")
            or cfg.training.get("linear_residual_only", False)
            or cfg.training.get("retrieval_repeat_input")
            or cfg.training.get("retrieval_subject_batch")):
        raise ValueError("token_masking requires the pure shared model without "
                         "input_dropout or other input interventions")
    return resolved


def token_masking_metadata(options):
    return {**copy.deepcopy(options), "application": "encoder_plan_after_mixup_and_target_sampling",
            "evaluation_masking": False, "targets_modified": False,
            "fmri_source_modified": False, "decoder_queries_modified": False,
            "scaling": "none", "retained_positions": "original_native_patch_indices",
            "subset_scope": "one_subset_per_batch", "minimum_image_tokens": 1,
            "dose_coupling": "same_gate_draws_and_nested_permutation_prefixes_across_keep_fractions",
            "rounding": "ceil(keep_fraction * visible_patch_count)",
            "rng": "independent_numpy_seed_epoch_0x544D4153_rank_synchronized",
            "rng_guarantee": "mask_draws_do_not_consume_task_source_target_mixup_or_torch_rng;"
                             "changed_forward_shapes_may_change_later_torch_rng"}


def _indices(value, count, label, *, whole=False):
    if value is None and whole:
        return np.arange(count, dtype=np.int64)
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if (not np.issubdtype(array.dtype, np.integer) or array.ndim != 1
            or not array.size or (array < 0).any() or (array >= count).any()
            or len(np.unique(array)) != len(array)):
        raise ValueError(f"token_masking {label} requires nonempty unique native integer indices")
    if len(array) > 1 and not bool((array[1:] > array[:-1]).all()):
        raise ValueError(f"token_masking {label} requires sorted native indices")
    return array.astype(np.int64, copy=False)


class ImageTokenMasking:
    """An isolated epoch stream; no learned state and no per-example zeroing."""

    def __init__(self, model, options, seed, epoch):
        self.options = _options(options)
        if (isinstance(epoch, bool) or not isinstance(epoch, numbers.Integral) or epoch <= 0
                or isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0):
            raise ValueError("token_masking requires a nonnegative seed and positive TRAIN epoch")
        if (not model.multi_subject or model.fmri_linear_residual_groups
                or model.fmri_native_shared_linear_rank
                or model.mindeye2_retrieval_adapter is not None or model.image_input_dropout
                or getattr(model, "masking_scheme", None) != "task_mixture"
                or "xreg_image" not in getattr(model, "_task_names", ())
                or list(model.image_order) != [self.options["image_modality"]]):
            raise ValueError("token_masking requires pure shared task_mixture with only dinov3 image input")
        self.rng = np.random.default_rng(np.random.SeedSequence([
            int(seed), int(epoch), 0x544D4153]))
        self.task_counts = {}
        self.counts = {}
        self.digest = hashlib.sha256()
        self.gate_digest = hashlib.sha256()

    def apply(self, model, batch, split):
        if not model.training:
            return split
        mode = getattr(model, "_last_split_mode", None)
        active = {f"task:{task}": task for task in model._task_names}
        if not isinstance(mode, str) or mode not in active:
            raise ValueError("token_masking requires an actual sampled task identity")
        task = active[mode]
        rows = len(batch["fmri"])
        counters = self.task_counts.setdefault(task, {
            "sampled_batches": 0, "sampled_rows": 0, "eligible_batches": 0,
            "masked_batches": 0, "clean_batches": 0,
            "effective_joint_batches": 0, "effective_roi_only_batches": 0})
        counters["sampled_batches"] += 1
        counters["sampled_rows"] += rows
        if task != "xreg_image":
            return split  # No mask RNG draws, plan conversion or batch mutation.
        if "_augmented_inputs" in batch:
            raise ValueError("token_masking cannot combine with augmented input values")
        if (not isinstance(split, Mapping) or "enc" not in split or "dec" not in split
                or split.get("_training_token_masking", False)):
            raise ValueError("token_masking requires an unmodified explicit encoder/decoder plan")
        image_name = self.options["image_modality"]
        if (not isinstance(split["enc"], (list, tuple))
                or not isinstance(split["dec"], (list, tuple))
                or any(not isinstance(piece, (list, tuple)) or len(piece) != 2
                       for piece in list(split["enc"]) + list(split["dec"]))
                or len(split["enc"]) != 2 or len(split["dec"]) != 1
                or [name for name, _ in split["dec"]] != [model.FMRI]
                or set(name for name, _ in split["enc"]) != {model.FMRI, image_name}):
            raise ValueError("token_masking sampled xreg_image identity does not match input/target plan")
        subject = torch.as_tensor(batch["subject_idx"]).reshape(-1)
        if not subject.numel() or not bool((subject == subject[0]).all()):
            raise ValueError("token_masking requires a subject-homogeneous batch")
        sid = int(subject[0].item())
        parent_count = model.fmri_embed.num_tokens_of(sid)
        source = _indices(next(idx for name, idx in split["enc"] if name == model.FMRI),
                          parent_count, "fMRI source")
        target = _indices(split["dec"][0][1], parent_count, "fMRI target")
        if np.intersect1d(source, target).size:
            raise ValueError("token_masking requires disjoint fMRI source/target indices")
        tokens = batch["modalities"][image_name]["tokens"]
        patch_count = model.image_embed[image_name].num_tokens
        if tokens.ndim != 3 or tokens.shape[0] != rows or tokens.shape[1] != patch_count:
            raise ValueError("token_masking image input must have native [batch,patch,feature] layout")
        visible = _indices(next(idx for name, idx in split["enc"] if name == image_name),
                           patch_count, "visible image", whole=True)
        keep_count = max(1, math.ceil(self.options["keep_fraction"] * len(visible)))
        probability = self.options["probability"]
        masked = keep_count < len(visible) and probability > 0
        if masked and probability < 1:
            masked = bool(self.rng.random() < probability)
        selected = visible
        result = split
        if masked:
            # Full permutations make retained subsets nested across keep-rate
            # arms without changing later clean/masked gate draws.
            chosen = np.sort(self.rng.permutation(len(visible))[:keep_count])
            selected = visible[chosen]
            # Do not rebuild decoder/source arrays or alter target-sampling metadata.
            result = {**split, "enc": [(piece[0], selected) if piece[0] == image_name else piece
                                      for piece in split["enc"]],
                      "_training_token_masking": True}
        counters["eligible_batches"] += 1
        counters["masked_batches" if masked else "clean_batches"] += 1
        counters["effective_joint_batches"] += 1  # Whole-modality omission is unsupported.
        key = f"{sid}:{mode}:{image_name}"
        counts = self.counts.setdefault(key, {
            "batches": 0, "rows": 0, "original_tokens": 0, "retained_tokens": 0,
            "removed_tokens": 0, "original_token_rows": 0, "retained_token_rows": 0,
            "retained_tokens_per_batch": {}})
        for name, value in {"batches": 1, "rows": rows, "original_tokens": len(visible),
                            "retained_tokens": len(selected), "removed_tokens": len(visible) - len(selected),
                            "original_token_rows": rows * len(visible),
                            "retained_token_rows": rows * len(selected)}.items():
            counts[name] += int(value)
        histogram = counts["retained_tokens_per_batch"]
        histogram[str(len(selected))] = histogram.get(str(len(selected)), 0) + 1
        self.digest.update(key.encode())
        self.digest.update(np.asarray([rows, masked, len(source), len(target),
                                       len(visible), len(selected)], dtype="<i8").tobytes())
        for indices in (source, target, visible, selected):
            self.digest.update(np.asarray(indices, dtype="<i8").tobytes())
        self.gate_digest.update(key.encode())
        self.gate_digest.update(np.asarray([rows, masked, len(source), len(target),
                                            len(visible)], dtype="<i8").tobytes())
        for indices in (source, target, visible):
            self.gate_digest.update(np.asarray(indices, dtype="<i8").tobytes())
        return result

    def epoch_report(self):
        return {**token_masking_metadata(self.options), "by_task": copy.deepcopy(self.task_counts),
                "counts": copy.deepcopy(self.counts), "plan_sequence_sha256": self.digest.hexdigest(),
                "mask_gate_sequence_sha256": self.gate_digest.hexdigest(),
                "effective_task_semantics": "all_sampled_xreg_image_remain_joint;only_image_token_count_changes",
                "nonmatching_tasks": "unchanged_plan_no_mask_rng_draws"}
