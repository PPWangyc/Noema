"""Training-only corruption of visible values, never supervision or positions.

Applied after MixUp and source/target-plan sampling. The original batch remains
the loss target; a separate input mapping is consumed only by the shared encoder.
Independent NumPy randomness preserves task, MixUp, target and torch RNG streams.
An optional task allowlist gates corruption by the actual sampled task identity;
omitting it retains the original masks, random stream and report layout.
"""

from collections.abc import Mapping
import hashlib
import math
import numbers

import numpy as np
import torch


def _task_inputs(task, image_names, fmri="fmri", caption="caption"):
    """Expected input modalities of an existing task-mixture template."""
    names = set()
    if task.startswith("xreg") or task.startswith("dec_"):
        names.add(fmri)
    if "image" in task and not task.startswith("dec_"):
        names.update(image_names)
    if "caption" in task and not task.startswith("dec_"):
        names.add(caption)
    return names


def _resolve_tasks(cfg, options):
    if "tasks" not in options:
        return None
    from fmri_enc.models.fourm_brain import FourMBrain

    tasks = options["tasks"]
    known = {name for name, _ in FourMBrain._TASK_TEMPLATES}
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(task, str) or task not in known for task in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError("input_dropout.tasks must be a nonempty list of unique task-template names")
    masking = cfg.model.get("masking", {})
    if masking.get("scheme") != "task_mixture" or cfg.model.get("split", {}).get("fixed") is not None:
        raise ValueError("input_dropout.tasks requires task_mixture without a fixed split")
    weights = masking.get("task_weights", {})
    if not isinstance(weights, Mapping):
        raise ValueError("input_dropout.tasks requires a task_weights mapping or omitted weights")
    for task in tasks:
        weight = weights.get(task, 1.)
        if (isinstance(weight, (bool, np.bool_)) or not isinstance(weight, numbers.Real)
                or not np.isfinite(weight) or weight <= 0):
            raise ValueError(f"input_dropout.tasks includes inactive task {task!r}")
        inputs = _task_inputs(task, {"image"})
        if not ((options["voxel"] > 0 and "fmri" in inputs)
                or (options["image_patch"] > 0 and "image" in inputs)):
            raise ValueError(f"input_dropout.tasks task {task!r} has no enabled corruption input")
    return list(tasks)


def resolve_input_dropout(cfg):
    options = cfg.training.get("input_dropout")
    if options is None:
        return None
    required = {"voxel", "image_patch"}
    if (not isinstance(options, Mapping) or not required <= set(options)
            or set(options) - required - {"image_patch_block_size", "tasks"}):
        raise ValueError("input_dropout requires voxel and image_patch probabilities; "
                         "only image_patch_block_size and tasks are optional")
    for name in required:
        value = options[name]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or not 0 <= value < 1):
            raise ValueError("input_dropout probabilities must be finite numbers in [0,1)")
    block_size = options.get("image_patch_block_size", 1)
    if (isinstance(block_size, (bool, np.bool_))
            or not isinstance(block_size, numbers.Integral) or block_size not in (1, 2)):
        raise ValueError("image_patch_block_size must be integer 1 or 2")
    if block_size > 1 and not options["image_patch"]:
        raise ValueError("image_patch_block_size=2 requires positive image_patch dropout")
    tasks = _resolve_tasks(cfg, options)
    if not any(options[name] for name in required):
        return None
    fmri = cfg.model.get("fmri", {})
    if (cfg.model.get("image_input_dropout", 0)
            or fmri.get("linear_residual_groups", 0)
            or fmri.get("native_shared_linear")
            or cfg.model.get("mindeye2_retrieval_adapter")
            or cfg.training.get("linear_residual_only", False)
            or cfg.training.get("retrieval_repeat_input")
            or cfg.training.get("retrieval_subject_batch")):
        raise ValueError("input_dropout pilot requires the pure shared model without other input interventions")
    resolved = {name: float(options[name]) for name in ("voxel", "image_patch")}
    if "image_patch_block_size" in options:
        resolved["image_patch_block_size"] = int(block_size)
    if tasks is not None:
        resolved["tasks"] = tasks
    return resolved


class VisibleInputDropout:
    """One epoch's independent masks; no learned parameters or persistent state."""

    def __init__(self, model, options, seed, epoch, rank=0):
        if epoch <= 0:
            raise ValueError("input_dropout is training-only, not initialization evaluation")
        if (not model.multi_subject or model.fmri_linear_residual_groups
                or model.fmri_native_shared_linear_rank
                or model.mindeye2_retrieval_adapter is not None
                or model.image_input_dropout):
            raise ValueError("input_dropout requires the pure shared input path")
        self.options = options
        self.tasks = options.get("tasks")
        if "tasks" in options:
            # Preflight validates configuration; also guard direct use and a
            # configured task silently unavailable in the instantiated model.
            known = {name for name, _ in model._TASK_TEMPLATES}
            if (not isinstance(self.tasks, list) or not self.tasks
                    or any(not isinstance(task, str) or task not in known for task in self.tasks)
                    or len(set(self.tasks)) != len(self.tasks)
                    or getattr(model, "masking_scheme", None) != "task_mixture"
                    or not set(self.tasks) <= set(getattr(model, "_task_names", ()))):
                raise ValueError("input_dropout.tasks requires active task-mixture templates")
            for task in self.tasks:
                inputs = _task_inputs(task, model.image_order, model.FMRI, model.CAPTION)
                if not any(options["voxel" if name == model.FMRI else "image_patch"] > 0
                           for name in inputs if name != model.CAPTION):
                    raise ValueError("input_dropout.tasks contains a task without enabled visible inputs")
            self.task_counts = {}
        self.image_block_size = options.get("image_patch_block_size", 1)
        if self.image_block_size > 1:
            for name in model.image_order:
                self._block_grid_side(model.image_embed[name].num_tokens, self.image_block_size)
        self.rng = np.random.default_rng(np.random.SeedSequence([
            int(seed), int(epoch), int(rank), 0x494E4452]))
        self.layouts = [slot.gather_tok.detach().cpu().numpy()
                        for slot in model.fmri_embed.slots]
        self.counts = {}
        self.digest = hashlib.sha256()

    @staticmethod
    def _block_grid_side(count, block_size):
        side = math.isqrt(count)
        if count == 0 or side * side != count or side % block_size:
            raise ValueError("block image dropout requires a square patch-only grid "
                             "whose side is divisible by image_patch_block_size")
        return side

    def _mask(self, rows, count, probability, key, block_size=1):
        if count == 0:
            raise ValueError("input_dropout requires nonempty visible inputs")
        if block_size > 1:
            side = self._block_grid_side(count, block_size)
            units = count // (block_size * block_size)
        else:
            units = count
        keep = self.rng.random((rows, units)) >= probability
        # Do not erase a complete small source ROI (or complete image). A
        # singleton is left unchanged; guarded rows retain one random value.
        empty = np.flatnonzero(~keep.any(axis=1))
        if len(empty):
            keep[empty, self.rng.integers(units, size=len(empty))] = True
        if block_size > 1:
            # Row-major (B,H/b,W/b) block decisions -> (B,H,W) native patches.
            # Disjoint, grid-aligned tiles give every patch marginal drop p,
            # not p*b*b. Rescue a whole tile, preserving its shared mask bit.
            keep = keep.reshape(rows, side // block_size, side // block_size)
            keep = keep.repeat(block_size, axis=1).repeat(block_size, axis=2).reshape(rows, count)
        counts = self.counts.setdefault(key, dict(batches=0, rows=0, visible=0, dropped=0, rescued_rows=0))
        for name, value in dict(batches=1, rows=rows, visible=rows * count,
                                dropped=int((~keep).sum()), rescued_rows=len(empty)).items():
            counts[name] += int(value)
        self.digest.update(key.encode())
        self.digest.update(np.asarray([rows, count], dtype="<i8").tobytes())
        self.digest.update(keep.tobytes())
        # Ordinary inverted dropout except for the explicit empty-source guard;
        # do not claim exact unbiasedness for that exceptional conditional draw.
        return keep.astype(np.float32) / (1. - probability) if units > 1 else keep.astype(np.float32)

    def apply(self, model, batch, split):
        if not model.training:
            return batch
        if "_augmented_inputs" in batch:
            raise ValueError("input_dropout must not be applied twice")
        task = None
        if self.tasks is not None:
            # sample_split records this exact tag before the trainer modifies
            # only the source/target indices. Never infer a task from modalities
            # alone, or silently apply to an explicit/evaluation/unknown plan.
            mode = getattr(model, "_last_split_mode", None)
            active = {f"task:{name}": name for name in model._task_names}
            if not isinstance(mode, str) or mode not in active:
                raise ValueError("task-scoped input_dropout requires an actual sampled task identity")
            task = active[mode]
            counts = self.task_counts.setdefault(task, dict(
                sampled_batches=0, sampled_rows=0, eligible_batches=0,
                eligible_rows=0, applied_batches=0, applied_rows=0))
            counts["sampled_batches"] += 1
            counts["sampled_rows"] += len(batch["fmri"])
            if task not in self.tasks:
                return batch  # No mask draws or changes to clean task inputs.
        subject = torch.as_tensor(batch["subject_idx"]).reshape(-1)
        if not subject.numel() or not bool((subject == subject[0]).all()):
            raise ValueError("input_dropout requires subject-homogeneous batches")
        sid = int(subject[0].item())
        resolved = model._resolve_split_for_subject(split, sid)
        enc, dec = model._as_plan(resolved, batch["fmri"].device)
        if task is not None:
            expected_enc = _task_inputs(task, model.image_order, model.FMRI, model.CAPTION)
            expected_dec = ({model.CAPTION} if task == "dec_caption" else
                            set(model.image_order) if task == "dec_image" else {model.FMRI})
            if (set(name for name, _ in enc) != expected_enc
                    or set(name for name, _ in dec) != expected_dec):
                raise ValueError("input_dropout sampled task identity does not match the input/target plan")
            if task.startswith("xreg"):
                source = next(idx for name, idx in enc if name == model.FMRI)
                target = next(idx for name, idx in dec if name == model.FMRI)
                if (source is None or target is None or not source.numel() or not target.numel()
                        or bool(torch.isin(source, target).any())):
                    raise ValueError("task-scoped xreg dropout requires disjoint nonempty source/target indices")
            counts["eligible_batches"] += 1
            counts["eligible_rows"] += len(batch["fmri"])
        inputs = {}
        for name, idx in enc:
            if name == model.CAPTION:
                continue
            probability = self.options["voxel" if name == model.FMRI else "image_patch"]
            if not probability:
                continue
            if name in inputs:
                raise ValueError("input_dropout requires one visible piece per modality")
            if name == model.FMRI:
                raw = batch["fmri"]                          # (B,V)
                layout = self.layouts[sid]
                if idx is not None:
                    layout = layout[idx.detach().cpu().numpy()]
                selected = np.unique(layout[layout >= 0])
            else:
                raw = batch["modalities"][name]["tokens"]   # (B,P,D)
                selected = (np.arange(raw.shape[1]) if idx is None
                            else idx.detach().cpu().numpy())
            key = f"{sid}:{getattr(model, '_last_split_mode', 'explicit')}:{name}"
            block_size = 1 if name == model.FMRI else self.image_block_size
            if block_size > 1 and not np.array_equal(selected, np.arange(raw.shape[1])):
                raise ValueError("block image dropout requires the full image in native patch order")
            mask = self._mask(len(raw), len(selected), probability, key, block_size)
            self.digest.update(np.asarray(selected, dtype="<i8").tobytes())
            columns = torch.as_tensor(selected, device=raw.device, dtype=torch.long)
            weights = torch.as_tensor(mask, device=raw.device, dtype=raw.dtype)
            values = raw.clone()
            # Whole image feature vectors share one mask bit; native patch
            # indices and positional embeddings do not move or disappear.
            values[:, columns] = raw[:, columns] * (weights if raw.ndim == 2 else weights[..., None])
            inputs[name] = values
        if task is not None:
            if not inputs:
                raise ValueError("eligible input_dropout task did not produce an augmented input")
            counts["applied_batches"] += 1
            counts["applied_rows"] += len(batch["fmri"])
        return {**batch, "_augmented_inputs": inputs} if inputs else batch

    def epoch_report(self):
        report = {"probabilities": {name: self.options[name] for name in ("voxel", "image_patch")},
                "application": "visible_inputs_after_mixup",
                "evaluation_dropout": False, "targets_modified": False,
                "scaling": "inverted_except_singleton;at_least_one_visible_value",
                "rng": "independent_numpy_seed_epoch_rank_0x494E4452",
                "counts": self.counts, "mask_sequence_sha256": self.digest.hexdigest()}
        if self.tasks is not None:
            report["task_filter"] = {
                "tasks": list(self.tasks), "identity": "actual_sampled_task_template",
                "by_task": self.task_counts,
                "coverage_denominator": "eligible_visible_values_only",
                "application_count_semantics": "mask_applied_even_if_no_values_dropped",
                "nonmatching_tasks": "unchanged_inputs_no_mask_rng_draws"}
        if self.image_block_size > 1:
            report["image_patch_masking"] = {
                "pattern": "disjoint_grid_aligned_blocks", "block_size": self.image_block_size,
                "probability_semantics": "per_block_and_per_patch_marginal",
                "count_units": "native_patches", "empty_guard": "retain_one_whole_block"}
        return report
