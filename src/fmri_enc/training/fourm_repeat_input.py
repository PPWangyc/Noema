"""TRAIN-only single-repeat inputs for the image-retrieval task.

The ordinary dataset still supplies image means. Only a dec_image batch's
visible fMRI input is replaced, before BiMixCo; other tasks and every evaluator
retain the original means. No parameters or global RNG state are introduced.
"""

import hashlib

import numpy as np
import torch


def resolve_repeat_input(cfg):
    options = cfg.training.get("retrieval_repeat_input")
    if options is None:
        return False
    if not isinstance(options, dict) or options != {"mode": "single_trial"}:
        raise ValueError("retrieval_repeat_input requires mode: single_trial")
    if (cfg.training.get("core5_protocol") != "single_roi_nc_v1"
            or cfg.training.get("val_metric") != "five_task"
            or cfg.training.get("average_repeats") is not True
            or cfg.training.get("exploratory_test_selection", False)
            or not 0 < float(cfg.data.val_frac) < 1
            or cfg.model.get("masking", {}).get("scheme") != "task_mixture"):
        raise ValueError("repeat inputs require image-mean core5 with TRAIN-derived VALID")
    return True


class RetrievalRepeatInput:
    """Hold TRAIN trial indices, not another copy of the full beta matrices."""

    def __init__(self, specs, seed):
        self.seed = int(seed)
        self.subjects = {}
        self.metadata = {
            "version": 1, "mode": "single_trial", "task": "dec_image",
            "application": "visible_fmri_before_BiMixCo",
            "other_tasks": "unchanged_image_means",
            "validation_and_diagnostics": "unchanged_image_means",
            "distribution": "uniform_over_this_TRAIN_image_repeats",
            "rng": "independent_numpy_SeedSequence(training_seed,epoch,0x525054)",
            "training_seed": self.seed, "per_subject": {},
        }
        for spec in specs:
            view, splits = spec["view"], spec["split_image_ids"]
            groups = {k: set(splits[k]) for k in ("train", "validation", "test")}
            if any(groups[a] & groups[b] for a, b in (
                    ("train", "validation"), ("train", "test"), ("validation", "test"))):
                raise ValueError("repeat input image IDs overlap TRAIN/VALID/TEST")
            labels = view.trials["label"].astype(str).to_numpy()
            if view.betas.ndim != 2 or len(view.betas) != len(labels):
                raise ValueError("repeat input beta/trial alignment differs")
            indices = {image_id: [] for image_id in groups["train"]}
            for trial, image_id in enumerate(labels):
                if image_id in indices:
                    indices[image_id].append(trial)
            counts = [len(rows) for rows in indices.values()]
            if not counts or min(counts) < 2:
                raise ValueError("repeat augmentation needs at least two trials per TRAIN image")
            sid = int(view.subject_idx)
            if sid in self.subjects:
                raise ValueError("duplicate repeat input subject index")
            self.subjects[sid] = (spec["s"], view.betas, indices)
            self.metadata["per_subject"][spec["s"]] = {
                "subject_idx": sid, "train_images": len(indices),
                "train_trials": sum(counts), "min_repeats": min(counts),
                "max_repeats": max(counts),
            }
        self.rng = None

    def start_epoch(self, epoch):
        if int(epoch) <= 0:
            raise ValueError("repeat inputs are forbidden during initialization evaluation")
        self.rng = np.random.default_rng(np.random.SeedSequence([
            self.seed, int(epoch), 0x525054]))
        self.counts = {name: {"batches": 0, "images": 0, "repeat_position_counts": {}}
                       for name, _, _ in self.subjects.values()}
        self.digest = hashlib.sha256()

    def apply(self, batch, split, mode):
        if mode != "task:dec_image":
            return batch
        if self.rng is None:
            raise ValueError("repeat input epoch was not initialized")
        if split != {"enc": [("fmri", None)], "dec": [("dinov3", None)]}:
            raise ValueError("repeat input requires the whole-brain DINOv3 retrieval plan")
        subject = torch.as_tensor(batch["subject_idx"]).reshape(-1)
        brain, image_ids = batch["fmri"], batch["image_id"]
        if (brain.ndim != 2 or len(image_ids) != len(brain)
                or subject.numel() != len(brain) or not subject.numel()
                or not bool((subject == subject[0]).all())
                or len(set(image_ids)) != len(image_ids)):
            raise ValueError("repeat inputs require aligned, unique-image, single-subject batches")
        sid = int(subject[0].item())
        name, betas, indices = self.subjects[sid]
        if any(image_id not in indices for image_id in image_ids):
            raise ValueError("repeat inputs reject non-TRAIN image IDs")
        positions = [int(self.rng.integers(len(indices[image_id]))) for image_id in image_ids]
        trials = np.asarray([indices[image_id][pos] for image_id, pos in zip(image_ids, positions)],
                            dtype=np.int64)
        values = betas[trials]  # (B,V), same image/voxel order; advanced indexing copies.
        if values.shape != tuple(brain.shape) or not np.isfinite(values).all():
            raise ValueError("repeat inputs have invalid voxel shape or nonfinite responses")
        result = {**batch, "fmri": torch.as_tensor(values, device=brain.device, dtype=brain.dtype)}
        counts = self.counts[name]
        counts["batches"] += 1
        counts["images"] += len(trials)
        for pos in positions:
            key = str(pos)
            counts["repeat_position_counts"][key] = counts["repeat_position_counts"].get(key, 0) + 1
        self.digest.update(np.asarray([sid, len(trials), *trials], dtype="<i8").tobytes())
        return result

    def epoch_report(self):
        return {"per_subject": self.counts, "sampled_trial_sequence_sha256": self.digest.hexdigest()}
