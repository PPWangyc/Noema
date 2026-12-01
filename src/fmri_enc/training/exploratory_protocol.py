"""Explicit opt-in for development-exposed TEST selection; defaults stay VALID-only."""

import hashlib
import json

import numpy as np

from fmri_enc.config import PROJECT_ROOT
from fmri_enc.training.five_task_report import FIVE_TASKS


def exploratory_test_selection(cfg):
    enabled = getattr(cfg, "training", {}).get("exploratory_test_selection", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.exploratory_test_selection must be a boolean")
    if enabled and float(cfg.data.get("val_frac", -1)) != 0:
        raise ValueError("exploratory_test_selection requires data.val_frac=0")
    return enabled


def exploratory_metadata(cfg):
    if not exploratory_test_selection(cfg):
        return {}
    return {"evaluation_split": "test", "selection_split": "test_as_validation",
            "test_used_for_selection": True, "exploratory": True,
            "independent_test_estimate": False}


def image_ids_sha256(ids):
    """Hash sorted, unique image IDs with LF separators and no final LF."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()


def layout_sha256(layout):
    """Hash the ordered ROI vocabulary and the checkpoint's voxel-token mapping."""
    header = [int(layout.n_voxels), int(layout.num_tokens), int(layout.chunk),
              list(layout.roi_names)]
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    for values in (layout.gather_idx, layout.token_roi):
        digest.update(np.asarray(values, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def load_selection_reference(cfg):
    """Restore the original five task scales before running joint selection."""
    settings = cfg.training.selection_reference
    path = PROJECT_ROOT / settings.path
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != settings.sha256:
        raise ValueError(f"Selection reference checksum mismatch: {path}")
    reference = json.loads(contents)
    if (reference["version"] != 1 or dict(cfg.data) != reference["data_config"]
            or list(cfg.data.subjects) != list(reference["subjects"])
            or cfg.training.get("average_repeats") is not False
            or cfg.training.get("val_metric") != "five_task"
            or cfg.training.get("core5_protocol") != "single_roi_nc_v1"
            or not exploratory_test_selection(cfg)):
        raise ValueError("Selection reference requires the original subjects, data and five-task TEST protocol")
    scales = reference["selection_definition"]["scales"]
    if set(scales) != set(FIVE_TASKS) or any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("Selection reference requires five positive finite normalizers")
    cfg.training.five_task_scales = dict(scales)
    return reference


def verify_selection_inputs(reference, specs):
    """Verify the actual loader split, training rows and ordered brain targets."""
    if [spec["s"] for spec in specs] != list(reference["subjects"]):
        raise ValueError("Subject order differs from the selection reference")
    for spec in specs:
        subject = spec["s"]
        expected = reference["subjects"][subject]
        splits = spec["split_image_ids"]
        if splits["validation"] or set(splits["train"]).intersection(splits["test"]):
            raise ValueError(f"{subject}: expected image-disjoint TRAIN and TEST")
        for split in ("train", "test"):
            if image_ids_sha256(splits[split]) != expected[split + "_ids_sha256"]:
                raise ValueError(f"{subject}: {split.upper()} image IDs differ from the original run")
        if spec["n_train_trials"] != expected["train_trials"]:
            raise ValueError(f"{subject}: single-trial TRAIN row count differs from the original fit")
        if layout_sha256(spec["view"].fmri_token_layout) != expected["voxel_layout_sha256"]:
            raise ValueError(f"{subject}: voxel target or ROI token layout differs from the original checkpoint")
