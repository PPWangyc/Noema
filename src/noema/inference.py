"""Checkpoint-backed inference without brain data, feature caches or a tokenizer."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fmri_enc.config import load_config
from fmri_enc.models.fourm_brain import FourMBrain
from fmri_enc.rois import FMRITokenLayout, STAGE_MAP, STAGE_OTHER


def load_checkpoint(dataset, release_dir=".", device="cpu"):
    """Return (model, subject IDs) from a Noema checkout and its paper weights."""
    root = Path(release_dir)
    records = json.loads((root / "checkpoints.json").read_text())
    key = "laion-fmri" if dataset in ("laion", "vif") else dataset
    if key not in records:
        raise ValueError("Choose laion or nsd.")
    record = records[key]
    path = root / record["path"]
    if not path.is_file() or path.stat().st_size != record["source_bytes"]:
        raise FileNotFoundError(f"Full checkpoint required at {path}. See the README checkpoint instructions.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["source_sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch at {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["epoch"] != record["epoch"] or bool(saved.get("ema", False)) != (record["weights"] == "ema"):
        raise ValueError("Checkpoint epoch or EMA flag differs from the manifest.")
    weights = saved["model"]
    cfg = load_config(root / record["config"])
    subjects = tuple(cfg.data.subjects)
    if list(subjects) != record["subjects"]:
        raise ValueError("Subject order differs between config and checkpoint manifest.")
    # The trained tokenizer stored the exact padded gather map and global ROI ID
    # of each token. Reconstruct it without opening any participant's responses.
    names = record["roi_names"]
    stages = np.asarray([STAGE_MAP.get(name, STAGE_OTHER) for name in names])
    layouts = []
    for idx in range(len(subjects)):
        prefix = f"fmri_embed.slots.{idx}."
        gather = weights[prefix + "gather_tok"].numpy()
        roi = weights[prefix + "token_roi"].numpy()
        n_tokens, width = gather.shape
        n_voxels = weights[prefix + "read_w"].shape[0]
        if not np.array_equal(np.sort(gather[gather >= 0]), np.arange(n_voxels)):
            raise ValueError(f"Invalid voxel map for {subjects[idx]}")
        layouts.append(FMRITokenLayout(gather_idx=gather.ravel(), token_roi=roi,
                                       token_stage=stages[roi], chunk=width, num_tokens=n_tokens,
                                       n_voxels=n_voxels, roi_names=names, n_rois=len(names)))
    image_specs = [{"name": "dinov3", "in_dim": weights["image_embed.dinov3.proj.weight"].shape[1],
                    "num_patches": weights["image_embed.dinov3.pos"].shape[0]}]
    model = FourMBrain(image_specs, None, cfg.model, fmri_layouts=layouts, n_subjects=len(subjects),
                       n_rois=len(names), caption_spec=record["caption_spec"])
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), subjects


def _region_tokens(model, subject_index, roi):
    if not 0 <= subject_index < model.n_subjects or roi not in model.roi_names:
        raise ValueError(f"Unknown subject index {subject_index} or ROI {roi!r}")
    slot = model.fmri_embed.slots[subject_index]
    visible = slot.token_roi == model.roi_names.index(roi)
    if not visible.any() or visible.all():
        raise ValueError(f"{roi} must have source and complementary targets for this participant")
    return slot, visible


def source_voxels(model, subject_index, roi="V1"):
    """Sorted indices into the prepared participant-specific fMRI vector."""
    slot, visible = _region_tokens(model, subject_index, roi)
    gather = slot.gather_tok[visible]
    return gather[gather >= 0].sort().values.cpu().numpy()


@torch.inference_mode()
def predict_region(model, subject_index, image_tokens, source_values, roi="V1"):
    """Compare image-only and image-plus-ROI predictions on identical targets.

    image_tokens is one (196, 384) raw DINOv3 patch array. source_values contains
    only the selected ROI's betas in source_voxels() order. Returned indices
    address the same participant's cleaned voxel vector, in ascending order.
    """
    slot, visible = _region_tokens(model, subject_index, roi)
    device = slot.pos.device
    tokens = torch.as_tensor(image_tokens, dtype=torch.float32, device=device)
    values = torch.as_tensor(source_values, dtype=torch.float32, device=device)
    src = source_voxels(model, subject_index, roi)
    expected = (model.image_embed["dinov3"].num_tokens, model.image_embed["dinov3"].proj.in_features)
    if tuple(tokens.shape) != expected or tuple(values.shape) != (len(src),):
        raise ValueError(f"Expected image_tokens {expected} and source_values ({len(src)},)")
    if not torch.isfinite(tokens).all() or not torch.isfinite(values).all():
        raise ValueError("Inputs must contain finite values.")
    brain = values.new_zeros((1, slot.n_voxels))
    brain[0, torch.as_tensor(src, device=device)] = values
    batch = {"subject_idx": subject_index, "fmri": brain,
             "modalities": {"dinov3": {"tokens": tokens.unsqueeze(0)}}}
    target = (~visible).nonzero().flatten()
    gather = slot.gather_tok[target]
    valid = gather >= 0
    indices, order = gather[valid].sort()
    result = {"target_indices": indices.cpu().numpy()}
    image_query = [("dinov3", None)]
    joint_query = [("fmri", visible.nonzero().flatten()), ("dinov3", None)]
    for key, encoder in (("image_only", image_query), ("image_and_roi", joint_query)):
        output = model.predict_plan(batch, {"enc": encoder, "dec": [("fmri", target)]})
        result[key] = output["preds"]["fmri"][0][valid][order].float().cpu().numpy()
    return result
