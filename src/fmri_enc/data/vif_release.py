"""Read Noema's public-format ViF records without unpickling data from the Hub."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCHEMA = "noema-vif-single-trial-v1"
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
FILES = ("betas.npy", "voxels.npz", "trials.csv")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def subject_folder(data_dir, subject):
    if subject not in SUBJECTS:
        return None
    folder = Path(data_dir) / "noema" / "vif" / subject
    return folder if (folder / "manifest.json").is_file() else None


def read(folder, key, verify=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["schema"] != SCHEMA or manifest["subject"] != folder.name
            or manifest["brain_configuration"] != key):
        raise ValueError(f"{folder}: incompatible paper brain configuration")
    if set(manifest["files"]) != set(FILES):
        raise ValueError(f"{folder}: incomplete participant manifest")
    for name in FILES:
        path = folder / name
        record = manifest["files"][name]
        if path.stat().st_size != record["bytes"] or (verify and digest(path) != record["sha256"]):
            raise ValueError(f"{path}: size or SHA-256 differs from manifest")
    betas = np.load(folder / "betas.npy", mmap_mode="r", allow_pickle=False)
    trials = pd.read_csv(folder / "trials.csv", keep_default_na=False)
    with np.load(folder / "voxels.npz", allow_pickle=False) as voxels:
        mask = voxels["voxel_mask"]
        nc = voxels["noise_ceiling"]
        groups = manifest["roi_groups"]
        roi_masks = {name: voxels["roi_" + name] for name in groups}
    if (betas.shape != tuple(manifest["shape"]) or betas.dtype != np.float32
            or len(trials) != len(betas) or nc.shape != (betas.shape[1],)
            or mask.dtype != bool or mask.sum() != len(nc)
            or any(v.dtype != bool or v.shape != nc.shape for v in roi_masks.values())):
        raise ValueError(f"{folder}: inconsistent trial or voxel axes")
    if not np.array_equal(trials.row.to_numpy(), np.arange(len(trials))) or not trials.subject.eq(folder.name).all():
        raise ValueError(f"{folder}: unexpected participant or trial row order")
    return betas, trials, nc, groups, mask, roi_masks
