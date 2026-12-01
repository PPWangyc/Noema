"""Predict from a synthetic fixture or from a prepared participant and image."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noema import load_checkpoint, predict_region, source_voxels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("laion", "vif", "nsd"), required=True)
    p.add_argument("--subject", help="Participant ID (defaults to the first trained participant).")
    p.add_argument("--roi", default="V1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--inputs", type=Path, help="NPZ with image_tokens and source_values; omit for the synthetic example.")
    p.add_argument("--output", type=Path, help="Save predictions and voxel indices in a new NPZ file.")
    args = p.parse_args()
    model, subjects = load_checkpoint(args.dataset, ROOT, args.device)
    subject = args.subject or subjects[0]
    if subject not in subjects:
        p.error(f"Choose a trained participant from {subjects}")
    sid = subjects.index(subject)
    source = source_voxels(model, sid, args.roi)
    if args.inputs:
        with np.load(args.inputs, allow_pickle=False) as archive:
            patches, values = archive["image_tokens"], archive["source_values"]
    else:
        rng = np.random.default_rng(0)
        patches = rng.standard_normal((196, 384), dtype=np.float32)
        values = rng.standard_normal(len(source), dtype=np.float32)
    result = predict_region(model, sid, patches, values, args.roi)
    print(f"{subject} | {args.roi}: {len(source)} source voxels, {len(result['target_indices'])} held-out voxels")
    print("First three image-only predictions:", result["image_only"][:3])
    print("First three image + ROI predictions:", result["image_and_roi"][:3])
    if args.output:
        with args.output.open("xb") as f:
            np.savez(f, source_indices=source, **result)


if __name__ == "__main__":
    main()
