"""Build and validate the shareable Noema dataset from an authorized local acquisition."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from fmri_enc.config import load_config
from fmri_enc.data.brain import _cache_key, _legacy_rsquare_cache_key, _load_cache_pair, load_brain_data, setup_subject
from fmri_enc.data.splits import make_splits
from fmri_enc.data.vif_release import SCHEMA, SUBJECTS, digest, read
from fmri_enc.rois import build_fmri_token_layout
from prepare_data import fingerprint


ROOT = Path(__file__).resolve().parents[1]
CAPTION_CACHE = "task-images_desc-captions_human_allsub.h5"
CAPTION_TABLE = "task-images_desc-captions.csv"


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def file_record(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def source_data(cfg, data_dir, cached):
    if not cached:
        # A full explicit session list bypasses writes to the acquisition cache.
        sessions = list(setup_subject(data_dir, cfg.subject).get_sessions())
        return load_brain_data(cfg, sessions=sessions)
    for key in (_cache_key(cfg), _legacy_rsquare_cache_key(cfg)):
        base = data_dir / "cache"
        betas = base / f"brain_{cfg.subject}_{key}_betas.npy"
        meta = base / f"brain_{cfg.subject}_{key}_meta.pkl"
        if betas.is_file() and meta.is_file():
            return _load_cache_pair(betas, meta, label="trusted author cache", mmap_mode="r")
    raise FileNotFoundError(f"{cfg.subject}: trusted acquisition cache required")


def write_clean_betas(path, original, nc, found):
    # Mirror assemble._clean in bounded memory. Its first operation removes
    # every column that is NaN anywhere in the acquisition or noise ceiling.
    # Afterward its NaN-trial predicate is false for every surviving row.
    keep_vox = ~np.isnan(nc)
    for first in range(0, len(original), 256):
        keep_vox &= ~np.isnan(original[first:first+256]).any(axis=0)
    rows = np.where(found)[0]
    if not keep_vox.any() or not len(rows):
        raise ValueError("Empty trial or voxel population")
    copy = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(rows), int(keep_vox.sum())))
    for i in range(0, len(rows), 256):
        copy[i:i+256] = original[rows[i:i+256]][:, keep_vox]
    copy.flush()
    del copy
    cleaned = np.load(path, mmap_mode="r", allow_pickle=False)
    for i in range(0, len(rows), 256):
        if not np.array_equal(cleaned[i:i+256], original[rows[i:i+256]][:, keep_vox]):
            raise ValueError("On-disk beta values differ from the original cleaned acquisition")
    return cleaned, keep_vox


def subject_record(cfg, data_dir, dest, image_ids, expected_ids, checkpoint_roi_names, ood_reference, cached):
    from laion_fmri.splits import get_train_test_ids

    subject = cfg.subject
    folder = dest / "vif" / subject
    folder.mkdir()
    original, trials, nc, groups, source_mask, group_masks = source_data(cfg, data_dir, cached)
    kept = trials.label.astype(str).isin(image_ids).to_numpy()
    betas, keep_vox = write_clean_betas(folder / "betas.npy", original, nc, kept)
    del original
    trials = trials.loc[kept].reset_index(drop=True)
    nc = nc[keep_vox]
    masks = {name: value[keep_vox] for name, value in group_masks.items()}
    voxel_mask = source_mask.copy()
    voxel_mask[source_mask] = keep_vox
    train, val, test = make_splits(cfg, trials)
    _, ood_ids = get_train_test_ids("ood", pool="shared")
    ood = trials.label.astype(str).isin(ood_ids).to_numpy()
    if val.any() or not np.all(train.astype(int) + test.astype(int) + ood.astype(int) == 1):
        raise ValueError(f"{subject}: official TRAIN/TEST/OOD assignments differ")
    for split, selected in (("train", train), ("test", test)):
        if fingerprint(set(trials.label[selected])) != expected_ids[split]:
            raise ValueError(f"{subject}: {split} image set differs from the published protocol")
    # Bind all native voxel columns / OOD brain means and ceilings to the
    # original experiment as well as comparing the disk copy to its input.
    from hashlib import sha256
    def array_hash(values):
        x = np.ascontiguousarray(values, dtype="<f4")
        h = sha256(f"{x.dtype.str}{x.shape}".encode())
        h.update(x.tobytes())
        return h.hexdigest()
    labels = trials.label.astype(str).to_numpy()
    ood_means = np.stack([betas[labels == i].mean(0) for i in sorted(ood_ids)])
    if (betas.shape[1] != ood_reference["n_voxels"] or array_hash(ood_means) != ood_reference["target_sha256"]
            or array_hash(nc) != ood_reference["nc_sha256"]):
        raise ValueError(f"{subject}: brain axes, OOD means or ceilings differ from the archived study")
    roi_vocab = (checkpoint_roi_names, {name: i for i, name in enumerate(checkpoint_roi_names)})
    layout = build_fmri_token_layout(masks, betas.shape[1], voxels_per_token=80, roi_vocab=roi_vocab)
    # Only public trial-table columns supply stimulus identifiers. Exclude any
    # stimulus metadata CSV, image contents, and data acquisition access state.
    table = trials.loc[:, ["session", "session_id", "run", "beta_index", "label"]].copy()
    table.insert(0, "subject", subject)
    table.insert(1, "row", np.arange(len(table)))
    table.insert(2, "source_trial", np.flatnonzero(kept))
    table["split"] = np.select([train, test], ["train", "test"], default="ood")
    table.to_csv(folder / "trials.csv", index=False)
    np.savez_compressed(folder / "voxels.npz", noise_ceiling=nc, voxel_mask=voxel_mask,
                        gather_idx=layout.gather_idx.reshape(layout.num_tokens, layout.chunk),
                        token_roi=layout.token_roi, token_stage=layout.token_stage,
                        roi_names=np.asarray(checkpoint_roi_names), **{"roi_"+g:v for g,v in masks.items()})
    counts = {name: {"trials": int(mask.sum()), "images": int(trials.label[mask].nunique())}
              for name, mask in (("train", train), ("test", test), ("ood", ood))}
    files = {f: file_record(folder / f) for f in ("betas.npy", "voxels.npz", "trials.csv")}
    manifest = {"schema": SCHEMA, "subject": subject, "brain_configuration": _cache_key(cfg),
                "normalization": "per-session per-voxel z-score, float32, before cleaning, population SD; zero SD replaced by one",
                "noise_ceiling": "NoiseceilingAllrep fraction; minimum 0.2", "mask_source": "rsquare",
                "shape": list(betas.shape), "splits": counts, "roi_groups": groups, "files": files}
    write_json(folder / "manifest.json", manifest)
    disk, disk_trials, disk_nc, disk_groups, disk_voxel_mask, disk_masks = read(folder, _cache_key(cfg))
    if not (disk.shape == betas.shape and np.array_equal(disk_nc, nc)
            and np.array_equal(disk_voxel_mask, voxel_mask) and disk_groups == groups
            and all(np.array_equal(masks[k], v) for k,v in disk_masks.items())
            and disk_trials.equals(table)):
        raise ValueError(f"{subject}: on-disk records differ from cleaned original")
    print(f"{subject} verified every sample in {betas.shape}, {counts}", flush=True)
    return {"shape": list(betas.shape), "splits": counts, "manifest_sha256": digest(folder / "manifest.json")}


def build(args):
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "vif").mkdir()
    (dest / "nsd").mkdir()
    cfg = load_config(ROOT / "configs/laion.yaml")
    data_dir = args.data_dir.resolve()
    cfg.data.data_dir = str(data_dir)
    expected = json.loads((ROOT / "configs/precompute/paper_image_ids.json").read_text())
    frozen = json.loads((ROOT / "checkpoints.json").read_text())["laion-fmri"]
    ood = json.loads((ROOT / "reference/analyses/ood_bindings.json").read_text())["subjects"]
    shared = data_dir / "stimuli"
    with h5py.File(shared / CAPTION_CACHE) as f:
        ids = set(f["image_ids"].asstr()[:])
        if (fingerprint(ids) != expected["laion"]["image_ids_sha256"] or f.attrs["sources"] != "human"
                or set(f) != {"image_ids", "caption_ids", "caption_valid"} or f["caption_ids"].shape != (25052,5,34)):
            raise ValueError("Expected exactly the paper's human caption token cache")
    shutil.copyfile(shared / CAPTION_CACHE, dest / "vif/captions.h5")
    with (shared / CAPTION_TABLE).open(newline="") as inp, (dest / "vif/human_captions.csv").open("x", newline="") as out:
        columns = ["image_name", "caption_idx", "source", "caption"]
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        human_images = set()
        n_human = 0
        for row in csv.DictReader(inp):
            if row["source"] == "human" and row["image_name"] in ids:
                writer.writerow({k: row[k] for k in columns})
                n_human += 1
                human_images.add(row["image_name"])
        if human_images != ids:
            raise ValueError("Incomplete public human caption coverage")
    participants = {}
    for subject in SUBJECTS:
        cfg.subject = subject
        participants[subject] = subject_record(cfg, data_dir, dest, ids, expected["laion"]["subjects"][subject],
                                              frozen["roi_names"], ood[subject], args.cached)
    nsd = {"subjects": expected["nsd"]["subjects"], "unique_ids_sha256": expected["nsd"]["image_ids_sha256"],
           "cache_images": expected["nsd"]["cache_images"], "train_images_per_participant": 9000,
           "test_images_per_participant": 1000, "dataset_revision": "26421f100e4c6012a35ecadb272a0ec1d999202d",
           "sources": {"agreement": "https://naturalscenesdataset.org/", "mindeye2": "https://huggingface.co/datasets/pscotti/mindeyev2",
                       "official_maps": "https://natural-scenes-dataset.s3.amazonaws.com/", "coco_captions": "https://cocodataset.org/#download"},
           "commands_from_noema_checkout": ["bash scripts/prepare_sources.sh models", "bash scripts/prepare_sources.sh nsd",
                                            "python scripts/prepare_data.py nsd captions", "python scripts/prepare_data.py nsd features",
                                            "python scripts/prepare_data.py nsd check"]}
    write_json(dest / "nsd/reconstruction.json", nsd)
    shutil.copyfile(ROOT / "docs/dataset_card.md", dest / "README.md")
    write_json(dest / "manifest.json", {"schema": SCHEMA, "participants": participants, "n_human_captions": n_human,
               "files": {rel: file_record(dest / rel) for rel in ("vif/captions.h5", "vif/human_captions.csv", "nsd/reconstruction.json")}})
    print("Wrote", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory for the Hugging Face dataset")
    p.add_argument("--cached", action="store_true", help="Require existing trusted acquisition caches for every participant")
    build(p.parse_args())
