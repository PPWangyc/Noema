"""Build paper feature/caption caches or check cached inputs against the paper runs."""

import argparse
import errno
import hashlib
import json
import os
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

from fmri_enc.config import load_config


def require(value, message):
    if not value:
        raise ValueError(message)


def fingerprint(ids):
    """SHA-256 of UTF-8, lexicographically sorted IDs joined with LF, no trailing LF."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def check_splits(subject, train, test, expected):
    train, test = set(train), set(test)
    require(not train.intersection(test), f"{subject}: TRAIN and TEST overlap")
    for split, labels in (("train", train), ("test", test)):
        require(fingerprint(labels) == expected[split],
                f"{subject}: {split} image set differs from the paper")
    print(f"{subject}: {len(train)} TRAIN / {len(test)} TEST images")


def install_caption(source, target, allowed_digests):
    """Install once, including when the snapshot cache and data directory are on different mounts."""
    from fmri_enc.data.vif_release import digest

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            os.link(source, target)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            with NamedTemporaryFile(dir=target.parent) as tmp, source.open("rb") as inp:
                shutil.copyfileobj(inp, tmp)
                tmp.flush()
                os.link(tmp.name, target)
    except FileExistsError:
        require(digest(target) in allowed_digests, f"Different existing file at {target}")


def verify_snapshot(data, *, install=False):
    from fmri_enc.data.brain import _cache_key
    from fmri_enc.data.vif_release import SCHEMA, SUBJECTS, digest, read

    snapshot = data / "noema"
    manifest = json.loads((snapshot / "manifest.json").read_text())
    require(manifest["schema"] == SCHEMA and set(manifest["participants"]) == set(SUBJECTS),
            "Expected the complete five-participant ViF snapshot")
    cfg = load_config("configs/laion.yaml")
    for subject in SUBJECTS:
        folder = snapshot / "vif" / subject
        require(digest(folder / "manifest.json") == manifest["participants"][subject]["manifest_sha256"],
                f"{subject}: participant manifest digest mismatch")
        cfg.subject = subject
        _, trials, _, _, _, _ = read(folder, _cache_key(cfg), verify=install)
        expected = json.loads(Path("configs/precompute/paper_image_ids.json").read_text())["laion"]["subjects"][subject]
        check_splits(subject, trials.label[trials.split == "train"], trials.label[trials.split == "test"], expected)
    for source, target in [("vif/captions.h5", "task-images_desc-captions_human_allsub.h5"),
                           ("vif/human_captions.csv", "task-images_desc-captions.csv")]:
        path = snapshot / source
        sig = manifest["files"][source]["sha256"]
        require(digest(path) == sig, f"Wrong digest for {path}")
        if install:
            dest = data / "stimuli" / target
            allowed = {sig}
            if source.endswith(".csv"):
                # An acquisition checkout can already have the merged public
                # CSV, including the AI rows filtered from this snapshot.
                allowed.add("5fda4794844380c2f52523594a3e8985a596ee9cfef7652b6da2cdfc41c5c204")
            install_caption(path, dest, allowed)
    if install:
        print("Verified all five ViF beta arrays and installed both human-caption files.")


def check_laion(data, expected, cached_images):
    from laion_fmri.splits import get_train_test_ids

    shared = set().union(*get_train_test_ids("tau", pool="shared"))
    for subject, split in expected.items():
        root = data / "derivatives/glmsingle-tedana" / subject
        tables = sorted(root.glob("ses-*/func/*_desc-SingletrialBetas_trials.tsv"))
        require(len(tables) == 30, f"{subject}: expected 30 session trial tables in {root}")
        require(any(root.glob("*_desc-NoiseceilingAllrep_statmap.nii.gz")), f"{subject}: missing NC map")
        require(any(root.glob("*_desc-R2mean_statmap.nii.gz")), f"{subject}: missing R2mean map")
        require((data / "derivatives/rois" / subject).is_dir(), f"{subject}: missing ROI directory")
        image_ids = set()
        for table in tables:
            session = pd.read_csv(table, sep="\t")
            betas = list(table.parent.glob("*_stat-effect_desc-SingletrialBetas_statmap.nii.gz"))
            require(len(betas) == 1, f"{table}: expected one single-trial beta volume")
            require(nib.load(betas[0]).shape[-1] == len(session), f"{table}: beta rows differ")
            require(session.run.is_monotonic_increasing and
                    np.array_equal(session.beta_index, session.groupby("run", sort=False).cumcount()),
                    f"{table}: beta_index does not match NIfTI trial order")
            image_ids.update(session.label)
        require(image_ids <= cached_images, f"{subject}: a trial has no cached image")
        pool = set().union(*get_train_test_ids("tau", pool=subject))
        check_splits(subject, image_ids & (pool - shared), image_ids & shared, split)


def check_nsd(data, expected, cached_images):
    from fmri_enc.data.nsd import _check_voxel_order, _paths, roi_masks

    root = data / "nsd/source"
    meta = pd.read_csv(root / "coco/nsd_stim_info_merged.csv")
    require(np.array_equal(meta.nsdId, np.arange(73000)), "Unexpected NSD image order")
    for subject, split in expected.items():
        s = int(subject[-2:])
        paths = _paths(root, s)
        with h5py.File(paths["betas"]) as f:
            shape = f["betas"].shape
        require(shape[0] == 30000, f"{subject}: unexpected beta row count")
        voxel_indices = np.flatnonzero(np.asarray(nib.load(paths["roi_dir"] / "nsdgeneral.nii.gz").dataobj) > 0)
        require(len(voxel_indices) == shape[1], f"{subject}: nsdgeneral voxel count differs")
        _, masks = roi_masks(root, s, voxel_indices, report_all_rois=True)
        _check_voxel_order(paths, s, masks)
        for tar in [*(paths["wds"] / "train" / f"{i}.tar" for i in range(40)),
                    paths["wds"] / "new_test/0.tar"]:
            require(tar.is_file(), f"{subject}: missing {tar}")
        seen = meta[meta[f"subject{s}"] == 1]
        train = {f"nsd{i:05d}" for i in seen.loc[~seen.shared1000, "nsdId"]}
        test = {f"nsd{i:05d}" for i in seen.loc[seen.shared1000, "nsdId"]}
        require(train | test <= cached_images, f"{subject}: a trial has no cached image")
        check_splits(subject, train, test, split)


def check(dataset, data):
    expected = json.loads(Path("configs/precompute/paper_image_ids.json").read_text())[dataset]
    cfg = load_config(f"configs/{dataset}.yaml")
    modalities = cfg.data.modalities
    feature = data / Path(modalities.dinov3.cache_path).relative_to("data")
    caption = data / Path(modalities.caption.cache_path).relative_to("data")
    n = expected["cache_images"]
    with h5py.File(feature) as f, h5py.File(caption) as c:
        image_ids = set(f["image_ids"].asstr()[:])
        require(f["image_ids"].shape == (n,) and len(image_ids) == n and fingerprint(image_ids) == expected["image_ids_sha256"],
                f"{feature}: image IDs differ from the paper cache")
        require(f["patch_tokens"].shape == (n, 196, 384) and f["cls_token"].shape == (n, 384),
                f"{feature}: unexpected feature shapes")
        require(f["patch_tokens"].dtype == np.float16 and f["cls_token"].dtype == np.float16,
                f"{feature}: expected float16 features")
        require(f.attrs.get("model_id") == "facebook/dinov3-vits16-pretrain-lvd1689m" and
                f.attrs.get("num_special_tokens") == 5 and f.attrs.get("image_size") == 224,
                f"{feature}: unexpected model or feature extraction geometry")
        sample = np.asarray(f["patch_tokens"][[0, n // 2, n - 1]], dtype="<f2")
        require(np.isfinite(sample).all(), f"{feature}: nonfinite sampled image features")
        digest = hashlib.sha256(sample.tobytes()).hexdigest()
        if digest == expected["sampled_patch_tokens_sha256"]:
            print("Sampled DINOv3 patch values match the paper cache.")
        else:
            print("Sampled DINOv3 patch values differ from the paper cache. "
                  "The Table 1 comparison will report the effect on the scores. See docs/data.md.")
        require(np.array_equal(f["image_ids"].asstr()[:], c["image_ids"].asstr()[:]),
                f"{caption}: row order differs from the feature cache")
        refs = 5 if dataset == "laion" else 7
        require(c["caption_ids"].shape == (n, refs, 34) and c["caption_valid"].shape == (n, refs),
                f"{caption}: unexpected caption shapes")
        for key, value in {"sources": "human", "bos_id": 0, "eos_id": 2, "pad_id": 1, "vocab_size": 30527}.items():
            require(c.attrs.get(key) == value, f"{caption}: unexpected {key}")
        require(c["caption_valid"][:].any(axis=1).all(), f"{caption}: missing human reference")
    if dataset == "nsd":
        check_nsd(data, expected["subjects"], image_ids)
    else:
        if (data / "noema/manifest.json").is_file():
            verify_snapshot(data)
        else:
            check_laion(data, expected["subjects"], image_ids)
    print(f"Checked both caches ({n} images), brain input headers and paper split IDs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("vif", "laion", "nsd"))
    parser.add_argument("stage", choices=("features", "captions", "check", "install"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Read prepared data here for the check or install stage (default: data).")
    args = parser.parse_args()
    if args.dataset == "vif":
        args.dataset = "laion"
    if args.stage == "install":
        if args.dataset != "laion":
            parser.error("NSD is acquired directly. The install stage accepts only ViF.")
        verify_snapshot(args.data_dir, install=True)
        return
    if args.stage == "check":
        check(args.dataset, args.data_dir)
        return
    if args.data_dir != Path("data"):
        parser.error("--data-dir applies to the read-only check stage")
    cfg = load_config(f"configs/precompute/{args.dataset}_{args.stage}.yaml")
    if args.stage == "features":
        from fmri_enc.backbone import precompute_features
        precompute_features(cfg)
    else:
        from fmri_enc.data.captions import precompute_captions
        precompute_captions(cfg)


if __name__ == "__main__":
    main()
