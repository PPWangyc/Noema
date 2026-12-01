"""NSD brain data and stimuli from the official MindEye2 release.

Selected by ``cfg.data.dataset: nsd``; :func:`fmri_enc.data.brain.load_brain_data`
dispatches here to assemble single-trial brain inputs. The data come from
``pscotti/mindeyev2`` and the official NSD release and are staged under ``cfg.data.nsd_root``::

    mindeyev2/betas_all_subj0S_fp32_renorm.hdf5    betas (750 * sessions, V) f32
    mindeyev2/wds/subj0S/train/<session-1>.tar     per-trial behav (1, 17)
    mindeyev2/wds/subj0S/new_test/0.tar            the shared1000 TEST trials
    mindeyev2/brain_region_masks.hdf5              V1-V4 masks over the V voxels
    mindeyev2/coco_images_224_float16.hdf5         images (73000, 3, 224, 224)
    nsddata/ppdata/subj0S/func1pt8mm/roi/*.nii.gz  NSD ROI volumes

The betas are single trials of ``betas_fithrf_GLMdenoise_RR`` that MindEye2
z-scored once per voxel over all sessions with non-shared1000 statistics; no
further normalization is applied here. Their columns are the nsdgeneral
voxels in C-order ``flatnonzero`` of the (X, Y, Z) mask -- checked at load
time against the release's own V1-V4 masks. Trial labels are
``nsd{index:05d}`` with the 0-based 73k NSD image index.
"""

import io
import re
import tarfile
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

# Sessions actually acquired per subject (NSD; MindEye2 Train.ipynb).
SESSIONS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}
TRIALS_PER_SESSION = 750
NSD_SHARED1000 = "nsd_shared1000"

# behav.npy columns (mindeyev2 README): 73k index, session, run, trial in
# run, global trial (row of the betas file), shared1000 flag.
_B_IMAGE, _B_SESSION, _B_RUN, _B_TRIAL, _B_GLOBAL, _B_SHARED = 0, 2, 3, 4, 5, 16

# Project ROI name -> (NSD atlas, labels). V1-V4 come from prf-visualrois, as
# MindEye2's brain_region_masks.hdf5 does; names follow fmri_enc.rois so the
# fMRI tokenizer stages and per-ROI reports line up with LAION-fMRI.
CANONICAL_ROIS = {
    "V1": ("prf-visualrois", ("V1v", "V1d")),
    "V2": ("prf-visualrois", ("V2v", "V2d")),
    "V3": ("prf-visualrois", ("V3v", "V3d")),
    "V4": ("prf-visualrois", ("hV4",)),
    "LOC": ("Kastner2015", ("LO1", "LO2")),
    "FFA": ("floc-faces", ("FFA-1", "FFA-2")),
    "PPA": ("floc-places", ("PPA",)),
}
# Added with ``report_all_rois``; an ROI with no nsdgeneral voxels is dropped.
EXTRA_ROIS = {
    "OFA": ("floc-faces", ("OFA",)),
    "aTLfaces": ("floc-faces", ("aTL-faces",)),
    "mTLfaces": ("floc-faces", ("mTL-faces",)),
    "EBA": ("floc-bodies", ("EBA",)),
    "FBA": ("floc-bodies", ("FBA-1", "FBA-2")),
    "mTLbodies": ("floc-bodies", ("mTL-bodies",)),
    "OPA": ("floc-places", ("OPA",)),
    "RSC": ("floc-places", ("RSC",)),
    "OWFA": ("floc-words", ("OWFA",)),
    "VWFA1": ("floc-words", ("VWFA-1",)),
    "VWFA2": ("floc-words", ("VWFA-2",)),
    "mfswords": ("floc-words", ("mfs-words",)),
    "mTLwords": ("floc-words", ("mTL-words",)),
    **{n: ("Kastner2015", (n,)) for n in (
        "VO1", "VO2", "PHC1", "PHC2", "TO1", "TO2", "V3A", "V3B",
        "IPS0", "IPS1", "IPS2", "IPS3", "IPS4", "IPS5", "SPL1", "FEF")},
}


def subject_number(subject):
    """``'subj01'`` -> 1 (NSD naming, as in MindEye2)."""
    m = re.fullmatch(r"subj0([1-8])", str(subject))
    if not m:
        raise ValueError(f"NSD subject must be 'subj01'..'subj08', got {subject!r}")
    return int(m.group(1))


def image_label(index):
    """Trial/feature-cache label of one 0-based 73k NSD image index."""
    return f"nsd{int(index):05d}"


def _images_path(nsd_root):
    return Path(nsd_root).expanduser() / "mindeyev2" / "coco_images_224_float16.hdf5"


def _paths(nsd_root, s):
    root = Path(nsd_root).expanduser()
    me = root / "mindeyev2"
    return dict(
        betas=me / f"betas_all_subj0{s}_fp32_renorm.hdf5",
        wds=me / "wds" / f"subj0{s}",
        region_masks=me / "brain_region_masks.hdf5",
        roi_dir=root / "nsddata" / "ppdata" / f"subj0{s}" / "func1pt8mm" / "roi",
        ctab_dir=root / "nsddata" / "freesurfer" / f"subj0{s}" / "label")


def _read_behav(tar_path):
    rows = []
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name.endswith(".behav.npy"):
                rows.append(np.load(io.BytesIO(t.extractfile(m).read())).reshape(-1))
    if not rows:
        raise ValueError(f"no behav records in {tar_path}")
    return np.stack(rows)                                    # (n_trials, 17)


def load_trials(nsd_root, s):
    """One row per acquired trial of subject ``s``, in betas-row order.

    Columns: ``label``, ``image_index`` (73k), ``session_id``, ``run``,
    ``trial`` (within run), ``global_trial`` (betas row), ``shared1000`` and
    ``nsd_split`` (``train`` from ``wds/train``, ``test`` from
    ``wds/new_test``). Raises unless the two splits tile every betas row and
    TRAIN holds no shared1000 image.
    """
    p = _paths(nsd_root, s)
    n_ses = SESSIONS[s]
    parts = []
    for split, tars in (("train", [p["wds"] / "train" / f"{i}.tar" for i in range(n_ses)]),
                        ("test", [p["wds"] / "new_test" / "0.tar"])):
        for tar in tars:
            b = _read_behav(tar).astype(np.int64)
            parts.append(pd.DataFrame({
                "image_index": b[:, _B_IMAGE], "session_id": b[:, _B_SESSION],
                "run": b[:, _B_RUN], "trial": b[:, _B_TRIAL],
                "global_trial": b[:, _B_GLOBAL],
                "shared1000": b[:, _B_SHARED].astype(bool), "nsd_split": split}))
    trials = pd.concat(parts, ignore_index=True).sort_values("global_trial")
    trials = trials.reset_index(drop=True)
    n = n_ses * TRIALS_PER_SESSION
    if not np.array_equal(trials["global_trial"].to_numpy(), np.arange(n)):
        raise ValueError(f"subj0{s}: wds train + new_test do not tile the {n} betas rows")
    is_train = trials["nsd_split"].to_numpy() == "train"
    if trials["shared1000"].to_numpy()[is_train].any():
        raise ValueError(f"subj0{s}: a shared1000 image is in TRAIN")
    if not trials["shared1000"].to_numpy()[~is_train].all():
        raise ValueError(f"subj0{s}: a TEST image is not in shared1000")
    trials.insert(0, "label", [image_label(i) for i in trials["image_index"]])
    return trials


def _ctab(path):
    names = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            idx, name = line.split()[:2]
            names[name] = int(idx)
    return names


def roi_masks(nsd_root, s, voxel_index, report_all_rois=False):
    """``(groups, group_voxel_masks)`` over the nsdgeneral voxels.

    ``voxel_index`` holds the flat C-order (X, Y, Z) index of every betas
    column. ``groups`` maps an ROI name to its ``atlas:label`` members.
    """
    p = _paths(nsd_root, s)
    table = dict(CANONICAL_ROIS, **(EXTRA_ROIS if report_all_rois else {}))
    volumes = {}
    groups, masks = {}, {}
    for name, (atlas, labels) in table.items():
        if atlas not in volumes:
            vol = np.asarray(nib.load(p["roi_dir"] / f"{atlas}.nii.gz").dataobj)
            volumes[atlas] = (vol.ravel()[voxel_index].astype(np.int64),
                              _ctab(p["ctab_dir"] / f"{atlas}.mgz.ctab"))
        lab, ctab = volumes[atlas]
        mask = np.isin(lab, [ctab[x] for x in labels])
        if mask.any():
            groups[name] = [f"{atlas}:{x}" for x in labels]
            masks[name] = mask
    return groups, masks


def _check_voxel_order(p, s, masks):
    """Our V1-V4 must equal MindEye2's, or the voxel order is wrong."""
    with h5py.File(p["region_masks"], "r") as f:
        for name in ("V1", "V2", "V3", "V4"):
            ref = f[f"subj0{s}/{name}"][:].astype(bool)
            if not np.array_equal(ref, masks.get(name, np.zeros_like(ref))):
                raise ValueError(
                    f"subj0{s} {name}: NSD prf labels disagree with MindEye2's "
                    "brain_region_masks; the betas voxel order is not C-order nsdgeneral")


def noise_ceiling(betas, trials):
    """Per-voxel noise ceiling (fraction) for input-side-averaged TEST images.

    NSD's ncsnr (Allen et al., 2022) from TRAIN images with three trials:
    noise variance = mean within-image variance (ddof 1), signal variance =
    max(0, total TRAIN-trial variance - noise variance). The ceiling for TEST
    images averaged over n_i trials is ncsnr^2 / (ncsnr^2 + mean_i(1 / n_i)).
    TEST trials are not used.
    """
    is_train = trials["nsd_split"].to_numpy() == "train"
    img = trials["image_index"].to_numpy()
    ids, counts = np.unique(img[is_train], return_counts=True)
    full_ids = ids[counts == 3]
    rows = np.flatnonzero(is_train & np.isin(img, full_ids))
    rows = rows[np.argsort(img[rows], kind="stable")]      # 3 consecutive rows per image
    train_rows = np.flatnonzero(is_train)
    noise_var = np.empty(betas.shape[1])
    total_var = np.empty(betas.shape[1])
    for v0 in range(0, betas.shape[1], 2048):                # voxel blocks bound memory
        v = slice(v0, v0 + 2048)
        y = betas[rows, v].astype(np.float64).reshape(len(full_ids), 3, -1)
        noise_var[v] = y.var(axis=1, ddof=1).mean(axis=0)
        total_var[v] = betas[train_rows, v].astype(np.float64).var(axis=0)
    signal_var = np.maximum(total_var - noise_var, 0.0)
    ncsnr2 = signal_var / np.maximum(noise_var, 1e-12)
    _, test_counts = np.unique(img[~is_train], return_counts=True)
    inv_n = float(np.mean(1.0 / test_counts))
    return (ncsnr2 / (ncsnr2 + inv_n)).astype(np.float32)


def load_nsd_brain_data(cfg):
    """NSD counterpart of :func:`fmri_enc.data.brain.load_brain_data`.

    Needs ``cfg.subject`` (``subjNN``) and ``cfg.data.nsd_root``; optional
    ``report_all_rois`` and ``nc_threshold`` (default none: MindEye2's full
    nsdgeneral set). Returns ``(betas, trials, nc, groups, voxel_mask,
    group_voxel_masks)``; ``voxel_mask`` is over the nsdgeneral voxels.
    """
    s = subject_number(cfg.subject)
    p = _paths(cfg.data.nsd_root, s)
    trials = load_trials(cfg.data.nsd_root, s)
    with h5py.File(p["betas"], "r") as f:
        betas = f["betas"][:]                                # (750 * sessions, V) f32
    if betas.shape[0] != len(trials):
        raise ValueError(f"subj0{s}: betas rows {betas.shape[0]} != trials {len(trials)}")

    ng = np.asarray(nib.load(p["roi_dir"] / "nsdgeneral.nii.gz").dataobj) > 0
    voxel_index = np.flatnonzero(ng)                         # C-order over (X, Y, Z)
    if len(voxel_index) != betas.shape[1]:
        raise ValueError(f"subj0{s}: nsdgeneral has {len(voxel_index)} voxels, "
                         f"betas have {betas.shape[1]}")
    groups, gvm = roi_masks(cfg.data.nsd_root, s, voxel_index,
                            report_all_rois=bool(cfg.data.get("report_all_rois", False)))
    _check_voxel_order(p, s, gvm)
    nc = noise_ceiling(betas, trials)

    voxel_mask = np.ones(betas.shape[1], dtype=bool)
    threshold = cfg.data.get("nc_threshold")
    if threshold is not None:
        voxel_mask = nc >= float(threshold)
        print(f"  NC threshold {threshold}: {betas.shape[1]} -> {int(voxel_mask.sum())} voxels")
        betas, nc = betas[:, voxel_mask], nc[voxel_mask]
        gvm = {g: m[voxel_mask] for g, m in gvm.items()}
    print(f"  NSD subj0{s}: betas {betas.shape}, "
          f"{int((trials['nsd_split'] == 'train').sum())} TRAIN / "
          f"{int((trials['nsd_split'] == 'test').sum())} TEST trials; ROI groups: "
          + ", ".join(f"{g}({int(m.sum())})" for g, m in gvm.items()))
    return betas, trials, nc, groups, voxel_mask, gvm


def image_names(cfg):
    """Sorted labels of every image that ``cfg.data.subjects`` (or
    ``cfg.subject``) saw, TRAIN and TEST."""
    subjects = cfg.get("data", {}).get("subjects") or [cfg.subject]
    index = set()
    for subject in subjects:
        s = subject_number(subject)
        index.update(load_trials(cfg.data.nsd_root, s)["image_index"].tolist())
    return [image_label(i) for i in sorted(index)]


def coco_captions(nsd_root):
    """``{label -> [caption, ...]}`` for all 73k images: every human COCO 2017
    caption of the image's cocoId, in annotation-file order (slot 0 is the
    reference MindEye2 scores against). Reads ``coco/nsd_stim_info_merged.csv``
    and ``coco/captions_{train,val}2017.json`` under ``nsd_root``."""
    import json

    coco = Path(nsd_root).expanduser() / "coco"
    by_coco = {}
    for split in ("train2017", "val2017"):
        with open(coco / f"captions_{split}.json") as f:
            for a in json.load(f)["annotations"]:
                by_coco.setdefault(int(a["image_id"]), []).append(str(a["caption"]))
    stim = pd.read_csv(coco / "nsd_stim_info_merged.csv")
    if not np.array_equal(stim["nsdId"].to_numpy(), np.arange(len(stim))):
        raise ValueError("nsd_stim_info_merged.csv rows must be nsdId 0..N-1")
    return {image_label(i): by_coco.get(int(c), []) for i, c in enumerate(stim["cocoId"])}


def stimulus_images(cfg):
    """``(names, get_image)`` over every image the configured subjects saw.

    ``names`` are sorted trial labels; ``get_image(name)`` returns the
    release's 224 px image as an RGB PIL image (float16 [0, 1] -> uint8).
    """
    from PIL import Image

    names = image_names(cfg)
    images = h5py.File(_images_path(cfg.data.nsd_root), "r")["images"]  # open for the run

    def get_image(name):
        chw = images[int(name[3:])].astype(np.float32)       # (3, 224, 224) in [0, 1]
        hwc = np.clip(np.rint(chw.transpose(1, 2, 0) * 255), 0, 255).astype(np.uint8)
        return Image.fromarray(hwc, "RGB")

    return names, get_image
