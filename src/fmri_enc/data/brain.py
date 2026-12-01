"""Brain-data loading: betas / trials / noise ceiling, with a disk cache.

Decompressing 30 sessions of gzipped NIfTI betas (~33 GB) dominates the
wall time. :func:`load_brain_data` does that once and caches the
assembled arrays under ``<data_dir>/cache/``, so every later run (e.g.
a hyperparameter sweep, or one of the three ridge variants) skips the
decompression entirely. The cache key covers everything the result
depends on -- subject, NC config, ROI groups -- so it auto-invalidates
when those change.

Sequential session loading. Parallel decompression was tried but each
worker transiently holds a multi-GB volume in RAM and SIGKILL'd under
memory pressure; the cache pays the one-time cost just fine.
"""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import laion_fmri
from laion_fmri import load_subject

from fmri_enc.rois import ROI_GROUPS, resolve_rois

# Bump when the cached betas layout / preprocessing changes, to
# invalidate stale caches on disk.  Version 2 records the upstream
# LAION-fMRI brain-mask source explicitly; upstream changed its default from
# the historical R2mean mask to an anatomical mask, so relying on that default
# would silently change the voxel layout.
_CACHE_VERSION = 2
# Existing session-zscore caches retain v2/v1 identity. The optional no-zscore
# representation has a separate v3 key and must never read those legacy caches.
_UNNORMALIZED_CACHE_VERSION = 3
_DEFAULT_MASK_SOURCE = "rsquare"


def setup_subject(data_dir, subject):
    """Point laion_fmri at ``data_dir`` and return the subject handle.

    ``set_data_dir`` rewrites ``~/.config/laion_fmri/config.json`` (write-temp
    -then-rename), which fails with EDQUOT when the home **user quota** is full
    even though the filesystem has space. The written value is just the
    data_dir, so skip the write when it already matches (the read is quota-free).
    """
    # Persist an absolute path.  Configs intentionally use the portable
    # relative value ``data``; storing that relative value in LAION-fMRI's
    # process-global config would make it depend on the caller's cwd.
    data_dir = str(Path(data_dir).expanduser().resolve())
    try:
        current = laion_fmri.get_data_dir()
    except laion_fmri.DataDirNotSetError:
        current = None
    current = (str(Path(current).expanduser().resolve())
               if current is not None else None)
    if current != data_dir:
        laion_fmri.set_data_dir(data_dir)
    return load_subject(subject)


def _beta_normalization(cfg):
    """Project-side preprocessing, distinct from upstream GLMsingle fitting."""
    mode = cfg.data.get("beta_normalization", "session_zscore")
    if mode not in ("session_zscore", "none"):
        raise ValueError("data.beta_normalization must be 'session_zscore' or 'none'")
    return mode


def _cache_version(cfg):
    return (_CACHE_VERSION if _beta_normalization(cfg) == "session_zscore"
            else _UNNORMALIZED_CACHE_VERSION)


def _load_session(sub, ses, voxel_mask, mask_source,
                  beta_normalization="session_zscore"):
    """Decompress one session, optionally retaining GLMsingle beta units."""
    if beta_normalization not in ("session_zscore", "none"):
        raise ValueError("invalid beta_normalization")
    b = sub.get_betas(
        session=ses, mask=voxel_mask, mask_source=mask_source,
    ).astype(np.float32)
    if beta_normalization == "session_zscore":
        mu = np.nanmean(b, axis=0, keepdims=True)
        sd = np.nanstd(b, axis=0, keepdims=True)
        sd[sd == 0] = 1.0                          # guard zero-variance voxels
        b = (b - mu) / sd
    t = sub.get_trial_info(session=ses).copy()
    t["session_id"] = ses
    return b, t


def _mask_source(cfg):
    """Validated LAION-fMRI brain-mask source for this configuration."""
    source = str(cfg.data.get("mask_source", _DEFAULT_MASK_SOURCE))
    if source not in ("rsquare", "anatomical"):
        raise ValueError(
            "data.mask_source must be 'rsquare' or 'anatomical'; "
            f"got {source!r}.")
    return source


def _cache_payload(cfg, *, version, include_mask_source):
    """Fields that define one assembled brain-cache layout."""
    payload = {
        "v": version,
        "subject": cfg.subject,
        "nc_desc": cfg.data.nc_desc,
        "nc_threshold": cfg.data.get("nc_threshold"),
        "use_all_brain": bool(cfg.data.get("use_all_brain", False)),
        "report_all_rois": bool(cfg.data.get("report_all_rois", False)),
        "roi_groups": ROI_GROUPS,
    }
    if include_mask_source:
        payload["mask_source"] = _mask_source(cfg)
    if version >= _UNNORMALIZED_CACHE_VERSION:
        payload["beta_normalization"] = _beta_normalization(cfg)
    return payload


def _hash_payload(payload):
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.md5(blob).hexdigest()[:10]


def _cache_key(cfg):
    """Short hash over everything the current cached betas depend on."""
    return _hash_payload(_cache_payload(
        cfg, version=_cache_version(cfg), include_mask_source=True))


def _legacy_rsquare_cache_key(cfg):
    """Version-1 key used before ``mask_source`` became explicit.

    All version-1 caches in this project were built from the R2mean-derived
    mask.  Keeping a read-only fallback lets an already validated Torch-side
    cache be transferred to SC without renaming or rebuilding it.  New writes
    always use the version-2 key and provenance metadata.
    """
    return _hash_payload(_cache_payload(
        cfg, version=1, include_mask_source=False))


def _load_cache_pair(betas_path, meta_path, *, label,
                     beta_normalization="session_zscore", mmap_mode=None):
    """Load and minimally validate one brain-cache pair."""
    print(f"  [cache] {label} -> {betas_path.name}")
    betas = np.load(betas_path, mmap_mode=mmap_mode, allow_pickle=False)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    if meta.get("beta_normalization", "session_zscore") != beta_normalization:
        raise ValueError("brain cache beta_normalization differs from requested data")
    if (beta_normalization == "none"
            and meta.get("cache_version") != _UNNORMALIZED_CACHE_VERSION):
        raise ValueError("unnormalized brain cache requires explicit v3 provenance")
    if betas.ndim != 2:
        raise ValueError(
            f"brain cache {betas_path} must be 2-D, got {betas.shape}.")
    n_trials, n_voxels = betas.shape
    if len(meta["trials"]) != n_trials or len(meta["nc"]) != n_voxels:
        raise ValueError(
            f"brain cache pair is inconsistent: betas={betas.shape}, "
            f"trials={len(meta['trials'])}, nc={len(meta['nc'])}.")
    for name, mask in meta["group_voxel_masks"].items():
        if len(mask) != n_voxels:
            raise ValueError(
                f"brain cache ROI {name!r} has {len(mask)} entries, "
                f"expected {n_voxels}.")
    print(f"  [cache] betas {betas.shape} ({betas.nbytes/1e9:.2f} GB)")
    return (betas, meta["trials"], meta["nc"], meta["groups"],
            meta["voxel_mask"], meta["group_voxel_masks"])


def load_brain_data(cfg, sessions=None):
    """Load betas / trials / NC / ROI masks for ``cfg.subject``.

    Parameters
    ----------
    cfg : EasyDict
        Needs ``subject`` and ``data.{data_dir, nc_desc, nc_threshold,
        rebuild_cache}``.
    sessions : list[str], optional
        Restrict to these sessions. When given, the disk cache is
        bypassed (used by the quick 1-session sanity check).

    Returns
    -------
    (betas, trials, nc, groups, voxel_mask, group_voxel_masks)

    ``cfg.data.dataset: nsd`` reads the MindEye2 NSD release instead
    (:func:`fmri_enc.data.nsd.load_nsd_brain_data`); it needs no cache.
    """
    if cfg.data.get("dataset", "laion_fmri") == "nsd":
        if sessions is not None:
            raise ValueError("NSD loading does not support a session subset")
        from fmri_enc.data.nsd import load_nsd_brain_data
        return load_nsd_brain_data(cfg)

    use_cache = sessions is None
    cache_dir = Path(cfg.data.data_dir).expanduser().resolve() / "cache"
    mask_source = _mask_source(cfg)
    beta_normalization = _beta_normalization(cfg)
    cache_version = _cache_version(cfg)
    key = _cache_key(cfg)
    if use_cache and not cfg.data.get("rebuild_cache", False):
        from fmri_enc.data.vif_release import read, subject_folder
        folder = subject_folder(cfg.data.data_dir, cfg.subject)
        # The Hub shard represents only the paper's brain-selection options.
        # Other configurations retain their own raw-data/cache path.
        if folder is not None and json.loads((folder / "manifest.json").read_text())["brain_configuration"] == key:
            return read(folder, key)
    betas_path = cache_dir / f"brain_{cfg.subject}_{key}_betas.npy"
    meta_path = cache_dir / f"brain_{cfg.subject}_{key}_meta.pkl"

    if (use_cache and not cfg.data.get("rebuild_cache", False)
            and betas_path.exists() and meta_path.exists()):
        return _load_cache_pair(
            betas_path, meta_path, label=f"v{cache_version} hit",
            beta_normalization=beta_normalization)

    if use_cache and (betas_path.exists() or meta_path.exists()):
        raise FileExistsError("Refusing to overwrite an existing or partial brain cache; "
                              "use a new versioned representation")

    # Compatibility with the project's pre-mask-source caches.  Never treat a
    # legacy cache as anatomical: its historical layout is known to be
    # R2mean/rsquare.  ``rebuild_cache`` intentionally bypasses this fallback.
    if use_cache and not cfg.data.get("rebuild_cache", False) \
            and mask_source == "rsquare" and beta_normalization == "session_zscore":
        legacy_key = _legacy_rsquare_cache_key(cfg)
        legacy_betas = cache_dir / f"brain_{cfg.subject}_{legacy_key}_betas.npy"
        legacy_meta = cache_dir / f"brain_{cfg.subject}_{legacy_key}_meta.pkl"
        if legacy_betas.exists() and legacy_meta.exists():
            return _load_cache_pair(
                legacy_betas, legacy_meta, label="legacy v1 rsquare hit")

    # ── Cache miss: load from the raw NIfTI files ────────────────────
    sub = setup_subject(cfg.data.data_dir, cfg.subject)

    print("  resolving ROIs ...")
    groups, voxel_mask, group_voxel_masks = resolve_rois(
        sub, nc_desc=cfg.data.nc_desc,
        nc_threshold=cfg.data.get("nc_threshold"),
        use_all_brain=cfg.data.get("use_all_brain", False),
        report_all_rois=cfg.data.get("report_all_rois", False),
        mask_source=mask_source)
    print("  ROI groups: "
          + ", ".join(f"{g}({len(m)})" for g, m in groups.items()))

    if sessions is None:
        sessions = list(sub.get_sessions())
    print(f"  loading betas for {len(sessions)} session(s) ...")
    betas_parts, trial_parts = [], []
    for ses in sessions:
        b, t = _load_session(sub, ses, voxel_mask, mask_source, beta_normalization)
        print(f"    {ses}: {b.shape[0]} trials, {b.shape[1]} voxels")
        betas_parts.append(b)
        trial_parts.append(t)
    betas = np.concatenate(betas_parts, axis=0)
    trials = pd.concat(trial_parts, ignore_index=True)

    print(f"  loading noise ceiling ({cfg.data.nc_desc}) ...")
    nc = np.asarray(sub.get_noise_ceiling(
        desc=cfg.data.nc_desc, mask=voxel_mask,
        mask_source=mask_source), dtype=np.float32)
    if np.nanmax(nc) > 1.5:                        # shipped as percent 0-100
        nc = nc / 100.0

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [cache] writing {betas_path.name} "
              f"({betas.nbytes/1e9:.2f} GB) ...")
        with open(betas_path, "xb") as f:
            np.save(f, betas)
        with open(meta_path, "xb") as f:
            pickle.dump({"trials": trials, "nc": nc, "groups": groups,
                         "voxel_mask": voxel_mask,
                         "group_voxel_masks": group_voxel_masks,
                         "cache_version": cache_version,
                         "beta_normalization": beta_normalization,
                         "mask_source": mask_source}, f)
    return betas, trials, nc, groups, voxel_mask, group_voxel_masks
# Ordered full brain-axis mask identity shared by external-baseline audits.
# This intentionally matches the BrainJanus v1 bundle hash byte-for-byte so
# the tokenizer job already in flight remains checkpoint-compatible.
VOXEL_MASK_HASH_VERSION = "numpy-bool-dtype-int64-shape-bytes-sha256-v1"


def voxel_mask_sha256(value) -> str:
    """Hash one ordered boolean mask, including dtype and full-axis shape."""

    mask = np.ascontiguousarray(np.asarray(value, dtype=np.bool_))
    if mask.ndim != 1 or not mask.size:
        raise ValueError("voxel mask must be a nonempty one-dimensional array")
    digest = hashlib.sha256()
    digest.update(str(mask.dtype).encode("ascii"))
    digest.update(np.asarray(mask.shape, dtype=np.int64).tobytes())
    digest.update(mask.tobytes())
    return digest.hexdigest()
