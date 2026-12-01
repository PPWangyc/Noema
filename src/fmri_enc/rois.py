"""ROI group definitions and ROI-mask resolution.

The project targets V1-V4, LOC, FFA, PPA. The dataset ships finer
retinotopic parcels (dorsal/ventral banks) under hyphen-free BIDS-clean
labels, so each requested group maps to one or more on-disk masks;
members absent on disk are dropped at runtime.
"""

from dataclasses import dataclass

import numpy as np

ROI_GROUPS = {
    "V1": ["V1v", "V1d"],
    "V2": ["V2v", "V2d"],
    "V3": ["V3v", "V3d"],
    "V4": ["hV4"],
    "LOC": ["LO1", "LO2"],
    "FFA": ["FFA1", "FFA2"],
    "PPA": ["PPA"],
}
# Display order for plots / reports.
ROI_ORDER = ["V1", "V2", "V3", "V4", "LOC", "FFA", "PPA"]
# Early visual cortex groups, used for the success-criterion check.
EARLY_VISUAL = ["V1", "V2", "V3", "V4"]


# ── Ventral-stream hierarchy (for the ROI fMRI tokenizer) ────────────
# Each ROI-group name (the keys of ``group_voxel_masks`` -- canonical
# V1-PPA plus the singleton groups added by ``report_all_rois``) is
# assigned a coarse processing *stage* along the ventral object-
# recognition pathway. Stages 0-4 are the ventral hierarchy proper
# (V1 -> ... -> IT/VTC); 5-7 are kept (so all voxels are still
# reconstructed for a fair, all-brain comparison) but flagged as
# off-pathway / broad / unassigned so downstream analyses can focus on
# the ventral stages. Stage ids order the ROI token layout (tokens are
# sorted by stage) and drive per-stage reporting; the names are for
# reporting only. (The model no longer learns a stage embedding.)
STAGE_NAMES = ["V1", "V2", "V3/V4", "mid-ventral", "IT/VTC",
               "off-pathway", "broad", "other"]
STAGE_OTHER = 7   # voxels in no ROI mask at all

STAGE_MAP = {
    # stage 0-2: retinotopic early/mid ventral backbone
    "V1": 0,
    "V2": 1,
    "V3": 2, "V4": 2,
    # stage 3: intermediate ventral / object-form
    "VO1": 3, "VO2": 3, "LOC": 3,
    # stage 4: high-level ventral temporal cortex (human "IT")
    "FFA": 4, "FBA": 4, "OFA": 4, "VWFA1": 4, "VWFA2": 4,
    "PPA": 4, "vobjects": 4,
    # stage 5: on-cortex but off the ventral object pathway
    "EBA": 5, "lobjects": 5, "MT": 5, "MST": 5, "TO1": 5, "TO2": 5,
    "V3A": 5, "V3B": 5, "IPS0": 5, "IPCS": 5, "SPCS": 5, "MPA": 5,
    "OPA": 5, "pSTSfaces": 5, "pSTSwords": 5, "mfswords": 5,
    # stage 6: broad LAION functional networks (assignment fallback)
    "laionEVC": 6, "laionventral": 6, "laionlateral": 6,
    "laiondorsal": 6, "laiongeneral": 6,
}

# Overlap-resolution priority (lower tier wins). ROIs overlap on disk,
# so a voxel is assigned to the *most specific* ROI that contains it:
# category-selective patches first, then retinotopic/topographic maps,
# then the broad LAION nets as a coarse fallback.
_PRIORITY_TIERS = [
    # tier 0 -- specific category-/function-selective patches
    {"FFA", "FBA", "OFA", "VWFA1", "VWFA2", "PPA", "vobjects", "EBA",
     "lobjects", "pSTSfaces", "pSTSwords", "mfswords", "MT", "MST", "MPA"},
    # tier 1 -- retinotopic / topographic maps
    {"V1", "V2", "V3", "V4", "VO1", "VO2", "LOC", "TO1", "TO2",
     "V3A", "V3B", "IPS0", "IPCS", "SPCS", "OPA"},
    # tier 2 -- broad LAION functional networks (fallback)
    {"laionEVC", "laionventral", "laionlateral", "laiondorsal",
     "laiongeneral"},
]
ROI_PRIORITY = {name: tier for tier, names in enumerate(_PRIORITY_TIERS)
                for name in names}


@dataclass
class FMRITokenLayout:
    """Precomputed ROI-coherent fMRI token layout (see
    :func:`build_fmri_token_layout`).

    Tokens are contiguous within-ROI voxel chunks, ordered by ventral
    stage. ``gather_idx`` (length ``num_tokens * chunk``) maps each token
    slot to its original voxel index (``-1`` = zero-pad slot, used where
    an ROI's voxel count is not a multiple of ``chunk``). The model uses
    it to scatter/gather between the flat voxel vector and the token
    grid; voxel *order* in the model output is unchanged (still the
    native betas order), so all ROI / NC metrics are unaffected.
    """
    gather_idx: np.ndarray     # (num_tokens*chunk,) int64; -1 = pad
    token_roi: np.ndarray      # (num_tokens,) int64 -> roi id
    token_stage: np.ndarray    # (num_tokens,) int64 -> stage id
    chunk: int
    num_tokens: int
    n_voxels: int
    roi_names: list            # roi id -> name
    n_rois: int
    n_stages: int = len(STAGE_NAMES)


def _roi_sort_key(name):
    """Canonical ROI ordering key: (priority tier, ventral stage, name)."""
    return (ROI_PRIORITY.get(name, 99), STAGE_MAP.get(name, STAGE_OTHER), name)


def build_roi_vocab(group_voxel_masks_list):
    """Build a subject-independent ROI vocabulary across several subjects.

    Multi-subject training shares one ``roi_embed``, so every subject's
    ``token_roi`` ids must reference the SAME global ROI table -- a
    subject simply has no tokens for ROIs it lacks. This takes
    the per-subject ``group_voxel_masks`` dicts, unions their ROI names,
    orders them canonically (:func:`_roi_sort_key`), and appends the
    catch-all ``"other"`` bucket so every voxel of every subject maps to a
    valid id.

    Parameters
    ----------
    group_voxel_masks_list : list[dict[str, np.ndarray]]
        One ``group_voxel_masks`` per subject (only the keys matter here).

    Returns
    -------
    roi_names : list[str]
        Global ROI table; ``roi_names[i]`` is the name of global id ``i``.
        Always ends with ``"other"``.
    name_to_id : dict[str, int]
        Inverse map ``name -> global id`` (includes ``"other"``).
    """
    names = set()
    for gvm in group_voxel_masks_list:
        names.update(gvm.keys())
    roi_names = sorted(names, key=_roi_sort_key) + ["other"]
    name_to_id = {n: i for i, n in enumerate(roi_names)}
    return roi_names, name_to_id


def build_fmri_token_layout(group_voxel_masks, n_voxels,
                            voxels_per_token=80, roi_vocab=None):
    """Assign each voxel to one ROI and chunk into ~``n_voxels/voxels_per_token``
    ROI-coherent tokens.

    Steps:
      1. Priority assignment -- each voxel goes to the highest-priority
         ROI mask that contains it (:data:`ROI_PRIORITY`); leftovers go
         to an ``"other"`` bucket so every voxel is covered.
      2. Reorder voxels by (stage, roi id) and split each ROI's voxels
         into chunks of ``voxels_per_token`` (last chunk zero-padded so a
         chunk never straddles two ROIs).

    Parameters
    ----------
    roi_vocab : (list[str], dict[str, int]) or None
        Optional ``(roi_names, name_to_id)`` from :func:`build_roi_vocab`.
        When given, ``token_roi`` uses these **global** ids (so the layout
        is comparable across subjects sharing one embedding table) and
        ``roi_names`` / ``n_rois`` mirror the global table. When ``None``
        (single-subject default), ids are assigned locally in discovery
        order -- the original behavior, byte-identical to before.

    Returns a :class:`FMRITokenLayout`.
    """
    order = sorted(group_voxel_masks, key=_roi_sort_key)

    if roi_vocab is None:
        # ── Single-subject: local ids in discovery order (legacy path) ──
        label = np.full(n_voxels, -1, dtype=np.int64)
        roi_names = []
        for name in order:
            m = np.asarray(group_voxel_masks[name], dtype=bool)
            take = m & (label < 0)
            if not take.any():
                continue
            label[take] = len(roi_names)
            roi_names.append(name)
        if (label < 0).any():
            label[label < 0] = len(roi_names)
            roi_names.append("other")
        n_rois = len(roi_names)
    else:
        # ── Multi-subject: global ids from the shared vocabulary ──
        roi_names, name_to_id = roi_vocab
        n_rois = len(roi_names)
        label = np.full(n_voxels, -1, dtype=np.int64)
        for name in order:
            if name not in name_to_id:
                continue
            m = np.asarray(group_voxel_masks[name], dtype=bool)
            take = m & (label < 0)
            if not take.any():
                continue
            label[take] = name_to_id[name]
        if (label < 0).any():
            label[label < 0] = name_to_id["other"]

    stage_of_id = np.array(
        [STAGE_MAP.get(n, STAGE_OTHER) for n in roi_names], dtype=np.int64)

    C = int(voxels_per_token)
    # Only ROIs that actually have voxels in this subject become tokens;
    # ordering by (stage, global id) keeps the heatmap blocks readable.
    present = sorted(np.unique(label[label >= 0]).tolist(),
                     key=lambda r: (int(stage_of_id[r]), r))
    gather, token_roi, token_stage = [], [], []
    for rid in present:
        idx = np.where(label == rid)[0]
        n_tok = max(1, (len(idx) + C - 1) // C)
        padded = np.full(n_tok * C, -1, dtype=np.int64)
        padded[:len(idx)] = idx
        for ci in range(n_tok):
            gather.append(padded[ci * C:(ci + 1) * C])
            token_roi.append(rid)
            token_stage.append(int(stage_of_id[rid]))

    return FMRITokenLayout(
        gather_idx=np.concatenate(gather),
        token_roi=np.asarray(token_roi, dtype=np.int64),
        token_stage=np.asarray(token_stage, dtype=np.int64),
        chunk=C,
        num_tokens=len(token_roi),
        n_voxels=int(n_voxels),
        roi_names=roi_names,
        n_rois=n_rois)


def resolve_rois(sub, nc_desc=None, nc_threshold=None, use_all_brain=False,
                 report_all_rois=False, mask_source="rsquare"):
    """Map :data:`ROI_GROUPS` onto masks present on disk for ``sub``.

    Parameters
    ----------
    sub : laion_fmri subject handle
    nc_desc : str, optional
        Noise-ceiling map name, used only when ``nc_threshold`` is set.
    nc_threshold : float, optional
        If given, drop voxels whose cross-session noise ceiling is below
        this fraction (0-1) before betas are loaded, so every session
        shares the same voxel columns.
    use_all_brain : bool, default False
        If True, start from the full in-brain voxel set instead of the
        ROI-group union; ROI groups are still resolved for per-group
        reporting, but voxels outside any group are also kept.
    report_all_rois : bool, default False
        If True, every on-disk ROI label not already part of a canonical
        group is added as its own singleton group, so per-ROI reporting
        covers the full ROI catalog (not just V1-PPA).
    mask_source : {"rsquare", "anatomical"}, default "rsquare"
        LAION-fMRI brain mask used for every voxel-indexed loader.  This is
        explicit because upstream's default changed to ``"anatomical"``;
        this release uses ``"rsquare"`` (R2mean).

    Returns
    -------
    groups : dict[str, list[str]]
        Requested group -> on-disk ROI member names actually present.
    voxel_mask : np.ndarray[bool]
        Union of every group's voxels (post-threshold), over brain-mask
        voxels. This is the voxel selection used for betas / NC / labels.
    group_voxel_masks : dict[str, np.ndarray[bool]]
        Per group, a boolean mask over the *selected* voxels, so it
        indexes beta columns directly.
    """
    available = set(sub.get_available_rois())
    groups = {}
    for group, members in ROI_GROUPS.items():
        present = [m for m in members if m in available]
        if present:
            groups[group] = present
        else:
            print(f"  [warn] ROI group {group!r} has no on-disk members "
                  f"(wanted {members}); skipping.")

    if report_all_rois:
        covered = {m for ms in groups.values() for m in ms}
        extras = [r for r in sorted(available) if r not in covered]
        for roi in extras:
            groups[roi] = [roi]
        if extras:
            print(f"  report_all_rois: +{len(extras)} singleton ROI groups "
                  f"({', '.join(extras)})")

    if use_all_brain:
        voxel_mask = np.ones(
            sub.get_n_voxels(source=mask_source), dtype=bool)
        print(f"  use_all_brain: starting from {voxel_mask.size} in-brain voxels")
    else:
        all_members = sorted({m for ms in groups.values() for m in ms})
        voxel_mask = sub.get_roi_mask(
            all_members, mask_source=mask_source)     # over brain-mask voxels

    # Optional noise-ceiling threshold: drop low-NC (noise-dominated)
    # voxels up front, using the cross-session NC map.
    if nc_threshold is not None:
        nc_full = np.asarray(sub.get_noise_ceiling(
            desc=nc_desc, mask_source=mask_source), dtype=np.float32)
        if np.nanmax(nc_full) > 1.5:                  # shipped as percent
            nc_full = nc_full / 100.0
        n_before = int(voxel_mask.sum())
        voxel_mask = voxel_mask & (nc_full >= nc_threshold)
        print(f"  NC threshold {nc_threshold}: "
              f"{n_before} -> {int(voxel_mask.sum())} voxels")

    group_voxel_masks = {}
    for group, members in groups.items():
        full = sub.get_roi_mask(
            members, mask_source=mask_source)         # over brain-mask voxels
        group_voxel_masks[group] = full[voxel_mask]   # over selected voxels

    return groups, voxel_mask, group_voxel_masks
