"""Join trial responses with frozen image features and caption tokens by stimulus ID."""

import copy
from dataclasses import dataclass, field

import numpy as np

from fmri_enc.data.brain import load_brain_data
from fmri_enc.data.features import load_patch_token_cache


@dataclass
class ModalityFeatures:
    """Per-modality precomputed patch/CLS tokens shared by all trials.

    Tokens live once per *image*; ``trial_img_row`` maps trials
    onto rows of these arrays. ``has_cls=False`` indicates the cache
    stores zeros in ``cls_tokens`` (e.g. DA3), so the head should not
    attend to it. Tokens are fed to the 4M model **raw** (exactly as the
    frozen backbone cached them) -- no per-channel standardization -- so
    the model trains and retrieves in the same token space as the ridge
    decoder, for an apples-to-apples comparison.
    """
    patch_tokens: np.ndarray          # (n_images, P_m, D_m) f16
    cls_tokens: np.ndarray             # (n_images, D_m) f16 (zeros if !has_cls)
    has_cls: bool
    embed_dim: int
    num_patches: int
    trial_img_row: np.ndarray = None  # (n_trials,) -> row in patch_tokens


@dataclass
class Bundle:
    """Trial-aligned data for one subject.

    Modalities and caption rows share the cleaned trial order.
    """
    betas: np.ndarray                 # (n_trials, n_voxels) f32; cfg.data.beta_normalization
    trials: object                    # pandas DataFrame
    nc: np.ndarray                    # (n_voxels,) noise-ceiling fraction
    groups: dict                      # group -> on-disk ROI members
    group_voxel_masks: dict           # group -> bool mask over voxels
    voxel_mask: np.ndarray            # bool over brain-mask voxels
    modalities: dict = field(default_factory=dict)  # name -> ModalityFeatures
    # ── 4M-style brain model, ROI fMRI tokenizer (optional) ──
    fmri_token_layout: object = None  # rois.FMRITokenLayout or None
    # ── multi-subject 4M (set on each per-subject view) ──
    subject: str = None               # this view's subject id (e.g. sub-03)
    subject_idx: int = None           # its index in MultiSubjectBundle.subjects
    # ── caption modality (4M text path; optional) ──
    caption_ids: np.ndarray = None    # (n_images, C, L) int -> token ids
    caption_valid: np.ndarray = None  # (n_images, C) bool -> real caption slot
    caption_trial_row: np.ndarray = None  # (n_trials,) -> row in caption_ids
    caption_spec: dict = None         # {vocab_size, seq_len, bos/eos/pad_id}


@dataclass
class MultiSubjectBundle:
    """Several subjects' :class:`Bundle` views sharing one image-feature set.

    Each subject keeps its own voxel space (count, ROI masks, NC)
    in a per-subject :class:`Bundle` (``views[name]``), so all the existing
    single-bundle eval / metrics helpers work unchanged on one view at a
    time. Image-modality patch caches are loaded once and referenced by
    every view (the stimuli are identical across subjects). The fMRI
    tokenizer ids are aligned across subjects through a shared global ROI
    vocabulary (:func:`fmri_enc.rois.build_roi_vocab`), so the model can
    share ``roi_embed`` and add a learned per-subject embedding to the
    fMRI tokens.
    """
    subjects: list            # subject ids; list index == subject_idx
    views: dict               # subject id -> per-subject Bundle
    roi_names: list           # global ROI vocabulary (id -> name)
    n_rois: int
    modality_names: list      # image-modality names, stable order
    caption_spec: dict = None  # caption vocab/seq/special ids (None if no text)

    def ordered_views(self):
        """Per-subject Bundles in ``subject_idx`` order."""
        return [self.views[s] for s in self.subjects]


def _clean(betas, nc, trials, found, group_voxel_masks, voxel_mask):
    """Drop NaN voxels and unmatched / NaN trials.

    Returns cleaned ``(betas, nc, trials, group_voxel_masks,
    voxel_mask)`` plus the kept-trial boolean mask, so the caller can
    subset its own per-trial feature arrays consistently.
    """
    # ── voxels: drop any NaN-anywhere / NaN-NC voxel ──
    bad_vox = np.isnan(betas).any(axis=0) | np.isnan(nc)
    if bad_vox.any():
        print(f"  dropping {int(bad_vox.sum())} NaN voxels")
    keep_vox = ~bad_vox
    betas = betas[:, keep_vox]
    nc = nc[keep_vox]
    group_voxel_masks = {g: m[keep_vox] for g, m in group_voxel_masks.items()}
    final_vm = voxel_mask.copy()
    final_vm[voxel_mask] = keep_vox

    # ── trials: drop unmatched features / NaN betas ──
    bad_trial = ~found | np.isnan(betas).any(axis=1)
    if bad_trial.any():
        print(f"  dropping {int(bad_trial.sum())} trials "
              f"(no feature match or NaN betas)")
    keep = ~bad_trial
    return (betas[keep].astype(np.float32), nc,
            trials.loc[keep].reset_index(drop=True),
            group_voxel_masks, final_vm, keep)


def assemble_fourm_multi(cfg):
    """Assemble a :class:`MultiSubjectBundle` for the 4M-style brain model.

    Joint multi-subject training on a shared stimulus pool. ``cfg.data``
    needs:

    * ``subjects`` -- list of subject ids (each must be downloaded);
      list order fixes ``subject_idx`` (the id of the learned subject
      embedding), so keep it stable across train / re-eval runs.
    * ``modalities`` -- image patch-token caches, loaded once and shared
      by every subject (the stimuli are identical across subjects).

    Multi-subject requires the ROI fMRI tokenizer (fixed
    ``voxels_per_token`` chunk so the chunk projection is shareable). Each
    subject keeps its own voxel space in a per-subject :class:`Bundle`;
    ROI token ids are aligned through a global ROI vocabulary so the model
    shares ``roi_embed`` and adds a per-subject embedding to the fMRI
    tokens.
    """
    from fmri_enc.rois import build_fmri_token_layout, build_roi_vocab

    subjects = list(cfg.data.subjects)
    if not subjects:
        raise ValueError("assemble_fourm_multi: cfg.data.subjects is empty.")
    if not getattr(cfg.data, "modalities", None):
        raise ValueError("assemble_fourm_multi: cfg.data.modalities required.")

    fmri_cfg = cfg.get("model", {}).get("fmri", {})
    if fmri_cfg.get("tokenizer", "chunk") not in ("roi", "roi_linear"):
        raise ValueError(
            "multi-subject 4M requires model.fmri.tokenizer in "
            "('roi', 'roi_linear') -- a fixed voxels_per_token chunk across "
            "subjects (the layout is identical; 'roi_linear' only swaps the "
            "shared chunk projection for per-voxel read/write weights in the "
            f"model). Got tokenizer={fmri_cfg.get('tokenizer', 'chunk')!r}.")

    # ── 1) Image-modality caches: load once, share across subjects ──
    # The 'caption' modality is text (discrete token cache), not patch
    # tokens -- it is loaded separately below, so skip it here.
    shared = {}
    for name, mcfg in cfg.data.modalities.items():
        if name == "caption":
            continue
        print(f"  [multi] loading patch-token cache for modality '{name}' ...")
        patch, cls, name_to_row, _ = load_patch_token_cache(mcfg.cache_path)
        shared[name] = dict(
            patch=patch, cls=cls, name_to_row=name_to_row,
            has_cls=bool(mcfg.get("has_cls", True)),
            embed_dim=int(patch.shape[2]), num_patches=int(patch.shape[1]))

    # ── 1b) Caption token cache (text modality): load once, share ──
    cap_shared = None
    if "caption" in cfg.data.modalities:
        from fmri_enc.data.captions import load_caption_cache
        cpath = cfg.data.modalities["caption"]["cache_path"]
        print(f"  [multi] loading caption token cache '{cpath}' ...")
        cap_ids, cap_valid, cap_n2r, cap_attrs = load_caption_cache(cpath)
        cap_spec = dict(vocab_size=int(cap_attrs["vocab_size"]),
                        seq_len=int(cap_attrs["seq_len"]),
                        bos_id=int(cap_attrs["bos_id"]),
                        eos_id=int(cap_attrs["eos_id"]),
                        pad_id=int(cap_attrs["pad_id"]))
        cap_shared = dict(ids=cap_ids, valid=cap_valid, name_to_row=cap_n2r,
                          spec=cap_spec)
        print(f"    caption cache: ids {cap_ids.shape}, vocab "
              f"{cap_spec['vocab_size']}, seq_len {cap_spec['seq_len']}")

    # ── 2) Per-subject brain data + cleaned trial->image rows ──
    per_subject = []
    for s in subjects:
        csub = copy.deepcopy(cfg)
        csub.subject = s
        print(f"  [multi] === subject {s} ===")
        betas, trials, nc, groups, vm, gvm = load_brain_data(csub)
        labels = trials["label"].astype(str).to_numpy()
        per_mod_rows, found = {}, np.ones(len(labels), bool)
        for name, sm in shared.items():
            rows = np.array([sm["name_to_row"].get(lab, -1) for lab in labels])
            found &= rows >= 0
            per_mod_rows[name] = rows
        # Caption rows (not gated into `found`: a missing caption -> row -1,
        # handled as an all-invalid caption by the dataset, never drops a
        # trial). All LAION-fMRI images have captions, so -1 is unexpected.
        cap_rows = None
        if cap_shared is not None:
            cap_rows = np.array([cap_shared["name_to_row"].get(lab, -1)
                                 for lab in labels])
        betas, nc, trials, gvm, vm, keep = _clean(
            betas, nc, trials, found, gvm, vm)
        per_mod_rows = {n: r[keep].astype(np.int64)
                        for n, r in per_mod_rows.items()}
        if cap_rows is not None:
            cap_rows = cap_rows[keep].astype(np.int64)
        per_subject.append(dict(
            s=s, betas=betas, trials=trials, nc=nc, groups=groups,
            gvm=gvm, vm=vm, per_mod_rows=per_mod_rows,
            caption_row=cap_rows))
        print(f"    {s}: betas {betas.shape}, {len(groups)} ROI groups")

    # ── 3) Global ROI vocabulary (id alignment across subjects) ──
    roi_names, name_to_id = build_roi_vocab([ps["gvm"] for ps in per_subject])
    print(f"  [multi] global ROI vocab ({len(roi_names)} ids): "
          f"{', '.join(roi_names)}")

    # ── 4) Per-subject views (Bundle) with global-id ROI layouts ──
    vpt = int(fmri_cfg.get("voxels_per_token", 80))
    views = {}
    for idx, ps in enumerate(per_subject):
        modalities = {
            name: ModalityFeatures(
                patch_tokens=sm["patch"], cls_tokens=sm["cls"],
                has_cls=sm["has_cls"], embed_dim=sm["embed_dim"],
                num_patches=sm["num_patches"],
                trial_img_row=ps["per_mod_rows"][name])
            for name, sm in shared.items()}
        layout = build_fmri_token_layout(
            ps["gvm"], ps["betas"].shape[1], voxels_per_token=vpt,
            roi_vocab=(roi_names, name_to_id))
        views[ps["s"]] = Bundle(
            betas=ps["betas"], trials=ps["trials"], nc=ps["nc"],
            groups=ps["groups"], group_voxel_masks=ps["gvm"],
            voxel_mask=ps["vm"], modalities=modalities,
            fmri_token_layout=layout,
            subject=ps["s"], subject_idx=idx,
            caption_ids=(cap_shared["ids"] if cap_shared else None),
            caption_valid=(cap_shared["valid"] if cap_shared else None),
            caption_trial_row=ps["caption_row"],
            caption_spec=(cap_shared["spec"] if cap_shared else None))
        print(f"    {ps['s']}: ROI layout {layout.num_tokens} tokens "
              f"(chunk={layout.chunk}); n_voxels={ps['betas'].shape[1]}")

    return MultiSubjectBundle(
        subjects=subjects, views=views, roi_names=roi_names,
        n_rois=len(roi_names), modality_names=list(shared),
        caption_spec=(cap_shared["spec"] if cap_shared else None))
