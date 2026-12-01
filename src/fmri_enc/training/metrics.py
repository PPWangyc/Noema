"""Encoding metrics: per-voxel correlation, signed R^2, per-ROI summaries.

Pure-numpy, no torch -- shared by the ridge baseline and the encoding
model.

Headline metric for early stopping is **mean signed R^2** (total
explained variance across the voxel set -- favors broad improvements
over wins concentrated in a few voxels). Median signed R^2 is logged
alongside as a robustness diagnostic: it's stable to the heavy tails of
single-trial GLMsingle betas and matches what NSD-style ridge baselines
report, so it stays comparable across runs.

NC-normalized R^2 has two flavors here:
- per-voxel ``r2 / max(nc, 0.01)`` -- averaged or median'd across voxels
  (each voxel weighted equally).
- pooled ratio-of-sums ``sum(r2) / sum(nc)`` -- the fraction of *total*
  explainable variance captured in the ROI as a whole.
"""

import numpy as np
from scipy import sparse


def pearson_per_column(y_true, y_pred):
    """Per-column Pearson r between two ``(n, v)`` matrices."""
    a = y_true - y_true.mean(axis=0, keepdims=True)
    b = y_pred - y_pred.mean(axis=0, keepdims=True)
    num = (a * b).sum(axis=0)
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def signed_r2(r):
    """Signed R^2: ``sign(r) * r**2``."""
    return np.sign(r) * r ** 2


def nc_normalized_signed_r2(r, nc, floor=0.01):
    """Per-voxel signed correlation-squared divided by noise ceiling.

    ``r`` and ``nc`` must describe the same voxel axis.  The repository's
    selected voxels normally have NC >= 0.2; the small floor only keeps the
    helper well-defined for synthetic checks and explicitly requested wider
    masks.  Aggregation is deliberately left to the caller so source ROIs and
    subjects can receive equal weight in the core cross-region protocol.
    """
    r = np.asarray(r)
    nc = np.asarray(nc)
    if r.shape != nc.shape:
        raise ValueError(
            f"correlation and noise ceiling shapes differ: {r.shape} vs {nc.shape}")
    if not np.isfinite(nc).all():
        raise ValueError("noise ceilings must be finite")
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("noise-ceiling floor must be finite and positive")
    return signed_r2(r) / np.maximum(nc, float(floor))


def per_group_summary(bundle, values, agg=np.nanmedian):
    """Aggregate a per-voxel array within each ROI group (default: median)."""
    out = {}
    for group, vmask in bundle.group_voxel_masks.items():
        vals = values[vmask]
        out[group] = float(agg(vals)) if vals.size else float("nan")
    return out


def per_group_pooled_norm(bundle, r2):
    """Per-ROI ratio-of-sums NC normalization: ``sum(r2) / sum(nc)``.

    Negative NC values (noisy estimates of zero) are clipped to 0 in the
    denominator so they don't shrink the sum below what's physical.
    """
    nc_pos = np.maximum(bundle.nc, 0.0)
    out = {}
    for group, vmask in bundle.group_voxel_masks.items():
        num = float(np.nansum(r2[vmask]))
        den = float(np.nansum(nc_pos[vmask]))
        out[group] = num / den if den > 1e-8 else float("nan")
    return out


def group_by_image_mean(arr, inverse, counts):
    """Mean ``arr`` rows within each unique-image group.

    ``inverse[i]`` is the group index of trial ``i``; ``counts[g]`` is
    the number of trials in group ``g``. Trailing dims of ``arr`` are
    preserved -- this works for ``(n_trials, n_voxels)`` fMRI tensors
    and ``(n_trials, P, D)`` patch-token tensors alike.

    Implemented as a sparse averaging-matrix multiply (``M @ flat``,
    ``M[g, i] = 1/counts[g]`` iff trial ``i`` is in group ``g``) rather
    than ``np.add.at``: the latter is an unbuffered scatter that ran a
    Python-level per-element loop and dominated 4M decoding-eval wall
    time on the wide ``(N, P, D)`` patch-token arrays (~9s/call vs
    ~2.5s here). Accumulates in float32 -- drift over the ~10
    trials/image is orders of magnitude below the f16 token
    quantization -- then casts back to ``arr.dtype``.
    """
    n_img = counts.shape[0]
    n_trials = arr.shape[0]
    flat = arr.reshape(n_trials, -1).astype(np.float32, copy=False)
    weights = (1.0 / counts[inverse]).astype(np.float32)
    avg_mat = sparse.csr_matrix(
        (weights, (inverse, np.arange(n_trials))),
        shape=(n_img, n_trials))
    out = avg_mat @ flat                                 # (n_img, prod)
    return out.reshape((n_img,) + arr.shape[1:]).astype(arr.dtype)


def per_image_averaged_metrics(pred, target, labels, bundle):
    """NSD-style per-image-averaged eval for fMRI targets.

    Groups test trials by stimulus label, averages predictions AND
    targets within each group, then runs :func:`compute_metrics` plus
    :func:`per_stimulus_signed_r2` once. Use this for the headline
    voxel-encoding direction only -- where the target is fMRI -- since
    the per-stim helpers are written against a brain-voxel
    interpretation (NC weighting, etc.).

    Returns ``(metrics, img_labels, counts)``:

    * ``metrics`` -- the :func:`compute_metrics` dict augmented with
      ``per_stim_r2`` / ``per_stim_r2_nc_weighted`` arrays and the four
      ``per_stim_{mean,median}_r2{,_nc_weighted}`` scalars.
    * ``img_labels`` -- sorted unique-stimulus labels.
    * ``counts`` -- ``(n_unique_images,)`` repeat counts.
    """
    labels = np.asarray(labels)
    img_labels, inverse, counts = np.unique(
        labels, return_inverse=True, return_counts=True)
    pred_img = group_by_image_mean(pred, inverse, counts)
    tgt_img = group_by_image_mean(target, inverse, counts)
    m = compute_metrics(pred_img, tgt_img, bundle)
    r2_stim, r2_stim_nc = per_stimulus_signed_r2(
        pred_img, tgt_img, nc=bundle.nc)
    m["per_stim_r2"] = r2_stim
    m["per_stim_r2_nc_weighted"] = r2_stim_nc
    m["per_stim_mean_r2"] = float(np.nanmean(r2_stim))
    m["per_stim_median_r2"] = float(np.nanmedian(r2_stim))
    m["per_stim_mean_r2_nc_weighted"] = float(np.nanmean(r2_stim_nc))
    m["per_stim_median_r2_nc_weighted"] = float(np.nanmedian(r2_stim_nc))
    return m, img_labels, counts


def per_stimulus_signed_r2(pred, target, nc=None):
    """Per-stimulus cross-voxel signed R^2 (and optional NC-weighted R^2).

    This is the **transpose** of the standard voxel-encoding R^2:

    * ``overall_mean_r2`` correlates across **stimuli** per voxel, then
      averages across voxels.
    * ``per_stimulus_signed_r2`` correlates across **voxels** per
      stimulus -- one R^2 per stimulus -- and the caller averages /
      medians across stimuli.

    For each row of ``pred`` / ``target`` (one stimulus, one
    ``(n_voxels,)`` brain map) computes Pearson r across voxels, then
    signed R^2 = sign(r) * r^2.

    If ``nc`` is provided, also computes an NC-weighted variant:
    voxels weighted by ``max(nc, 0)`` so reliable voxels drive the
    score and noise-only voxels drop out.

    Parameters
    ----------
    pred, target : ``(n_stim, n_vox)`` arrays
    nc : ``(n_vox,)`` array, optional

    Returns
    -------
    r2 : ``(n_stim,)`` array
    r2_nc : ``(n_stim,)`` array
        Filled with NaN if ``nc`` is ``None``.
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    a = target - target.mean(axis=1, keepdims=True)
    b = pred - pred.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, num / den, np.nan)
    r2 = np.sign(r) * r ** 2

    if nc is None:
        return r2, np.full_like(r2, np.nan)

    w = np.maximum(np.asarray(nc), 0.0).astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-8:
        return r2, np.full_like(r2, np.nan)
    gt_w = (target.astype(np.float64) * w).sum(axis=1) / w_sum
    pr_w = (pred.astype(np.float64) * w).sum(axis=1) / w_sum
    aw = target - gt_w[:, None]
    bw = pred - pr_w[:, None]
    num_w = (w * aw * bw).sum(axis=1)
    den_w = np.sqrt((w * aw ** 2).sum(axis=1) * (w * bw ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r_w = np.where(den_w > 0, num_w / den_w, np.nan)
    r2_nc = np.sign(r_w) * r_w ** 2
    return r2, r2_nc


RETRIEVAL_SCORER_VERSION = "cosine-uniform-ties-v2"


def cosine_similarity_matrix(query, gallery):
    """Cosine similarities for aligned non-empty ``(N, D)`` arrays.

    A zero vector has zero similarity to every gallery entry and represents
    an uninformative query. Nonfinite inputs are errors, never retrieval hits.
    Row scaling before normalization avoids overflow for large finite values.
    """
    query = np.asarray(query, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)
    if (query.ndim != 2 or query.shape != gallery.shape
            or any(size == 0 for size in query.shape)):
        raise ValueError(
            "retrieval inputs must have matching non-empty (images, features) "
            f"shapes; got {query.shape} and {gallery.shape}")
    if not np.isfinite(query).all() or not np.isfinite(gallery).all():
        raise ValueError("retrieval inputs must contain only finite values")

    def _norm(values):
        scale = np.max(np.abs(values), axis=1, keepdims=True)
        scaled = values / np.where(scale > 0, scale, 1.0)
        norm = np.linalg.norm(scaled, axis=1, keepdims=True)
        return scaled / np.where(norm > 0, norm, 1.0)

    return _norm(query) @ _norm(gallery).T


def retrieval_outcomes(similarity, ks=(1, 5)):
    """Per-query expected hits, midrank and 2-AFC from an aligned gallery.

    The correct item is on the diagonal of a finite ``(N, N)`` matrix. Ties
    use a uniform random ordering *in expectation*, so outputs are fully
    deterministic and top-k hits can be fractional. Exact numerical equality
    defines a tie. ``two_way`` credits tied negatives by one half; its neutral
    singleton-gallery value is 0.5 because no negative comparison exists.
    """
    similarity = np.asarray(similarity, dtype=np.float64)
    if (similarity.ndim != 2 or similarity.shape[0] == 0
            or similarity.shape[0] != similarity.shape[1]):
        raise ValueError("retrieval similarity must be a non-empty square matrix")
    if not np.isfinite(similarity).all():
        raise ValueError("retrieval similarity must contain only finite values")
    ks = tuple(ks)
    if not ks or any(isinstance(k, (bool, np.bool_))
                     or not isinstance(k, (int, np.integer)) or k < 1 for k in ks):
        raise ValueError("retrieval ks must contain positive integers")
    correct = np.diag(similarity)[:, None]
    greater = (similarity > correct).sum(axis=1)
    equal = (similarity == correct).sum(axis=1)  # includes correct item
    rank = 1.0 + greater + (equal - 1) / 2.0
    n = similarity.shape[0]
    outcomes = {f"top{k}": np.clip((k - greater) / equal, 0., 1.) for k in ks}
    outcomes["two_way"] = ((n - rank) / (n - 1) if n > 1
                           else np.full(n, 0.5))
    outcomes["rank"] = rank
    return outcomes


def retrieval_metrics(pred, tgt, ks=(1, 5), *, return_per_query=False):
    """Full-set N-way retrieval between aligned ``(N, D)`` embedding sets.

    Row ``i`` of ``pred`` (decoded-from-fMRI) and row ``i`` of ``tgt``
    (ground-truth image feature) are the SAME stimulus. Rows are
    L2-normalized and scored by cosine similarity against the WHOLE test
    gallery (no distractor subsampling -- gallery size = N). Both
    retrieval directions are reported:

    * ``forward``  -- brain -> image (query = decoded, gallery = true).
      The decoding-accuracy direction: "did the decoded brain signal
      pull up the correct image?"
    * ``backward`` -- image -> brain (query = true,    gallery = decoded).

    Per direction:

    * ``top{k}``     -- expected fraction whose correct match is within the
      top k under uniform tie-breaking (chance = ``min(k / N, 1)``).
    * ``two_way``    -- 2-AFC / mean percentile rank ``(N - rank)/(N - 1)``,
      pool-size independent (chance = 0.5).
    * ``median_rank`` / ``mean_rank`` -- rank of the correct match,
      1 = perfect (ties use midranks; chance mean = ``(N + 1) / 2``).

    Default output remains a numeric nested summary for ridge replay. With
    ``return_per_query=True``, return ``(summary, outcomes)``; outcomes has
    ``forward`` and ``backward`` dictionaries of aligned per-image arrays
    ``top{k}``, ``two_way`` and ``rank``. Version: RETRIEVAL_SCORER_VERSION.
    """
    sim = cosine_similarity_matrix(pred, tgt)
    ks = tuple(ks)
    outcomes = {"forward": retrieval_outcomes(sim, ks),
                "backward": retrieval_outcomes(sim.T, ks)}
    summary = {"n_gallery": int(sim.shape[0])}
    for direction, values in outcomes.items():
        summary[direction] = {
            key: float(np.mean(value)) for key, value in values.items()
            if key != "rank"
        }
        summary[direction]["median_rank"] = float(np.median(values["rank"]))
        summary[direction]["mean_rank"] = float(np.mean(values["rank"]))
    return (summary, outcomes) if return_per_query else summary


def retrieval_chance(n_gallery, ks=(1, 5)):
    """Chance levels for :func:`retrieval_metrics` at a given gallery size."""
    chance = {f"top{k}": min(k / n_gallery, 1.0) for k in ks}
    chance["two_way"] = 0.5
    chance["median_rank"] = (n_gallery + 1) / 2.0
    return chance


def format_retrieval_table(results, order, n_gallery, ks=(1, 5),
                           title="full-set retrieval"):
    """Render a retrieval-results table as a list of lines (no prefix).

    ``results`` maps name -> the dict returned by :func:`retrieval_metrics`;
    ``order`` is the display order of names. Forward = brain -> image (the
    decoding direction); backward = image -> brain. The caller prefixes /
    prints the returned lines.
    """
    chance = retrieval_chance(n_gallery, ks)
    lines = ["=" * 60, f" {title}",
             f" gallery = {n_gallery} unique test stimuli",
             " chance:  "
             + "  ".join(f"top{k}={chance[f'top{k}']*100:.2f}%" for k in ks)
             + f"  2-way=50.00%  median-rank={chance['median_rank']:.0f}",
             "=" * 60]
    ktop = "  ".join(f"{'top'+str(k):>6}" for k in ks)
    lines.append(f"  {'modality':<8} {'direction':<12} {ktop}  "
                 f"{'2-way':>6}  {'medR':>5}")
    for name in order:
        for d, label in (("forward", "brain->img"), ("backward", "img->brain")):
            m = results[name][d]
            cells = "  ".join(f"{m['top'+str(k)]*100:>5.1f}%" for k in ks)
            lines.append(f"  {name:<8} {label:<12} {cells}  "
                         f"{m['two_way']*100:>5.1f}%  {m['median_rank']:>5.0f}")
    return lines


def compute_metrics(pred, target, bundle):
    """Per-voxel r / signed R^2 / NC-normalized R^2 + per-ROI summaries.

    Returns a dict with per-voxel arrays (``r``, ``r2``, ``r2_normalized``),
    per-ROI median and mean aggregates of both raw and NC-normalized R^2,
    a per-ROI pooled NC-normalized R^2 (ratio-of-sums), and overall
    versions of each aggregate.
    """
    r = pearson_per_column(target, pred)
    r2 = signed_r2(r)
    r2_norm = nc_normalized_signed_r2(r, bundle.nc)
    nc_pos = np.maximum(bundle.nc, 0.0)
    pooled = float(np.nansum(r2)) / max(float(np.nansum(nc_pos)), 1e-8)
    return {
        "r": r, "r2": r2, "r2_normalized": r2_norm,
        "per_roi": per_group_summary(bundle, r2),
        "per_roi_norm": per_group_summary(bundle, r2_norm),
        "per_roi_mean": per_group_summary(bundle, r2, np.nanmean),
        "per_roi_mean_norm": per_group_summary(bundle, r2_norm, np.nanmean),
        "per_roi_norm_pooled": per_group_pooled_norm(bundle, r2),
        "overall_median_r2": float(np.nanmedian(r2)),
        "overall_mean_r2": float(np.nanmean(r2)),
        "overall_median_r2_normalized": float(np.nanmedian(r2_norm)),
        "overall_mean_r2_normalized": float(np.nanmean(r2_norm)),
        "overall_pooled_r2_normalized": pooled,
    }
