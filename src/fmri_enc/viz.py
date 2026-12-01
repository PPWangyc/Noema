"""Figures for encoding results (shared by the ridge baseline and the
DINOv3 encoding model)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fmri_enc.rois import ROI_ORDER  # noqa: E402


def bar_r2_per_roi(per_roi, per_roi_norm, out_path, split):
    """Two-panel bar plot: raw and NC-normalized median R^2 per ROI.

    Display order is canonical groups first (V1..PPA), then any extra
    ROIs alphabetically (when ``report_all_rois`` is on).
    """
    canonical = [r for r in ROI_ORDER if r in per_roi]
    extras = sorted(r for r in per_roi if r not in ROI_ORDER)
    rois = canonical + extras
    x = np.arange(len(rois))
    width = max(12, 0.45 * len(rois) + 4)

    fig, axes = plt.subplots(1, 2, figsize=(width, 5))
    for ax, vals, title, ylab in (
        (axes[0], [per_roi[r] for r in rois],
         "raw encoding accuracy", "median signed $R^2$"),
        (axes[1], [per_roi_norm[r] for r in rois],
         "noise-ceiling-normalized", "median $R^2$ / noise ceiling"),
    ):
        colors = ["tab:blue"] * len(canonical) + ["tab:gray"] * len(extras)
        ax.bar(x, vals, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(rois, rotation=45, ha="right")
        ax.set_xlabel("ROI")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.axhline(0, color="k", lw=0.8)
    fig.suptitle(f"encoding accuracy per ROI ({split} split)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def scatter_pred_vs_actual(res, bundle, out_path, split):
    """Predicted vs actual beta for the best V1 and LOC voxel (test set).

    ``res`` needs ``r``, ``r2``, ``y_test``, ``y_pred``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, group in zip(axes, ["V1", "LOC"]):
        vmask = bundle.group_voxel_masks.get(group)
        if vmask is None or not vmask.any():
            ax.set_title(f"{group}: no voxels")
            continue
        idx = np.where(vmask)[0]
        best = idx[np.nanargmax(res["r2"][idx])]
        yt, yp = res["y_test"][:, best], res["y_pred"][:, best]
        ax.scatter(yt, yp, s=8, alpha=0.4)
        lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("actual beta (z)")
        ax.set_ylabel("predicted beta (z)")
        ax.set_title(f"{group} voxel #{best}  r={res['r'][best]:.3f}")
    fig.suptitle(f"predicted vs actual betas ({split} test set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
