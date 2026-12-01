"""Paired image bootstrap of per-voxel raw and ceiling-normalized signed R²."""

import hashlib
from dataclasses import dataclass

import numpy as np


def ids_sha256(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def array_sha256(values, dtype):
    """Hash the little-endian array, including its dtype and shape."""
    array = np.ascontiguousarray(values, dtype=dtype)
    digest = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def voxel_index_sha256(indices):
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(np.unique(indices)) != len(indices):
        raise ValueError("Expected unique native voxel indices")
    return array_sha256(np.sort(indices), "<i8")


@dataclass
class DrawRegistry:
    image_ids: tuple
    indices: np.ndarray  # (draws, images), sampled image positions with replacement
    weights: np.ndarray  # (draws + 1, images), row zero gives every image weight one

    @classmethod
    def sample(cls, ids, rng, draws=2000):
        n = len(ids)
        indices = rng.integers(0, n, size=(draws, n))
        weights = np.ones((draws + 1, n), dtype=np.float64)
        for i, draw in enumerate(indices, start=1):
            weights[i] = np.bincount(draw, minlength=n)
        return cls(tuple(ids), indices, weights)

    @property
    def indices_sha256(self):
        return hashlib.sha256(np.ascontiguousarray(self.indices, dtype="<i8").tobytes()).hexdigest()


def direct_signed_r2(target, prediction):
    """Score across rows and omit a voxel if either vector is constant in those rows."""
    valid = (np.ptp(target, axis=0) > 0) & (np.ptp(prediction, axis=0) > 0)
    x = target - target.mean(axis=0)
    y = prediction - prediction.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (x * y).sum(axis=0) / np.sqrt((x * x).sum(axis=0) * (y * y).sum(axis=0))
    return np.where(valid, np.sign(r) * r**2, np.nan)


def bootstrap_scores(target, prediction, nc, registry, voxel_chunk):
    """Score every draw in voxel blocks without materializing (draws, images, voxels)."""
    if (target.ndim != 2 or target.shape != prediction.shape or target.shape[0] != len(registry.image_ids)
            or nc.shape != (target.shape[1],) or voxel_chunk < 1):
        raise ValueError("Mismatched OOD prediction, truth, ceiling or image dimensions")
    if not all(np.isfinite(a).all() for a in (target, prediction, nc)):
        raise ValueError("OOD targets, model outputs and ceilings must be finite")
    n, voxels = target.shape
    weights = registry.weights
    sums = np.zeros((2, len(weights)))
    counts = np.zeros(len(weights), dtype=np.int64)
    for start in range(0, voxels, voxel_chunk):
        block = slice(start, start + voxel_chunk)
        x = np.asarray(target[:, block], dtype=np.float64)
        y = np.asarray(prediction[:, block], dtype=np.float64)
        divisor = np.maximum(nc[block].astype(np.float64), .01)
        keep = (np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0)
        if not keep.any():
            continue
        x, y, divisor = x[:, keep], y[:, keep], divisor[keep]
        # Center before computing weighted moments to reduce cancellation.
        # Each integer weight counts repetitions of this image in a bootstrap draw.
        xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
        moments = weights @ np.concatenate([xc, yc, xc**2, yc**2, xc * yc], axis=1)
        sx, sy, qx, qy, xy = np.split(moments, 5, axis=1)
        vx, vy = qx - sx**2 / n, qy - sy**2 / n
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (xy - sx * sy / n) / np.sqrt(vx * vy)
            scores = np.sign(r) * r**2
        # A draw over few distinct images can have zero or nearly zero variance.
        # Recenter those voxel columns on the actual sampled rows.
        eps = 64 * n * np.finfo(np.float64).eps
        unstable = (vx <= eps * qx) | (vy <= eps * qy)
        for i in np.flatnonzero(unstable[1:].any(axis=1)) + 1:
            columns = np.flatnonzero(unstable[i])
            positions = np.ix_(registry.indices[i - 1], columns)
            scores[i, columns] = direct_signed_r2(x[positions], y[positions])
        scores[0] = direct_signed_r2(x, y)
        sums[0] += np.nansum(scores, axis=1)
        sums[1] += np.nansum(scores / divisor, axis=1)
        counts += np.isfinite(scores).sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("A bootstrap draw contains no voxels with a defined correlation")
    return sums / counts
