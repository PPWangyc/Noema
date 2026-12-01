"""Sample TRAIN fMRI target parents without changing visible inputs.

The caller owns TRAIN-only dispatch and subject-specific ROI resolution. This
module receives no response values and has no access to a model or dataset.
It samples whole parent tokens, preserving native voxel groups and padding.
"""

from collections.abc import Mapping

import numpy as np
import torch


def _integer(value, name, *, minimum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def make_target_sampling_rng(seed, epoch):
    """Independent epoch stream, identical across ranks; no global RNG draws.

    Reconstructing an epoch's sequence requires the same ordered eligible
    plans. This does not implement mid-epoch optimizer/sampler resumption.
    """
    seed = _integer(seed, 'target sampling seed', minimum=0)
    epoch = _integer(epoch, 'target sampling epoch', minimum=0)
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, 0x46544D52]))


def _integer_array(value, name):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f'{name} must contain integer indices')
    return array


def _parent_indices(value, count, name):
    if value is None:
        return np.arange(count, dtype=np.int64)
    if isinstance(value, Mapping):
        raise ValueError(f'{name} must be subject-resolved before target sampling')
    indices = _integer_array(value, name)
    if (indices.ndim != 1 or not indices.size or (indices < 0).any()
            or (indices >= count).any() or len(np.unique(indices)) != len(indices)):
        raise ValueError(f'{name} must be nonempty, unique parent indices within [0, {count})')
    return indices.astype(np.int64, copy=False)


def _copy_plan(plan):
    if not isinstance(plan, Mapping) or not {'enc', 'dec'} <= set(plan):
        raise ValueError('Target sampling requires a resolved enc/dec plan mapping')
    for side in ('enc', 'dec'):
        if not isinstance(plan[side], (list, tuple)) or any(
                not isinstance(piece, (list, tuple)) or len(piece) != 2
                or not isinstance(piece[0], str) for piece in plan[side]):
            raise ValueError('Each plan side must contain (modality, indices) pieces')
    # Index objects and other metadata are read-only here; copy only containers
    # that this utility changes. In particular, visible arrays remain untouched.
    return {**plan, 'enc': list(plan['enc']), 'dec': list(plan['dec'])}


def sample_fmri_target_parents(resolved_plan, gather_tok, max_parents, rng):
    """Return ``(copied_plan, metadata)`` for one already-resolved TRAIN plan.

    ``gather_tok`` is the active subject's integer ``[T, C]`` native-voxel grid
    with -1 padding; pass a CPU copy cached by the caller. ``max_parents=None``
    disables sampling; otherwise it must be a positive integer. Only a sole
    fMRI decoder piece is eligible. Image/caption plans pass through without
    inspecting the layout or consuming randomness. Disabled/passthrough calls
    return ``metadata=None``. A full budget preserves the exact original target
    representation, including ``None``, and consumes no randomness.

    Actual sampling returns int64 NumPy target indices, ordered as the original
    target set, and counts plus ``mse_scale``. Multiply only the ordinary fMRI
    MSE (including optional voxel variance weights) by this scalar BEFORE its
    modality weight. For T original parents, k sampled parents and V/Vs valid
    voxels, scale = (T/k)*(Vs/V). This makes selected SSE/(batch*Vs) unbiased
    for the original per-voxel mean even when ROI-tail sizes differ. It does
    not provide an estimator for the optional correlation auxiliary.
    """
    if max_parents is not None:
        max_parents = _integer(max_parents, 'fMRI target parent budget', minimum=1)
    result = _copy_plan(resolved_plan)
    if max_parents is None or not any(name == 'fmri' for name, _ in result['dec']):
        return result, None
    if len(result['dec']) != 1:
        raise ValueError('Target sampling requires fMRI-only decoder targets')
    if not isinstance(rng, np.random.Generator):
        raise ValueError('Target sampling requires its dedicated numpy Generator')
    grid = _integer_array(gather_tok, 'gather_tok')
    if grid.ndim != 2 or not all(grid.shape) or (grid < -1).any():
        raise ValueError('gather_tok must be a nonempty [parents, voxels_per_parent] grid with -1 padding')
    valid = grid >= 0
    counts = valid.sum(axis=1)
    if (counts == 0).any() or np.unique(grid[valid]).size != int(counts.sum()):
        raise ValueError('gather_tok requires distinct native voxels and at least one valid voxel per parent')
    target = _parent_indices(result['dec'][0][1], len(grid), 'fMRI target')
    for name, indices in result['enc']:
        if name == 'fmri':
            visible = _parent_indices(indices, len(grid), 'visible fMRI')
            if np.intersect1d(visible, target).size:
                raise ValueError('Visible fMRI and original target parents must be disjoint')

    original_count, original_voxels = len(target), int(counts[target].sum())
    selected_count = min(max_parents, original_count)
    selected = target
    if selected_count < original_count:
        positions = np.sort(rng.choice(original_count, size=selected_count, replace=False))
        selected = target[positions]
        result['dec'][0] = ('fmri', selected)
    selected_voxels = int(counts[selected].sum())
    return result, {
        'original_parent_count': original_count,
        'original_voxel_count': original_voxels,
        'selected_parent_count': selected_count,
        'selected_voxel_count': selected_voxels,
        'mse_scale': (original_count / selected_count) * (selected_voxels / original_voxels),
    }
