"""Opt-in FP64 weighted bootstrap with canonical numerical fallback and checks.

The direct engine remains the default. This implementation retains canonical
point estimates and exact image-index draws, and verifies its first eight draws
against the original complete-array scorer before returning confidence intervals.
"""

import hashlib
import time

import numpy as np

from fmri_enc.training.five_task_report import (
    _image_ids, _paired_interval, _paired_scores, paired_image_bootstrap)


def _prepare(subject_data):
    if not subject_data:
        raise ValueError('subject_data must contain at least one subject')
    subjects, arrays, image_ids = sorted(subject_data), [], None
    for subject in subjects:
        record = subject_data[subject]
        ids = _image_ids(record.get('image_ids', []), subject)
        if image_ids is None:
            image_ids = sorted(ids)
        elif set(ids) != set(image_ids):
            raise ValueError(f'{subject}: shared image ID set differs across subjects')
        positions = {image: i for i, image in enumerate(ids)}
        order = [positions[image] for image in image_ids]
        prepared = {}
        for name in ('model', 'baseline', 'target'):
            if name not in record:
                raise ValueError(f'{subject}: missing paired arrays {name}')
            value = np.asarray(record[name], dtype=np.float64)
            if value.ndim != 2 or value.shape[0] != len(ids) or not value.size:
                raise ValueError(f'{subject}/{name}: expected (n_images, n_voxels)')
            if not np.isfinite(value).all():
                raise ValueError(f'{subject}/{name}: paired arrays must be finite')
            prepared[name] = value[order]
        if len({value.shape for value in prepared.values()}) != 1:
            raise ValueError(f'{subject}: model, baseline and target shapes must match')
        arrays.append(prepared)
    if len(image_ids) < 2:
        raise ValueError('paired bootstrap requires at least two images')
    return subjects, arrays, image_ids


def _indices_and_counts(n_images, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    indices = np.empty((n_bootstrap, n_images), np.int64)
    counts = np.empty((n_bootstrap, n_images), np.float64)
    for draw in range(n_bootstrap):
        # Same calls, sizes and order as the production loop; multinomial draws
        # would be distributionally equivalent but would change this sequence.
        indices[draw] = rng.integers(0, n_images, size=n_images)
        counts[draw] = np.bincount(indices[draw], minlength=n_images)
    return indices, counts


def _subject_scores(array, indices, counts, *, batch_size, voxel_chunk):
    n_draws, n_images = indices.shape
    n_voxels = array['target'].shape[1]
    score_sums, finite_counts = np.zeros((n_draws, 2)), np.zeros((n_draws, 2), np.int64)
    fallback = np.zeros(n_draws, bool)
    eps, cancellation_factor = np.finfo(np.float64).eps, 64. * n_images
    offset_relative_tolerance = 1e-11
    global_risky_columns = 0
    for first in range(0, n_voxels, voxel_chunk):
        last = min(first + voxel_chunk, n_voxels)
        originals = [array[name][:, first:last] for name in ('target', 'model', 'baseline')]
        with np.errstate(over='ignore', invalid='ignore'):
            centered = [x - x.mean(0) for x in originals]
            risky = np.zeros(last - first, bool)
            for raw, x in zip(originals, centered):
                spread = np.sqrt(np.mean(x * x, axis=0))
                # Constants need the original scorer: decimal constants can
                # acquire nonzero roundoff variance in its resampled mean.
                risky |= np.ptp(raw, axis=0) == 0
                risky |= ~np.isfinite(spread)
                risky |= 128. * eps * np.max(np.abs(raw), axis=0) > offset_relative_tolerance * spread
            global_risky_columns += int(risky.sum())
            if risky.any():
                fallback[:] = True
                break
            t, m, b = centered
            features = np.concatenate((t, m, b, t*t, m*m, b*b, t*m, t*b), axis=1)
        if not np.isfinite(features).all():
            fallback[:] = True
            break
        for begin in range(0, n_draws, batch_size):
            end = min(begin + batch_size, n_draws)
            moments = counts[begin:end] @ features
            st, sm, sb, qt, qm, qb, ctm, ctb = np.split(moments, 8, axis=1)
            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                vt = qt - st * st / n_images
                for column, sx, qx, cross in ((0, sm, qm, ctm), (1, sb, qb, ctb)):
                    vx = qx - sx * sx / n_images
                    covariance = cross - st * sx / n_images
                    # This tolerance triggers canonical recomputation; it is
                    # never an epsilon added to the score or a clipping rule.
                    error_t = cancellation_factor * eps * (np.abs(qt) + st*st/n_images)
                    error_x = cancellation_factor * eps * (np.abs(qx) + sx*sx/n_images)
                    unstable = ((vt <= error_t) | (vx <= error_x)
                                | ~np.isfinite(vt) | ~np.isfinite(vx) | ~np.isfinite(covariance))
                    denominator = np.sqrt(vt * vx)
                    correlation = np.where(denominator > 0, covariance / denominator, np.nan)
                    error_r = (cancellation_factor * eps *
                               (np.sqrt(np.abs(qt * qx)) + np.abs(st*sx) / n_images) / denominator
                               + .5 * np.abs(correlation) * (error_t/vt + error_x/vx))
                    unstable |= (~np.isfinite(denominator) | (denominator <= 0)
                                 | ~np.isfinite(error_r) | (error_r > 5e-11))
                    fallback[begin:end] |= unstable.any(axis=1)
                    values = np.sign(correlation) * correlation**2
                    finite = np.isfinite(values)
                    score_sums[begin:end, column] += np.where(finite, values, 0.).sum(axis=1)
                    finite_counts[begin:end, column] += finite.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        scores = np.where(finite_counts > 0, score_sums / finite_counts, np.nan)
    for draw in np.flatnonzero(fallback):
        # Recompute complete original-width arrays, not selected columns:
        # column slicing can change NumPy reduction order/undefined constants.
        scores[draw] = _paired_scores([array], indices[draw], 'signed_r2')[0]
    return scores, {'fallback_subject_draws': int(fallback.sum()),
                    'global_risky_columns_before_fallback': global_risky_columns,
                    'cancellation_factor_eps': cancellation_factor,
                    'offset_relative_tolerance': offset_relative_tolerance}


def paired_image_bootstrap_weighted(subject_data, *, metric='signed_r2', n_bootstrap=2000,
                                seed=0, batch_size=32, voxel_chunk=2048):
    """Return canonical report fields plus separate engine diagnostics.

    Ordinary per-image means retain the direct implementation. Accelerated
    draws are numerically checked; universal bitwise equality is not assumed.
    """
    started = time.perf_counter()
    if metric != 'signed_r2':
        return paired_image_bootstrap(subject_data, metric=metric, n_bootstrap=n_bootstrap,
                                      seed=seed), {'fast_path_used': False}
    for name, value, minimum in (('n_bootstrap', n_bootstrap, 2), ('batch_size', batch_size, 1),
                                 ('voxel_chunk', voxel_chunk, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    subjects, arrays, image_ids = _prepare(subject_data)
    n_images = len(image_ids)
    point = _paired_scores(arrays, np.arange(n_images), metric)
    if not np.isfinite(point).all():
        raise ValueError('observed neural score has no defined voxel correlations')
    indices, counts = _indices_and_counts(n_images, n_bootstrap, seed)
    draws, diagnostics = [], []
    for array in arrays:
        scores, info = _subject_scores(array, indices, counts,
                                      batch_size=batch_size, voxel_chunk=voxel_chunk)
        check_count = min(8, n_bootstrap)
        direct = np.asarray([_paired_scores([array], row, 'signed_r2')[0]
                             for row in indices[:check_count]])
        checked = scores[:check_count]
        finite = np.isfinite(direct)
        if not np.array_equal(finite, np.isfinite(checked)):
            raise ValueError('weighted bootstrap canonical spotcheck finite masks differ')
        max_error = float(np.max(np.abs(checked[finite] - direct[finite]))) if finite.any() else 0.
        if max_error > 1e-10:
            raise ValueError(f'weighted bootstrap canonical spotcheck differs by {max_error:.6g}')
        info['canonical_spotcheck'] = {
            'n_draws': check_count, 'atol': 1e-10, 'rtol': 0.,
            'max_absolute_score_difference': max_error, 'finite_masks_match': True}
        draws.append(scores)
        diagnostics.append(info)
    draws = np.stack(draws, axis=1)
    valid = np.isfinite(draws).all(axis=(1, 2))
    draws = draws[valid]
    if len(draws) < 2:
        raise ValueError('fewer than two valid paired bootstrap draws; neural targets may be degenerate')
    report = {
        'metric': metric, 'confidence': .95, 'interval': 'paired_percentile',
        'n_bootstrap': int(n_bootstrap), 'n_valid_bootstrap': len(draws),
        'n_degenerate_bootstrap': int(n_bootstrap - len(draws)), 'seed': int(seed),
        'resampling_unit': 'shared_image_id', 'gallery_resampled': False,
        'subject_aggregation': 'equal_weight_mean', 'subjects_resampled': False,
        'subjects': subjects, 'n_images': n_images, 'image_ids': image_ids,
        'mean_over_subjects': _paired_interval(point.mean(0), draws.mean(1)),
        'per_subject': {subject: _paired_interval(point[i], draws[:, i])
                        for i, subject in enumerate(subjects)},
    }
    return report, {'fast_path_used': True, 'precision': 'float64', 'subject_diagnostics': diagnostics,
                    'draw_indices_sha256': hashlib.sha256(indices.tobytes()).hexdigest(),
                    'seconds': time.perf_counter() - started,
                    'batch_size': batch_size, 'voxel_chunk': voxel_chunk}
