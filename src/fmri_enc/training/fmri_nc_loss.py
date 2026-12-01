"""Explicit NC-score training for the bounded frozen-native joint pilot.

No held-out responses are used here. Noise ceilings are the existing dataset
metadata used by voxel selection/evaluation, NOT TRAIN-estimated statistics.
They never become model inputs, trainable parameters, or inference state.
"""

from collections.abc import Mapping
import hashlib
import math

import numpy as np
import torch


def resolve_fmri_nc_loss(cfg):
    options = cfg.training.get('fmri_nc_loss')
    if options is None:
        return None
    if (not isinstance(options, Mapping)
            or set(options) != {'weight', 'mse_weight', 'nc_source'}
            or options['nc_source'] != 'predeclared_dataset'):
        raise ValueError('fmri_nc_loss requires weight/mse_weight/nc_source=predeclared_dataset')
    for key in ('weight', 'mse_weight'):
        value = options[key]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'fmri_nc_loss.{key} must be finite and positive')
    if (cfg.training.get('core5_protocol') != 'single_roi_nc_v1'
            or cfg.training.get('val_metric') != 'five_task'
            or cfg.training.get('frozen_native_residual') is not True
            or cfg.training.get('average_repeats') is not True
            or not 0 < float(cfg.data.val_frac) < 1
            or cfg.model.fmri.get('loss_var_norm', False)
            or float((cfg.training.get('fmri_correlation_loss') or {}).get('weight', 0)) != 0):
        raise ValueError('fmri_nc_loss requires the image-averaged frozen-native core5 pilot '
                         'with VALID selection, no variance loss or legacy Pearson auxiliary')
    return dict(options)


def build_nc_loss_weights(msb, cfg, device):
    """Bind fixed per-subject NC values to the assembled native voxel layout."""
    weights, hashes = [], {}
    for subject in msb.subjects:
        view = msb.views[subject]
        nc = np.asarray(view.nc, dtype=np.float32)
        if nc.shape != (view.fmri_token_layout.n_voxels,) or not np.isfinite(nc).all():
            raise ValueError(f'{subject}: NC loss weights disagree with native voxel layout')
        nc = np.ascontiguousarray(nc)
        weights.append(torch.tensor(nc, dtype=torch.float32, device=device))
        hashes[subject] = hashlib.sha256(nc.tobytes()).hexdigest()
    return weights, {
        'options': dict(cfg.training.fmri_nc_loss),
        'objective': 'mse_weight * MSE - weight * mean(sign(r)*r**2/max(NC,0.01))',
        'noise_ceiling_source': 'predeclared_dataset_metadata_not_train_estimated',
        'nc_desc': cfg.data.nc_desc, 'nc_sha256_by_subject': hashes,
        'batch_statistics': 'TRAIN_only_after_aligned_MixUp',
        'constant_targets': 'zero_score_in_full_valid_voxel_denominator',
        'prediction_std_floor': '0.1 * target_std', 'target_variance_floor': 1e-8,
        'target_sampling': 'uniform_parent_inverse_inclusion_full_voxel_mean',
        'limitation': 'Minibatch correlation is not unbiased full-dataset correlation.',
    }


def nc_weights_for_output(model, out, batch, nc_by_subject):
    """Gather ``[V]`` or padded ``[parents, chunk]`` NC weights for this output."""
    if 'fmri' not in out['preds']:
        return None
    sid_values = torch.as_tensor(batch['subject_idx']).reshape(-1)
    if not sid_values.numel() or not bool((sid_values == sid_values[0]).all()):
        raise ValueError('NC loss requires a subject-homogeneous batch')
    sid = int(sid_values[0].item())
    if nc_by_subject is None or not 0 <= sid < len(nc_by_subject):
        raise ValueError('NC loss is missing this subject\'s fixed noise ceilings')
    nc = nc_by_subject[sid]
    slot = model.fmri_embed.slots[sid]
    if nc.shape != (slot.n_voxels,):
        raise ValueError('NC loss native voxel width differs')
    idx = out['fmri_tgt_idx']
    if idx is not None:
        gather = slot.gather_tok[idx]
        nc = torch.where(gather >= 0, nc[gather.clamp_min(0)], torch.ones_like(gather, dtype=nc.dtype))
    if nc.shape != out['preds']['fmri'].shape[1:]:
        raise ValueError('NC loss target ordering/shape differs')
    return nc
