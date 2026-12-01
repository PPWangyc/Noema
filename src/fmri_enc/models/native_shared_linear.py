"""An eval-only, TRAIN-calibrated linear branch with one native output basis.

This module contains two input factors and a common native response factor; it
does not contain separate task output heads. The first supported joint query
uses the visible-brain input factor only (image weight zero). Input statistics
and affine offsets must be fitted on TRAIN and installed explicitly by the
calibration caller. Construction uses no random draws. No fitting occurs here.
"""

from collections.abc import Mapping
import math
import numbers

import torch
from torch import nn


def native_shared_linear_options(value):
    """Validate the opt-in configuration without creating tensors or using RNG."""
    if value is None:
        return None
    fields = {'rank', 'neural_weight', 'joint_image_weight'}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError('model.fmri.native_shared_linear requires exactly '
                         'rank, neural_weight and joint_image_weight')
    rank = value['rank']
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral) or not 1 <= rank <= 1024:
        raise ValueError('native_shared_linear rank must be an integer in [1, 1024]')
    weights = []
    for name in ('neural_weight', 'joint_image_weight'):
        weight = value[name]
        if (isinstance(weight, bool) or not isinstance(weight, numbers.Real)
                or not math.isfinite(weight) or not 0 <= weight <= 1):
            raise ValueError(f'native_shared_linear {name} must be finite in [0, 1]')
        weights.append(float(weight))
    if weights[1] != 0.:
        raise ValueError('native_shared_linear currently requires joint_image_weight=0')
    return int(rank), *weights


class NativeSharedLinear(nn.Module):
    """Shared response-basis operator with explicit visible native input indices.

    Parameters are ``image_weight[P,D,r]``, ``brain_weight[V,r]`` and the shared
    ``output_basis[V,r]``. Means/scales, input-factor biases, response mean and
    fixed mixture weights are FP32 buffers. Zero parameters and unit scales are
    placeholders, not a fitted model. A multi-subject 4M owns one instance per
    subject; no native voxel basis is shared across subjects. The configured
    neural weight is fixed for one saved checkpoint and applies to all three
    brain conditions and every subject branch.
    """

    VERSION = 1

    def __init__(self, num_patches, image_dim, n_voxels, rank,
                 neural_weight, joint_image_weight):
        super().__init__()
        parsed = native_shared_linear_options(dict(rank=rank, neural_weight=neural_weight,
                                                    joint_image_weight=joint_image_weight))
        for name, value in (('num_patches', num_patches), ('image_dim', image_dim), ('n_voxels', n_voxels)):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
                raise ValueError(f'native_shared_linear {name} must be a positive integer')
        self.num_patches, self.image_dim, self.n_voxels = int(num_patches), int(image_dim), int(n_voxels)
        self.rank = parsed[0]
        if self.rank > self.n_voxels:
            raise ValueError('native_shared_linear rank cannot exceed the native voxel count')
        p, d, v, r = self.num_patches, self.image_dim, self.n_voxels, self.rank
        self.image_weight = nn.Parameter(torch.zeros(p, d, r, dtype=torch.float32))
        self.brain_weight = nn.Parameter(torch.zeros(v, r, dtype=torch.float32))
        self.output_basis = nn.Parameter(torch.zeros(v, r, dtype=torch.float32))
        for name, shape in (('image_mean', (p, d)), ('brain_mean', (v,)),
                            ('image_bias', (r,)), ('brain_bias', (r,)), ('response_mean', (v,))):
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float32))
        self.register_buffer('image_scale', torch.ones(p, d, dtype=torch.float32))
        self.register_buffer('brain_scale', torch.ones(v, dtype=torch.float32))
        self.register_buffer('neural_weight', torch.tensor(parsed[1], dtype=torch.float32))
        self.register_buffer('joint_image_weight', torch.tensor(parsed[2], dtype=torch.float32))

    @staticmethod
    def _indices(value, size, device, name):
        if (not torch.is_tensor(value) or value.ndim != 1 or value.numel() == 0
                or value.dtype not in (torch.int32, torch.int64) or value.device != device
                or bool((value < 0).any()) or bool((value >= size).any())
                or value.unique().numel() != value.numel()):
            raise ValueError(f'native_shared_linear {name} must be nonempty unique native indices on {device}')
        return value

    @staticmethod
    def _input(value, shape, device, name):
        if (not torch.is_tensor(value) or tuple(value.shape) != shape
                or value.dtype != torch.float32 or value.device != device):
            raise ValueError(f'native_shared_linear {name} must be FP32 with shape {shape} on {device}')

    def forward(self, neural_prediction, *, image_tokens, brain_values,
                image_indices, brain_indices, target_indices=None, target_mask=None):
        """Blend predictions, indexing visible values before any input arithmetic.

        ``image_indices`` indexes raw patches; ``brain_indices`` indexes native
        voxels. ``None`` means the input modality is absent. Both may be present,
        but the supported joint linear component uses brain only. Target indices
        are native, in the requested order. With a token padding mask, those
        indices correspond exactly to its flattened true entries, and padded
        outputs remain zero. No target values are consumed by this module.
        """
        if self.training:
            raise ValueError('native_shared_linear is eval-only; SGD augmentation is not defined')
        if (not torch.is_tensor(neural_prediction) or neural_prediction.ndim not in (2, 3)
                or neural_prediction.dtype != torch.float32):
            raise ValueError('native_shared_linear neural prediction must be FP32 [B,V] or [B,T,C]')
        device, batch_size = neural_prediction.device, neural_prediction.shape[0]
        if any(t.dtype != torch.float32 or t.device != device
               for t in (*self.parameters(), *self.buffers())):
            raise ValueError('native_shared_linear parameters and buffers must remain FP32 on the prediction device')
        eta = float(self.neural_weight.item())
        if not math.isfinite(eta) or not 0 <= eta <= 1 or self.joint_image_weight.item() != 0.:
            raise ValueError('native_shared_linear mixture buffers are invalid')
        if eta == 1.:
            return neural_prediction  # Exact source control, without multiplication or extra reads.
        if brain_indices is None and image_indices is None:
            raise ValueError('native_shared_linear needs visible image or native brain inputs')
        # Ambient autocast must not silently change the calibrated FP32 operator.
        with torch.autocast(device_type=device.type, enabled=False):
            if brain_indices is not None:
                idx = self._indices(brain_indices, self.n_voxels, device, 'brain_indices')
                self._input(brain_values, (batch_size, self.n_voxels), device, 'brain_values')
                # Gather first: hidden voxel values/statistics/weights are never read.
                visible, mean, scale = brain_values[:, idx], self.brain_mean[idx], self.brain_scale[idx]
                if not bool(torch.isfinite(visible).all()) or not bool((torch.isfinite(scale) & (scale > 0)).all()):
                    raise ValueError('native_shared_linear visible brain values/scales are invalid')
                latent = ((visible - mean) / scale) @ self.brain_weight[idx] + self.brain_bias
            else:
                idx = self._indices(image_indices, self.num_patches, device, 'image_indices')
                self._input(image_tokens, (batch_size, self.num_patches, self.image_dim), device, 'image_tokens')
                visible, mean, scale = image_tokens[:, idx], self.image_mean[idx], self.image_scale[idx]
                if not bool(torch.isfinite(visible).all()) or not bool((torch.isfinite(scale) & (scale > 0)).all()):
                    raise ValueError('native_shared_linear visible image values/scales are invalid')
                latent = ((visible - mean) / scale).reshape(batch_size, -1) @ self.image_weight[idx].reshape(-1, self.rank)
                latent = latent + self.image_bias
            if target_indices is None:
                if target_mask is not None or tuple(neural_prediction.shape) != (batch_size, self.n_voxels):
                    raise ValueError('native_shared_linear full native target shape is invalid')
                raw = latent @ self.output_basis.T + self.response_mean
            else:
                idx = self._indices(target_indices, self.n_voxels, device, 'target_indices')
                values = latent @ self.output_basis[idx].T + self.response_mean[idx]
                if target_mask is None:
                    if tuple(neural_prediction.shape) != (batch_size, idx.numel()):
                        raise ValueError('native_shared_linear native target shape is invalid')
                    raw = values
                else:
                    if (not torch.is_tensor(target_mask) or target_mask.dtype != torch.bool
                            or target_mask.device != device or target_mask.ndim != 2
                            or tuple(neural_prediction.shape[1:]) != tuple(target_mask.shape)
                            or int(target_mask.sum()) != idx.numel()):
                        raise ValueError('native_shared_linear target mask disagrees with native targets')
                    raw = torch.zeros_like(neural_prediction)
                    raw[:, target_mask] = values
            result = raw if eta == 0. else eta * neural_prediction + (1. - eta) * raw
            if target_mask is not None:
                result = result.masked_fill(~target_mask.unsqueeze(0), 0.)
            if not bool(torch.isfinite(result).all()):
                raise ValueError('native_shared_linear prediction is nonfinite')
            return result
