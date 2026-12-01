"""Mask-dependent ROI grouping for the visible fMRI input only.

The existing parent-token layout still defines masks, output queries and voxel
targets. This module repartitions its *visible* voxels in native index order,
never across ROI boundaries. No response values enter allocation or grouping.
Read vectors and averaged parent positional embeddings are reused; no learned
parameters, training statistics, teacher or prediction branch are introduced.
"""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def allocate_roi_tokens(counts, budget):
    """Capped proportional allocation, with one token per present ROI."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or not len(counts) or np.any(counts < 1):
        raise ValueError("adaptive input requires nonempty visible ROI counts")
    if budget < len(counts):
        raise ValueError("adaptive_input_token_budget must cover every visible ROI")
    total = min(int(counts.sum()), budget)
    allocation = np.ones_like(counts)
    remaining = total - len(counts)
    capacity = counts - 1
    if remaining:
        quota = remaining * capacity / capacity.sum()
        extra = np.floor(quota).astype(np.int64)
        remainder = remaining - int(extra.sum())
        # Stable ROI-order tie breaking; quota never exceeds available capacity.
        order = np.argsort(-(quota - extra), kind="stable")
        extra[order[:remainder]] += 1
        allocation += extra
    return allocation


@dataclass(frozen=True)
class AdaptiveInputPlan:
    voxels: np.ndarray                 # (groups, max_group_size), -1 padding
    parents: np.ndarray                # original parent for each visible voxel
    counts: np.ndarray                 # (groups,), strictly positive
    rois: np.ndarray                   # (groups,)


def build_adaptive_input_plan(layout, selected, budget):
    """Cover each selected voxel exactly once, keeping ROI and target identity."""
    parents = (np.arange(layout.num_tokens, dtype=np.int64) if selected is None
               else np.asarray(selected, dtype=np.int64))
    if (parents.ndim != 1 or not len(parents) or np.any(parents < 0)
            or np.any(parents >= layout.num_tokens)
            or len(np.unique(parents)) != len(parents)):
        raise ValueError("adaptive visible parent indices must be unique and in range")
    grid = np.asarray(layout.gather_idx).reshape(layout.num_tokens, layout.chunk)
    visible = grid[parents].reshape(-1)
    owners = np.repeat(parents, layout.chunk)
    valid = visible >= 0
    visible, owners = visible[valid], owners[valid]
    roi_ids = np.asarray(layout.token_roi)[owners]
    present, counts = np.unique(roi_ids, return_counts=True)
    allocation = allocate_roi_tokens(counts, budget)
    groups, group_parents, group_rois = [], [], []
    for roi, number in zip(present, allocation):
        positions = np.flatnonzero(roi_ids == roi)
        positions = positions[np.argsort(visible[positions], kind="stable")]
        for piece in np.array_split(positions, int(number)):
            groups.append(visible[piece])
            group_parents.append(owners[piece])
            group_rois.append(roi)
    sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    shape = (len(groups), int(sizes.max()))
    vg, pg = np.full(shape, -1, dtype=np.int64), np.full(shape, -1, dtype=np.int64)
    for i, (voxels, parent) in enumerate(zip(groups, group_parents)):
        vg[i, :len(voxels)], pg[i, :len(parent)] = voxels, parent
    return AdaptiveInputPlan(vg, pg, sizes, np.asarray(group_rois, dtype=np.int64))


class AdaptiveROIInput(nn.Module):
    """Parameter-free regrouping with a persistent checkpoint contract."""

    def __init__(self, layouts, budget):
        super().__init__()
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError("adaptive_input_token_budget must be a positive integer")
        for layout in layouts:
            if len(np.unique(layout.token_roi)) > budget:
                raise ValueError("adaptive_input_token_budget must cover every visible ROI")
        self.budget = budget
        self.layouts = layouts
        # Adding/changing this option cannot silently reuse another tokenizer's
        # checkpoint even though the learned tensor shapes are identical.
        self.register_buffer("budget_contract", torch.tensor(budget, dtype=torch.int64))
        self._plans = OrderedDict()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        saved = state_dict.get(prefix + "budget_contract")
        if saved is not None and (saved.dtype != torch.int64 or saved.shape != ()
                                  or saved.item() != self.budget):
            error_msgs.append(prefix + "adaptive input token budget differs from checkpoint")
            return
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def plan(self, sid, idx, device):
        selected = None if idx is None else tuple(idx.detach().cpu().tolist())
        key = (sid, selected, str(device))
        if key in self._plans:
            self._plans.move_to_end(key)
            return self._plans[key]
        layout = self.layouts[sid]
        plan = build_adaptive_input_plan(layout, selected, self.budget)
        tensors = (
            torch.as_tensor(np.where(plan.voxels < 0, layout.n_voxels, plan.voxels), device=device),
            torch.as_tensor(np.where(plan.parents < 0, layout.num_tokens, plan.parents), device=device),
            torch.as_tensor(plan.counts, device=device),
        )
        self._plans[key] = tensors
        if len(self._plans) > 128:
            self._plans.popitem(last=False)
        return tensors

    def forward(self, fmri, sid, idx, slot, parent_extra, normalization):
        """Return (batch, <=budget, hidden) pre-LN input features.

        Gather visible responses before arithmetic: hidden NaNs, magnitudes,
        or gradients cannot enter either grouping or token contents.
        """
        voxels, parents, counts = self.plan(sid, idx, fmri.device)
        values = torch.cat([fmri, fmri.new_zeros(fmri.size(0), 1)], dim=1)[:, voxels]
        weights = torch.cat([slot.read_w, slot.read_w.new_zeros(1, slot.read_w.size(1))])[voxels]
        content = torch.einsum("bgv,gvh->bgh", values, weights.to(values.dtype))
        denominator = counts.to(content.dtype)
        if normalization == "sqrt_count":
            denominator = denominator.sqrt()
        content = content / denominator[None, :, None]
        extra = torch.cat([parent_extra, parent_extra.new_zeros(1, parent_extra.size(1))])[parents]
        extra = extra.sum(dim=1) / counts[:, None]
        return content + extra
