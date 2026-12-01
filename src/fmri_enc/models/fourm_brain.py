"""4M-style any-to-any brain model: sparse encoder + cross-attn decoder.

Per training step, modalities (fMRI + image modalities) are randomly
partitioned into two whole-modality sets:

* **encoder set** -- visible inputs. Their tokens are projected to a
  shared hidden space, given positional + modality embeds, and run
  through a bidirectional Transformer encoder.
* **decoder set** -- reconstruction targets. A learned per-modality
  ``[MASK_m]`` vector is placed at every position of each target
  modality (still summed with the same pos + mod embeds); these mask
  queries go through a Transformer decoder that cross-attends to the
  encoder output. Per-modality output heads regress back to the
  original token space.

Loss is MSE between predicted and ground-truth tokens for the decoder
set; the encoder set contributes only as context.

This mirrors Apple 4M's structure (https://github.com/apple/ml-4m):
asymmetric encoder/decoder with cross-attention, per-step random split
between input and target modalities. It deliberately **skips** 4M's VQ
tokenization and CE loss -- modalities stay continuous and the loss is
MSE on the original feature space. It also **skips** per-token masking
inside a modality: whole modalities go to one side or the other, which
is the simplest non-trivial any-to-any setup.

The model is joint multi-subject only, with a single supported fMRI
tokenizer: ``roi_linear``. Voxels are grouped into ROI-coherent tokens
(``fmri_enc.rois.build_fmri_token_layout``); each voxel owns a learned
per-subject read/write vector, so a token is ``sum_v beta_v * read_w_v``
and the readout is ``<write_w_v, latent>`` (ridge-like per-voxel freedom,
UBE / MindEye2-style). One shared transformer + ROI / subject embeddings
serve all subjects; each subject has its own voxel slots. The optional
caption modality rides an autoregressive text head (4M's text path).
"""

import math
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn as nn

from .mindeye2 import MINDEYE2_ARCHITECTURE, MindEye2Retrieval
from .native_shared_linear import NativeSharedLinear, native_shared_linear_options
from .adaptive_roi_input import AdaptiveROIInput
from .moe_ffn import convert_stack_to_moe, resolve_moe_options, routing_summary

# Defaults for the focused "recurrence-only" fixed split (ceiling test): train
# only the three completions the recurrence analysis scores -- V1->IT,
# image->IT, V1+image->IT -- so a dedicated 4M can be compared head-to-head
# with the linear ridge. Same ROI sets as src/analyze_recurrence.py.
_DEFAULT_RECUR_EARLY = ["V1", "V2"]
_DEFAULT_RECUR_TARGET = ["LOC", "FFA", "OFA", "FBA", "PPA", "VWFA1", "VWFA2",
                         "EBA", "vobjects"]


# ── Per-modality input embedders ─────────────────────────────────────

class _ImageInputEmbed(nn.Module):
    """Project image patch tokens to H and add pos + modality embeds."""

    def __init__(self, in_dim, num_patches, hidden, input_dropout=0.0):
        super().__init__()
        self.num_tokens = int(num_patches)
        self.input_dropout = float(input_dropout)
        self.proj = nn.Linear(in_dim, hidden)
        self.pos = nn.Parameter(torch.randn(num_patches, hidden) * 0.02)
        self.mod_embed = nn.Parameter(torch.randn(hidden) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(hidden) * 0.02)
        self.in_norm = nn.LayerNorm(hidden)

    def encode_input(self, tokens, idx=None):
        """Encoder side. ``(B, P, D_in) -> (B, P, H)`` (or the ``idx`` token
        subset, ``(B, len(idx), H)``, for partial-image masking)."""
        if self.training and self.input_dropout > 0:
            # Augment only visible raw inputs; targets and the original MixCo
            # gallery may share the caller's storage and must stay untouched.
            visible = tokens if idx is None else tokens[:, idx]
            visible = nn.functional.dropout(
                visible, p=self.input_dropout, training=True, inplace=False)
            pos = self.pos if idx is None else self.pos[idx]
            return self.in_norm(self.proj(visible) + pos + self.mod_embed)
        x = self.proj(tokens) + self.pos + self.mod_embed
        x = self.in_norm(x)
        return x if idx is None else x[:, idx]

    def decoder_queries(self, B, idx=None):
        """Decoder side. ``[MASK_m] + pos + mod + LN`` -> ``(B, P, H)`` (or the
        ``idx`` masked-token subset for partial-image masking)."""
        x = self.mask_token.expand(B, self.num_tokens, -1) \
            + self.pos + self.mod_embed
        x = self.in_norm(x)
        return x if idx is None else x[:, idx]


# ── Per-modality output heads ────────────────────────────────────────

class _ImageOutputHead(nn.Module):
    """Predict the modality's original patch embedding back from H."""

    def __init__(self, hidden, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.head(self.norm(x))


# ── Multi-subject ROI fMRI tokenizer (shared backbone + per-subject) ──

class _SubjFMRISlot(nn.Module):
    """Per-subject buffers + position embedding for the shared ROI fMRI
    tokenizer.

    Holds everything that is *specific* to one subject's voxel space:
    the ROI gather indices (voxel <-> token-slot map), the per-token ROI
    ids (in the GLOBAL ROI vocabulary, so they index the shared
    embeddings), the scatter buffers for the output head, and the
    positional embedding (its length is this subject's token count). The
    learned projection / ROI / subject embeddings and the mask token live
    once on :class:`_MultiSubjectROIFMRIEmbed` and are shared across all
    slots -- that sharing is the point of multi-subject training."""

    def __init__(self, layout, hidden):
        super().__init__()
        self.num_tokens = int(layout.num_tokens)
        self.chunk = int(layout.chunk)
        self.n_voxels = int(layout.n_voxels)
        self.pos = nn.Parameter(torch.randn(self.num_tokens, hidden) * 0.02)
        gi = torch.as_tensor(layout.gather_idx, dtype=torch.long)
        self.register_buffer(
            "gather_clamped",
            torch.where(gi < 0, torch.full_like(gi, self.n_voxels), gi))
        self.register_buffer(
            "token_roi", torch.as_tensor(layout.token_roi, dtype=torch.long))
        self.register_buffer(
            "valid_mask", (gi.view(self.num_tokens, self.chunk) >= 0))
        valid = gi >= 0
        self.register_buffer(
            "valid_slots", torch.nonzero(valid, as_tuple=False).squeeze(1))
        self.register_buffer("vox_of_valid", gi[valid])
        self.register_buffer("gather_tok", gi.view(self.num_tokens, self.chunk))
        self.register_buffer("valid_tok", valid.view(self.num_tokens, self.chunk))
        # roi_linear tokenizer: each voxel gets its OWN learned H-dim read /
        # write weight (ridge-like per-voxel freedom; UBE / MindEye2-style), so
        # a token is sum_v(beta_v * read_w_v) over its voxels and the readout is
        # <write_w_v, latent_token(v)>. Per-subject (different voxel spaces); the
        # downstream transformer + ROI/subject embeds stay shared. The
        # token LAYOUT (gather/valid_mask/scatter) is identical to the shared
        # chunk tokenizer -- only the projection changes.
        self.read_w = nn.Parameter(torch.randn(self.n_voxels, hidden) * 0.02)
        self.write_w = nn.Parameter(torch.randn(self.n_voxels, hidden) * 0.02)
        self.register_buffer(
            "tok_counts",
            self.valid_mask.sum(1).clamp(min=1).to(torch.float32))

    def _grid(self, w):
        """Per-voxel weight ``(V, H)`` -> token grid ``(T, chunk, H)`` (pad=0)."""
        wp = torch.cat([w, w.new_zeros(1, w.size(1))], dim=0)   # sentinel pad row
        return wp[self.gather_clamped].view(self.num_tokens, self.chunk, -1)

    def read_grid(self):
        return self._grid(self.read_w)

    def write_grid(self):
        return self._grid(self.write_w)


class _MultiSubjectROIFMRIEmbed(nn.Module):
    """ROI fMRI tokenizer shared across subjects, plus subject embedding.

    Shared (learned once): ``roi_embed`` (indexed by GLOBAL ROI ids),
    ``subject_embed`` (the per-subject token added to every fMRI token),
    ``mask_token``, and ``in_norm``. Per-subject state (incl. the per-voxel
    read/write weights) lives in :class:`_SubjFMRISlot` (``self.slots[sid]``).

    ``encode_input`` / ``decoder_queries`` take ``sid`` to select the slot.
    Optional decoder subdivision gives each parent token K output queries.
    Its offsets may be shared or independent for each subject/parent/group;
    visible input tokens and the native voxel layout remain unchanged."""

    def __init__(self, layouts, n_subjects, hidden, n_rois=None,
                 readout_normalization="mean", decoder_queries_per_token=1,
                 independent_decoder_queries=False, adaptive_input_token_budget=0):
        super().__init__()
        if readout_normalization not in ("mean", "sqrt_count"):
            raise ValueError(
                "model.fmri.readout_normalization must be 'mean' or "
                f"'sqrt_count', got {readout_normalization!r}.")
        self.readout_normalization = readout_normalization
        chunk = int(layouts[0].chunk)
        if any(int(l.chunk) != chunk for l in layouts):
            raise ValueError(
                "multi-subject ROI tokenizer needs a shared voxels_per_token "
                "(chunk) across subjects so the layout is shareable.")
        self.chunk = chunk
        if (isinstance(decoder_queries_per_token, (bool, np.bool_))
                or not isinstance(decoder_queries_per_token, (int, np.integer))
                or decoder_queries_per_token < 1
                or chunk % decoder_queries_per_token):
            raise ValueError(
                "model.fmri.decoder_queries_per_token must be a positive integer "
                f"dividing voxels_per_token={chunk}; got {decoder_queries_per_token!r}.")
        self.decoder_queries_per_token = int(decoder_queries_per_token)
        if not isinstance(independent_decoder_queries, bool):
            raise ValueError("model.fmri.independent_decoder_queries must be a boolean")
        if independent_decoder_queries and self.decoder_queries_per_token == 1:
            raise ValueError("model.fmri.independent_decoder_queries requires decoder_queries_per_token > 1")
        self.independent_decoder_queries = independent_decoder_queries
        self.roi_embed = nn.Embedding(int(n_rois), hidden)
        self.subject_embed = nn.Embedding(int(n_subjects), hidden)
        nn.init.normal_(self.roi_embed.weight, std=0.02)
        nn.init.normal_(self.subject_embed.weight, std=0.02)
        self.mask_token = nn.Parameter(torch.randn(hidden) * 0.02)
        # Per-modality identity tag (parallel to the image path's mod_embed):
        # one learned vector added to every fMRI token on BOTH the encoder and
        # decoder sides (via _extra), shared across subjects.
        self.mod_embed = nn.Parameter(torch.randn(hidden) * 0.02)
        self.in_norm = nn.LayerNorm(hidden)
        self.slots = nn.ModuleList([_SubjFMRISlot(l, hidden) for l in layouts])
        if (isinstance(adaptive_input_token_budget, bool)
                or not isinstance(adaptive_input_token_budget, int)
                or adaptive_input_token_budget < 0):
            raise ValueError("adaptive_input_token_budget must be a nonnegative integer")
        self.adaptive_input_token_budget = adaptive_input_token_budget
        # Optional shared MLP after the per-voxel read projection; FourMBrain
        # attaches it last (see ``model.fmri.input_head``).
        self.input_mlp = None
        if adaptive_input_token_budget:
            self.adaptive_input = AdaptiveROIInput(layouts, adaptive_input_token_budget)
        if self.decoder_queries_per_token > 1:
            # Both variants consume the same single draw. Untied offsets start
            # identically, while clone gives every parent/group independent
            # storage and gradients. K=1 still adds no state or random draws.
            offsets = torch.randn(self.decoder_queries_per_token, hidden) * 0.02
            if self.independent_decoder_queries:
                for slot in self.slots:
                    slot.subquery_pos = nn.Parameter(
                        offsets.unsqueeze(0).expand(slot.num_tokens, -1, -1).clone())
            else:
                self.subquery_pos = nn.Parameter(offsets)

    def num_tokens_of(self, sid):
        return self.slots[sid].num_tokens

    def _extra(self, slot, sid):
        """pos + roi + subject + modality -> (T_s, H)."""
        return (slot.pos + self.roi_embed(slot.token_roi)
                + self.subject_embed.weight[sid] + self.mod_embed)

    def _chunks(self, fmri, slot):
        B = fmri.size(0)
        padded = torch.cat([fmri, fmri.new_zeros(B, 1)], dim=1)
        return padded[:, slot.gather_clamped].view(B, slot.num_tokens, slot.chunk)

    def _project(self, fmri, slot, idx=None):
        """Betas ``(B, V)`` -> token features ``(B, T, H)`` via the per-voxel
        read weights. Legacy mean divides by count; optional sqrt-count
        scaling retains stronger input variation for large voxel chunks.
        Optional ``idx`` projects only the selected visible token rows."""
        if idx is None:
            b_tok = self._chunks(fmri, slot)             # (B, T, chunk)
            rg = slot.read_grid().to(b_tok.dtype)        # (T, chunk, H)
        else:
            padded = torch.cat([fmri, fmri.new_zeros(fmri.size(0), 1)], dim=1)
            gather = slot.gather_clamped.view(slot.num_tokens, slot.chunk)[idx]
            b_tok = padded[:, gather]                  # (B, n, chunk)
            rg = slot.read_grid()[idx].to(b_tok.dtype)  # (n, chunk, H)
        proj = torch.einsum("btc,tch->bth", b_tok, rg)
        denominator = slot.tok_counts.view(1, -1, 1).to(proj.dtype)
        if idx is not None:
            denominator = denominator[:, idx]
        if self.readout_normalization == "sqrt_count":
            denominator = denominator.sqrt()
        return proj / denominator

    def encode_input(self, fmri, sid, idx=None):
        slot = self.slots[sid]
        if self.adaptive_input_token_budget:
            return self.in_norm(self.adaptive_input(
                fmri, sid, idx, slot, self._extra(slot, sid), self.readout_normalization))
        projected = self._project(fmri, slot)              # (B, T, H)
        if self.input_mlp is not None:
            projected = self.input_mlp(projected)          # token-wise, shared across voxels
        x = self.in_norm(projected + self._extra(slot, sid))
        return x if idx is None else x[:, idx]

    def summary_tokens(self, fmri, sid, idx=None):
        """One extra input token per visible ROI (``model.fmri.roi_summary_tokens``).

        Each token reads all visible voxels of one ROI with the existing
        per-voxel ``read_w``: ``sum_v beta_v * read_w_v``, normalized like the
        chunk tokens (sqrt or mean of the ROI's visible voxel count), plus the
        ROI, subject and modality embeddings and a learned summary-type
        embedding (no position), then ``in_norm``. It is an input token only:
        it enters the shared encoder like every other token. Returns
        ``(B, R, H)`` with ROIs in ascending global-id order.
        """
        slot = self.slots[sid]
        device = fmri.device
        tokens = (torch.arange(slot.num_tokens, device=device)
                  if idx is None else torch.as_tensor(idx, dtype=torch.long, device=device))
        rois, inverse = torch.unique(slot.token_roi[tokens], sorted=True, return_inverse=True)
        # Exact integer voxel counts and fp32 sums even under bf16 autocast, so
        # training, forward-based evaluation and fp32 caption generation see the
        # same token; a one-hot contraction keeps the ROI sums deterministic.
        counts = slot.valid_mask[tokens].sum(1)
        n_voxels = torch.zeros(len(rois), dtype=torch.long, device=device).index_add(
            0, inverse, counts).clamp(min=1).to(torch.float32)
        onehot = (inverse[None, :] == torch.arange(len(rois), device=device)[:, None]).float()
        with torch.autocast(device_type=device.type, enabled=False):
            padded = torch.cat([fmri.float(), fmri.new_zeros(fmri.size(0), 1, dtype=torch.float32)], dim=1)
            gather = slot.gather_clamped.view(slot.num_tokens, slot.chunk)[tokens]
            b_tok = padded[:, gather]                                # (B, n, chunk)
            rg = slot.read_grid()[tokens].float()                    # (n, chunk, H)
            raw = torch.einsum("btc,tch->bth", b_tok, rg)            # unnormalized token sums
            sums = torch.einsum("rt,bth->brh", onehot, raw)          # (B, R, H)
            denominator = n_voxels.sqrt() if self.readout_normalization == "sqrt_count" else n_voxels
            extra = (self.roi_embed(rois) + self.subject_embed.weight[sid]
                     + self.mod_embed + self.summary_embed).float()
            return self.in_norm(sums / denominator[None, :, None] + extra)

    def decoder_queries(self, B, sid, idx=None):
        slot = self.slots[sid]
        if self.decoder_queries_per_token > 1:
            parent = self.mask_token.expand(B, slot.num_tokens, -1) + self._extra(slot, sid)
            offsets = (slot.subquery_pos if self.independent_decoder_queries
                       else self.subquery_pos)
            if idx is not None:
                parent = parent[:, idx]
                if self.independent_decoder_queries:
                    offsets = offsets[idx]
            # Preserve parent-token order, then contiguous voxel-group order.
            x = parent.unsqueeze(2) + offsets
            return self.in_norm(x).flatten(1, 2)          # (B, n*K, H)
        x = self.in_norm(
            self.mask_token.expand(B, slot.num_tokens, -1)
            + self._extra(slot, sid))
        return x if idx is None else x[:, idx]

    def decoder_padding_mask(self, sid, idx=None):
        """True for fine queries whose whole voxel group is padding: ``(n*K,)``."""
        valid = self.slots[sid].valid_tok
        if idx is not None:
            valid = valid[idx]
        groups = valid.reshape(len(valid), self.decoder_queries_per_token,
                               self.chunk // self.decoder_queries_per_token)
        return ~groups.any(-1).flatten()

    def token_targets(self, fmri, sid):
        """Ground-truth betas in token space: ``(B, T_s, chunk)`` (pad=0)."""
        return self._chunks(fmri, self.slots[sid])


class _FMRILinearResidualSlot(nn.Module):
    """Per-subject position mixers; contiguous channel groups share a matrix."""

    def __init__(self, groups, n_tokens, image_specs):
        super().__init__()
        counts = {"fmri": n_tokens,
                  **{spec["name"]: int(spec["num_patches"]) for spec in image_specs}}
        self.mixers = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(groups, n_tokens, count))
            for name, count in counts.items()})


class _MultiSubjectFMRILinearResidual(nn.Module):
    """Sum visible raw projections into fMRI output tokens, without normalization.

    Each subject/modality has one ``(G, T_output, T_input)`` position mixer,
    shared across all tasks that predict fMRI. Zero initialization adds no RNG
    draws and leaves the initial joint model's predictions unchanged.
    """

    def __init__(self, groups, hidden, token_counts, image_specs, joint_gates=False):
        super().__init__()
        self.groups = groups
        self.group_width = hidden // groups
        self.joint_gates = joint_gates
        self.slots = nn.ModuleList([
            _FMRILinearResidualSlot(groups, count, image_specs) for count in token_counts])
        if joint_gates:
            # Global source gains share the same subject-specific operators.
            # Offsets start at zero (gain one) without drawing random numbers.
            self.joint_gate_offsets = nn.ParameterDict({
                name: nn.Parameter(torch.zeros(()))
                for name in ["fmri"] + [spec["name"] for spec in image_specs]})

    def forward(self, visible, sid, target_idx=None):
        """``visible`` holds ``(name, projected[B,I,H], native_input_idx)`` pieces.

        Gather output rows and visible input columns before mixing. No caption
        or absent modality contributes; an empty list returns ``None``. Optional
        gains apply only when nonempty brain and image pieces are both visible.
        """
        joint_visible = False
        if self.joint_gates:
            present = {name for name, projected, _ in visible if projected.size(1) > 0}
            joint_visible = "fmri" in present and any(name != "fmri" for name in present)
        residual = None
        for name, projected, input_idx in visible:
            weights = self.slots[sid].mixers[name]
            if target_idx is not None:
                weights = weights[:, target_idx]
            if input_idx is not None:
                weights = weights[:, :, input_idx]
            values = projected.reshape(projected.size(0), projected.size(1),
                                       self.groups, self.group_width)
            contribution = torch.einsum("goi,bigh->bogh", weights, values).flatten(2)
            if joint_visible:
                gain = (1 + self.joint_gate_offsets[name]).to(contribution.dtype)
                contribution = contribution * gain
            residual = contribution if residual is None else residual + contribution
        return residual


class _MultiSubjectROIFMRIHead(nn.Module):
    """Read ``(B, T_s*K, H)`` decoder queries into ``(B, V_s)`` voxel responses.

    Reads out through the subject slot's per-voxel write weights; the scatter
    back to native voxel order uses the subject's slot buffers."""

    def __init__(self, hidden, chunk, decoder_queries_per_token=1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.decoder_queries_per_token = decoder_queries_per_token
        # Optional shared MLP between the normalized query latent and the
        # per-voxel write; FourMBrain attaches it last (see ``output_head``).
        self.mlp = None

    def _to_tokens(self, latent, slot, idx=None, residual=None):
        """``(B, n*K, H)`` latents -> original ``(B, n, chunk)`` voxel groups.

        K=1 shares one latent across a parent token; K>1 writes contiguous
        groups of ``chunk/K`` voxels with their corresponding fine query.
        Every voxel retains its existing native per-voxel write vector.
        """
        latent = self.norm(latent)
        if residual is not None:
            if residual.shape != latent.shape:
                raise ValueError("fMRI linear residual must match normalized decoder latent shape")
            # Preserve the head's activation dtype, including zero-init BF16
            # replay; no post-add normalization may erase the linear path.
            latent = latent + residual.to(dtype=latent.dtype)
        if self.mlp is not None:
            latent = self.mlp(latent)                     # (B, n*K, H), shared across voxels
        wg = slot.write_grid().to(latent.dtype)          # (T, chunk, H)
        if idx is not None:
            wg = wg[idx]                                  # (n, chunk, H)
        if self.decoder_queries_per_token > 1:
            B, n_queries, H = latent.shape
            n, K = len(wg), self.decoder_queries_per_token
            if n_queries != n * K:
                raise ValueError(f"fMRI head expected {n*K} decoder queries, got {n_queries}")
            latent = latent.reshape(B, n, K, H)
            weights = wg.reshape(n, K, slot.chunk // K, H)
            # Each fine query writes only its contiguous native voxel group;
            # reconstruct the original coarse token shape for losses/scatter.
            return torch.einsum("bnkh,nkch->bnkc", latent, weights).reshape(B, n, slot.chunk)
        return torch.einsum("bnh,nch->bnc", latent, wg)

    def forward(self, x, slot, residual=None):    # (B, T_s*K, H) -> (B, V_s)
        x = (self._to_tokens(x, slot) if residual is None else
             self._to_tokens(x, slot, residual=residual))  # (B, T_s, chunk)
        flat = x.reshape(x.size(0), -1)
        out = flat.new_zeros(flat.size(0), slot.n_voxels)
        out[:, slot.vox_of_valid] = flat[:, slot.valid_slots]
        return out

    def head_tokens(self, latent, slot=None, idx=None, residual=None):
        """Token-space readout for the partial-fMRI loss. ``slot``/``idx`` are
        required for roi_linear (per-voxel write weights for tokens ``idx``);
        ignored by the shared-Linear head."""
        return (self._to_tokens(latent, slot, idx) if residual is None else
                self._to_tokens(latent, slot, idx, residual=residual))

    def scatter_tokens(self, pred_tok, tok_idx, slot):
        """Scatter ``(B, n, chunk)`` masked-token predictions to ``(B, V_s)``."""
        gi = slot.gather_tok[tok_idx]
        vmask = slot.valid_tok[tok_idx]
        vox = gi[vmask]
        out = pred_tok.new_zeros(pred_tok.size(0), slot.n_voxels)
        out[:, vox] = pred_tok[:, vmask]
        return out, vox


# ── Autoregressive caption head (text modality, 4M's text path) ──────

class _CaptionARHead(nn.Module):
    """Autoregressive text decoder for the caption modality.

    A small causal Transformer decoder grafted onto the shared encoder:
    token embedding + learned text positional embedding, self-attention
    under a CAUSAL mask (each position sees only earlier text tokens),
    cross-attention to the brain/image encoder output ``memory``, and a
    vocab classifier. This is 4M's text path (autoregressive next-token
    cross-entropy) -- discrete + sequential, unlike the parallel-MSE
    spatial decoder. At eval, ``generate`` samples left-to-right from BOS,
    so ``encoder_set=[fmri]`` gives fMRI->caption.

    v1 wiring: the caption is a decode-only AUXILIARY target (it never
    joins the random whole-modality split / ``modality_order``); every
    step the head conditions on whatever ``memory`` the encoder produced.

    With ``model.caption.shared_decoder`` the private ``decoder`` is dropped
    (``None``) and callers pass the model's shared Transformer decoder, as in
    4M: text keeps its own embeddings and vocab classifier only.
    """

    def __init__(self, vocab_size, hidden, seq_len, pad_id, bos_id, eos_id,
                 n_layers=4, n_heads=6, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.pad_id, self.bos_id, self.eos_id = int(pad_id), int(bos_id), int(eos_id)
        self.tok_embed = nn.Embedding(self.vocab_size, hidden,
                                      padding_idx=self.pad_id)
        self.pos = nn.Parameter(torch.randn(self.seq_len, hidden) * 0.02)
        self.in_norm = nn.LayerNorm(hidden)
        # Per-modality identity tag (parallel to the image path's mod_embed):
        # one learned vector added to the caption token embedding in BOTH roles
        # (encoder-input and decoder) via _embed_with -- shared across the two
        # positional tables, like DINOv3's single mod_embed across its sides.
        self.mod_embed = nn.Parameter(torch.randn(hidden) * 0.02)
        # Encoder-INPUT role (any-to-any): own positional embedding + norm,
        # but SHARED token embedding (weight-tied with the decode path) so
        # "read text" and "write text" use the same word vectors.
        self.enc_pos = nn.Parameter(torch.randn(self.seq_len, hidden) * 0.02)
        self.enc_in_norm = nn.LayerNorm(hidden)
        self.decoder = _decoder_stack(hidden, n_layers, n_heads, mlp_ratio,
                                      dropout)
        self.head = nn.Linear(hidden, self.vocab_size)
        nn.init.normal_(self.tok_embed.weight, std=0.02)

    def _embed_with(self, tokens, pos, norm):         # (B, L) -> (B, L, H)
        return norm(self.tok_embed(tokens) + pos[:tokens.size(1)]
                    + self.mod_embed)

    def _embed(self, tokens):                         # decode role (causal)
        return self._embed_with(tokens, self.pos, self.in_norm)

    def encode_input(self, tokens):
        """Caption as ENCODER INPUT (any-to-any). Returns ``(B, L, H)``
        bidirectional token embeddings (its own pos/norm; shared token
        embedding) + ``(B, L)`` PAD key-padding mask (True = PAD, ignored by
        the encoder / cross-attention)."""
        x = self._embed_with(tokens, self.enc_pos, self.enc_in_norm)
        return x, tokens.eq(self.pad_id)

    def forward(self, tokens_in, memory, memory_key_padding_mask=None, decoder=None):
        """Teacher-forcing logits. ``tokens_in`` ``(B, L)`` = ``[BOS, w1..
        w_{n-1}]``; ``memory`` ``(B, M, H)`` = encoder output;
        ``memory_key_padding_mask`` ``(B, M)`` masks PAD positions in
        ``memory`` (when caption rides in the encoder, unused here).
        ``decoder`` overrides the private stack (required when it was
        dropped for a shared decoder). Returns ``(B, L, vocab)``."""
        decoder = self.decoder if decoder is None else decoder
        if decoder is None:
            raise ValueError("caption head has no private decoder; pass the shared decoder")
        x = self._embed(tokens_in)
        L = tokens_in.size(1)
        # Bool masks (True = disallowed) for both, so types match. Upper
        # triangle = future positions; PAD keys are never attended.
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
        kpm = tokens_in.eq(self.pad_id)               # don't attend to PAD
        h = decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=kpm,
                    memory_key_padding_mask=memory_key_padding_mask)
        return self.head(h)

    @torch.no_grad()
    def generate(self, memory, max_new=None, temperature=1.0, top_p=1.0,
                 memory_key_padding_mask=None, decoder=None):
        """Left-to-right sampling from ``[BOS]`` conditioned on ``memory``.

        Greedy when ``temperature==0``; otherwise temperature + nucleus
        (top-p) sampling. Returns token ids ``(B, T)`` incl. BOS, up to the
        first EOS per row (padded with PAD after EOS)."""
        B = memory.size(0)
        max_new = self.seq_len - 1 if max_new is None else int(max_new)
        dev = memory.device
        seq = torch.full((B, 1), self.bos_id, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(max_new):
            logits = self.forward(seq, memory, memory_key_padding_mask,
                                  decoder=decoder)[:, -1]
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / max(temperature, 1e-6)
                if top_p < 1.0:
                    logits = self._top_p_filter(logits, top_p)
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            done = done | nxt.eq(self.eos_id)
            if bool(done.all()):
                break
        return seq

    @staticmethod
    def _top_p_filter(logits, top_p):
        """Mask out the tail beyond cumulative prob ``top_p`` (nucleus)."""
        s, idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.softmax(s, dim=-1).cumsum(-1)
        drop = cum - torch.softmax(s, dim=-1) > top_p   # keep first crossing
        s = s.masked_fill(drop, float("-inf"))
        out = torch.full_like(logits, float("-inf"))
        return out.scatter(-1, idx, s)


# ── Encoder / decoder stacks ─────────────────────────────────────────

class _IdentityEncoder(nn.Module):
    """Zero encoder layers: retain input embeddings without a final norm.

    Tokens never interact here, so masks do not modify the memory. Callers
    still pass memory padding to every downstream cross-attention consumer.
    """

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        return src


def _encoder_stack(hidden, num_layers, num_heads, mlp_ratio, dropout):
    if (isinstance(num_layers, (bool, np.bool_))
            or not isinstance(num_layers, (int, np.integer)) or num_layers < 0):
        raise ValueError("model.encoder.num_layers must be a nonnegative integer")
    if num_layers == 0:
        return _IdentityEncoder()
    # Preserve positive-depth initialization, state keys and arithmetic.
    layer = nn.TransformerEncoderLayer(
        d_model=hidden, nhead=num_heads,
        dim_feedforward=int(hidden * mlp_ratio),
        dropout=dropout, activation="gelu",
        batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=num_layers,
                                 norm=nn.LayerNorm(hidden))


def _decoder_stack(hidden, num_layers, num_heads, mlp_ratio, dropout):
    layer = nn.TransformerDecoderLayer(
        d_model=hidden, nhead=num_heads,
        dim_feedforward=int(hidden * mlp_ratio),
        dropout=dropout, activation="gelu",
        batch_first=True, norm_first=True)
    return nn.TransformerDecoder(layer, num_layers=num_layers,
                                 norm=nn.LayerNorm(hidden))


# ── Top-level model ──────────────────────────────────────────────────

class FourMBrain(nn.Module):
    """Encoder-decoder any-to-any brain model with whole-modality split.

    Parameters
    ----------
    image_specs : list[dict]
        ``[{name, in_dim, num_patches}, ...]`` in stable order.
    n_voxels : int
        Total voxel count (``bundle.betas.shape[1]``).
    mcfg : EasyDict
        ``cfg.model`` section. Required keys::

            hidden_dim
            fmri.num_tokens
            encoder.{num_layers, num_heads, mlp_ratio, dropout}
            decoder.{num_layers, num_heads, mlp_ratio, dropout}
            split.{min_encoder, min_decoder}   # optional, default 1 / 1
    """

    FMRI = "fmri"
    CAPTION = "caption"

    def __init__(self, image_specs, n_voxels, mcfg, fmri_layouts=None,
                 n_subjects=None, n_rois=None, voxel_std_list=None,
                 caption_spec=None):
        super().__init__()
        H = int(mcfg.hidden_dim)
        # Training permission is deliberately not an inference/checkpoint setting.
        # Only the trainer may enable it after strictly loading a fitted branch.
        self.fmri_native_frozen_residual_training = False
        native_linear = native_shared_linear_options(mcfg.fmri.get('native_shared_linear'))
        self.fmri_native_shared_linear_rank = 0 if native_linear is None else native_linear[0]
        if native_linear is not None:
            self.fmri_native_shared_linear_version = NativeSharedLinear.VERSION
            self.fmri_native_shared_linear_neural_weight = native_linear[1]
            self.fmri_native_shared_linear_joint_image_weight = native_linear[2]
            if (fmri_layouts is None or n_subjects is None
                    or len(fmri_layouts) != int(n_subjects)
                    or len(image_specs) != 1 or image_specs[0]['name'] != 'dinov3'
                    or mcfg.fmri.get('decoder_queries_per_token', 1) != 80
                    or mcfg.fmri.get('independent_decoder_queries', False) is not True
                    or mcfg.fmri.get('decoder_attention', 'standard') != 'cross_only'):
                raise ValueError('native_shared_linear requires matched subject layouts, '
                                 'one DINOv3 modality, and independent K80 cross_only queries')
        isolate = mcfg.encoder.get("isolate_modalities", False)
        if not isinstance(isolate, bool):
            raise ValueError("model.encoder.isolate_modalities must be a boolean")
        self.encoder_isolate_modalities = isolate
        groups = mcfg.fmri.get("linear_residual_groups", 0)
        if (isinstance(groups, (bool, np.bool_))
                or not isinstance(groups, (int, np.integer)) or groups < 0
                or (groups > 0 and H % groups)):
            raise ValueError(
                "model.fmri.linear_residual_groups must be zero or a positive integer "
                f"dividing hidden_dim={H}; got {groups!r}.")
        self.fmri_linear_residual_groups = int(groups)
        adaptive_budget = mcfg.fmri.get("adaptive_input_token_budget", 0)
        if adaptive_budget and (groups or native_linear is not None):
            raise ValueError("adaptive input pilot does not support auxiliary linear branches")
        input_dropout = mcfg.get("image_input_dropout", 0.0)
        if (isinstance(input_dropout, (bool, np.bool_))
                or not isinstance(input_dropout, (int, float, np.integer, np.floating))
                or not math.isfinite(input_dropout) or not 0 <= input_dropout < 1):
            raise ValueError("model.image_input_dropout must be a finite number in [0, 1)")
        self.image_input_dropout = float(input_dropout)
        if self.image_input_dropout > 0 and groups:
            raise ValueError("model.image_input_dropout>0 does not support "
                             "linear_residual_groups>0, whose raw input path bypasses dropout")
        joint_gates = mcfg.fmri.get("linear_residual_joint_gates", False)
        if not isinstance(joint_gates, bool) or (joint_gates and not groups):
            raise ValueError("model.fmri.linear_residual_joint_gates must be a boolean "
                             "and requires linear_residual_groups>0 when enabled")
        self.fmri_linear_residual_joint_gates = joint_gates
        attention = mcfg.fmri.get("decoder_attention", "standard")
        if not isinstance(attention, str) or attention not in ("standard", "cross_only"):
            raise ValueError("model.fmri.decoder_attention must be 'standard' or 'cross_only'")
        self.fmri_decoder_attention = attention
        eval_chunk = mcfg.fmri.get("decoder_eval_parent_chunk_size", 32)
        if (isinstance(eval_chunk, (bool, np.bool_))
                or not isinstance(eval_chunk, (int, np.integer)) or eval_chunk < 1):
            raise ValueError("model.fmri.decoder_eval_parent_chunk_size must be a positive integer")
        self.fmri_decoder_eval_parent_chunk_size = int(eval_chunk)
        output_head = mcfg.fmri.get("output_head")
        self.fmri_output_head_contract = None
        if output_head is not None:
            if (not isinstance(output_head, Mapping) or set(output_head) != {"architecture"}
                    or output_head["architecture"] != "mlp3"):
                raise ValueError("model.fmri.output_head must be {architecture: mlp3}, "
                                 "or omitted for the linear per-voxel readout")
            # Closed-form readout fits and linear residual branches assume the
            # write acts directly on the normalized latent; reject them.
            if native_linear is not None or groups:
                raise ValueError("model.fmri.output_head=mlp3 does not support "
                                 "native_shared_linear or linear_residual_groups")
            self.fmri_output_head_contract = {"architecture": "mlp3", "version": 1}
        input_head = mcfg.fmri.get("input_head")
        self.fmri_input_head_contract = None
        if input_head is not None:
            if (not isinstance(input_head, Mapping) or set(input_head) != {"architecture"}
                    or input_head["architecture"] != "mlp3"):
                raise ValueError("model.fmri.input_head must be {architecture: mlp3}, "
                                 "or omitted for the linear per-voxel read")
            # Linear residual/native branches reuse the raw read projection and
            # adaptive tokens bypass encode_input's projection; reject them.
            if native_linear is not None or groups or mcfg.fmri.get("adaptive_input_token_budget", 0):
                raise ValueError("model.fmri.input_head=mlp3 does not support native_shared_linear, "
                                 "linear_residual_groups or adaptive_input_token_budget")
            self.fmri_input_head_contract = {"architecture": "mlp3", "version": 1}
        tie = mcfg.fmri.get("tie_read_write", False)
        if not isinstance(tie, bool):
            raise ValueError("model.fmri.tie_read_write must be a boolean")
        if tie and (native_linear is not None or groups):
            raise ValueError("model.fmri.tie_read_write does not support native_shared_linear "
                             "or linear_residual_groups")
        self.fmri_tie_read_write = tie
        # Joint multi-subject only: per-subject ``fmri_layouts`` (a list),
        # each subject owning its own voxel space, so ``n_voxels`` is a
        # per-subject list. (The scalar ``n_voxels`` arg is legacy / unused.)
        if fmri_layouts is None:
            raise ValueError(
                "FourMBrain is multi-subject only: pass fmri_layouts "
                "(a list of per-subject FMRITokenLayout).")
        self.multi_subject = True
        self.n_subjects = int(n_subjects)
        self.n_voxels_list = [int(l.n_voxels) for l in fmri_layouts]
        self.n_voxels = self.n_voxels_list[0]
        self.image_order = [s["name"] for s in image_specs]
        self.image_retrieval_head_modality = None
        self.image_retrieval_head = None
        self.mindeye2_retrieval_adapter = None
        self.mindeye2_retrieval_joint_weight = 0.0
        mindeye_adapter = mcfg.get("mindeye2_retrieval_adapter")
        if "image_retrieval_head" in mcfg:
            retrieval_cfg = mcfg.image_retrieval_head
            if not isinstance(retrieval_cfg, Mapping) or set(retrieval_cfg) != {"modality"}:
                raise ValueError("model.image_retrieval_head must contain only 'modality'")
            retrieval_modality = retrieval_cfg["modality"]
            if not isinstance(retrieval_modality, str) or retrieval_modality not in self.image_order:
                raise ValueError("model.image_retrieval_head.modality must name a configured image modality")
            self.image_retrieval_head_modality = retrieval_modality
        if mindeye_adapter is not None:
            required = {"architecture", "modality", "hidden_dim", "n_blocks",
                        "dropout", "target_num_patches", "target_embed_dim",
                        "joint_prediction_weight"}
            if not isinstance(mindeye_adapter, Mapping) or set(mindeye_adapter) != required:
                raise ValueError(
                    "model.mindeye2_retrieval_adapter must contain exactly "
                    + ", ".join(sorted(required)))
            if mindeye_adapter["architecture"] != MINDEYE2_ARCHITECTURE:
                raise ValueError("mindeye2_retrieval_adapter architecture is unsupported")
            if self.image_retrieval_head_modality is not None:
                raise ValueError(
                    "mindeye2_retrieval_adapter cannot coexist with image_retrieval_head")
            retrieval_modality = mindeye_adapter["modality"]
            if not isinstance(retrieval_modality, str) or retrieval_modality not in self.image_order:
                raise ValueError(
                    "model.mindeye2_retrieval_adapter.modality must name a configured image modality")
            spec = next(s for s in image_specs if s["name"] == retrieval_modality)
            target_shape = (int(mindeye_adapter["target_num_patches"]),
                            int(mindeye_adapter["target_embed_dim"]))
            if target_shape != (int(spec["num_patches"]), int(spec["in_dim"])):
                raise ValueError(
                    "mindeye2_retrieval_adapter target shape must match its image modality")
            joint_weight = mindeye_adapter["joint_prediction_weight"]
            if (isinstance(joint_weight, bool)
                    or not isinstance(joint_weight, (int, float, np.integer, np.floating))
                    or not math.isfinite(joint_weight) or not 0 <= joint_weight <= 1):
                raise ValueError(
                    "mindeye2_retrieval_adapter.joint_prediction_weight must be in [0,1]")
            self.mindeye2_retrieval_joint_weight = float(joint_weight)
            self.image_retrieval_head_modality = retrieval_modality
        self.image_output_head_modality = None
        if "image_output_head" in mcfg:
            output_cfg = mcfg.image_output_head
            if (not isinstance(output_cfg, Mapping)
                    or set(output_cfg) != {"modality", "architecture"}
                    or output_cfg["architecture"] != "mlp3"):
                raise ValueError("model.image_output_head requires modality and architecture: mlp3")
            output_modality = output_cfg["modality"]
            if not isinstance(output_modality, str) or output_modality not in self.image_order:
                raise ValueError("model.image_output_head.modality must name a configured image modality")
            if (self.image_retrieval_head_modality is not None
                    and mindeye_adapter is None):
                raise ValueError("shared image_output_head cannot coexist with image_retrieval_head")
            self.image_output_head_modality = output_modality
        # Fixed iteration order across all calls; encoder/decoder sets
        # are subsequences of this list, so token offsets are
        # reproducible.
        self.modality_order = [self.FMRI] + self.image_order

        # Input embedders.
        self.image_embed = nn.ModuleDict({
            s["name"]: _ImageInputEmbed(s["in_dim"], s["num_patches"], H,
                                       input_dropout=self.image_input_dropout)
            for s in image_specs})

        # fMRI tokenizer + head: the shared ROI-coherent tokenizer with
        # per-subject slots + a learned subject embedding on the fMRI tokens.
        # roi_linear = ROI layout with per-subject per-voxel learned read/write
        # weights (ridge-like per-voxel freedom; UBE / MindEye2-style) -- the
        # only supported tokenizer.
        tokenizer = mcfg.fmri.get("tokenizer", "roi_linear")
        if tokenizer != "roi_linear":
            raise ValueError(
                "fmri.tokenizer must be 'roi_linear' (the only supported "
                f"tokenizer); got {tokenizer!r}.")
        roi_like = True
        self.fmri_embed = _MultiSubjectROIFMRIEmbed(
            fmri_layouts, self.n_subjects, H, n_rois=n_rois,
            readout_normalization=mcfg.fmri.get("readout_normalization", "mean"),
            decoder_queries_per_token=mcfg.fmri.get("decoder_queries_per_token", 1),
            independent_decoder_queries=mcfg.fmri.get("independent_decoder_queries", False),
            adaptive_input_token_budget=adaptive_budget)
        if self.fmri_tie_read_write:
            # One per-voxel vector both reads (source) and writes (target), so
            # every target update also trains the voxel's input weights. Both
            # were drawn above, keeping every other parameter and RNG draw.
            for slot in self.fmri_embed.slots:
                slot.write_w = slot.read_w
        self.fmri_head = _MultiSubjectROIFMRIHead(
            H, self.fmri_embed.chunk, self.fmri_embed.decoder_queries_per_token)
        if self.fmri_linear_residual_groups:
            self.fmri_linear_residual = _MultiSubjectFMRILinearResidual(
                self.fmri_linear_residual_groups, H,
                [slot.num_tokens for slot in self.fmri_embed.slots], image_specs,
                joint_gates=self.fmri_linear_residual_joint_gates)

        # ── Partial-fMRI (region->region) bookkeeping ──────────────────
        # Intra-fMRI masking splits the brain by ROI: some ROIs visible
        # (encoder), the rest reconstructed (decoder). Needs the ROI
        # tokenizer + the token-space head. `partial_fmri_prob` is the
        # per-step probability of a partial split (0 = original
        # whole-modality-only training).
        self.partial_fmri_prob = float(mcfg.fmri.get("partial_fmri_prob", 0.0))
        # Partial-split shaping (default = legacy uniform-k, images random side):
        #   partial_k_dist: 'uniform' (legacy) | 'loguniform' (skew toward few
        #     visible ROIs -- the hard region->region regime -- while still
        #     covering the full range up to n_rois-1) | 'single' (exactly one
        #     visible ROI, for the directed 1-region -> all-others protocol).
        #   image_free_prob: per partial step, probability that ALL image
        #     modalities go to the DECODER (no image crutch -> forces the model
        #     to actually read the visible brain regions). 0 = legacy.
        self.partial_k_dist = str(mcfg.fmri.get("partial_k_dist", "uniform"))
        if self.partial_k_dist not in ("uniform", "loguniform", "single"):
            raise ValueError(
                "model.fmri.partial_k_dist must be uniform, loguniform, or single")
        self.image_free_prob = float(mcfg.fmri.get("image_free_prob", 0.0))
        # 4M-style cross-modality random masking (ADDS to whole/partial modes):
        #   dirichlet_mask_prob: per-step probability of a Dirichlet split
        #     (0 = off -> sample_split byte-identical to before). The remaining
        #     1-prob of steps use the existing whole/partial-fMRI logic, so the
        #     pure enc/dec whole-modality steps are preserved.
        #   dirichlet_alpha: Dirichlet concentration over modalities. Small
        #     (<1) -> mass on the cross-modal EXTREMES (one modality ~fully
        #     visible, the rest ~fully masked == pure encoding / decoding);
        #     large -> balanced (every modality ~equally visible/masked).
        #     Accepts a scalar (fixed concentration, original behavior) OR a
        #     list -> a 4M-21-style SCHEDULE: one alpha is drawn uniformly at
        #     random per Dirichlet step, so a single run spans the whole
        #     extremes<->balanced spectrum (e.g. [0.01, 0.1, 1.0, 10.0]). A
        #     low-alpha entry yields ~pure enc/dec, letting the schedule stand
        #     in for the explicit whole-modality regime.
        self.dirichlet_mask_prob = float(mcfg.fmri.get("dirichlet_mask_prob", 0.0))
        _alpha = mcfg.fmri.get("dirichlet_alpha", 0.5)
        if isinstance(_alpha, (list, tuple)):
            self.dirichlet_alphas = [float(a) for a in _alpha]
            self.dirichlet_alpha = float(self.dirichlet_alphas[0])   # repr only
        else:
            self.dirichlet_alphas = None
            self.dirichlet_alpha = float(_alpha)
        self.fmri_partial_ok = roi_like
        self._last_split_mode = "?"   # set by sample_split; for the train log
        self._roi_token_groups, self._n_rois = [], 0
        # Multi-subject keeps one token-group list per subject (global ROI
        # ids; absent ROIs -> empty token groups); single-subject keeps the
        # one local list. Both expose roi_names = the (global) ROI table.
        self._roi_token_groups_list = None
        if self.multi_subject:
            self._n_rois = int(n_rois)
            self._roi_token_groups_list = []
            for l in fmri_layouts:
                troi = np.asarray(l.token_roi)
                self._roi_token_groups_list.append([
                    np.nonzero(troi == rid)[0].tolist()
                    for rid in range(self._n_rois)])
            self.roi_names = list(fmri_layouts[0].roi_names)
        elif roi_like:
            troi = np.asarray(fmri_layout.token_roi)
            self._n_rois = int(fmri_layout.n_rois)
            self._roi_token_groups = [
                np.nonzero(troi == rid)[0].tolist()
                for rid in range(self._n_rois)]
            self.roi_names = list(fmri_layout.roi_names)
        else:
            self.roi_names = None
        if self.partial_fmri_prob > 0 and not self.fmri_partial_ok:
            raise ValueError(
                "fmri.partial_fmri_prob > 0 requires tokenizer in "
                "('roi', 'roi_linear').")
        if self.dirichlet_mask_prob > 0:
            if not self.fmri_partial_ok:
                raise ValueError(
                    "fmri.dirichlet_mask_prob > 0 requires a partial-capable "
                    "fMRI tokenizer (tokenizer in ('roi','roi_linear')).")
            if not self.multi_subject:
                raise ValueError(
                    "fmri.dirichlet_mask_prob > 0 is implemented for the "
                    "multi-subject path only.")

        # ── Variance-normalized fMRI loss (objective<->metric alignment) ──
        # Raw-beta MSE is dominated by high-amplitude voxels; the headline
        # metric is per-voxel cross-image correlation (signed R^2), which
        # weights every voxel equally. With `fmri.loss_var_norm: true` the
        # per-voxel squared error is divided by the voxel's TRAIN variance
        # (== MSE on z-scored betas), so the gradient matches what R^2 scores
        # and small high-ventral ROIs are no longer drowned. Per-voxel std is
        # passed in (train-split only -> no leakage); buffers are gathered into
        # the ROI token layout for the partial-fMRI (region->region) loss.
        # Multi-subject only for now (the regime maskv4 uses); single-subject
        # falls back to plain MSE if std is not provided.
        self.loss_var_norm = bool(mcfg.fmri.get("loss_var_norm", False))
        if self.loss_var_norm and voxel_std_list:
            self._install_var_norm_multi(voxel_std_list)

        # Output heads (image modalities).
        self.image_head = nn.ModuleDict({
            s["name"]: _ImageOutputHead(H, s["in_dim"]) for s in image_specs})

        # Encoder + decoder.
        enc = mcfg.encoder
        self.encoder = _encoder_stack(
            H, enc.num_layers, enc.num_heads,
            enc.get("mlp_ratio", 4), enc.dropout)
        dec = mcfg.decoder
        self.decoder = _decoder_stack(
            H, dec.num_layers, dec.num_heads,
            dec.get("mlp_ratio", 4), dec.dropout)

        # Optional autoregressive caption head (text modality, 4M's text
        # path). v1 = decode-only AUXILIARY: it does NOT join modality_order
        # / the random split; every step it conditions on the encoder
        # memory and is supervised by token cross-entropy. vocab / seq_len /
        # special ids come from the caption cache (caption_spec); the head
        # depth/width from cfg.model.caption.
        self.has_caption = caption_spec is not None
        self.caption_spec = caption_spec
        # v1 (default): caption is a decode-only AUXILIARY head, supervised
        # every step regardless of the split. v2 (`caption.any_to_any: true`):
        # caption is a full modality placed whole on a random side each step
        # -- encoder INPUT (condition on text) or decoder TARGET (generate
        # text) -- like 4M's any-to-any text path. It stays OUT of
        # modality_order (so the spatial split / min-counts are unchanged)
        # and is appended to a random side in sample_split.
        self.caption_anytoany = False
        # Opt-in 4M-style single decoder: caption targets run through the
        # spatial ``self.decoder`` (causal self-attention) instead of a private
        # caption stack; text keeps its own embeddings and vocab classifier.
        shared_caption = mcfg.get("caption", {}).get("shared_decoder", False)
        if not isinstance(shared_caption, bool):
            raise ValueError("model.caption.shared_decoder must be a boolean")
        if shared_caption and not self.has_caption:
            raise ValueError("model.caption.shared_decoder requires a caption modality")
        self.caption_shared_decoder = shared_caption
        if self.has_caption:
            ccfg = mcfg.get("caption", {})
            self.caption_anytoany = bool(ccfg.get("any_to_any", False))
            caption_layers = dict(
                n_layers=int(ccfg.get("num_layers", 4)),
                n_heads=int(ccfg.get("num_heads", dec.num_heads)),
                mlp_ratio=int(ccfg.get("mlp_ratio", 4)),
                dropout=float(ccfg.get("dropout", dec.dropout)))
            if shared_caption and caption_layers != dict(
                    n_layers=dec.num_layers, n_heads=dec.num_heads,
                    mlp_ratio=dec.get("mlp_ratio", 4), dropout=dec.dropout):
                raise ValueError("model.caption.shared_decoder requires caption num_layers/"
                                 "num_heads/mlp_ratio/dropout equal to model.decoder")
            self.caption_head = _CaptionARHead(
                vocab_size=int(caption_spec["vocab_size"]), hidden=H,
                seq_len=int(caption_spec["seq_len"]),
                pad_id=int(caption_spec["pad_id"]),
                bos_id=int(caption_spec["bos_id"]),
                eos_id=int(caption_spec["eos_id"]), **caption_layers)
            if shared_caption:
                # Built and then dropped, so every later parameter and the
                # data/dropout streams match the private-decoder model. Delete
                # the submodule entry (a None entry would let strict loading
                # silently skip stale caption_head.decoder.* weights).
                del self.caption_head.decoder
                self.caption_head.decoder = None

        # Modality-split sampler knobs. Whole modalities go to one side.
        split = mcfg.get("split", {})
        self.min_encoder = int(split.get("min_encoder", 1))
        self.min_decoder = int(split.get("min_decoder", 1))
        n = len(self.modality_order)
        if self.min_encoder + self.min_decoder > n:
            raise ValueError(
                f"split.min_encoder ({self.min_encoder}) + "
                f"split.min_decoder ({self.min_decoder}) exceeds the "
                f"number of modalities ({n}).")
        # Fixed-split ablation: train only one direction (skip the
        # random any-to-any partition). Useful for isolating the
        # "joint multi-direction" effect from the architecture itself.
        #   None        -> standard random whole-modality split.
        #   "encoding"  -> always (image_modalities, [fmri]).
        #   "decoding"  -> always ([fmri], image_modalities).
        #   "recurrence" -> focused ceiling test: every step is one of the
        #       three recurrence completions (V1->IT, image->IT, V1+image->IT),
        #       decoder always the IT target ROIs. Trains ONLY what the
        #       recurrence analysis scores, for a clean head-to-head vs ridge.
        self.fixed_split = split.get("fixed", None)
        if self.fixed_split is not None and self.fixed_split not in (
                "encoding", "decoding", "recurrence"):
            raise ValueError(
                f"split.fixed must be 'encoding', 'decoding', 'recurrence' "
                f"(or unset); got {self.fixed_split!r}")
        if self.fixed_split == "recurrence":
            if self.roi_names is None:
                raise ValueError(
                    "split.fixed == 'recurrence' requires the ROI tokenizer.")
            n2i = {n: i for i, n in enumerate(self.roi_names)}
            early = split.get("recurrence_early", _DEFAULT_RECUR_EARLY)
            tgt = split.get("recurrence_target", _DEFAULT_RECUR_TARGET)
            self._recur_early_ids = [n2i[n] for n in early if n in n2i]
            self._recur_target_ids = [n2i[n] for n in tgt if n in n2i]
            if not self._recur_early_ids or not self._recur_target_ids:
                raise ValueError(
                    "recurrence split: no early/target ROIs resolved from "
                    f"roi_names (early={early}, target={tgt}).")

        # ── Explicit task-mixture masking (Option 2) ──────────────────
        # Alternative to the Dirichlet/whole/region sampler: instead of a
        # random modality split, each step draws ONE named omni task
        # template from a fixed categorical (configurable weights), so every
        # eval conditional gets a guaranteed share of training. The nine
        # templates ARE the omni eval set:
        #   encoding  P(fmri|image), P(fmri|caption), P(fmri|image,caption)
        #   decoding  P(image|fmri), P(caption|fmri)
        #   x-region  P(fmri_miss | fmri_obs [, image] [, caption])
        # Caption placement is PART of the template (not the 50/50 rider), so
        # it requires the any-to-any caption path (else the aux caption CE
        # would fire on the caption-free templates too). Default scheme is
        # "dirichlet" -> this is skipped and the legacy sampler is
        # byte-identical.
        mask_cfg = mcfg.get("masking", {})
        self.masking_scheme = str(mask_cfg.get("scheme", "dirichlet"))
        if self.masking_scheme not in ("dirichlet", "task_mixture"):
            raise ValueError(
                "model.masking.scheme must be 'dirichlet' (default) or "
                f"'task_mixture'; got {self.masking_scheme!r}.")
        if self.masking_scheme == "task_mixture":
            self._init_task_mixture(mask_cfg)

        # Append only after all original modules have initialized: enabling this
        # eval-only calibration branch consumes no RNG and preserves every
        # pre-existing parameter and buffer exactly under the same seed.
        if native_linear is not None:
            if self.fmri_embed.chunk != 80:
                raise ValueError('native_shared_linear requires 80 native voxels per parent token')
            spec = image_specs[0]
            branches = [NativeSharedLinear(
                spec['num_patches'], spec['in_dim'], n_voxels, *native_linear)
                for n_voxels in self.n_voxels_list]
            # Preserve the complete single-subject state-dict interface.  A
            # multi-subject checkpoint instead owns one explicit calibrated
            # native branch per subject, in data.subjects order.
            self.fmri_native_shared_linear = (
                branches[0] if self.n_subjects == 1 else nn.ModuleList(branches))

        # Initialize last to preserve the backbone's initial weights and match
        # the nonlinear head's initialization across shared/separate variants.
        # A shared head replaces the original head; it does not retain a branch.
        # Omitting both options preserves the original parameters and RNG draws.
        nonlinear_modality = (self.image_output_head_modality
                              or (None if mindeye_adapter is not None
                                  else self.image_retrieval_head_modality))
        if nonlinear_modality is not None:
            spec = next(s for s in image_specs if s['name'] == nonlinear_modality)
            D = int(spec['in_dim'])
            nonlinear_head = nn.Sequential(
                nn.LayerNorm(H), nn.GELU(), nn.Linear(H, D),
                nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D),
                nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))
            if self.image_output_head_modality is not None:
                self.image_output_head_version = 1
                self.image_head[nonlinear_modality] = nonlinear_head
            else:
                self.image_retrieval_head_version = 1
                self.image_retrieval_head = nonlinear_head
        # The external direct expert is a true appended branch. Instantiate it
        # after the complete joint parent (including an optional mlp3 output
        # head) so adding the expert consumes no RNG before any parent tensor.
        if mindeye_adapter is not None:
            self.mindeye2_retrieval_adapter = MindEye2Retrieval(
                self.n_voxels_list,
                hidden_dim=int(mindeye_adapter["hidden_dim"]),
                target_shape=(int(mindeye_adapter["target_num_patches"]),
                              int(mindeye_adapter["target_embed_dim"])),
                n_blocks=int(mindeye_adapter["n_blocks"]),
                dropout=float(mindeye_adapter["dropout"]),
            )
            self.image_retrieval_head_contract = {
                "modality": self.image_retrieval_head_modality,
                "architecture": MINDEYE2_ARCHITECTURE,
                "hidden_dim": int(mindeye_adapter["hidden_dim"]),
                "n_blocks": int(mindeye_adapter["n_blocks"]),
                "dropout": float(mindeye_adapter["dropout"]),
                "target_shape": [int(mindeye_adapter["target_num_patches"]),
                                 int(mindeye_adapter["target_embed_dim"])],
                "joint_prediction_weight": self.mindeye2_retrieval_joint_weight,
                "version": 1,
            }

        # A task label is an input condition, not another prediction branch.
        # Append a zero table after every existing module without consuming RNG
        # so an enabled pilot starts from exactly the same parent parameters.
        self.task_conditioning_contract = None
        task_conditioning = mcfg.get("task_conditioning")
        if task_conditioning is not None:
            if (not isinstance(task_conditioning, Mapping)
                    or set(task_conditioning) != {"mode", "version"}
                    or task_conditioning["mode"] != "encoder_bias"
                    or type(task_conditioning["version"]) is not int
                    or task_conditioning["version"] != 1):
                raise ValueError("model.task_conditioning requires exactly "
                                 "{mode: encoder_bias, version: 1}, or null to disable")
            if (self.image_order != ["dinov3"]
                    or self.masking_scheme != "task_mixture"
                    or int(enc.num_layers) < 1
                    or (self.has_caption and not self.caption_anytoany)
                    or self.fmri_native_shared_linear_rank
                    or self.fmri_linear_residual_groups
                    or self.image_retrieval_head_modality is not None):
                raise ValueError("task_conditioning requires a pure shared DINOv3 "
                                 "task_mixture model with a nonempty encoder and "
                                 "any-to-any captions; auxiliary prediction branches "
                                 "are unsupported")
            self.task_conditioning_contract = {
                "mode": "encoder_bias", "version": 1,
                "task_names": [name for name, _ in self._TASK_TEMPLATES],
            }
            self.task_condition_embedding = nn.Embedding.from_pretrained(
                torch.zeros(len(self._TASK_TEMPLATES), H), freeze=False)

        # Optional fMRI output MLP, analogous to the image mlp3 head: three
        # LN-GELU-Linear stages whose third Linear is the existing per-voxel
        # write, i.e. head.norm -> GELU -> Linear -> LN -> GELU -> Linear -> LN
        # -> GELU -> write. Initialized last inside a forked RNG so every other
        # parameter and the subsequent data/dropout/MixUp streams match the
        # linear-readout model built from the same seed.
        # The optional input MLP mirrors it: the per-voxel read is the first
        # Linear, followed by LN -> GELU -> Linear -> LN -> GELU -> Linear before
        # the positional/ROI/subject embeddings and the input LayerNorm.
        if self.fmri_output_head_contract is not None or self.fmri_input_head_contract is not None:
            with torch.random.fork_rng(devices=[]):
                if self.fmri_output_head_contract is not None:
                    self.fmri_head.mlp = nn.Sequential(
                        nn.GELU(), nn.Linear(H, H),
                        nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H),
                        nn.LayerNorm(H), nn.GELU())
                if self.fmri_input_head_contract is not None:
                    self.fmri_embed.input_mlp = nn.Sequential(
                        nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H),
                        nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))

        # Optional 4M decoder context (apple/ml-4m ``fm.py``): the encoder
        # output is projected by ``decoder_proj_context`` (Linear H->H) and the
        # visible tokens' non-content embeddings are added back, i.e. context =
        # proj(memory) + emb; every decoder layer then normalizes that context
        # with its own ``context_norm`` before cross-attention keys/values.
        # Built last in a forked RNG (4M/MAE init: xavier weight, zero bias), so
        # every other parameter and the data/dropout streams are unchanged.
        fourm_context = mcfg.decoder.get("fourm_context", False)
        if not isinstance(fourm_context, bool):
            raise ValueError("model.decoder.fourm_context must be a boolean")
        if fourm_context and self.has_caption and not self.caption_shared_decoder:
            raise ValueError("model.decoder.fourm_context requires model.caption.shared_decoder: true")
        if fourm_context and self.fmri_embed.adaptive_input_token_budget:
            raise ValueError("model.decoder.fourm_context does not support adaptive_input_token_budget")
        self.decoder_fourm_context = fourm_context
        if fourm_context:
            with torch.random.fork_rng(devices=[]):
                self.decoder_proj_context = nn.Linear(H, H)
                nn.init.xavier_uniform_(self.decoder_proj_context.weight)
                nn.init.zeros_(self.decoder_proj_context.bias)
                self.decoder_context_norms = nn.ModuleList(
                    nn.LayerNorm(H) for _ in self.decoder.layers)

        # Optional ROI summary input tokens (``model.fmri.roi_summary_tokens``):
        # one extra encoder token per visible ROI built from the existing
        # per-voxel read weights (see ``summary_tokens``). The only new tensor is
        # a zero-initialized summary-type embedding, so no RNG is consumed and
        # every other parameter starts as in the model without summaries.
        self.fmri_roi_summary_contract = None
        roi_summary = mcfg.fmri.get("roi_summary_tokens")
        if roi_summary is not None:
            if (not isinstance(roi_summary, Mapping) or set(roi_summary) != {"version"}
                    or type(roi_summary["version"]) is not int or roi_summary["version"] != 1):
                raise ValueError("model.fmri.roi_summary_tokens must be {version: 1}, or omitted")
            if (self.fmri_embed.adaptive_input_token_budget or self.fmri_input_head_contract
                    or self.fmri_native_shared_linear_rank or self.fmri_linear_residual_groups
                    or fourm_context):
                raise ValueError("model.fmri.roi_summary_tokens does not support adaptive input "
                                 "tokens, input_head, native/linear residual branches or fourm_context")
            self.fmri_embed.summary_embed = nn.Parameter(torch.zeros(H))
            self.fmri_roi_summary_contract = {
                "version": 1, "normalization": self.fmri_embed.readout_normalization}

        # Optional token-routed MoE FFNs in the shared encoder and decoder
        # (``model.moe``; see ``moe_ffn``). Only the dense FFN of each layer is
        # replaced; built last in a forked RNG so every other parameter and the
        # data/dropout streams start exactly as in the dense model.
        self.moe_contract = None
        moe = resolve_moe_options(mcfg.get("moe"))
        if moe is not None:
            if self.fmri_decoder_attention == "cross_only" or fourm_context:
                raise ValueError("model.moe supports the standard decoder only "
                                 "(not cross_only fMRI decoding or fourm_context)")
            if self.has_caption and not self.caption_shared_decoder:
                raise ValueError("model.moe requires model.caption.shared_decoder: true, "
                                 "otherwise a private caption decoder would stay dense")
            if int(enc.num_layers) < 1 or int(dec.num_layers) < 1:
                raise ValueError("model.moe requires nonempty shared encoder and decoder stacks")
            with torch.random.fork_rng(devices=[]):
                convert_stack_to_moe(self.encoder, H, moe)
                convert_stack_to_moe(self.decoder, H, moe)
            self.moe_contract = {**moe, "stacks": ["encoder", "decoder"]}

    # ── MoE bookkeeping (no-ops for dense models) ──

    def moe_layers(self):
        """``[(name, MoEFeedForward)]`` in encoder-then-decoder layer order."""
        if getattr(self, "moe_contract", None) is None:
            return []
        return [(f"{stack}{i}", layer.moe)
                for stack, module in (("enc", self.encoder), ("dec", self.decoder))
                for i, layer in enumerate(module.layers)]

    def moe_after_optimizer_step(self, tag):
        """Book routed counts under the sampled task tag; update balance biases."""
        for _, moe in self.moe_layers():
            moe.after_optimizer_step(tag)

    def moe_epoch_report(self):
        """Per-layer routing counts by task tag, load statistics and biases."""
        report = {}
        for name, moe in self.moe_layers():
            layer = moe.pop_report()
            layer.update(routing_summary(layer["routes_by_tag"]))
            report[name] = layer
        return report

    # ── per-modality helpers ──

    def enable_frozen_native_residual_training(self):
        """Keep the fitted affine operator fixed while training the shared 4M.

        Inference stays eta * neural + (1 - eta) * native. SGD now sees that
        same prediction, so the neural path learns its remaining error. This
        is anchored joint fine-tuning, not end-to-end training of every weight.
        """
        branch = self.fmri_native_shared_linear
        if (self.fmri_native_shared_linear_rank <= 0 or branch is None
                or not 0 < self.fmri_native_shared_linear_neural_weight < 1):
            raise ValueError('frozen native residual training needs a fitted interior-weight branch')
        branch.requires_grad_(False)
        branch.eval()
        self.fmri_native_frozen_residual_training = True

    def train(self, mode=True):
        super().train(mode)
        if self.fmri_native_frozen_residual_training:
            self.fmri_native_shared_linear.eval()
        return self

    def _native_shared_linear_prediction(self, prediction, batch, enc_plan,
                                         target_idx, sid):
        branch = (self.fmri_native_shared_linear[sid]
                  if isinstance(self.fmri_native_shared_linear, nn.ModuleList)
                  else self.fmri_native_shared_linear)
        if branch.neural_weight.item() == 1.:
            return prediction
        slot = self.fmri_embed.slots[sid]
        device = prediction.device

        def visible_indices(name, size):
            pieces = [torch.arange(size, device=device) if idx is None else idx
                      for modality, idx in enc_plan if modality == name]
            if not pieces:
                return None
            # A native input contributes once even if a plan splits it into
            # several pieces; duplicates are rejected rather than overweighted.
            indices = torch.cat(pieces)
            if indices.numel() == 0:
                return None
            return branch._indices(indices, size, device, f'{name} visible indices')

        parent_indices = visible_indices(self.FMRI, slot.num_tokens)
        brain_indices = (None if parent_indices is None else
                         slot.gather_tok[parent_indices][slot.valid_tok[parent_indices]])
        image_indices = visible_indices(self.image_order[0], branch.num_patches)
        target_mask = None if target_idx is None else slot.valid_tok[target_idx]
        native_targets = (None if target_idx is None else
                          slot.gather_tok[target_idx][target_mask])
        # The calibrated operator is always FP32, including inside bf16 SGD.
        # Casting preserves the neural path's autograd graph.
        return branch(prediction.float(), image_tokens=batch['modalities'][self.image_order[0]]['tokens'],
                      brain_values=batch['fmri'], image_indices=image_indices, brain_indices=brain_indices,
                      target_indices=native_targets, target_mask=target_mask)

    def _token_count(self, name, sid=None):
        if name == self.FMRI:
            return (self.fmri_embed.num_tokens_of(sid) if self.multi_subject
                    else self.fmri_embed.num_tokens)
        return self.image_embed[name].num_tokens

    def _piece_token_count(self, name, idx, sid=None):
        return self._token_count(name, sid) if idx is None else int(idx.numel())

    def _piece_decoder_query_count(self, name, idx, sid=None):
        count = self._piece_token_count(name, idx, sid)
        return count * self.fmri_embed.decoder_queries_per_token if name == self.FMRI else count

    def _embed_input(self, name, batch, idx=None, sid=None):
        # Ephemeral TRAIN-only input views leave batch targets, MixCo galleries,
        # checkpoint tensors and every evaluation path unchanged.
        inputs = batch.get("_augmented_inputs", {}) if self.training else {}
        if name == self.FMRI:
            fmri = inputs.get(name, batch["fmri"])
            if self.multi_subject:
                tokens = self.fmri_embed.encode_input(fmri, sid, idx)
                if getattr(self, "fmri_roi_summary_contract", None) is not None:
                    tokens = torch.cat(
                        [tokens, self.fmri_embed.summary_tokens(fmri, sid, idx)], dim=1)
                return tokens
            return self.fmri_embed.encode_input(fmri, idx)
        tok = inputs.get(name, batch["modalities"][name]["tokens"])
        return self.image_embed[name].encode_input(tok, idx)

    def _linear_residual_inputs(self, batch, enc_plan, sid):
        """Bias-free pre-normalization projections of resolved visible pieces.

        Reuse the trainable read/input weights, omitting all positional,
        modality and subject embeddings. Hidden token values never contribute.
        """
        visible = []
        for name, idx in enc_plan:
            if name == self.CAPTION:
                continue
            if name == self.FMRI:
                projected = self.fmri_embed._project(batch["fmri"], self.fmri_embed.slots[sid], idx)
            else:
                tokens = batch["modalities"][name]["tokens"]
                if idx is not None:
                    tokens = tokens[:, idx]
                projected = nn.functional.linear(tokens, self.image_embed[name].proj.weight, bias=None)
            visible.append((name, projected, idx))
        return visible

    def _decoder_queries(self, name, B, idx=None, sid=None):
        if name == self.FMRI:
            if self.multi_subject:
                return self.fmri_embed.decoder_queries(B, sid, idx)
            return self.fmri_embed.decoder_queries(B, idx)
        return self.image_embed[name].decoder_queries(B, idx)

    def _head(self, name, x, sid=None):
        if name == self.FMRI:
            if self.multi_subject:
                return self.fmri_head(x, self.fmri_embed.slots[sid])
            return self.fmri_head(x)
        return self.image_head[name](x)

    def _target(self, name, batch):
        if name == self.FMRI:
            return batch["fmri"]
        return batch["modalities"][name]["tokens"]

    @staticmethod
    def _to_idx(idx, device):
        if idx is None:
            return None
        if torch.is_tensor(idx):
            return idx.to(device)
        return torch.as_tensor(idx, dtype=torch.long, device=device)

    def _as_plan(self, split, device):
        """Normalize a split to ``(enc_pieces, dec_pieces)``, each a list
        of ``(name, idx)`` with ``idx`` a token-index tensor or ``None``
        (whole modality). Accepts the legacy ``(encoder_set, decoder_set)``
        name-list tuple or a ``{"enc": [(name, idx)], "dec": [...]}`` dict."""
        if isinstance(split, dict):
            enc = [(n, self._to_idx(i, device)) for n, i in split["enc"]]
            dec = [(n, self._to_idx(i, device)) for n, i in split["dec"]]
        else:
            encoder_set, decoder_set = split
            enc = [(n, None) for n in encoder_set]
            dec = [(n, None) for n in decoder_set]
        return enc, dec

    # ── modality split ──

    def sample_split(self, rng):
        """Per-step split using a ``numpy`` Generator (seeded identically
        across DDP ranks so every rank uses the same parameters).

        With :attr:`partial_fmri_prob` > 0 and the ROI tokenizer, each
        step is a coin flip:

        * **whole-modality** (prob ``1 - partial_fmri_prob``) -- the
          original any-to-any split: every modality goes entirely to the
          encoder or the decoder side.
        * **partial-fMRI** (prob ``partial_fmri_prob``) -- fMRI is split
          *within itself* by ROI: a uniform-random number of ROIs is made
          visible (encoder), the rest are reconstruction targets
          (decoder); image modalities still go whole to either side. This
          trains region->region (+ region->image) prediction.

        Returns a plan dict ``{"enc": [(name, idx)], "dec": [...]}``
        (idx = token indices for a partial fMRI piece, else ``None``).

        When :attr:`caption_anytoany`, the caption modality is appended
        WHOLE to a random side on top of the spatial plan (it lives outside
        ``modality_order``, so the spatial split / min-counts are
        unchanged). The extra ``rng`` draw is only consumed in that mode, so
        the v1 split stream stays byte-identical.

        With ``model.masking.scheme='task_mixture'`` this is bypassed
        entirely: one named omni task template is drawn instead (see
        :meth:`_sample_task_template`), which places caption itself.
        """
        if self.masking_scheme == "task_mixture":
            return self._sample_task_template(rng)
        plan = self._sample_split_core(rng)
        if self.caption_anytoany and isinstance(plan, dict):
            side = "enc" if rng.random() < 0.5 else "dec"
            plan = {"enc": list(plan["enc"]), "dec": list(plan["dec"])}
            plan[side].append((self.CAPTION, None))
            self._last_split_mode += ("  +cap:in" if side == "enc"
                                      else "  +cap:tgt")
        return plan

    def _sample_split_core(self, rng):
        """The spatial-modality split (fMRI + images); caption is added by
        :meth:`sample_split`. Records the sampled masking mode in
        ``self._last_split_mode`` (for the training log) so the printed tag
        is the mode ACTUALLY sampled, not one inferred from the resulting
        shape."""
        if self.fixed_split == "encoding":
            self._last_split_mode = "encoding(fixed)"
            return {"enc": [(n, None) for n in self.image_order],
                    "dec": [(self.FMRI, None)]}
        if self.fixed_split == "decoding":
            self._last_split_mode = "decoding(fixed)"
            return {"enc": [(self.FMRI, None)],
                    "dec": [(n, None) for n in self.image_order]}
        if self.fixed_split == "recurrence":
            self._last_split_mode = "recurrence"
            return self._sample_recurrence_split(rng)

        # 4M-style cross-modality masking (adds to whole/partial). The
        # short-circuit keeps the default (dirichlet_mask_prob == 0) split
        # stream byte-identical -- no rng draw is consumed when it is off.
        if self.dirichlet_mask_prob > 0 \
                and rng.random() < self.dirichlet_mask_prob:
            return self._sample_dirichlet_split_multi(rng)   # sets mode (w/ alpha)

        partial = (self.fmri_partial_ok
                   and rng.random() < self.partial_fmri_prob)
        if partial:
            self._last_split_mode = "region->region"
            return (self._sample_partial_split_multi(rng) if self.multi_subject
                    else self._sample_partial_split(rng))
        enc, dec = self._sample_whole_split(rng)
        # Sub-label the whole-modality direction (spatial only; caption is not
        # added yet): images->fmri = encoding, fmri->images = decoding.
        e, d = set(enc), set(dec)
        if self.FMRI in d and self.FMRI not in e and (e - {self.FMRI}):
            self._last_split_mode = "whole:encoding"
        elif self.FMRI in e and self.FMRI not in d and (d - {self.FMRI}):
            self._last_split_mode = "whole:decoding"
        else:
            self._last_split_mode = "whole:mixed"
        return {"enc": [(n, None) for n in enc],
                "dec": [(n, None) for n in dec]}

    def _sample_whole_split(self, rng):
        N = len(self.modality_order)
        while True:
            bits = rng.integers(0, 2, size=N).astype(bool)
            if (int(bits.sum()) >= self.min_encoder
                    and N - int(bits.sum()) >= self.min_decoder):
                break
        bits = bits.tolist()
        enc = [m for m, b in zip(self.modality_order, bits) if b]
        dec = [m for m, b in zip(self.modality_order, bits) if not b]
        return enc, dec

    def _sample_vis_k(self, rng):
        """Number of visible ROIs in a partial split, in [1, n_rois-1].
        'loguniform' skews toward few-source (the hard region->region regime,
        under-sampled by uniform) while still reaching n_rois-1 so dense
        multi-region conditioning stays in-distribution; 'single' fixes the
        exact 1-region -> all-others task; 'uniform' = legacy."""
        n = self._n_rois
        if self.partial_k_dist == "single":
            return 1
        if self.partial_k_dist == "loguniform":
            u = float(rng.uniform(0.0, float(np.log(n - 1))))
            return int(np.clip(np.floor(np.exp(u)), 1, n - 1))
        return int(rng.integers(1, n))                 # uniform [1, n-1]

    def _place_images(self, rng, enc, dec):
        """Append image modalities to encoder/decoder. With ``image_free_prob``
        ALL images go to the DECODER (no image crutch -> the model must read the
        visible brain regions); otherwise each image goes to a random side."""
        image_free = rng.random() < self.image_free_prob
        for name in self.image_order:
            to_enc = False if image_free else (rng.random() < 0.5)
            (enc if to_enc else dec).append((name, None))

    def _sample_partial_split(self, rng):
        """fMRI split by ROI: k visible ROIs (``_sample_vis_k``), rest masked;
        image modalities placed by ``_place_images``."""
        n_rois = self._n_rois
        k = self._sample_vis_k(rng)
        vis_rois = set(rng.choice(n_rois, size=k, replace=False).tolist())
        vis_tok, tgt_tok = [], []
        for rid, toks in enumerate(self._roi_token_groups):
            (vis_tok if rid in vis_rois else tgt_tok).extend(toks)
        enc = [(self.FMRI, np.asarray(sorted(vis_tok), dtype=np.int64))]
        dec = [(self.FMRI, np.asarray(sorted(tgt_tok), dtype=np.int64))]
        self._place_images(rng, enc, dec)
        return {"enc": enc, "dec": dec}

    def _sample_recurrence_split(self, rng):
        """Focused ceiling split: one of the three recurrence completions,
        decoder = IT target ROIs. Encoder is V1-only, image-only, or
        V1+image (uniform 1/3). Subject-agnostic dicts (resolved per subject
        in :meth:`_resolve_explicit_rois`), so DDP ranks stay in sync."""
        early = {"vis_rois": self._recur_early_ids}
        tgt = {"roi_ids": self._recur_target_ids}
        choice = int(rng.integers(0, 3))
        if choice == 0:                     # V1 -> IT
            enc = [(self.FMRI, early)]
        elif choice == 1:                   # image -> IT
            enc = [(m, None) for m in self.image_order]
        else:                               # V1 + image -> IT
            enc = [(self.FMRI, early)] + [(m, None) for m in self.image_order]
        return {"enc": enc, "dec": [(self.FMRI, tgt)]}

    def _sample_partial_split_multi(self, rng):
        """Multi-subject partial-fMRI split: choose visible GLOBAL ROI ids
        (subject-agnostic, so DDP ranks stay in sync); the concrete token
        indices are resolved per subject in :meth:`forward` via
        :meth:`_resolve_split_for_subject` (which also guards a subject
        that lacks the chosen ROIs)."""
        n_rois = self._n_rois
        k = self._sample_vis_k(rng)
        vis_rois = sorted(rng.choice(n_rois, size=k, replace=False).tolist())
        enc = [(self.FMRI, {"vis_rois": vis_rois})]
        dec = [(self.FMRI, {"masked": True})]
        self._place_images(rng, enc, dec)
        return {"enc": enc, "dec": dec}

    def _sample_dirichlet_split_multi(self, rng):
        """4M-style cross-modality random masking (multi-subject).

        Draws per-modality VISIBLE FRACTIONS from a Dirichlet over modalities
        (``f_m = w_m``, ``w ~ Dir(alpha)``). For each modality, that fraction
        of its tokens go to the encoder (visible) and the rest are decoder
        reconstruction targets:

        * fully visible (f_m -> 1)  -> whole modality in the encoder (idx None)
        * fully masked  (f_m -> 0)  -> whole modality in the decoder (idx None)
        * partial                    -> visible subset in enc, masked rest in dec

        With small ``alpha`` the mass sits on the cross-modal EXTREMES -- one
        modality (nearly) fully visible, the rest (nearly) fully masked -- which
        for 2 modalities reduces to pure encoding (image->fMRI) and pure
        decoding (fMRI->image), using the *same* whole-modality path as the
        existing splits. fMRI uses ROI-level selection (subject-agnostic global
        ROI ids, resolved per subject in :meth:`_resolve_split_for_subject`);
        images use concrete patch-token indices (P is fixed across subjects).
        """
        mods = self.modality_order
        # Schedule support: draw one concentration per step (4M-21 style).
        # Scalar alpha keeps the original single rng draw (byte-identical
        # stream); only a configured schedule consumes the extra choice.
        alpha = (float(rng.choice(self.dirichlet_alphas))
                 if self.dirichlet_alphas is not None else self.dirichlet_alpha)
        self._last_split_mode = f"dirichlet(a={alpha:g})"
        w = rng.dirichlet([alpha] * len(mods))
        enc, dec = [], []
        for m, f_vis in zip(mods, w):
            if m == self.FMRI:
                n = self._n_rois
                k = int(round(float(f_vis) * n))
                if k >= n:
                    enc.append((m, None))                       # whole visible
                elif k <= 0:
                    dec.append((m, None))                       # whole masked
                else:
                    vis = sorted(rng.choice(n, size=k, replace=False).tolist())
                    enc.append((m, {"vis_rois": vis}))
                    dec.append((m, {"masked": True}))
            else:
                P = self._token_count(m)
                k = int(round(float(f_vis) * P))
                if k >= P:
                    enc.append((m, None))
                elif k <= 0:
                    dec.append((m, None))
                else:
                    perm = rng.permutation(P)
                    enc.append((m, np.asarray(sorted(perm[:k].tolist()),
                                              dtype=np.int64)))
                    dec.append((m, np.asarray(sorted(perm[k:].tolist()),
                                              dtype=np.int64)))
        # Guard min_encoder/min_decoder = 1: if rounding pushed every modality
        # to one side, fall back to a valid pure split (fMRI -> images).
        if not enc or not dec:
            enc = [(self.FMRI, None)]
            dec = [(m, None) for m in self.image_order]
        return {"enc": enc, "dec": dec}

    # ── explicit task-mixture masking (Option 2) ──

    # (template name, needs_caption). Builders below turn each into a plan.
    _TASK_TEMPLATES = (
        ("enc_image",          False),   # P(fmri | image)
        ("enc_caption",        True),    # P(fmri | caption)
        ("enc_image_caption",  True),    # P(fmri | image, caption)
        ("dec_image",          False),   # P(image | fmri)
        ("dec_caption",        True),    # P(caption | fmri)
        ("xreg",               False),   # P(fmri_miss | fmri_obs)
        ("xreg_image",         False),   # P(fmri_miss | fmri_obs, image)
        ("xreg_caption",       True),    # P(fmri_miss | fmri_obs, caption)
        ("xreg_image_caption", True),    # P(fmri_miss | fmri_obs, image, caption)
    )

    def _init_task_mixture(self, mask_cfg):
        """Parse ``model.masking.task_weights`` into a fixed categorical over
        the nine omni task templates (caption ones dropped when caption is
        off / not any-to-any). Stores ``self._task_names`` +
        ``self._task_probs`` + ``self._task_builders``."""
        self.core_region_probability = float(mask_cfg.get("core_region_probability", 0.0))
        if not 0.0 <= self.core_region_probability <= 1.0:
            raise ValueError("model.masking.core_region_probability must be finite and in [0, 1].")
        if self.core_region_probability > 0:
            for sid in range(self.n_subjects):
                if any(not len(self._tokens_for_rois_subject(
                        range(parity, self._n_rois, 2), sid)) for parity in (0, 1)):
                    raise ValueError(
                        "core_region_probability requires nonempty even-ROI source "
                        f"and odd-ROI target partitions for subject index {sid}.")
        if self.fixed_split is not None:
            raise ValueError(
                "model.masking.scheme='task_mixture' is incompatible with "
                f"split.fixed ({self.fixed_split!r}); unset one.")
        if not self.fmri_partial_ok:
            raise ValueError(
                "task_mixture needs a partial-capable fMRI tokenizer "
                "(roi_linear) for the x-region templates.")
        if self.has_caption and not self.caption_anytoany:
            raise ValueError(
                "task_mixture with a caption modality requires "
                "caption.any_to_any: true -- caption placement is part of "
                "the template, and the v1 aux head would otherwise supervise "
                "caption on every step (polluting the caption-free tasks).")
        caption_ok = self.has_caption and self.caption_anytoany
        all_names = [n for n, _ in self._TASK_TEMPLATES]
        available = [n for n, needs_cap in self._TASK_TEMPLATES
                     if caption_ok or not needs_cap]
        raw = mask_cfg.get("task_weights", None)
        if raw is None:
            wmap = {n: 1.0 for n in available}          # uniform over available
        else:
            unknown = set(raw) - set(all_names)
            if unknown:
                raise ValueError(
                    f"unknown model.masking.task_weights keys: "
                    f"{sorted(unknown)}; valid names: {all_names}")
            # Listed weights override; unlisted available tasks default to 1.0
            # (so a partial spec still trains everything). Set 0 to disable.
            wmap = {n: float(raw.get(n, 1.0)) for n in available}
        names = [n for n in available if wmap[n] > 0]
        if not names:
            raise ValueError("task_mixture: every task weight is zero.")
        probs = np.asarray([wmap[n] for n in names], dtype=np.float64)
        self._task_names = names
        self._task_probs = probs / probs.sum()
        self._task_builders = {
            "enc_image":          lambda r: self._plan_encoding(r, True,  False),
            "enc_caption":        lambda r: self._plan_encoding(r, False, True),
            "enc_image_caption":  lambda r: self._plan_encoding(r, True,  True),
            "dec_image":          lambda r: self._plan_decoding(r, self.image_order),
            "dec_caption":        lambda r: self._plan_decoding(r, None),
            "xreg":               lambda r: self._plan_xregion(r, False, False),
            "xreg_image":         lambda r: self._plan_xregion(r, True,  False),
            "xreg_caption":       lambda r: self._plan_xregion(r, False, True),
            "xreg_image_caption": lambda r: self._plan_xregion(r, True,  True),
        }

    def _sample_task_template(self, rng):
        """Draw one omni task template (task_mixture masking), record it in
        ``_last_split_mode`` for the train log, and return a complete plan
        dict (caption placed inside the template -> no rider added)."""
        name = self._task_names[
            int(rng.choice(len(self._task_names), p=self._task_probs))]
        self._last_split_mode = f"task:{name}"
        return self._task_builders[name](rng)

    def _plan_encoding(self, rng, use_image, use_caption):
        """Encoding template: predict whole fMRI from image and/or caption."""
        enc = []
        if use_image:
            enc += [(n, None) for n in self.image_order]
        if use_caption:
            enc.append((self.CAPTION, None))
        return {"enc": enc, "dec": [(self.FMRI, None)]}

    def _plan_decoding(self, rng, image_names):
        """Decoding template: predict image (``image_names``) or caption
        (``image_names is None``) from whole fMRI."""
        enc = [(self.FMRI, None)]
        dec = ([(n, None) for n in image_names] if image_names is not None
               else [(self.CAPTION, None)])
        return {"enc": enc, "dec": dec}

    def _plan_xregion(self, rng, use_image, use_caption):
        """Cross-region template: predict masked fMRI ROIs from the visible
        ones, optionally also conditioning on image and/or caption."""
        probability = self.core_region_probability
        if (not use_caption and probability > 0
                and (probability == 1 or rng.random() < probability)):
            # The predeclared core evaluator uses this exact global-ROI
            # parity partition. Explicit target ROIs avoid fallback masks.
            enc_f = (self.FMRI, {"roi_ids": list(range(0, self._n_rois, 2))})
            dec_f = (self.FMRI, {"roi_ids": list(range(1, self._n_rois, 2))})
        else:
            enc_f, dec_f = self._partial_fmri_pieces(rng)
        enc = [enc_f]
        if use_image:
            enc += [(n, None) for n in self.image_order]
        if use_caption:
            enc.append((self.CAPTION, None))
        return {"enc": enc, "dec": [dec_f]}

    def _partial_fmri_pieces(self, rng):
        """One region->region fMRI split -- ``k`` visible ROIs
        (:meth:`_sample_vis_k`), the rest masked targets -- WITHOUT placing
        any image modality (the task template controls conditioning). Returns
        ``(enc_piece, dec_piece)``. Multi-subject uses subject-agnostic global
        ROI ids (resolved per subject in :meth:`forward`); single-subject uses
        concrete token arrays."""
        k = self._sample_vis_k(rng)
        if self.multi_subject:
            vis = sorted(rng.choice(self._n_rois, size=k,
                                    replace=False).tolist())
            return ((self.FMRI, {"vis_rois": vis}),
                    (self.FMRI, {"masked": True}))
        vis_rois = set(rng.choice(self._n_rois, size=k,
                                  replace=False).tolist())
        vis_tok, tgt_tok = [], []
        for rid, toks in enumerate(self._roi_token_groups):
            (vis_tok if rid in vis_rois else tgt_tok).extend(toks)
        return ((self.FMRI, np.asarray(sorted(vis_tok), dtype=np.int64)),
                (self.FMRI, np.asarray(sorted(tgt_tok), dtype=np.int64)))

    def _tokens_for_rois_subject(self, roi_ids, sid):
        """Token indices for global ROI ids in subject ``sid`` (numpy int64)."""
        groups = self._roi_token_groups_list[sid]
        toks = []
        for rid in roi_ids:
            toks.extend(groups[int(rid)])
        return np.asarray(sorted(toks), dtype=np.int64)

    def _resolve_split_for_subject(self, split, sid):
        """Turn a subject-agnostic partial plan into concrete per-subject
        token indices. fMRI pieces tagged ``{"vis_rois": [...]}`` (encoder)
        and ``{"masked": True}`` (decoder) become the subject's visible /
        held-out token arrays; everything else (whole modalities, explicit
        token arrays from region eval) passes through unchanged."""
        if not isinstance(split, dict):
            return split
        pieces = list(split["enc"]) + list(split["dec"])
        if not any(isinstance(idx, dict) for _, idx in pieces):
            return split
        # Recurrence-style plans tag the decoder fMRI with explicit target ROIs
        # ({"roi_ids": ...}) rather than the masked complement -> resolve each
        # fMRI dict directly to its ROI tokens (no complement). Leaves the
        # partial-fMRI (vis_rois + masked) path below byte-identical.
        if any(isinstance(i, dict) and "roi_ids" in i for _, i in pieces):
            return self._resolve_explicit_rois(split, sid)
        vis_tok = None
        for name, idx in split["enc"]:
            if name == self.FMRI and isinstance(idx, dict) and "vis_rois" in idx:
                vis_tok = self._tokens_for_rois_subject(idx["vis_rois"], sid)
        all_tok = np.arange(self.fmri_embed.num_tokens_of(sid))
        if vis_tok is not None and len(vis_tok) == 0:   # subject lacks ROIs
            vis_tok = all_tok[:1]
        tgt_tok = (np.setdiff1d(all_tok, vis_tok)
                   if vis_tok is not None else None)
        if tgt_tok is not None and len(tgt_tok) == 0:    # everything visible
            tgt_tok = all_tok[-1:]
            vis_tok = np.setdiff1d(all_tok, tgt_tok)
        enc = [((n, vis_tok) if (n == self.FMRI and isinstance(i, dict)) else (n, i))
               for n, i in split["enc"]]
        dec = [((n, tgt_tok) if (n == self.FMRI and isinstance(i, dict)) else (n, i))
               for n, i in split["dec"]]
        return {"enc": enc, "dec": dec}

    def _resolve_explicit_rois(self, split, sid):
        """Resolve every fMRI dict piece (``{"vis_rois"|"roi_ids": [...]}``)
        to that subject's concrete ROI token indices -- no masked-complement
        logic. Used by the recurrence ceiling split (encoder = V1 ROIs,
        decoder = IT ROIs)."""
        all_tok = np.arange(self.fmri_embed.num_tokens_of(sid))

        def res(name, idx):
            if name != self.FMRI or not isinstance(idx, dict):
                return (name, idx)
            ids = idx.get("vis_rois", idx.get("roi_ids"))
            tok = self._tokens_for_rois_subject(ids, sid)
            if len(tok) == 0:                    # subject lacks these ROIs
                tok = all_tok[:1]
            return (name, tok)

        return {"enc": [res(n, i) for n, i in split["enc"]],
                "dec": [res(n, i) for n, i in split["dec"]]}

    # ── variance-normalized loss buffers ──

    @staticmethod
    def _inv_var_from_std(std):
        """Per-voxel ``1/var`` weight from a train std vector ``(V,)``.

        Std is floored at 20% of its median (so near-constant voxels can't
        blow up the weight / amplify noise), squared to a variance, inverted,
        then mean-normalized to ~1 over voxels so the overall fMRI loss scale
        (and ``modality_weights``) stays comparable to plain MSE."""
        std = torch.as_tensor(std, dtype=torch.float32)
        med = std.median().clamp(min=1e-6)
        var = std.clamp(min=0.2 * med) ** 2
        inv = 1.0 / var
        return inv / inv.mean().clamp(min=1e-12)

    def _build_inv_var_tok(self, inv_vox, gather_tok, valid_tok):
        """Scatter a per-voxel ``(V,)`` weight into the ``(T, chunk)`` ROI
        token grid (pad slots -> 0)."""
        gt = gather_tok.clamp(min=0)
        return inv_vox[gt] * valid_tok.to(inv_vox.dtype)

    def _install_var_norm_multi(self, voxel_std_list):
        for sid, slot in enumerate(self.fmri_embed.slots):
            inv = self._inv_var_from_std(voxel_std_list[sid])
            slot.register_buffer("inv_var_vox", inv)
            slot.register_buffer(
                "inv_var_tok",
                self._build_inv_var_tok(inv, slot.gather_tok, slot.valid_tok))

    def _fmri_var_src(self, sid):
        """The module holding the inv-var buffers for the active subject."""
        return self.fmri_embed.slots[sid]

    # ── forward ──

    def _task_condition_for_plan(self, enc_plan, dec_plan, sid):
        """Infer a task from resolved routing, never labels or target values.

        Parent/patch subsets affect visible values and output queries, not the
        task identity. The opt-in only accepts the nine named task patterns;
        legacy Dirichlet/mixed-output calls remain unchanged when disabled.
        """
        if self.task_conditioning_contract is None:
            return None
        allowed = {self.FMRI, *self.image_order}
        if self.has_caption:
            allowed.add(self.CAPTION)
        for side, plan in (("encoder", enc_plan), ("decoder", dec_plan)):
            names = [name for name, _ in plan]
            if not names or len(names) != len(set(names)) or not set(names) <= allowed:
                raise ValueError("task_conditioning requires nonempty, unique, "
                                 f"supported {side} modality pieces")
            for name, indices in plan:
                if indices is None:
                    continue
                if name == self.CAPTION:
                    raise ValueError("task_conditioning requires whole caption pieces")
                count = self._token_count(name, sid)
                if (not torch.is_tensor(indices) or indices.dtype != torch.long
                        or indices.ndim != 1 or not indices.numel()
                        or indices.unique().numel() != indices.numel()
                        or bool((indices < 0).any()) or bool((indices >= count).any())):
                    raise ValueError("task_conditioning requires unique, nonempty, "
                                     "in-range long token indices")
        enc = dict(enc_plan)
        dec = dict(dec_plan)
        inputs, outputs = set(enc), set(dec)
        image = set(self.image_order)
        caption = {self.CAPTION}
        if outputs == {self.FMRI}:
            brain_visible = self.FMRI in inputs
            if brain_visible:
                visible, target = enc[self.FMRI], dec[self.FMRI]
                if (visible is None or target is None
                        or bool(torch.isin(visible, target).any())):
                    raise ValueError("task_conditioning requires disjoint visible "
                                     "and target fMRI parent indices")
                inputs = inputs - {self.FMRI}
            suffix = ("_image" if inputs == image else
                      "_caption" if inputs == caption else
                      "_image_caption" if inputs == image | caption else
                      "" if not inputs else None)
            if suffix is not None and (brain_visible or suffix):
                return ("xreg" if brain_visible else "enc") + suffix
        elif inputs == {self.FMRI} and enc[self.FMRI] is None:
            if outputs == image:
                return "dec_image"
            if outputs == caption:
                return "dec_caption"
        raise ValueError("task_conditioning does not support this input/output "
                         "plan; use one of the nine named task templates")

    def _condition_encoder_parts(self, parts, task_name):
        """Broadcast one learned [H] task bias over visible [B,T,H] pieces."""
        if self.task_conditioning_contract is None:
            return parts
        names = self.task_conditioning_contract["task_names"]
        if task_name not in names:
            raise ValueError("task_conditioning requires an explicit resolved task")
        bias = self.task_condition_embedding.weight[names.index(task_name)]
        return [part + bias.to(dtype=part.dtype)[None, None, :] for part in parts]

    def _encode_visible_parts(self, parts, names, memory_key_padding_mask=None):
        """Encode visible [B,T,H] pieces with optional modality isolation.

        Pieces sharing a modality name share attention, even when nonadjacent.
        Isolation changes only encoder self-attention; the decoder receives the
        complete concatenated memory and its original key-padding mask.
        """
        if not parts or len(parts) != len(names):
            raise ValueError("visible encoder parts and modality names must align")
        source = torch.cat(parts, dim=1)
        active_names = {name for part, name in zip(parts, names) if part.size(1)}
        if not self.encoder_isolate_modalities or len(active_names) < 2:
            # Keep the legacy no-attention-mask call and its RNG/arithmetic.
            return self.encoder(source, src_key_padding_mask=memory_key_padding_mask)
        owners = {name: index for index, name in enumerate(dict.fromkeys(names))}
        token_owner = torch.cat([
            torch.full((part.size(1),), owners[name], dtype=torch.long, device=source.device)
            for part, name in zip(parts, names)])
        # TransformerEncoder boolean masks use True for forbidden attention.
        isolation_mask = token_owner[:, None] != token_owner[None, :]
        encoder_padding = memory_key_padding_mask
        if encoder_padding is not None:
            if (encoder_padding.dtype != torch.bool or encoder_padding.device != source.device
                    or encoder_padding.shape != source.shape[:2]):
                raise ValueError("isolated encoder padding must be aligned boolean [B,T]")
            encoder_padding = encoder_padding.clone()
            for name in active_names:
                indices = torch.where(token_owner == owners[name])[0]
                all_pad = encoder_padding[:, indices].all(dim=1)
                # An all-PAD caption block cannot borrow keys from other
                # modalities. Keep one encoder key finite for that block only;
                # downstream consumers still mask every original PAD position.
                encoder_padding[all_pad, indices[0]] = False
        return self.encoder(source, mask=isolation_mask,
                            src_key_padding_mask=encoder_padding)

    def _encoder_emb(self, name, B, idx=None, sid=None, length=None):
        """Non-content embeddings of visible encoder tokens, ``(B, n, H)``.

        4M's ``encoder_emb``: everything the input embedding adds except the
        token content -- fMRI position + ROI + subject + modality, image patch
        position + modality, caption (encoder role) position + modality.
        """
        if name == self.FMRI:
            emb = self.fmri_embed._extra(self.fmri_embed.slots[sid], sid)   # (T_s, H)
        elif name == self.CAPTION:
            emb = self.caption_head.enc_pos[:length] + self.caption_head.mod_embed
        else:
            emb = self.image_embed[name].pos + self.image_embed[name].mod_embed  # (P, H)
        if idx is not None:
            emb = emb[idx]
        return emb.unsqueeze(0).expand(B, -1, -1)

    def _fourm_context(self, memory, emb_parts):
        """``decoder_proj_context(memory) + encoder_emb`` (apple/ml-4m ``fm.py``)."""
        emb = torch.cat(emb_parts, dim=1)
        if emb.shape != memory.shape:
            raise ValueError("4M decoder context embeddings must align with encoder memory")
        return self.decoder_proj_context(memory) + emb

    def _run_fourm_decoder(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                           memory_key_padding_mask=None):
        """4M ``DecoderBlock`` stack over the shared decoder's layers.

        Per layer: x += SA(norm1(x)); x += XA(norm2(x), context_norm(memory));
        x += FFN(norm3(x)); then the decoder's final norm. ``memory`` is the
        4M context. Same call signature as ``nn.TransformerDecoder``.
        """
        x = tgt
        for layer, context_norm in zip(self.decoder.layers, self.decoder_context_norms):
            if not layer.norm_first:
                raise ValueError("4M decoder context requires pre-LayerNorm decoder layers")
            query = layer.norm1(x)
            x = x + layer.dropout1(layer.self_attn(
                query, query, query, attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask, need_weights=False)[0])
            kv = context_norm(memory)
            x = x + layer.dropout2(layer.multihead_attn(
                layer.norm2(x), kv, kv, key_padding_mask=memory_key_padding_mask,
                need_weights=False)[0])
            hidden = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x)))))
            x = x + layer.dropout3(hidden)
        return x if self.decoder.norm is None else self.decoder.norm(x)

    def _cross_only_fmri_tokens(self, memory, memory_key_padding_mask, sid, idx,
                                residual=None):
        """Decode independent queries, retaining only (B, parents, chunk) outputs.

        Evaluation constructs and heads one parent chunk at a time against the
        same encoded memory. Training receives its sampled parent set in one
        call; no target sampling or loss reweighting happens inside the model.
        An optional parent-level linear residual is repeated across that
        parent's fine voxel queries immediately before the native write head.
        Padding-only queries need no attention mask because queries never mix.
        """
        slot = self.fmri_embed.slots[sid]
        selected = (torch.arange(slot.num_tokens, device=memory.device)
                    if idx is None else idx)
        if len(selected) == 0:
            raise ValueError("cross_only fMRI targets require at least one parent token")
        if residual is not None and residual.shape != (
                memory.size(0), len(selected), memory.size(2)):
            raise ValueError("cross_only linear residual must align with target parents")
        chunk_size = len(selected) if self.training else self.fmri_decoder_eval_parent_chunk_size
        # 4M context: ``memory`` is already proj(memory) + emb; each layer
        # attends to its own normalized copy (computed once, reused by chunks).
        keys = ([norm(memory) for norm in self.decoder_context_norms]
                if self.decoder_fourm_context else [memory] * len(self.decoder.layers))
        predictions = []
        offset = 0
        for parent_idx in selected.split(chunk_size):
            latent = self.fmri_embed.decoder_queries(memory.size(0), sid, parent_idx)
            for layer, kv in zip(self.decoder.layers, keys):
                if not layer.norm_first:
                    raise ValueError("cross_only fMRI decoder requires pre-LayerNorm decoder layers")
                attended = layer.multihead_attn(
                    layer.norm2(latent), kv, kv,
                    key_padding_mask=memory_key_padding_mask, need_weights=False)[0]
                latent = latent + layer.dropout2(attended)
                hidden = layer.norm3(latent)
                hidden = layer.linear2(layer.dropout(layer.activation(layer.linear1(hidden))))
                latent = latent + layer.dropout3(hidden)
            if self.decoder.norm is not None:
                latent = self.decoder.norm(latent)
            chunk_residual = None
            if residual is not None:
                chunk_residual = residual[:, offset:offset + len(parent_idx)]
                chunk_residual = chunk_residual.repeat_interleave(
                    self.fmri_embed.decoder_queries_per_token, dim=1)
            predictions.append(self.fmri_head.head_tokens(
                latent, slot, parent_idx, residual=chunk_residual))
            offset += len(parent_idx)
        return torch.cat(predictions, dim=1)

    def forward(self, batch, split):
        """One pass with an explicit split.

        ``split`` is either a legacy ``(encoder_set, decoder_set)`` tuple
        of modality names (whole modalities) or a plan dict
        ``{"enc": [(name, idx)], "dec": [(name, idx)]}`` where an fMRI
        piece may carry a token-index subset (partial-fMRI; idx ``None``
        = all tokens). fMRI may appear on *both* sides (visible tokens in
        the encoder, masked tokens in the decoder).

        Returns a dict with ``preds`` / ``targets`` (per decoder piece;
        a partial fMRI piece is in token space ``(B, n, chunk)``, else
        full ``(B, V)`` for fMRI or ``(B, P, D)`` for images),
        ``token_masks`` (per piece: ``(n, chunk)`` validity for a partial
        fMRI piece, else ``None``), ``fmri_tgt_idx`` (the decoder fMRI
        token index, or ``None``), and the resolved encoder/decoder name
        lists. With ``image_retrieval_head`` enabled, ``retrieval_preds``
        additionally maps wholly absent image targets to separate ``(B,P,D)``
        predictions from shared decoder latents; ``preds`` keeps raw regression.
        """
        fmri = batch["fmri"]
        B, device = fmri.size(0), fmri.device
        # Multi-subject: the active subject is uniform within a batch
        # (subject-homogeneous batching); resolve any subject-agnostic
        # partial plan to this subject's concrete token indices.
        sid = None
        if self.multi_subject:
            si = batch["subject_idx"]
            sid = int(si[0].item()) if torch.is_tensor(si) else int(si)
            if (self.fmri_native_shared_linear_rank > 0
                    and not bool((torch.as_tensor(si) == sid).all())):
                raise ValueError('native_shared_linear requires a subject-homogeneous batch')
            split = self._resolve_split_for_subject(split, sid)
        enc_plan, dec_plan = self._as_plan(split, device)
        task_condition = self._task_condition_for_plan(enc_plan, dec_plan, sid)
        # Caption (text) is handled apart from the spatial pieces: as encoder
        # INPUT it's embedded bidirectionally (PAD-masked) and appended to the
        # token stream; as a decoder TARGET it's generated by the AR head (CE),
        # never through the spatial mask-token decoder. Strip it from the
        # spatial plans here and remember which side it was on.
        cap_in_enc = any(n == self.CAPTION for n, _ in enc_plan)
        cap_in_dec = any(n == self.CAPTION for n, _ in dec_plan)
        enc_plan = [(n, i) for n, i in enc_plan if n != self.CAPTION]
        dec_plan = [(n, i) for n, i in dec_plan if n != self.CAPTION]
        native_fmri = self.fmri_native_shared_linear_rank > 0 and any(n == self.FMRI for n, _ in dec_plan)
        if native_fmri:
            if ((self.training and not self.fmri_native_frozen_residual_training)
                    or self.fmri_native_shared_linear.training):
                raise ValueError('native_shared_linear fMRI forward is eval-only; no SGD augmentation policy is defined')
            if self.fmri_native_frozen_residual_training and any(
                    p.requires_grad for p in self.fmri_native_shared_linear.parameters()):
                raise ValueError('frozen native residual training cannot update the native branch')
            if cap_in_enc:
                raise ValueError('native_shared_linear currently supports caption-free brain queries only')
            if sum(n == self.FMRI for n, _ in dec_plan) != 1:
                raise ValueError('native_shared_linear requires one fMRI target piece')
        has_cap_batch = self.has_caption and batch.get("caption") is not None
        cross_only = (self.fmri_decoder_attention == "cross_only"
                      and any(n == self.FMRI for n, _ in dec_plan))
        if cross_only and any(n != self.FMRI for n, _ in dec_plan):
            raise ValueError("cross_only decoder rejects mixed fMRI and image spatial targets")

        # 1) Encoder over the visible pieces (sparse: only these tokens). When
        #    caption rides in the encoder, append its (PAD-masked) text tokens
        #    and build a memory key-padding mask so PAD is never attended (in
        #    the encoder OR in any cross-attention to `memory`).
        enc_parts = [self._embed_input(n, batch, idx, sid) for n, idx in enc_plan]
        enc_names = [n for n, _ in enc_plan]
        mem_kpm = None
        if cap_in_enc and has_cap_batch:
            n_spatial = sum(p.size(1) for p in enc_parts)
            cap_tok, cap_pad = self.caption_head.encode_input(batch["caption"])
            enc_parts.append(cap_tok)
            enc_names.append(self.CAPTION)
            mem_kpm = torch.cat(
                [torch.zeros(B, n_spatial, dtype=torch.bool, device=device),
                 cap_pad], dim=1)
            # Caption-only encoder (P(fmri|caption), a task_mixture template):
            # a fully-padded caption would mask EVERY memory position -> NaN in
            # the decoder / caption cross-attention softmax. Keep one position
            # attendable per such row. No-op when a spatial modality is also
            # visible (n_spatial > 0 -> those positions are already unmasked).
            if n_spatial == 0:
                all_pad = mem_kpm.all(dim=1)
                if bool(all_pad.any()):
                    mem_kpm[all_pad, 0] = False
        conditioned_parts = self._condition_encoder_parts(enc_parts, task_condition)
        memory = self._encode_visible_parts(conditioned_parts, enc_names, mem_kpm)
        decode = self.decoder
        if self.decoder_fourm_context:
            # From here on ``memory`` is the 4M decoder context (all consumers).
            emb_parts = [self._encoder_emb(n, B, idx, sid) for n, idx in enc_plan]
            if cap_in_enc and has_cap_batch:
                emb_parts.append(self._encoder_emb(
                    self.CAPTION, B, length=batch["caption"].size(1)))
            memory = self._fourm_context(memory, emb_parts)
            decode = self._run_fourm_decoder

        # 2) Decoder: mask-token queries for the spatial target pieces cross-
        #    attend to the encoder output (PAD positions in memory masked).
        dec_parts = ([] if cross_only else
                     [self._decoder_queries(n, B, idx, sid) for n, idx in dec_plan])
        if cross_only:
            dec_out = None
        elif (self.fmri_embed.decoder_queries_per_token > 1
                and any(n == self.FMRI for n, _ in dec_plan)):
            masks = [self.fmri_embed.decoder_padding_mask(sid, idx) if n == self.FMRI
                     else torch.zeros(part.size(1), dtype=torch.bool, device=device)
                     for (n, idx), part in zip(dec_plan, dec_parts)]
            query_padding = torch.cat(masks).unsqueeze(0).expand(B, -1)
            dec_out = decode(torch.cat(dec_parts, dim=1), memory,
                             tgt_key_padding_mask=query_padding,
                             memory_key_padding_mask=mem_kpm)
        else:
            # Preserve the existing K=1 and image-only decoder call exactly.
            dec_out = (decode(torch.cat(dec_parts, dim=1), memory,
                              memory_key_padding_mask=mem_kpm)
                       if dec_parts else None)

        # 3) Per-piece slicing + heads. A partial fMRI piece is scored in
        #    token space (only its masked tokens / voxels).
        preds, targets, token_masks = {}, {}, {}
        retrieval_preds = {} if self.image_retrieval_head_modality is not None else None
        # Per-voxel variance weights for the fMRI loss (only when
        # `loss_var_norm`); token-space (n, chunk) for a partial piece, voxel
        # space (V,) for a whole-fMRI target. Empty dict otherwise.
        fmri_loss_weight = {}
        var_src = self._fmri_var_src(sid) if self.loss_var_norm else None
        fmri_tgt_idx = None
        # Visible (encoder-side) fMRI token index, if any -- for logging the
        # real partial-split visible count (the raw ``split`` carries an
        # unresolved dict in multi-subject mode) and for region-val scoring.
        fmri_vis_idx = next((idx for n, idx in enc_plan
                             if n == self.FMRI and idx is not None), None)
        residual_inputs = None
        if self.fmri_linear_residual_groups and any(n == self.FMRI for n, _ in dec_plan):
            residual_inputs = self._linear_residual_inputs(batch, enc_plan, sid)
        cursor = 0
        for n, idx in dec_plan:
            T_m = self._piece_decoder_query_count(n, idx, sid)
            slc = None if cross_only else dec_out[:, cursor:cursor + T_m]
            cursor += T_m
            if (n == self.image_retrieval_head_modality and idx is None
                    and not any(name == n for name, _ in enc_plan)):
                if self.mindeye2_retrieval_adapter is not None:
                    full_brain = any(name == self.FMRI and visible is None
                                     for name, visible in enc_plan)
                    if full_brain:
                        # Method-faithful direct path: raw selected voxels ->
                        # subject alignment -> MindEye2 mixer/projector.  It is
                        # used only for a wholly absent image target, so neither
                        # target tokens nor visible image patches can leak in.
                        _, retrieval_preds[n] = self.mindeye2_retrieval_adapter(
                            batch["fmri"], sid)
                else:
                    # (B,P,H) -> (B,P,D), independently of the raw image head.
                    # Use mask-query latents only: no target or visible-image path.
                    retrieval_preds[n] = self.image_retrieval_head(slc)
            residual = (self.fmri_linear_residual(residual_inputs, sid, idx)
                        if n == self.FMRI and residual_inputs is not None else None)
            cross_tokens = (self._cross_only_fmri_tokens(
                memory, mem_kpm, sid, idx, residual=residual)
                            if cross_only else None)
            query_residual = (residual.repeat_interleave(
                self.fmri_embed.decoder_queries_per_token, dim=1)
                              if residual is not None else None)
            if n == self.FMRI and idx is not None:
                # roi_linear needs the subject slot + token idx (per-voxel write
                # weights); the shared-Linear head ignores them.
                if self.multi_subject:
                    if cross_only:
                        preds[n] = cross_tokens
                    elif residual is None:
                        preds[n] = self.fmri_head.head_tokens(
                            slc, self.fmri_embed.slots[sid], idx)  # (B,n,chunk)
                    else:
                        preds[n] = self.fmri_head.head_tokens(
                            slc, self.fmri_embed.slots[sid], idx,
                            residual=query_residual)
                else:
                    preds[n] = self.fmri_head.head_tokens(slc)
                tt = (self.fmri_embed.token_targets(fmri, sid) if self.multi_subject
                      else self.fmri_embed.token_targets(fmri))
                targets[n] = tt[:, idx]
                vmask = (self.fmri_embed.slots[sid].valid_mask
                         if self.multi_subject else self.fmri_embed.valid_mask)
                token_masks[n] = vmask[idx]                       # (n,chunk)
                fmri_tgt_idx = idx
                if var_src is not None and hasattr(var_src, "inv_var_tok"):
                    fmri_loss_weight[n] = var_src.inv_var_tok[idx]  # (n,chunk)
            else:
                if cross_only:
                    slot = self.fmri_embed.slots[sid]
                    all_tokens = torch.arange(slot.num_tokens, device=device)
                    preds[n] = self.fmri_head.scatter_tokens(cross_tokens, all_tokens, slot)[0]
                else:
                    preds[n] = (self._head(n, slc, sid) if residual is None else
                                self.fmri_head(
                                    slc, self.fmri_embed.slots[sid],
                                    residual=query_residual))
                tgt = self._target(n, batch)
                # Partial-image piece: score only the masked patch subset so
                # preds (B, len(idx), D) match targets. Whole modality (idx
                # None, incl. whole fMRI) is unchanged.
                targets[n] = tgt if (idx is None or n == self.FMRI) else tgt[:, idx]
                token_masks[n] = None
                if n == self.FMRI and var_src is not None \
                        and hasattr(var_src, "inv_var_vox"):
                    fmri_loss_weight[n] = var_src.inv_var_vox        # (V,)

            if native_fmri and n == self.FMRI:
                preds[n] = self._native_shared_linear_prediction(
                    preds[n], batch, enc_plan, idx, sid)
            if (self.mindeye2_retrieval_adapter is not None
                    and n in retrieval_preds
                    and self.mindeye2_retrieval_joint_weight > 0):
                direct = retrieval_preds[n]
                neural = preds[n]
                if direct.shape != neural.shape:
                    raise ValueError("MindEye2/joint image predictions must share shape")
                weight = self.mindeye2_retrieval_joint_weight
                direct_flat = nn.functional.normalize(direct.flatten(1).float(), dim=1)
                neural_flat = nn.functional.normalize(neural.flatten(1).float(), dim=1)
                retrieval_preds[n] = (
                    (1.0 - weight) * direct_flat + weight * neural_flat
                ).reshape_as(direct)

        # Caption head: teacher-forcing logits from the encoder memory. Input
        # = [BOS, w1..w_{n-1}], target = [w1..wn, EOS] (cache stores the full
        # [BOS, ..., EOS, PAD...]). Loss (token CE, PAD-masked) added in
        # compute_loss. v1 (decode-only aux): supervised EVERY step. v2
        # (any-to-any): only when caption is the decoder target (cap_in_dec);
        # when it's the encoder input it conditions `memory` instead.
        cap_logits = cap_tgt = None
        run_caption = has_cap_batch and (cap_in_dec if self.caption_anytoany
                                         else True)
        if run_caption:
            cap = batch["caption"]                       # (B, L) full seq
            cap_logits = self.caption_logits(           # (B, L-1, V)
                cap[:, :-1], memory, memory_key_padding_mask=mem_kpm)
            cap_tgt = cap[:, 1:]                          # (B, L-1)

        # Encoder counts remain visible input tokens; spatial decoder counts
        # are actual queries (including padding-only subqueries). Coarse fMRI
        # target indices/masks keep their original voxel grouping and shapes.
        pieces = {
            "enc": [(n, part.size(1)) for (n, _), part in zip(enc_plan, enc_parts)],
            "dec": [(n, self._piece_decoder_query_count(n, idx, sid))
                    for n, idx in dec_plan]}
        if cap_in_enc:
            pieces["enc"].append((self.CAPTION, self.caption_head.seq_len))
        if cap_in_dec:
            pieces["dec"].append((self.CAPTION, self.caption_head.seq_len))
        output = {"preds": preds, "targets": targets,
                "token_masks": token_masks, "fmri_tgt_idx": fmri_tgt_idx,
                "fmri_vis_idx": fmri_vis_idx,
                "fmri_loss_weight": fmri_loss_weight,
                "caption_logits": cap_logits, "caption_tgt": cap_tgt,
                "caption_pad_id": (self.caption_head.pad_id
                                   if self.has_caption else None),
                "pieces": pieces,
                "encoder_set": ([n for n, _ in enc_plan]
                                + ([self.CAPTION] if cap_in_enc else [])),
                "decoder_set": ([n for n, _ in dec_plan]
                                + ([self.CAPTION] if cap_in_dec else []))}
        if retrieval_preds is not None:
            output['retrieval_preds'] = retrieval_preds
        return output

    @torch.no_grad()
    def predict(self, batch, encoder_set, decoder_set):
        """Eval-time whole-modality forward (no grad).

        ``encoder_set`` / ``decoder_set`` are disjoint name lists, each
        non-empty. For region->region eval use :meth:`predict_plan`.
        """
        if not encoder_set or not decoder_set:
            raise ValueError("encoder_set and decoder_set must be non-empty.")
        return self.forward(batch, split=(encoder_set, decoder_set))

    @torch.no_grad()
    def predict_plan(self, batch, plan):
        """Eval-time forward for an explicit plan dict (no grad). Used for
        partial-fMRI (region->region) framings."""
        return self.forward(batch, plan)

    @torch.no_grad()
    def caption_memory(self, batch, encoder_set=None):
        """Encoder memory for CONDITIONING the caption head (default
        ``encoder_set=[fmri]`` -> the fMRI->caption direction). Caption is
        never in the conditioning set, so there are no text PAD tokens in
        ``memory`` (no mask needed). With ``model.decoder.fourm_context`` this
        is the 4M decoder context that ``forward`` gives the caption head.
        Returns ``(memory (B, M, H), sid)``."""
        encoder_set = encoder_set or [self.FMRI]
        sid = None
        if self.multi_subject:
            si = batch["subject_idx"]
            sid = int(si[0].item()) if torch.is_tensor(si) else int(si)
        enc_parts = [self._embed_input(n, batch, None, sid) for n in encoder_set]
        task_condition = self._task_condition_for_plan(
            [(name, None) for name in encoder_set], [(self.CAPTION, None)], sid)
        conditioned_parts = self._condition_encoder_parts(enc_parts, task_condition)
        memory = self._encode_visible_parts(conditioned_parts, encoder_set)
        if self.decoder_fourm_context:
            B = memory.size(0)
            memory = self._fourm_context(
                memory, [self._encoder_emb(n, B, None, sid) for n in encoder_set])
        return memory, sid

    @torch.no_grad()
    def generate_caption(self, batch, encoder_set=None, temperature=0.0,
                         top_p=1.0, max_new=None):
        """Generate a caption from the brain (default ``encoder_set=[fmri]``
        -> fMRI->caption): embed the visible modalities, run the encoder,
        and sample the caption head left-to-right. Returns token ids
        ``(B, T)`` incl. BOS. Greedy by default (``temperature=0``)."""
        if not self.has_caption:
            raise RuntimeError("model has no caption head (caption_spec=None).")
        memory, _ = self.caption_memory(batch, encoder_set)
        return self.caption_head.generate(
            memory, max_new=max_new, temperature=temperature, top_p=top_p,
            decoder=self._caption_decoder())

    def _caption_decoder(self):
        """Decoder for caption targets: the shared ``self.decoder`` when
        ``model.caption.shared_decoder`` (run as the 4M block stack with
        ``model.decoder.fourm_context``); ``None`` selects the private stack."""
        if getattr(self, "decoder_fourm_context", False):
            return self._run_fourm_decoder
        return self.decoder if getattr(self, "caption_shared_decoder", False) else None

    def caption_logits(self, tokens_in, memory, memory_key_padding_mask=None):
        """Teacher-forcing caption logits ``(B, L, vocab)`` through the
        configured (private or shared) decoder."""
        return self.caption_head(tokens_in, memory,
                                 memory_key_padding_mask=memory_key_padding_mask,
                                 decoder=self._caption_decoder())

    def fmri_tokens_for_rois(self, roi_ids, sid=None):
        """Token indices belonging to the given ROI ids (numpy int64).

        ``sid`` selects the subject in multi-subject mode (required there);
        ignored for the single-subject path."""
        if self.multi_subject:
            return self._tokens_for_rois_subject(roi_ids, sid)
        toks = []
        for rid in roi_ids:
            toks.extend(self._roi_token_groups[int(rid)])
        return np.asarray(sorted(toks), dtype=np.int64)
