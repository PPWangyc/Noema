"""Retrieval-only MindEye2 architecture for frozen image-token targets.

This is a narrow PyTorch port of the retrieval path released with MindEye2.
It intentionally excludes the diffusion prior, SDXL/unCLIP stack and blurry
reconstruction branch.  The original implementation is MIT licensed and is
pinned here for provenance:

https://github.com/MedARC-AI/MindEyeV2/tree/c1847188200e075b960ad6b87333e51ea17be1b1

The native model predicts 256 x 1664 OpenCLIP ViT-bigG/14 tokens.  This
repository keeps that interface distinct from its 196 x 384 raw DINOv3
adaptation so their checkpoint identities cannot be confused.  Neither target
requires OpenCLIP or diffusion dependencies at training time.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


MINDEYE2_UPSTREAM_COMMIT = "c1847188200e075b960ad6b87333e51ea17be1b1"
MINDEYE2_ARCHITECTURE = "mindeye2_retrieval_dinov3_v1"
MINDEYE2_NATIVE_OPENCLIP_ARCHITECTURE = (
    "mindeye2_retrieval_openclip_bigg_native_v1"
)


class _MixerMLP(nn.Sequential):
    """The two-linear GELU/dropout MLP used by upstream ``BrainNetwork``."""

    def __init__(self, width: int, dropout: float):
        super().__init__(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )


class MindEye2Backbone(nn.Module):
    """Residual MLP-Mixer backbone and token-wise retrieval projector.

    Parameters
    ----------
    hidden_dim:
        Width of the shared-subject latent.  The paper model uses 4096; the
        authors also publish and recommend a lower-resource 1024-wide variant.
    target_shape:
        ``(num_patches, embed_dim)`` of the image-token target.  It is
        ``(196, 384)`` for this repository's DINOv3-small cache and
        ``(256, 1664)`` for native MindEye2 OpenCLIP bigG.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        target_shape: tuple[int, int] = (196, 384),
        n_blocks: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        n_blocks = int(n_blocks)
        num_patches, embed_dim = (int(value) for value in target_shape)
        if hidden_dim <= 0 or n_blocks <= 0 or num_patches <= 0 or embed_dim <= 0:
            raise ValueError("MindEye2 dimensions and n_blocks must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("MindEye2 dropout must lie in [0, 1)")

        self.hidden_dim = hidden_dim
        self.target_shape = (num_patches, embed_dim)
        self.n_blocks = n_blocks
        self.dropout = float(dropout)

        # Upstream uses sequence length one after each subject-specific linear.
        # Keeping both mixer axes, including the degenerate length-one channel
        # mixer, preserves its checkpoint/parameter layout exactly.
        self.mixer_blocks1 = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden_dim),
                          _MixerMLP(hidden_dim, self.dropout))
            for _ in range(n_blocks)
        ])
        self.mixer_blocks2 = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(1), _MixerMLP(1, self.dropout))
            for _ in range(n_blocks)
        ])
        self.backbone_linear = nn.Linear(hidden_dim, num_patches * embed_dim)
        self.retrieval_projector = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, shared_latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pre-projector backbone tokens and retrieval tokens.

        ``shared_latent`` may be ``(B, H)`` or the upstream-compatible
        ``(B, 1, H)``.  Outputs both have shape ``(B, P, D)``.
        """
        if shared_latent.ndim == 2:
            shared_latent = shared_latent.unsqueeze(1)
        if shared_latent.ndim != 3 or shared_latent.shape[1:] != (1, self.hidden_dim):
            raise ValueError(
                "shared_latent must have shape (batch, hidden_dim) or "
                f"(batch, 1, hidden_dim); got {tuple(shared_latent.shape)}")

        x = shared_latent
        residual1 = x
        residual2 = x.permute(0, 2, 1)
        for block1, block2 in zip(self.mixer_blocks1, self.mixer_blocks2):
            x = block1(x) + residual1
            residual1 = x
            x = x.permute(0, 2, 1)
            x = block2(x) + residual2
            residual2 = x
            x = x.permute(0, 2, 1)

        num_patches, embed_dim = self.target_shape
        backbone = self.backbone_linear(x.reshape(x.shape[0], -1))
        backbone = backbone.reshape(x.shape[0], num_patches, embed_dim)
        retrieval = self.retrieval_projector(backbone)
        return backbone, retrieval


class MindEye2Retrieval(nn.Module):
    """Subject-specific linear alignments followed by one shared backbone."""

    def __init__(
        self,
        voxel_widths: Sequence[int],
        hidden_dim: int = 1024,
        target_shape: tuple[int, int] = (196, 384),
        n_blocks: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in voxel_widths)
        if not widths or any(width <= 0 for width in widths):
            raise ValueError("voxel_widths must contain positive integers")
        self.voxel_widths = widths
        self.hidden_dim = int(hidden_dim)
        self.target_shape = tuple(int(value) for value in target_shape)
        self.subject_alignments = nn.ModuleList([
            nn.Linear(width, self.hidden_dim) for width in widths
        ])
        self.backbone = MindEye2Backbone(
            hidden_dim=self.hidden_dim,
            target_shape=self.target_shape,
            n_blocks=n_blocks,
            dropout=dropout,
        )

    def align_subject(self, brain: torch.Tensor, subject_idx: int) -> torch.Tensor:
        if isinstance(subject_idx, bool) or not isinstance(subject_idx, int):
            raise TypeError("subject_idx must be an integer")
        if not 0 <= subject_idx < len(self.subject_alignments):
            raise IndexError(f"subject_idx {subject_idx} is out of range")
        expected = self.voxel_widths[subject_idx]
        if brain.ndim != 2 or brain.shape[1] != expected:
            raise ValueError(
                f"subject {subject_idx} brain input must be (batch, {expected}); "
                f"got {tuple(brain.shape)}")
        return self.subject_alignments[subject_idx](brain).unsqueeze(1)

    def forward(
        self, brain: torch.Tensor, subject_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.backbone(self.align_subject(brain, subject_idx))


def mindeye2_parameter_count(
    voxel_widths: Sequence[int],
    *,
    hidden_dim: int,
    target_shape: tuple[int, int],
    n_blocks: int = 4,
) -> int:
    """Analytic count for the released retrieval architecture.

    This avoids constructing multi-hundred-million-parameter models in unit
    tests.  For the upstream low-resource single-subject fixture
    ``V=15724, H=1024, target=(256,1664)``, the result is exactly 469,462,680,
    matching the saved output in the official training notebook.
    """
    widths = tuple(int(width) for width in voxel_widths)
    hidden_dim = int(hidden_dim)
    n_blocks = int(n_blocks)
    num_patches, embed_dim = (int(value) for value in target_shape)
    if (not widths or any(width <= 0 for width in widths) or hidden_dim <= 0
            or n_blocks <= 0 or num_patches <= 0 or embed_dim <= 0):
        raise ValueError("all parameter-count dimensions must be positive")

    # Subject Linear(V,H), including bias.
    alignment = sum(width * hidden_dim + hidden_dim for width in widths)
    # Per block: LN(H), two Linear(H,H); LN(1), two Linear(1,1).
    mixer_h = n_blocks * (2 * hidden_dim + 2 * (hidden_dim ** 2 + hidden_dim))
    mixer_one = n_blocks * (2 + 2 * (1 + 1))
    flat_out = num_patches * embed_dim
    output = hidden_dim * flat_out + flat_out
    # Three LayerNorm(D) and three Linear(D,D).
    projector = 3 * (2 * embed_dim) + 3 * (embed_dim ** 2 + embed_dim)
    return alignment + mixer_h + mixer_one + output + projector
