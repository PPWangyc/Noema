"""Load raw frozen DINOv3 patch and CLS tokens from the image cache."""

from pathlib import Path

import h5py


def load_patch_token_cache(cache_path):
    """Read the precomputed DINOv3 patch-token cache.

    Returns ``(patch_tokens (N,P,D) f16, cls_tokens (N,D) f16,
    name_to_row dict, attrs dict)``.
    """
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(
            f"feature cache not found: {p}\n"
            "Prepare the frozen image features as described in docs/data.md.")
    with h5py.File(p, "r") as f:
        patch = f["patch_tokens"][:]
        cls = f["cls_token"][:]
        ids = [x.decode() if isinstance(x, bytes) else x
               for x in f["image_ids"][:]]
        attrs = dict(f.attrs)
    return patch, cls, {n: i for i, n in enumerate(ids)}, attrs
