"""Train / val / test trial splits.

Test is the re:vision ``cfg.data.split`` partition. Validation is carved
from train *by image id* so an image's repeated presentations never
straddle the boundary -- the same leakage discipline the re:vision
split itself uses.
"""

from numbers import Integral

import numpy as np

from laion_fmri.splits import get_split_masks, get_train_test_ids

from fmri_enc.data.nsd import NSD_SHARED1000

# Custom (non-re:vision) split for the per-subject-pool multi-subject
# design: TRAIN on a subject's 4,712 unique images, TEST on the 1,121
# cross-subject shared images. Unique ∩ shared = ∅, so the shared test is
# fully held out. Selected by ``cfg.data.split == 'unique_train_shared_test'``.
UNIQUE_TRAIN_SHARED_TEST = "unique_train_shared_test"


def _unique_shared_masks(cfg, trials):
    """Train = ``cfg.subject``'s unique images (pool − shared); test = the
    1,121 shared images. Image-id sets come from the bundled pools
    (``pool=subject`` minus ``pool=shared``); OOD images fall in neither
    set and are dropped from both."""
    s_tr, s_te = get_train_test_ids("tau", pool="shared")
    shared = set(s_tr) | set(s_te)                       # 1,121 shared
    p_tr, p_te = get_train_test_ids("tau", pool=cfg.subject)
    unique = (set(p_tr) | set(p_te)) - shared            # 4,712 subject-unique
    labels = trials["label"].astype(str).to_numpy()
    train_mask = np.array([lab in unique for lab in labels], dtype=bool)
    test_mask = np.array([lab in shared for lab in labels], dtype=bool)
    return train_mask, test_mask


def train_test_masks(cfg, trials):
    """Boolean train / test masks for ``cfg.data.split``.

    ``unique_train_shared_test`` is the custom per-subject-pool split
    (train on the subject's unique images, test on the shared images);
    everything else is a bundled re:vision split via ``get_split_masks``.
    """
    if cfg.data.split == UNIQUE_TRAIN_SHARED_TEST:
        train_mask, test_mask = _unique_shared_masks(cfg, trials)
    elif cfg.data.split == NSD_SHARED1000:
        # MindEye2 NSD split: TRAIN = wds/train, TEST = wds/new_test (shared1000).
        split = trials["nsd_split"].to_numpy()
        train_mask, test_mask = split == "train", split == "test"
    else:
        train_mask, test_mask = get_split_masks(
            trials, cfg.data.split, pool=cfg.data.pool)
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise SystemExit(
            f"split {cfg.data.split}: empty train/test "
            f"({int(train_mask.sum())}/{int(test_mask.sum())})")
    return train_mask, test_mask



def laion_ood_table_mask(cfg, trials, split, train_mask, validation_mask, test_mask):
    """Select the sealed OOD block or its four-repeat TEST reference for inference."""
    if cfg.data.split != UNIQUE_TRAIN_SHARED_TEST or split not in ("ood", "test_4rep"):
        raise ValueError("The OOD benchmark requires LAION-fMRI's unique_train_shared_test split")
    labels = trials["label"].astype(str).to_numpy()
    if split == "ood":
        _, ids = get_train_test_ids("ood", pool="shared")
        selected = np.isin(labels, list(ids))
        if np.any(selected & test_mask):
            raise ValueError("OOD images overlap TEST")
        expected = 371
    else:
        selected = test_mask & np.char.startswith(labels.astype(str), "shared_4rep_")
        expected = 240
    images, counts = np.unique(labels[selected], return_counts=True)
    expected_counts = np.full(expected, 4)
    if split == "ood" and cfg.subject == "sub-03":
        expected_counts[0] = 3
    if len(images) != expected or not np.array_equal(np.sort(counts), expected_counts):
        raise ValueError(f"{cfg.subject} {split}: image or repeat counts differ from the paper")
    if np.any(selected & (train_mask | validation_mask)):
        raise ValueError(f"{split} contains training or validation images")
    return selected


def resolve_split_seed(cfg):
    """Separate the image split from training randomness, preserving old configs."""
    # Do not use ``dict.get(key, cfg.training.seed)`` here: Python evaluates
    # the fallback eagerly, so a fully explicit split seed would still require
    # an otherwise unrelated training seed.
    seed = cfg.data.split_seed if "split_seed" in cfg.data else cfg.training.seed
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("data.split_seed (or training.seed fallback) must be a nonnegative integer")
    return int(seed)


def make_splits(cfg, trials):
    """Train / val / test boolean masks.

    Val is a ``cfg.data.val_frac`` fraction of the train *images*
    (seeded by ``cfg.data.split_seed``, falling back to ``cfg.training.seed``),
    removed from the train mask. Set an explicit split seed when comparing
    independent training seeds on the same images.

    Special case: ``cfg.data.val_frac <= 0`` returns an empty val mask
    and keeps the full train pool intact -- use this when you want the
    encoding heads to consume all train trials (matching the ridge
    baselines, which don't carve out a val set). The trainer then has
    to skip val-based early stopping and just run the configured
    number of epochs.
    """
    train_mask, test_mask = train_test_masks(cfg, trials)

    if cfg.data.val_frac <= 0:
        return train_mask, np.zeros_like(train_mask), test_mask

    labels = trials["label"].astype(str).to_numpy()
    train_imgs = np.array(sorted(set(labels[train_mask])))
    rng = np.random.default_rng(resolve_split_seed(cfg))
    rng.shuffle(train_imgs)
    n_val = max(1, int(round(cfg.data.val_frac * len(train_imgs))))
    val_imgs = set(train_imgs[:n_val].tolist())

    in_val = np.array([lab in val_imgs for lab in labels])
    val_mask = train_mask & in_val
    train_mask = train_mask & ~in_val
    return train_mask, val_mask, test_mask
