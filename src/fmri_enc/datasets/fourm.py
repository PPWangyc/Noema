"""Trial-level Dataset for the 4M-style brain model.

Each item bundles:
* ``modalities`` -- image-modality patch/CLS tokens (as in
  :class:`MultimodalEncodingDataset`);
* ``fmri`` -- the trial's voxel response. Per-parcel slicing happens
  inside the model (it owns the parcel layout), so the dataset just
  hands over the full voxel vector to keep collation simple.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


# ── Caption modality helpers (shared by both datasets) ────────────────
# Captions ride a separate token cache (bundle.caption_*). At item time we
# pick ONE caption per trial -> (L,) int64 ids [BOS, w.., EOS, PAD...] under
# key "caption". The key is emitted iff the modality is enabled (a dataset-
# level flag), so every item in a loader agrees -> default collation stacks
# to (B, L) with no custom collate_fn. Missing rows fall back to all-PAD,
# which the AR head's CE simply ignores (ignore_index=pad).

def _init_captions(ds, bundle, sample):
    """Attach caption arrays + sampling policy to a dataset instance."""
    ds.caption_ids = getattr(bundle, "caption_ids", None)        # (N,C,L)
    ds.caption_valid = getattr(bundle, "caption_valid", None)    # (N,C) bool
    ds.caption_trial_row = getattr(bundle, "caption_trial_row", None)
    ds._cap_sample = bool(sample)
    spec = getattr(bundle, "caption_spec", None)
    ds._cap_pad = int(spec["pad_id"]) if spec else 0


def _caption_for(ds, t):
    """One caption for trial ``t`` -> (L,) int64, or ``None`` if captions
    are disabled (then the key is omitted for every item, so collation
    still agrees). Training samples a random valid slot; eval takes the
    first. A missing/empty row -> all-PAD (ignored by the CE loss)."""
    if ds.caption_ids is None:
        return None
    r = int(ds.caption_trial_row[t])
    L = ds.caption_ids.shape[2]
    if r < 0 or not ds.caption_valid[r].any():
        return torch.full((L,), ds._cap_pad, dtype=torch.long)
    vs = np.where(ds.caption_valid[r])[0]
    c = int(np.random.randint(len(vs))) if ds._cap_sample else 0
    return torch.from_numpy(ds.caption_ids[r, vs[c]].astype(np.int64))


class FourMDataset(Dataset):
    """One trial -> ``{modalities: {name: {tokens, cls}}, fmri}``.

    For multi-subject training pass ``subject_idx`` (this subject's index
    in ``MultiSubjectBundle.subjects``); each item then also carries
    ``subject_idx`` so the model can select the subject's fMRI token
    layout and add the learned subject embedding. Left ``None`` for the
    single-subject path (the key is omitted, model treats it as subject
    0 with no subject embedding)."""

    def __init__(self, bundle, trial_mask, subject_idx=None):
        self.modalities = bundle.modalities    # name -> ModalityFeatures
        self.betas = bundle.betas              # (n_trials, n_voxels) f32
        self.image_ids = bundle.trials["label"].astype(str).to_numpy()
        self.idx = np.where(trial_mask)[0]
        self.subject_idx = subject_idx
        _init_captions(self, bundle, sample=True)  # train: random caption

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = self.idx[i]
        mods = {}
        for name, mf in self.modalities.items():
            r = mf.trial_img_row[t]
            # Raw backbone tokens (no per-channel standardization) -> same
            # token space as the ridge decoder, for a fair comparison.
            tok = mf.patch_tokens[r].astype(np.float32)
            mods[name] = {
                "tokens": torch.from_numpy(tok),
                "cls": torch.from_numpy(mf.cls_tokens[r].astype(np.float32)),
            }
        item = {
            "modalities": mods,
            "fmri": torch.from_numpy(self.betas[t]),
            "image_id": str(self.image_ids[t]),
        }
        if self.subject_idx is not None:
            item["subject_idx"] = self.subject_idx
        cap = _caption_for(self, t)
        if cap is not None:
            item["caption"] = cap
        return item


class ImageAvgFourMDataset(Dataset):
    """Per-image-averaged test set for **input-side** averaging.

    For each unique stimulus among the selected trials, the fMRI betas are
    averaged across its repeats into one denoised voxel vector (the
    MindEye / MinD-Vis protocol). Image-modality tokens are constant
    across repeats, so a representative trial supplies them. One item per
    unique image -> forward once, no post-hoc prediction averaging.

    ``self.idx`` is the representative trial index per image (so the same
    per-image grouping/order as ``np.unique(labels)`` is reproducible).

    ``subject_idx`` works exactly as in :class:`FourMDataset` (multi-
    subject routing); ``None`` for the single-subject path."""

    def __init__(self, bundle, trial_mask, subject_idx=None, sample_captions=False):
        self.modalities = bundle.modalities
        self.subject_idx = subject_idx
        test_idx = np.where(trial_mask)[0]
        labels = bundle.trials["label"].astype(str).to_numpy()[test_idx]
        img_labels, inverse, counts = np.unique(
            labels, return_inverse=True, return_counts=True)
        self.img_labels = img_labels
        self.counts = counts
        n_img, V = len(img_labels), bundle.betas.shape[1]
        self.avg_betas = np.zeros((n_img, V), np.float32)
        self.rep_trial = np.zeros(n_img, np.int64)
        for g in range(n_img):
            grp = test_idx[inverse == g]
            self.avg_betas[g] = bundle.betas[grp].mean(0)
            self.rep_trial[g] = grp[0]            # tokens are image-constant
        self.idx = self.rep_trial                 # for downstream grouping
        # Training can use denoised image means while still sampling all human
        # references. Validation/test retain deterministic first-caption input.
        _init_captions(self, bundle, sample=sample_captions)

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, g):
        t = int(self.rep_trial[g])
        mods = {}
        for name, mf in self.modalities.items():
            r = mf.trial_img_row[t]
            tok = mf.patch_tokens[r].astype(np.float32)   # raw (no standardization)
            mods[name] = {
                "tokens": torch.from_numpy(tok),
                "cls": torch.from_numpy(mf.cls_tokens[r].astype(np.float32)),
            }
        item = {"modalities": mods,
                "fmri": torch.from_numpy(self.avg_betas[g]),
                "image_id": str(self.img_labels[g])}
        if self.subject_idx is not None:
            item["subject_idx"] = self.subject_idx
        cap = _caption_for(self, t)
        if cap is not None:
            item["caption"] = cap
        return item


class SubjectBatchSampler(Sampler):
    """Subject-homogeneous batches over a per-subject ``ConcatDataset``,
    optionally sharded for DistributedDataParallel.

    Multi-subject fMRI vectors have different lengths (each subject's own
    voxel count), so a batch may not mix subjects -- default collation
    would fail. Given the per-subject subset sizes (in ``ConcatDataset``
    order), this yields batches whose global indices all fall inside one
    subject's contiguous index range, then shuffles the *order* of those
    batches so subjects interleave across the epoch.

    ``drop_last=True`` (training) keeps every batch full and thus
    same-length; eval builds its own per-subject loaders and does not
    need this sampler. Reseed per epoch with :meth:`set_epoch` for a
    fresh shuffle (deterministic given ``seed + epoch``).

    **DDP (``num_replicas > 1``).** The model has per-subject parameters,
    so a rank only touches the current batch's subject; for gradient
    all-reduce to be consistent, every rank must process the *same*
    subject on the same optimizer step (else ranks mark different params
    ready and DDP deadlocks). Batches are therefore grouped into *rounds*
    of ``num_replicas`` full, mutually-disjoint batches from one subject,
    and rank ``rank`` yields the ``rank``-th batch of each round. Every
    rank yields the same number of batches (``len(self)``) so no rank
    stalls at an all-reduce. The ragged tail of each subject (fewer than
    ``num_replicas`` leftover batches) is dropped. ``num_replicas == 1``
    reduces exactly to the single-GPU sampler (bit-identical order).

    The sampler shards itself, so the DataLoader it feeds must **not** be
    passed through ``accelerator.prepare`` (that would re-shard it)."""

    def __init__(self, subset_sizes, batch_size, shuffle=True,
                 drop_last=False, seed=0, num_replicas=1, rank=0):
        self.sizes = [int(n) for n in subset_sizes]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])[:-1]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _make_rounds(self):
        """List of rounds -- identical on every rank. Each round is a list
        of ``num_replicas`` batches (index lists) all drawn from ONE
        subject and mutually disjoint. Deterministic given ``seed +
        epoch``. With ``num_replicas == 1`` every round holds one batch, so
        this is the flat shuffled batch list of the single-GPU sampler."""
        rng = np.random.default_rng(self.seed + self.epoch)
        rounds = []
        for off, n in zip(self.offsets, self.sizes):
            idx = np.arange(off, off + n)
            if self.shuffle:
                rng.shuffle(idx)
            batches = []
            for i in range(0, n, self.batch_size):
                b = idx[i:i + self.batch_size]
                if self.drop_last and len(b) < self.batch_size:
                    continue
                batches.append(b.tolist())
            # Group into rounds of num_replicas; drop the ragged tail so
            # every rank gets the same subject and the same step count.
            nfull = len(batches) // self.num_replicas
            for g in range(nfull):
                s = g * self.num_replicas
                rounds.append(batches[s:s + self.num_replicas])
        if self.shuffle:
            rounds = [rounds[i] for i in rng.permutation(len(rounds))]
        return rounds

    def __iter__(self):
        for rnd in self._make_rounds():
            yield rnd[self.rank]

    def __len__(self):
        # Per-rank batch count == number of rounds (identical on every rank).
        total = 0
        for n in self.sizes:
            nb = (n // self.batch_size if self.drop_last
                  else (n + self.batch_size - 1) // self.batch_size)
            total += nb // self.num_replicas
        return total
