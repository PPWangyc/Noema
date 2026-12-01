"""Caption tokenization + token cache for the 4M caption modality (v1).

The caption modality is the text/language path of the brain-4M: an
autoregressive head decodes a natural-language caption from the brain
(``fMRI -> caption``). Unlike the continuous image modalities (DINOv3 /
DA3 patch tokens), captions are **discrete, variable-length token
sequences**, so they ride a different cache + a cross-entropy head.

This module does the offline half (analogous to ``backbone.precompute_
features``): tokenize every stimulus image's captions once into a fixed
``(N, C_max, L)`` int grid and write an HDF5 cache. Training samples one
caption per image per step from the valid slots.

LAION-fMRI captions (``laion-fmri download-captions`` ->
``stimuli/task-images_desc-captions.csv``):

* every image has 3 human captions (5 for shared images),
* the 1,121 shared-test images additionally have 1 ``gpt-5.1`` AI caption.

Cache layout (HDF5 at ``cfg.data.modalities.caption.cache_path``)::

    caption_ids   : (N, C_max, L) int32   [BOS, w1..wn, EOS, PAD...]
    caption_valid : (N, C_max)   bool      which slots hold a real caption
    image_ids     : (N,)         str       join key (== trials['label'])

file attrs: ``tokenizer_name, vocab_size, max_len, seq_len, c_max,
bos_id, eos_id, pad_id, sources``.

The tokenizer is a pretrained subword tokenizer (WordPiece, the 4M-21
family) used **for its vocab mapping only** -- no pretrained LM weights
are loaded; the brain-4M's token embedding + AR head train from scratch.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# Cached + offline-safe in the `fv` env; WordPiece (BERT-family), vocab
# 30,527. Override with cfg.data.modalities.caption.tokenizer_name.
_DEFAULT_TOKENIZER = "sentence-transformers/all-mpnet-base-v2"
_DEFAULT_MAX_LEN = 32          # content tokens; seq = +2 for BOS/EOS
_CAPTIONS_CSV = "stimuli/task-images_desc-captions.csv"


def caption_cfg(cfg):
    """The ``caption`` entry of ``cfg.data.modalities`` (raises if absent)."""
    mods = getattr(cfg.data, "modalities", None) or {}
    if "caption" not in mods:
        raise ValueError(
            "cfg.data.modalities.caption is required for the caption "
            "precompute (needs at least `cache_path`).")
    return mods["caption"]


def build_tokenizer(name=_DEFAULT_TOKENIZER):
    """Load the subword tokenizer + its (bos, eos, pad) ids for AR text.

    Uses ``cls``/``sep``/``pad`` as BOS/EOS/PAD when explicit bos/eos are
    absent (BERT/MPNet-style WordPiece vocab). Returns
    ``(tokenizer, dict(bos, eos, pad, vocab_size))``.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    if bos is None or eos is None:
        raise ValueError(
            f"tokenizer {name!r} has no usable BOS/EOS (bos={bos}, eos={eos}); "
            "pick a WordPiece/BPE tokenizer with cls/sep or bos/eos.")
    specials = {"bos": int(bos), "eos": int(eos), "pad": int(pad),
                "vocab_size": int(tok.vocab_size)}
    return tok, specials


def _captions_by_image(data_dir, sources):
    """``{image_name -> [caption, ...]}`` ordered AI-first then human rank.

    ``sources`` filters by the ``source`` column (e.g. ``["human"]`` to
    drop AI captions); ``None`` keeps all.
    """
    csv_path = Path(data_dir) / _CAPTIONS_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `laion-fmri download-captions` "
            "(public, no DUA) first.")
    df = pd.read_csv(csv_path)
    if sources is not None:
        df = df[df["source"].isin(list(sources))]
    df = df.sort_values(["image_name", "caption_idx"])
    return {name: g["caption"].astype(str).tolist()
            for name, g in df.groupby("image_name")}


def _encode_one(tok, text, specials, max_len, seq_len):
    """``text -> [BOS, w1..wn(<=max_len), EOS, PAD...]`` length ``seq_len``."""
    ids = tok.encode(text, add_special_tokens=False)[:max_len]
    seq = [specials["bos"], *ids, specials["eos"]]
    seq += [specials["pad"]] * (seq_len - len(seq))
    return seq


def precompute_captions(cfg, overwrite=False):
    """Tokenize all subject-image captions -> ``(N, C_max, L)`` HDF5 cache.

    Reads knobs from ``cfg.data.modalities.caption``: ``cache_path`` (out),
    ``tokenizer_name`` (default MPNet WordPiece), ``max_len`` (content
    tokens, default 32), ``sources`` (default both human + AI). Image set
    is the union over ``cfg.data.subjects`` (== the patch-token caches).
    """
    from fmri_enc.backbone import subject_image_names

    ccfg = caption_cfg(cfg)
    out_path = Path(ccfg["cache_path"]).expanduser()
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Caption cache already exists: {out_path}")
    tok_name = ccfg.get("tokenizer_name", _DEFAULT_TOKENIZER)
    max_len = int(ccfg.get("max_len", _DEFAULT_MAX_LEN))
    seq_len = max_len + 2                      # BOS + content + EOS
    sources = ccfg.get("sources", None)        # None -> human + ai

    nsd = cfg.data.get("dataset", "laion_fmri") == "nsd"
    if nsd:
        # NSD: human COCO captions only (MindEye2 release images, nsd labels).
        if sources is not None and list(sources) != ["human"]:
            raise ValueError("NSD captions are human COCO captions; sources must be [human]")
        from fmri_enc.data.nsd import coco_captions, image_names
        names = image_names(cfg)
        sources = ["human"]
    else:
        names = subject_image_names(cfg)
    print(f"[caption-precompute] {len(names)} distinct stimulus images")
    tok, specials = build_tokenizer(tok_name)
    print(f"[caption-precompute] tokenizer={tok_name} vocab={specials['vocab_size']} "
          f"bos={specials['bos']} eos={specials['eos']} pad={specials['pad']} "
          f"max_len={max_len} seq_len={seq_len} sources={sources or 'human+ai'}")

    by_image = (coco_captions(cfg.data.nsd_root) if nsd
                else _captions_by_image(cfg.data.data_dir, sources))
    have = [n for n in names if by_image.get(n)]
    missing = len(names) - len(have)
    if missing:
        print(f"  [warn] {missing} image(s) have no caption row; cached as "
              "all-invalid (no caption slot).")
    c_max = max((len(by_image[n]) for n in have), default=0)
    if c_max == 0:
        raise RuntimeError("no captions found for any subject image.")
    print(f"  C_max = {c_max} captions/image")

    N = len(names)
    ids = np.full((N, c_max, seq_len), specials["pad"], dtype=np.int32)
    valid = np.zeros((N, c_max), dtype=bool)
    n_caps = 0
    for i, name in enumerate(names):
        caps = by_image.get(name, [])
        for c, text in enumerate(caps):
            ids[i, c] = _encode_one(tok, text, specials, max_len, seq_len)
            valid[i, c] = True
            n_caps += 1
    print(f"  tokenized {n_caps} captions for {int(valid.any(1).sum())}/{N} images")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.incomplete.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with h5py.File(tmp_path, "x") as f:
            f.create_dataset("caption_ids", data=ids)
            f.create_dataset("caption_valid", data=valid)
            ds = f.create_dataset(
                "image_ids", (N,), dtype=h5py.string_dtype())
            ds[:] = names                          # list[str]; numpy <U fails
            f.attrs.update(tokenizer_name=tok_name,
                           vocab_size=specials["vocab_size"],
                           max_len=max_len, seq_len=seq_len, c_max=int(c_max),
                           bos_id=specials["bos"], eos_id=specials["eos"],
                           pad_id=specials["pad"],
                           sources=(",".join(sources) if sources
                                    else "human,ai"))
        if overwrite:
            os.replace(tmp_path, out_path)
        else:
            # Publish the complete HDF5 atomically. A concurrent writer wins
            # the name only once; link(2) reports EEXIST for the other writer.
            os.link(tmp_path, out_path)
            tmp_path.unlink()
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    print(f"[caption-precompute] wrote {out_path}  "
          f"caption_ids {ids.shape} int32, valid {valid.shape}")
    return str(out_path)


def load_caption_cache(cache_path):
    """Read a caption cache -> ``(ids (N,C,L) int64, valid (N,C) bool,
    name_to_row dict, attrs dict)``."""
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(
            f"caption cache {p} not found; run src/precompute_captions.py.")
    with h5py.File(p, "r") as f:
        ids = f["caption_ids"][:].astype(np.int64)
        valid = f["caption_valid"][:].astype(bool)
        raw = f["image_ids"][:]
        attrs = dict(f.attrs)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in raw]
    name_to_row = {n: i for i, n in enumerate(names)}
    return ids, valid, name_to_row, attrs
