"""DINOv3-S final-layer patch features for LAION-fMRI and NSD. Adapted from the paper run snapshot."""

import os
import uuid
from pathlib import Path

import torch
from tqdm import tqdm

from fmri_enc.data.brain import setup_subject

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16,
           "float32": torch.float32}


def load_backbone(model_id, device, revision):
    """Load a DINOv3 backbone + image processor, frozen and in eval mode."""
    from transformers import AutoImageProcessor, AutoModel

    print(f"  loading backbone {model_id} ...")
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


@torch.no_grad()
def encode_images(model, processor, images, image_size, dtype, device):
    """Patch tokens + CLS token for a list of PIL images.

    Returns ``(patch_tokens (B,P,D) f16, cls (B,D) f16, n_patches,
    n_special, patch_size)``.
    """
    inputs = processor(images=images, return_tensors="pt",
                       size={"height": image_size, "width": image_size})
    pixel_values = inputs["pixel_values"].to(device)

    autocast = torch.autocast(device_type=device.type, dtype=_DTYPES[dtype],
                              enabled=device.type == "cuda")
    with autocast:
        hidden = model(pixel_values=pixel_values).last_hidden_state.float()

    # Split CLS + register/storage tokens off the front. The patch count
    # is geometry, so derive the special-token count rather than guessing.
    patch_size = getattr(model.config, "patch_size", image_size // 14)
    n_patches = (image_size // patch_size) ** 2
    n_special = hidden.shape[1] - n_patches
    if n_special < 1:
        raise RuntimeError(
            f"unexpected token count L={hidden.shape[1]}, "
            f"expected >= {n_patches + 1} (n_patches + CLS)")

    cls = hidden[:, 0]
    patches = hidden[:, n_special:]
    return (patches.to(torch.float16).cpu().numpy(),
            cls.to(torch.float16).cpu().numpy(),
            n_patches, n_special, patch_size)


def subject_image_names(cfg):
    """Distinct stimulus filenames across the configured subject(s).

    Uses the union over ``cfg.data.subjects`` when that list is present
    (so one shared patch-token cache covers every subject's stimuli --
    per-subject pools have disjoint unique images), else the single
    ``cfg.subject``. All sessions of each subject are scanned."""
    subjects = cfg.get("data", {}).get("subjects") or [cfg.subject]
    names = set()
    from fmri_enc.data.vif_release import subject_folder
    for s in subjects:
        folder = subject_folder(cfg.data.data_dir, s)
        if folder is not None:
            import csv
            with (folder / "trials.csv").open(newline="") as handle:
                names.update(row["label"] for row in csv.DictReader(handle))
            continue
        sub = setup_subject(cfg.data.data_dir, s)
        for ses in sub.get_sessions():
            names.update(sub.get_trial_info(session=ses)["label"].astype(str))
    return sorted(names)


def precompute_features(cfg, overwrite=False):
    """Run the frozen backbone over the subject's images -> HDF5 cache.

    Output layout (mirrors the shipped DINOv2 embedding file)::

        patch_tokens : (N, P, D) float16
        cls_token    : (N, D)    float16
        image_ids    : (N,)      str

    with model / geometry metadata stored as file attrs.
    """
    out_path = Path(cfg.data.cache_path).expanduser()
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Feature cache already exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.incomplete.{os.getpid()}.{uuid.uuid4().hex}")

    import h5py

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[precompute] device={device}")

    who = (", ".join(cfg.data.subjects) if cfg.get("data", {}).get("subjects")
           else cfg.subject)
    if cfg.data.get("dataset", "laion_fmri") == "nsd":
        # MindEye2 NSD release: its 224 px images, labelled nsd{73k index}.
        from fmri_enc.data.nsd import stimulus_images
        names, get_image = stimulus_images(cfg)
        print(f"[precompute] {len(names)} distinct NSD images for {who}")
    else:
        names = subject_image_names(cfg)
        print(f"[precompute] {len(names)} distinct stimulus images for {who}")

        from laion_fmri import load_stimuli
        stim = load_stimuli(cfg.data.data_dir)
        missing = [n for n in names if n not in stim.images]
        if missing:
            print(f"  [warn] {len(missing)} image(s) absent from the stimuli "
                  f"HDF5; skipping (e.g. {missing[:3]})")
            absent = set(missing)
            names = [n for n in names if n not in absent]

        def get_image(name):
            return stim.images.get(name).convert("RGB")

    model, processor = load_backbone(cfg.backbone.model_id, device, cfg.backbone.revision)
    bs = cfg.backbone.batch_size

    f = None  # opened lazily once the first batch fixes (P, D)
    try:
        cursor = 0
        for start in tqdm(range(0, len(names), bs), desc="encoding"):
            batch = names[start:start + bs]
            images = [get_image(n) for n in batch]
            patches, cls, n_patches, n_special, patch_size = encode_images(
                model, processor, images, cfg.backbone.image_size, cfg.backbone.dtype, device)

            if f is None:
                N, P, D = len(names), patches.shape[1], patches.shape[2]
                f = h5py.File(tmp_path, "x")
                f.create_dataset("patch_tokens", (N, P, D), dtype="float16")
                f.create_dataset("cls_token", (N, D), dtype="float16")
                f.create_dataset("image_ids", (N,),
                                 dtype=h5py.string_dtype())
                f.attrs.update(kind="dinov3", revision=cfg.backbone.revision, model_id=cfg.backbone.model_id,
                               image_size=cfg.backbone.image_size,
                               patch_size=int(patch_size),
                               num_patches=int(n_patches),
                               num_special_tokens=int(n_special),
                               embed_dim=int(D), subject=cfg.subject)
                print(f"  cache: {N} images, {P} patch tokens, dim {D}")

            n = len(batch)
            f["patch_tokens"][cursor:cursor + n] = patches
            f["cls_token"][cursor:cursor + n] = cls
            f["image_ids"][cursor:cursor + n] = batch
            cursor += n
        if f is None:
            raise RuntimeError("no stimulus images were encoded; cache not written.")
        f.close()
        f = None

        # The target is made visible only after a complete HDF5 close.  Avoid a
        # race with another writer unless replacement was explicitly requested.
        if overwrite:
            os.replace(tmp_path, out_path)
        else:
            # Publish the complete HDF5 atomically. A concurrent writer wins
            # the name only once; link(2) reports EEXIST for the other writer.
            os.link(tmp_path, out_path)
            tmp_path.unlink()
    except BaseException:
        if f is not None:
            f.close()
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"[precompute] done -> {out_path}")
