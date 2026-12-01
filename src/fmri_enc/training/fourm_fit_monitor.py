"""Optional, RNG-isolated TRAIN/VALID brain-fit monitoring for pure joint runs."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fmri_enc.datasets.fourm import ImageAvgFourMDataset
from fmri_enc.training.exploratory_protocol import (
    exploratory_test_selection, exploratory_metadata,
)


def resolve_fit_monitor(cfg):
    options = cfg.training.get("fit_monitor")
    if options is None:
        return None
    if not isinstance(options, dict) or set(options) != {"every", "num_images", "seed"}:
        raise ValueError("training.fit_monitor requires exactly every, num_images and seed")
    for name, lower in (("every", 1), ("num_images", 2), ("seed", 0)):
        value = options[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < lower:
            raise ValueError(f"fit_monitor.{name} must be an integer >= {lower}")
    # The monitor scores a TRAIN subset on input-side image means (evaluation
    # averaging); the model itself may have been trained on single trials.
    if (not (fit_monitor_tasks(cfg))
            or not isinstance(cfg.training.get("average_repeats"), bool)
            or not (0 < float(cfg.data.val_frac) < 1
                    or exploratory_test_selection(cfg))):
        raise ValueError("fit_monitor requires image-averaged single_roi_nc_v1 five-task selection")
    if options["every"] % max(1, int(cfg.training.get("val_every", 1))):
        raise ValueError("fit_monitor.every must be a multiple of training.val_every")
    return dict(options)


def fit_monitor_tasks(cfg):
    """Brain tasks scored on a TRAIN subset during five-task selection."""
    training = cfg.training
    if (training.get("core5_protocol") == "single_roi_nc_v1"
            and training.get("val_metric") == "five_task"):
        return ("enc_image", "xreg", "xreg_image")
    return ()


def build_train_fit_specs(es_specs, options, batch_size):
    """Use a fixed image-ID subset of TRAIN; retain all repeats before averaging."""
    specs, ids_by_subject = [], {}
    for spec in es_specs:
        splits = spec["split_image_ids"]
        groups = {name: set(splits[name]) for name in ("train", "validation", "test")}
        if any(groups[a] & groups[b] for a, b in (
                ("train", "validation"), ("train", "test"), ("validation", "test"))):
            raise ValueError("fit_monitor image IDs overlap TRAIN/VALID/TEST")
        ids = np.asarray(sorted(groups["train"]))
        if options["num_images"] > len(ids):
            raise ValueError("fit_monitor.num_images exceeds available TRAIN images")
        view = spec["view"]
        rng = np.random.default_rng(np.random.SeedSequence([
            options["seed"], int(view.subject_idx), 0x464954]))
        chosen = sorted(rng.choice(ids, size=options["num_images"], replace=False).tolist())
        labels = view.trials["label"].astype(str).to_numpy()
        mask = np.isin(labels, chosen)
        dataset = ImageAvgFourMDataset(
            view, mask, subject_idx=view.subject_idx, sample_captions=False)
        if dataset.img_labels.tolist() != chosen:
            raise ValueError("fit_monitor TRAIN image IDs do not match assembled data")
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, generator=torch.Generator().manual_seed(options["seed"]))
        specs.append({**spec, "avg_loader": loader, "eval_idx": np.flatnonzero(mask)})
        ids_by_subject[spec["s"]] = chosen
    return specs, ids_by_subject


def _brain_scores(rows):
    result = {}
    for task in ("enc_image", "xreg", "xreg_image"):
        for row in rows.get(task, ()):
            subject, nc_score, raw_score = row[:3]
            result.setdefault(subject, {})[task] = {
                "mean_signed_r2": float(raw_score),
                "mean_nc_signed_r2": float(nc_score),
                **({"by_source_roi": row[3]} if len(row) > 3 else {}),
            }
    return result


def run_fit_monitor(accelerator, model, es_specs, cfg, epoch, validation_rows):
    """Diagnostic forward passes only; no optimization or checkpoint selection.

    Called after normal VALID scoring. The fixed TRAIN subset uses the same
    native masks, repeat means and signed-correlation scorers. TRAIN subset
    estimates describe fitting, not held-out performance or full-TRAIN scores.
    """
    options = resolve_fit_monitor(cfg)
    if options is None or epoch <= 0 or epoch % options["every"]:
        return None
    if accelerator.num_processes != 1:
        raise ValueError("fit_monitor currently supports one process only")
    from fmri_enc.training.fourm_trainer import (
        _multi_encoding_score, _multi_single_source_region_score,
    )

    train_specs, selected_ids = build_train_fit_specs(
        es_specs, options, cfg.training.batch_size)
    was_training = model.training
    devices = ([accelerator.device.index] if accelerator.device.type == "cuda" else [])
    try:
        # Extra diagnostics must not change the subsequent dropout RNG stream.
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            # The normal validation loaders are Accelerate-prepared by the
            # trainer. These newly constructed TRAIN loaders need the same
            # device transfer before either scorer forwards their batches.
            for spec in train_specs:
                spec["avg_loader"] = accelerator.prepare(spec["avg_loader"])
            tasks = fit_monitor_tasks(cfg)
            rows = {}
            if "enc_image" in tasks:
                encoding = _multi_encoding_score(
                    accelerator, model, train_specs, ["dinov3"], True)
                rows["enc_image"] = [(s, nc, raw) for s, raw, nc in encoding]
            for task in ("xreg", "xreg_image"):
                if task not in tasks:
                    continue
                rows[task] = _multi_single_source_region_score(
                    accelerator, model, train_specs,
                    conditioned=task == "xreg_image", return_by_source=True)
    finally:
        model.train(was_training)
    test_selection = exploratory_test_selection(cfg)
    heldout = "test" if test_selection else "validation"
    report = {
        "epoch": epoch, "weights": "raw", "diagnostic_only": True,
        "used_for_selection": False, "train_used_for_selection": False,
        "heldout_scores_used_for_selection": test_selection,
        "test_evaluated": test_selection,
        **exploratory_metadata(cfg),
        "metric_contract": "single_roi_nc_v1", "averaging": "input_side_per_image",
        "train_subset_seed": options["seed"], "train_image_ids": selected_ids,
        f"{heldout}_image_ids": {spec["s"]: spec["split_image_ids"][heldout]
                                 for spec in es_specs},
        "train_subset": _brain_scores(rows),
        heldout: _brain_scores(validation_rows),
    }
    with (Path(cfg.output.dir) / "brain_fit_diagnostics.jsonl").open("a") as stream:
        stream.write(json.dumps(report, allow_nan=False) + "\n")
    print(f"[fit_monitor] epoch={epoch} TRAIN subset={options['num_images']} images/subject; "
          f"matched {heldout.upper()} scores saved; TRAIN diagnostic never selects")
    return report
