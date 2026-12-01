"""Evaluate Noema on the 371-image ViF out-of-distribution set."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ood_report import compare_report, show_results, validate_reference


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reference" / "analyses"
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
CONDITIONS = ("image_only", "region_only", "region_image")


def official_scopes():
    from laion_fmri.splits import get_train_test_ids, list_ood_types

    reference = json.loads((REFERENCE / "ood_categories.json").read_text())
    expected = {row["key"]: row["n_images"] for row in reference["categories"]}
    if set(list_ood_types()) != set(expected):
        raise ValueError("Official OOD types differ from the paper")
    result = {}
    for name, count in [("all", 371), *expected.items()]:
        options = {} if name == "all" else {"ood_types": [name]}
        _, ids = get_train_test_ids("ood", pool="shared", **options)
        ids = sorted(map(str, ids))
        if len(ids) != len(set(ids)) or len(ids) != count:
            raise ValueError(f"{name}: unexpected official image count")
        result[name] = ids
    if sorted(i for name in expected for i in result[name]) != result["all"]:
        raise ValueError("Official categories must partition the 371-image gallery")
    return result


def registries(scopes, bindings):
    # Pooled draws use their own seed-0 stream. All nine categories share a
    # second seed-0 stream consumed in the paper's fixed order.
    import numpy as np
    from ood_draws import DrawRegistry, ids_sha256

    category_rng = np.random.default_rng(0)
    runs = {}
    for name, ids in scopes.items():
        rng = np.random.default_rng(0) if name == "all" else category_rng
        registry = DrawRegistry.sample(ids, rng)
        ref = bindings["registries"][name]
        if (ids_sha256(registry.image_ids), registry.indices_sha256) != (ref["image_ids_sha256"], ref["indices_sha256"]):
            raise ValueError(f"{name}: OOD membership or bootstrap indices differ from the paper")
        runs[name] = registry
    return runs


def predict(model, batch, subject_index, target_voxels):
    """Run the full encoding query and the two V1-complement region queries."""
    import numpy as np
    import torch

    slot = model.fmri_embed.slots[subject_index]
    v1 = slot.token_roi == model.roi_names.index("V1")
    source_tokens = torch.where(v1)[0]
    hidden_tokens = torch.where(~v1)[0]
    hidden = torch.as_tensor(target_voxels, device=slot.pos.device)
    # The paper's enc_image scores use whole-modality decoding and select
    # the V1 complement only AFTER the decoder has seen every target query.
    full = model.predict(batch, ["dinov3"], ["fmri"])["preds"]["fmri"]
    values = {"image_only": full[:, hidden].float().cpu().numpy()}
    for condition in ("region_only", "region_image"):
        encoder = [("fmri", source_tokens)]
        if condition == "region_image":
            encoder.append(("dinov3", None))
        result = model.predict_plan(batch, {"enc": encoder, "dec": [("fmri", hidden_tokens)]})
        prediction, covered = model.fmri_head.scatter_tokens(result["preds"]["fmri"], result["fmri_tgt_idx"], slot)
        if not torch.equal(covered.sort().values, hidden):
            raise ValueError("Region decoder returned different voxel indices")
        values[condition] = prediction[:, hidden].float().cpu().numpy()
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("Non-finite prediction")
    return values


def forward(args, scopes, bindings):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from fmri_enc.config import load_config
    from fmri_enc.data.assemble import assemble_fourm_multi
    from fmri_enc.data.splits import make_splits
    from fmri_enc.datasets.fourm import ImageAvgFourMDataset
    from noema.inference import load_checkpoint
    from ood_draws import array_sha256, voxel_index_sha256

    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((ROOT / "checkpoints.json").read_text())["laion-fmri"]
    cfg = load_config(ROOT / manifest["config"])
    if manifest["source_sha256"] != bindings["checkpoint"]:
        raise ValueError("ViF OOD scoring requires the final epoch 300 EMA checkpoint")
    model, subjects = load_checkpoint("laion", release_dir=ROOT, device=args.device)
    index = subjects.index(args.subject)
    model.requires_grad_(False)
    cfg.subject = args.subject
    cfg.data.subjects = [args.subject]
    view = assemble_fourm_multi(cfg).views[args.subject]
    labels = view.trials.label.astype(str).to_numpy()
    selected = np.isin(labels, scopes["all"])
    train, val, test = make_splits(cfg, view.trials)
    if val.any() or np.any(selected & (train | test)):
        raise ValueError("Official OOD images overlap another split")
    data = ImageAvgFourMDataset(view, selected, subject_idx=index, sample_captions=False)
    ids = data.img_labels.astype(str)
    expected_counts = np.array([3] + [4] * 370) if args.subject == "sub-03" else np.full(371, 4)
    if ids.tolist() != scopes["all"] or not np.array_equal(np.sort(data.counts), expected_counts):
        raise ValueError("OOD IDs or available repeat counts differ from the paper")
    slot = model.fmri_embed.slots[index]
    layout = view.fmri_token_layout
    if not np.array_equal(slot.gather_tok.cpu().numpy().ravel(), layout.gather_idx):
        raise ValueError("Prepared and checkpoint voxel ordering differs")
    slot_names = np.asarray(model.roi_names)[slot.token_roi.cpu().numpy()]
    if not np.array_equal(slot_names, np.asarray(layout.roi_names)[layout.token_roi]):
        raise ValueError("Prepared and checkpoint ROI ordering differs")
    gather = slot.gather_tok.cpu().numpy()[slot_names != "V1"]
    target = np.sort(gather[gather >= 0])
    expected = bindings["subjects"][args.subject]
    if (array_sha256(data.avg_betas, "<f4") != expected["target_sha256"] or
            array_sha256(view.nc, "<f4") != expected["nc_sha256"] or
            voxel_index_sha256(target) != expected["held_sha256"]):
        raise ValueError("Repeat means, native target mask or noise ceilings differ from the paper")
    batch_size = args.batch_size or cfg.training.batch_size
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    predictions = {name: [] for name in CONDITIONS}
    for rows in loader:
        modalities = {"dinov3": {k: v.to(args.device) for k, v in rows["modalities"]["dinov3"].items()}}
        brain = rows["fmri"].to(args.device)
        # The held voxel values serve as scoring targets; hide them in every
        # model input to make their unavailability explicit.
        brain[:, target] = 0
        batch = {"subject_idx": index, "modalities": modalities, "fmri": brain}
        # The archived Accelerate runtime wrapped model.forward in CUDA bf16.
        with torch.inference_mode(), torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16,
                            enabled=torch.device(args.device).type == "cuda"):
            values = predict(model, batch, index, target)
        for name in predictions:
            predictions[name].append(values[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as handle:
        np.savez(handle, subject=args.subject, checkpoint=bindings["checkpoint"], image_ids=ids,
                 repeat_counts=data.counts, target_native_indices=target,
                 truth=data.avg_betas[:, target], nc=view.nc[target],
                 **{k: np.concatenate(v) for k, v in predictions.items()})
        handle.flush()
        os.link(handle.name, args.output)
    print(f"{args.subject}: wrote three predictions on {len(ids)} images to {args.output}")


def draw_scores(ids, truth, nc, predictions, scope, registry, voxel_chunk):
    from ood_draws import bootstrap_scores

    positions = {image: row for row, image in enumerate(ids)}
    rows = [positions[image] for image in registry.image_ids]
    actual = truth[rows]
    conditions = CONDITIONS if scope == "all" else CONDITIONS[1:]
    results = {name: bootstrap_scores(actual, predictions[name][rows], nc, registry, voxel_chunk)
               for name in conditions}
    results["gain"] = results["region_image"] - results["region_only"]
    return results


def summarize(draws):
    import numpy as np

    scores = {"raw": {}, "nc": {}}
    for name, values in draws.items():
        if not np.isfinite(values).all() or values.shape != (2, 2001):
            raise ValueError(f"{name}: every metric and participant bootstrap draw must be finite")
        for idx, units in enumerate(scores):
            scores[units][name] = {"point": float(values[idx, 0]),
                                   "ci95": np.quantile(values[idx, 1:], [.025, .975]).tolist()}
    return scores


def score(args, scopes, bindings):
    import numpy as np
    from ood_draws import voxel_index_sha256

    if args.output.exists():
        raise FileExistsError(args.output)
    runs = registries(scopes, bindings)
    draws = {scope: [] for scope in runs}
    participants = {scope: {} for scope in runs}
    for subject in SUBJECTS:
        with np.load(args.predictions / f"{subject}.npz", allow_pickle=False) as archive:
            ids = archive["image_ids"].astype(str).tolist()
            if (str(archive["subject"]) != subject or str(archive["checkpoint"]) != bindings["checkpoint"]
                    or ids != scopes["all"] or
                    voxel_index_sha256(archive["target_native_indices"]) != bindings["subjects"][subject]["held_sha256"]):
                raise ValueError(f"{subject}: unexpected checkpoint, image order or target space")
            truth, nc = archive["truth"], archive["nc"]
            predictions = {name: archive[name] for name in CONDITIONS}
        if truth.shape != (371, len(nc)) or any(v.shape != truth.shape for v in predictions.values()):
            raise ValueError(f"{subject}: incompatible prediction/target shapes")
        for scope, registry in runs.items():
            print(f"Scoring {subject} / {scope}", flush=True)
            values = draw_scores(ids, truth, nc, predictions, scope, registry, args.voxel_chunk)
            participants[scope][subject] = summarize(values)
            draws[scope].append(values)
    results = {}
    differences = {"point": 0., "ci95": 0.}
    paper = json.loads((REFERENCE / "ood_categories.json").read_text())
    paper_scores = {"all": paper["pooled"], **{r["key"]: r["metrics"] for r in paper["categories"]}}
    for scope, rows in draws.items():
        group = summarize({name: np.mean([r[name] for r in rows], axis=0) for name in rows[0]})
        for metric, conditions in group.items():
            for name, estimate in conditions.items():
                for key, value in estimate.items():
                    expected = paper_scores[scope][metric][name][key]
                    diff = float(np.max(np.abs(np.asarray(value) - expected)))
                    differences[key] = max(diff, differences[key])
        results[scope] = {"n_images": len(scopes[scope]), "metrics": group, "participants": participants[scope]}
    report = {"model": "Noema", "checkpoint_sha256": bindings["checkpoint"], "bootstrap_draws": 2000,
              "max_abs_difference_from_paper": differences, "scopes": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Wrote {args.output}. Largest differences from paper reference: {differences}")
    for category in paper["categories"]:
        category["metrics"] = results[category["key"]]["metrics"]
    show_results(results["all"]["metrics"], paper["categories"], args.plot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    reference = sub.add_parser("reference", help="Print measured Noema scores and paired 95% intervals")
    reference.add_argument("--plot", type=Path, help="Optional output figure, e.g. outputs/ood.pdf")
    compare = sub.add_parser("compare", help="Check a rerun against published group and participant values")
    compare.add_argument("report", type=Path, help="JSON file written by score")
    p = sub.add_parser("forward", help="Run the three queries for one participant on all 371 images")
    p.add_argument("--subject", choices=SUBJECTS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int, help="Default is the paper batch size of 64")
    p = sub.add_parser("score", help="Compute pooled and category bootstrap intervals for all five participants")
    p.add_argument("--predictions", type=Path, required=True, help="Directory containing sub-NN.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voxel-chunk", type=int, default=512)
    p.add_argument("--plot", type=Path, help="Optional output figure, e.g. outputs/ood.pdf")
    args = parser.parse_args()
    if getattr(args, "plot", None) and args.plot.exists():
        parser.error(f"Figure output already exists: {args.plot}")
    if args.command in ("reference", "compare"):
        paper = json.loads((REFERENCE / "ood_categories.json").read_text())
        validate_reference(paper["categories"], SUBJECTS)
        if args.command == "compare":
            checkpoint = json.loads((REFERENCE / "ood_bindings.json").read_text())["checkpoint"]
            try:
                compare_report(json.loads(args.report.read_text()), paper, SUBJECTS, checkpoint)
            except (KeyError, ValueError) as exc:
                parser.exit(1, f"Comparison failed: {exc}\n")
        else:
            show_results(paper["pooled"], paper["categories"], args.plot)
        return
    from ood_draws import ids_sha256

    bindings = json.loads((REFERENCE / "ood_bindings.json").read_text())
    scopes = official_scopes()
    if getattr(args, "batch_size", None) is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if ids_sha256(scopes["all"]) != bindings["registries"]["all"]["image_ids_sha256"]:
        raise ValueError("Official OOD gallery differs from the paper")
    if args.command == "forward":
        forward(args, scopes, bindings)
    else:
        score(args, scopes, bindings)


if __name__ == "__main__":
    main()
