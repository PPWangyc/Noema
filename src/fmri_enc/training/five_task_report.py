"""One-checkpoint five-task scorecards and paired image-level comparisons.

Selection scores rank checkpoints; they do not establish that any task beats
its matched baseline. All subject aggregation gives each subject equal weight.
"""

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from fmri_enc.training.metrics import pearson_per_column, signed_r2


FIVE_TASKS = ("enc_image", "dec_image", "dec_caption", "xreg", "xreg_image")
PRIMARY_METRICS = dict(zip(FIVE_TASKS, (
    "mean_signed_r2", "top1", "CIDEr", "mean_signed_r2", "mean_signed_r2")))
CORE5_SINGLE_ROI_NC_PROTOCOL = "single_roi_nc_v1"
CORE5_SINGLE_ROI_NC_PRIMARY_METRICS = dict(zip(FIVE_TASKS, (
    "mean_nc_signed_r2", "top1", "CIDEr", "mean_nc_signed_r2",
    "mean_nc_signed_r2")))
METRIC_CONTRACT_VERSION = "five_core_tasks_v1"
MODEL_NATIVE_RETRIEVAL_METRIC_CONTRACT_VERSION = "five_core_tasks_v2"
SINGLE_ROI_NC_METRIC_CONTRACT_VERSION = "five_core_tasks_v3_single_roi_nc"
DEFAULT_SELECTION_SCALES = {task: 10.0 if task == "dec_caption" else 1.0
                            for task in FIVE_TASKS}


def _primary_metrics(protocol):
    """Resolve the declared contract while retaining old artifact semantics."""
    if protocol.get("core5_protocol") == CORE5_SINGLE_ROI_NC_PROTOCOL:
        return CORE5_SINGLE_ROI_NC_PRIMARY_METRICS
    return PRIMARY_METRICS


def _json_value(value):
    """Keep unavailable supporting scores as JSON null, never NaN/Infinity."""
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value) if isinstance(value, Path) else value


def _image_ids(values, context):
    ids = list(values)
    if not ids or any(not isinstance(v, str) or not v for v in ids):
        raise ValueError(f"{context}: image_ids must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{context}: duplicate image_ids")
    return ids


def _checkpoint_identity(checkpoint):
    weights = checkpoint.get("weights")
    if isinstance(checkpoint.get("ema"), bool):
        flagged_weights = "ema" if checkpoint["ema"] else "raw"
        weights = flagged_weights if weights is None else weights
        if weights != flagged_weights:
            weights = None
    epoch = checkpoint.get("epoch")
    if not isinstance(epoch, (int, np.integer)) or isinstance(epoch, bool) or epoch < 0:
        epoch = None
    return str(checkpoint.get("path") or ""), epoch, weights


def _metric_contract(protocol):
    """Return the legacy contract or its explicit model-native retrieval extension.

    Existing ridge/4M artifacts intentionally retain v1.  An external pixel
    generator can opt into v2 by declaring ``dec_image_retrieval_contract`` in
    its protocol; the declaration, rather than a hard-coded DINO feature space,
    then defines the query/gallery representation.  The observable primary is
    still forward Top-1 on one fixed gallery.
    """

    retrieval = protocol.get("dec_image_retrieval_contract")
    if retrieval is not None and not isinstance(retrieval, Mapping):
        raise ValueError("protocol.dec_image_retrieval_contract must be a mapping")
    primary_metrics = _primary_metrics(protocol)
    core5_protocol = protocol.get("core5_protocol")
    contract = {
        "version": (SINGLE_ROI_NC_METRIC_CONTRACT_VERSION
                    if core5_protocol == CORE5_SINGLE_ROI_NC_PROTOCOL else
                    MODEL_NATIVE_RETRIEVAL_METRIC_CONTRACT_VERSION
                    if retrieval is not None else METRIC_CONTRACT_VERSION),
        "primary_metrics": primary_metrics,
        "subject_aggregation": "equal_weight_mean",
        "signed_r2": "sign(Pearson_r) * Pearson_r**2",
        "caption_scorer": "CIDEr-D, n=4, sigma=6, scale=10",
        "image_retrieval": (
            "forward fixed-gallery cosine Top-1; query/gallery representation "
            "declared in protocol.dec_image_retrieval_contract"
            if retrieval is not None else
            "forward fixed-gallery cosine, flattened raw patches"
        ),
    }
    if retrieval is not None:
        contract["dec_image_retrieval_contract"] = retrieval
    if core5_protocol == CORE5_SINGLE_ROI_NC_PROTOCOL:
        contract.update({
            "brain_primary": "mean per-voxel signed R2 / max(noise ceiling, 0.01)",
            "region_query": "one source ROI -> all other ROIs",
            "region_source_aggregation": "unweighted mean over present source ROIs",
            "region_target_aggregation": "unweighted mean over held-out voxels",
        })
    return contract


def _task_classification(protocol, normalized, expected_subjects):
    """Classify optional task roles without turning probes into native coverage."""

    roles = protocol.get("task_roles")
    if roles is None:
        return None
    if not isinstance(roles, Mapping) or set(roles) != set(FIVE_TASKS):
        raise ValueError("protocol.task_roles must contain exactly the five core tasks")
    required = {
        "paper_native_direction", "evaluation_role", "counts_as_native", "trained_for_task"
    }
    normalized_roles = {}
    for task in FIVE_TASKS:
        role = roles[task]
        if not isinstance(role, Mapping) or not required.issubset(role):
            raise ValueError(f"protocol.task_roles.{task} is missing required role fields")
        for key in ("paper_native_direction", "counts_as_native", "trained_for_task"):
            if not isinstance(role[key], bool):
                raise ValueError(f"protocol.task_roles.{task}.{key} must be boolean")
        if not isinstance(role["evaluation_role"], str) or not role["evaluation_role"]:
            raise ValueError(f"protocol.task_roles.{task}.evaluation_role must be nonempty")
        if role["counts_as_native"] and not role["paper_native_direction"]:
            raise ValueError(f"protocol.task_roles.{task} cannot count unsupported work as native")
        if role["evaluation_role"] == "inference_time_zero_shot_probe" and (
            role["paper_native_direction"]
            or role["counts_as_native"]
            or role["trained_for_task"]
        ):
            raise ValueError(
                f"protocol.task_roles.{task}: a zero-shot probe must be unsupported, "
                "untrained, and non-native"
            )
        normalized_roles[task] = dict(role)
    available = [
        task for task in FIVE_TASKS
        if all(
            task in normalized.get(subject, {})
            and normalized[subject][task].get("primary") is not None
            for subject in expected_subjects
        )
    ]
    return {
        "task_roles": normalized_roles,
        "evaluated_tasks": available,
        "native_evaluated_tasks": [
            task for task in available if normalized_roles[task]["counts_as_native"]
        ],
        "zero_shot_probe_tasks": [
            task for task in available
            if normalized_roles[task]["evaluation_role"] == "inference_time_zero_shot_probe"
        ],
        "native_five_task_complete": all(
            task in available and normalized_roles[task]["counts_as_native"]
            for task in FIVE_TASKS
        ),
        "probe_results_count_as_native": False,
    }


def build_five_task_report(per_subject, *, checkpoint, protocol,
                          expected_subjects=None, require_complete=False):
    """Build a JSON-ready report; task entries inherit the shared checkpoint.

    Every task entry supplies ``primary``, ``metrics``, and unique ``image_ids``.
    Optional ``primary_name`` must match the protocol's primary metrics; optional
    ``checkpoint`` must identify the same weights as the report. Missing tasks
    remain visible. ``complete`` concerns evaluation coverage/provenance only,
    never baseline superiority or the validity of a held-out-test claim.
    """
    if not isinstance(checkpoint, Mapping) or not isinstance(protocol, Mapping):
        raise ValueError("checkpoint and protocol must be mappings")
    primary_metrics = _primary_metrics(protocol)
    expected = list(per_subject if expected_subjects is None else expected_subjects)
    if len(set(expected)) != len(expected):
        raise ValueError("expected_subjects contains duplicates")
    subjects = list(dict.fromkeys(expected + list(per_subject)))
    reasons, missing_tasks, normalized = [], {}, {}
    identity = _checkpoint_identity(checkpoint)
    if not identity[0] or identity[1] is None or identity[2] not in ("raw", "ema"):
        reasons.append("checkpoint requires path, actual epoch and raw/ema weights")
    if not subjects:
        reasons.append("no subjects supplied")
    unexpected = sorted(set(per_subject) - set(expected))
    if unexpected:
        reasons.append(f"unexpected subjects: {unexpected}")
    for subject in subjects:
        entries = per_subject.get(subject, {})
        unknown = set(entries) - set(FIVE_TASKS)
        if unknown:
            raise ValueError(f"{subject}: unknown tasks {sorted(unknown)}")
        normalized[subject] = {}
        missing_tasks[subject] = []
        reference_ids = None
        for task in FIVE_TASKS:
            entry = entries.get(task)
            if entry is None:
                missing_tasks[subject].append(task)
                continue
            primary = entry.get("primary")
            if primary is not None:
                primary = float(primary)
                if not np.isfinite(primary):
                    raise ValueError(f"{subject}/{task}: primary must be finite")
            else:
                missing_tasks[subject].append(task)
            name = entry.get("primary_name", primary_metrics[task])
            if name != primary_metrics[task]:
                raise ValueError(f"{subject}/{task}: inconsistent primary_name {name!r}")
            ids = _image_ids(entry.get("image_ids", []), f"{subject}/{task}")
            if reference_ids is None:
                reference_ids = set(ids)
            elif reference_ids != set(ids):
                reasons.append(f"{subject}/{task}: image set differs across tasks")
            if "checkpoint" in entry and _checkpoint_identity(entry["checkpoint"]) != identity:
                reasons.append(f"{subject}/{task}: mixed checkpoint or raw/EMA weights")
            normalized[subject][task] = {
                **entry, "primary": primary, "primary_name": name, "image_ids": ids,
                "metrics": entry.get("metrics", {}),
            }
        if missing_tasks[subject]:
            reasons.append(f"{subject}: missing tasks {', '.join(missing_tasks[subject])}")
    means = {}
    for task in FIVE_TASKS:
        values = [normalized[s][task]["primary"] for s in expected
                  if task in normalized[s] and normalized[s][task]["primary"] is not None]
        means[task] = {"primary": float(np.mean(values)) if values else None,
                       "primary_name": primary_metrics[task],
                       "n_subjects": len(values), "expected_subjects": len(expected)}
    if require_complete and reasons:
        raise ValueError("incomplete five-task report: " + "; ".join(reasons))
    report = {
        "schema_version": 1,
        "metric_contract": _metric_contract(protocol),
        "checkpoint": checkpoint, "protocol": protocol,
        "subjects": subjects, "expected_subjects": expected,
        "per_subject": normalized, "mean_over_subjects": means,
        "missing_subjects": [s for s in expected if s not in per_subject],
        "missing_tasks": {s: tasks for s, tasks in missing_tasks.items() if tasks},
        "incomplete_reasons": reasons, "complete": not reasons,
    }
    task_classification = _task_classification(protocol, normalized, expected)
    if task_classification is not None:
        report["task_classification"] = task_classification
    return _json_value(report)


def five_task_selection_definition(scales=None, *, aggregation="mean"):
    """Canonical, serializable definition of a predeclared selection score."""
    if aggregation not in ("mean", "minimum"):
        raise ValueError("five_task aggregation must be 'mean' or 'minimum'")
    selected_scales = dict(DEFAULT_SELECTION_SCALES)
    if scales is not None:
        if set(scales) - set(FIVE_TASKS):
            raise ValueError("selection scales contain unknown tasks")
        selected_scales.update(scales)
    for task, scale in selected_scales.items():
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{task}: selection scale must be finite and positive")
    return {"aggregation": aggregation,
            "scales": {task: float(selected_scales[task]) for task in FIVE_TASKS},
            "tie_breaker": "mean" if aggregation == "minimum" else None,
            "subject_aggregation": "equal_weight_mean"}


def five_task_selection_score(task_primary_scores, scales=None, *, aggregation="mean"):
    """Rank one checkpoint by the mean or minimum of five fixed-scale scores.

    The default mean and scales retain legacy arithmetic. With predeclared
    matched validation baseline scores as positive scales, ``minimum`` tracks
    the weakest task's baseline ratio. An exact tie may use the normalized mean
    as a secondary key. Selection never changes primary metrics or establishes
    a final-test performance claim; all five scores come from one checkpoint.
    """
    definition = five_task_selection_definition(scales, aggregation=aggregation)
    values = []
    for task in FIVE_TASKS:
        score, scale = task_primary_scores.get(task), definition["scales"][task]
        if score is None or not np.isfinite(score):
            raise ValueError(f"{task}: a finite primary score is required")
        values.append(float(score) / float(scale))
    return float(np.min(values) if aggregation == "minimum" else np.mean(values))


def _paired_scores(arrays, indices, metric):
    scores = []
    for array in arrays:
        if metric == "mean":
            scores.append([float(array[key][indices].mean()) for key in ("model", "baseline")])
        else:
            target = array["target"][indices]
            pair = []
            for key in ("model", "baseline"):
                values = signed_r2(pearson_per_column(target, array[key][indices]))
                finite = values[np.isfinite(values)]
                pair.append(float(finite.mean()) if finite.size else np.nan)
            scores.append(pair)
    return np.asarray(scores)


def _paired_interval(point, draws):
    result = {"model": float(point[0]), "baseline": float(point[1]),
              "delta": float(point[0] - point[1])}
    for key, values in (("model", draws[:, 0]), ("baseline", draws[:, 1]),
                        ("delta", draws[:, 0] - draws[:, 1])):
        result[f"{key}_ci95"] = np.percentile(values, [2.5, 97.5]).tolist()
    return result


def paired_image_bootstrap(subject_data, *, metric="mean", n_bootstrap=2000, seed=0,
                           engine="direct"):
    """Paired percentile 95% intervals with synchronized shared-image draws.

    Each subject supplies unique ``image_ids`` and already paired ``model`` /
    ``baseline`` arrays in that row order. ``mean`` accepts per-image scores
    shaped (N,), e.g. existing fixed-gallery retrieval hits or CIDEr-D scores
    computed with the original reference document frequencies. It never rebuilds
    galleries or reference frequencies. ``signed_r2`` accepts (N,V) predictions
    and a matching ``target``; correlations are recomputed across resampled
    images, then averaged over finite voxel scores, matching ``compute_metrics``.

    Subjects may have different voxel counts but must share the same image ID
    set; rows are aligned by ID before one image draw is applied to all subjects
    and both models. Subjects are fixed, with equal aggregation weights. Thus
    intervals quantify image-sampling uncertainty for this observed cohort,
    not population uncertainty over new subjects. Draws without a defined score
    for either model in any subject are excluded jointly and counted explicitly.
    """
    if not isinstance(engine, str) or engine not in ("direct", "weighted"):
        raise ValueError("bootstrap engine must be 'direct' or 'weighted'")
    if engine == "weighted":
        from fmri_enc.training.bootstrap_signed_r2 import paired_image_bootstrap_weighted
        report, diagnostics = paired_image_bootstrap_weighted(
            subject_data, metric=metric, n_bootstrap=n_bootstrap, seed=seed)
        report["bootstrap_engine"] = "weighted" if metric == "signed_r2" else "direct"
        report["bootstrap_diagnostics"] = diagnostics
        return report
    if metric not in ("mean", "signed_r2"):
        raise ValueError("metric must be 'mean' or 'signed_r2'")
    if not isinstance(n_bootstrap, (int, np.integer)) or isinstance(n_bootstrap, bool) \
            or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer >= 2")
    if not subject_data:
        raise ValueError("subject_data must contain at least one subject")
    subjects = sorted(subject_data)
    arrays, image_ids = [], None
    for subject in subjects:
        record = subject_data[subject]
        ids = _image_ids(record.get("image_ids", []), subject)
        if image_ids is None:
            image_ids = sorted(ids)
        elif set(ids) != set(image_ids):
            raise ValueError(f"{subject}: shared image ID set differs across subjects")
        positions = {image: i for i, image in enumerate(ids)}
        order = [positions[image] for image in image_ids]
        names = ("model", "baseline", "target") if metric == "signed_r2" else ("model", "baseline")
        missing = set(names) - set(record)
        if missing:
            raise ValueError(f"{subject}: missing paired arrays {sorted(missing)}")
        prepared = {}
        for name in names:
            value = np.asarray(record[name], dtype=np.float64)
            ndim = 2 if metric == "signed_r2" else 1
            if value.ndim != ndim or value.shape[0] != len(ids) or not value.size:
                shape = "(n_images, n_voxels)" if ndim == 2 else "(n_images,)"
                raise ValueError(f"{subject}/{name}: expected {shape}, got {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{subject}/{name}: paired arrays must be finite")
            prepared[name] = value[order]
        if len({value.shape for value in prepared.values()}) != 1:
            raise ValueError(f"{subject}: model, baseline and target shapes must match")
        arrays.append(prepared)
    n_images = len(image_ids)
    if n_images < 2:
        raise ValueError("paired bootstrap requires at least two images")
    point = _paired_scores(arrays, np.arange(n_images), metric)
    if not np.isfinite(point).all():
        raise ValueError("observed neural score has no defined voxel correlations")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_images, size=n_images)
        sample = _paired_scores(arrays, indices, metric)
        if np.isfinite(sample).all():
            draws.append(sample)
    if len(draws) < 2:
        raise ValueError("fewer than two valid paired bootstrap draws; neural targets may be degenerate")
    # (bootstrap draws, subjects, model/baseline), with paired differences.
    draws = np.asarray(draws)
    return {
        "metric": metric, "confidence": 0.95, "interval": "paired_percentile",
        "n_bootstrap": int(n_bootstrap), "n_valid_bootstrap": len(draws),
        "n_degenerate_bootstrap": int(n_bootstrap - len(draws)), "seed": int(seed),
        "resampling_unit": "shared_image_id", "gallery_resampled": False,
        "subject_aggregation": "equal_weight_mean", "subjects_resampled": False,
        "subjects": subjects, "n_images": n_images, "image_ids": image_ids,
        "mean_over_subjects": _paired_interval(point.mean(0), draws.mean(1)),
        "per_subject": {s: _paired_interval(point[i], draws[:, i])
                        for i, s in enumerate(subjects)},
    }


def _read_task_artifact(entry, task, subject, report_path):
    context = f"{subject}/{task} in {report_path}"
    artifact = entry.get("artifacts", {}).get("predictions")
    if not artifact:
        raise ValueError(f"{context}: missing predictions artifact; export evaluation predictions first")
    path = Path(artifact)
    if not path.is_absolute():
        path = report_path.parent / path
    if not path.is_file():
        raise ValueError(f"{context}: predictions artifact does not exist: {path}")
    if task in ("enc_image", "xreg", "xreg_image"):
        with np.load(path, allow_pickle=False) as saved:
            missing = {"prediction", "target", "image_ids"} - set(saved.files)
            if missing:
                raise ValueError(f"{context}: artifact missing arrays {sorted(missing)}")
            loaded = {key: saved[key] for key in
                      ("prediction", "target", "image_ids", "target_voxel_indices")
                      if key in saved.files}
        ids = _image_ids(loaded["image_ids"].tolist(), context)
        for key in ("prediction", "target"):
            array = loaded[key]
            if array.ndim != 2 or array.shape[0] != len(ids) or not np.isfinite(array).all():
                raise ValueError(f"{context}: {key} must be a finite (n_images, n_voxels) array")
        if loaded["prediction"].shape != loaded["target"].shape:
            raise ValueError(f"{context}: prediction and target shapes differ")
        declared_voxels = entry.get("region_protocol", {}).get("target_voxel_indices")
        if declared_voxels is not None and "target_voxel_indices" in loaded \
                and not np.array_equal(declared_voxels, loaded["target_voxel_indices"]):
            raise ValueError(f"{context}: artifact voxel indices differ from region_protocol")
    else:
        rows = json.loads(path.read_text())
        ids = _image_ids([row["image_id"] for row in rows], context)
        try:
            values = [row["top1"] if task == "dec_image" else row["metrics"]["CIDEr"]
                      for row in rows]
            loaded = {"prediction": np.asarray(values, dtype=np.float64)}
            if task == "dec_caption":
                reference_groups = [row["refs"] for row in rows]
                if any(
                    not isinstance(refs, list)
                    or not refs
                    or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
                    for refs in reference_groups
                ):
                    raise ValueError(
                        f"{context}: refs must be non-empty lists of non-empty strings"
                    )
                loaded["refs"] = [sorted(refs) for refs in reference_groups]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{context}: artifact is missing per-image scores or references") from exc
        if not np.isfinite(loaded["prediction"]).all():
            raise ValueError(f"{context}: per-image scores must be finite")
    declared = _image_ids(entry.get("image_ids", []), context)
    if set(ids) != set(declared):
        raise ValueError(f"{context}: artifact image IDs differ from the report")
    order = np.argsort(ids)
    loaded["image_ids"] = sorted(ids)
    for key in ("prediction", "target", "refs"):
        if key in loaded:
            loaded[key] = ([loaded[key][i] for i in order] if key == "refs"
                           else loaded[key][order])
    return loaded


def compare_five_task_reports(model_report_path, baseline_report_path, *,
                             n_bootstrap=2000, seed=0, bootstrap_engine="direct"):
    """Read existing five-task artifacts and return paired bootstrap comparisons.

    Artifact paths may be absolute or relative to their report. Inputs are never
    changed. Matching scorer/preprocessing metadata, image IDs, neural target
    arrays and voxel order, region masks, and human references are required.
    Target equality allows only float roundoff (rtol=1e-6, atol=1e-7). Stored
    per-image caption scores retain the original corpus document frequencies.
    The result quantifies each difference; it does not select a checkpoint.
    """
    if not isinstance(bootstrap_engine, str) or bootstrap_engine not in ("direct", "weighted"):
        raise ValueError("bootstrap engine must be 'direct' or 'weighted'")
    paths = [Path(path).resolve() for path in (model_report_path, baseline_report_path)]
    reports = [json.loads(path.read_text()) for path in paths]
    # Revalidate coverage and checkpoint identity before reading any replay
    # arrays. A stored complete=True flag alone cannot certify a modified
    # report. A ridge bundle identifies five independent fits by one manifest;
    # it does not imply that those task-specific fits share learned weights.
    for path, report in zip(paths, reports):
        if not isinstance(report, Mapping):
            raise ValueError(f"{path}: comparison report must be a mapping")
        if (("complete" in report and report["complete"] is not True)
                or any(report.get(key) for key in
                       ("incomplete_reasons", "missing_tasks", "missing_subjects"))):
            raise ValueError(f"{path}: comparison requires a complete five-task report")
        validated = build_five_task_report(
            report.get("per_subject", {}), checkpoint=report.get("checkpoint", {}),
            protocol=report.get("protocol", {}),
            expected_subjects=report.get("expected_subjects", report.get("subjects")),
            require_complete=True)
        if "subjects" in report and set(report["subjects"]) != set(validated["subjects"]):
            raise ValueError(f"{path}: declared subject coverage differs from task entries")
    protocol_keys = ("split", "averaging", "retrieval_scorer", "caption_scorer",
                     "caption_tokenizer", "image_modality")
    for key in protocol_keys:
        if any(key not in report.get("protocol", {}) for report in reports):
            raise ValueError(f"comparison requires protocol metadata {key!r} in both reports")
        if reports[0]["protocol"][key] != reports[1]["protocol"][key]:
            raise ValueError(f"comparison protocol mismatch: {key}")
    if reports[0].get("metric_contract") != reports[1].get("metric_contract"):
        raise ValueError("comparison metric contract/version mismatch")
    if reports[0]["protocol"].get("core5_protocol") == CORE5_SINGLE_ROI_NC_PROTOCOL:
        # The existing bootstrap replays raw voxel signed-R2, not NC division
        # and equal-source-ROI aggregation. Relabeling that result would be
        # wrong even when a synthetic report happens to have identical means.
        raise ValueError("single_roi_nc_v1 paired comparison is not yet supported: "
                         "it requires aligned noise ceilings and per-source ROI predictions; "
                         "raw signed-R2 intervals cannot be labeled NC-normalized")
    primary_metrics = _primary_metrics(reports[0]["protocol"])
    subjects = sorted(reports[0].get("per_subject", {}))
    if not subjects or set(subjects) != set(reports[1].get("per_subject", {})):
        raise ValueError("comparison requires identical nonempty subject sets")
    for report in reports:
        for subject in subjects:
            entries = report["per_subject"][subject]
            if entries.get("xreg", {}).get("region_protocol") != entries.get(
                    "xreg_image", {}).get("region_protocol"):
                raise ValueError(f"{subject}: region conditions use different source/target queries")
    tasks = {}
    for task in FIVE_TASKS:
        subject_data, primary_values = {}, {}
        for subject in subjects:
            entries = [report["per_subject"][subject].get(task) for report in reports]
            if any(entry is None for entry in entries):
                raise ValueError(f"{subject}/{task}: missing required task in a comparison report")
            for entry in entries:
                if entry.get("primary_name") != primary_metrics[task]:
                    raise ValueError(f"{subject}/{task}: primary metric definition mismatch")
            if task.startswith("xreg"):
                if any(not entry.get("region_protocol") for entry in entries) \
                        or entries[0]["region_protocol"] != entries[1]["region_protocol"]:
                    raise ValueError(f"{subject}/{task}: region_protocol source/target mismatch")
            arrays = [_read_task_artifact(entry, task, subject, path)
                      for entry, path in zip(entries, paths)]
            model, baseline = arrays
            if model["image_ids"] != baseline["image_ids"]:
                raise ValueError(f"{subject}/{task}: paired image ID sets differ")
            pair = {"image_ids": model["image_ids"], "model": model["prediction"],
                    "baseline": baseline["prediction"]}
            if task in ("enc_image", "xreg", "xreg_image"):
                if model["target"].shape != baseline["target"].shape or not np.allclose(
                        model["target"], baseline["target"], rtol=1e-6, atol=1e-7):
                    raise ValueError(f"{subject}/{task}: paired neural targets differ")
                indices = [array.get("target_voxel_indices") for array in arrays]
                if any(index is not None for index in indices) and (
                        any(index is None for index in indices) or not np.array_equal(*indices)):
                    raise ValueError(f"{subject}/{task}: target voxel indices/order differ")
                pair["target"] = model["target"]
            elif task == "dec_caption" and model["refs"] != baseline["refs"]:
                raise ValueError(f"{subject}/{task}: human caption references differ")
            subject_data[subject] = pair
            primary_values[subject] = [entry.get("primary") for entry in entries]
        comparison = paired_image_bootstrap(
            subject_data, metric="signed_r2" if task in ("enc_image", "xreg", "xreg_image") else "mean",
            n_bootstrap=n_bootstrap, seed=seed, engine=bootstrap_engine)
        for subject in subjects:
            for key, primary in zip(("model", "baseline"), primary_values[subject]):
                if primary is None or not np.isfinite(primary) or not np.isclose(
                        comparison["per_subject"][subject][key], primary, rtol=1e-5, atol=1e-7):
                    raise ValueError(f"{subject}/{task}: {key} artifact score differs from report primary")
        tasks[task] = {"primary_name": primary_metrics[task], **comparison}
    result = {
        "schema_version": 1, "comparison": "paired_image_bootstrap",
        "model_report": str(paths[0]), "baseline_report": str(paths[1]),
        "model_checkpoint": reports[0].get("checkpoint"),
        "baseline_checkpoint": reports[1].get("checkpoint"),
        "protocol": {key: reports[0]["protocol"][key] for key in protocol_keys},
        "subjects": subjects, "tasks": tasks,
    }
    if bootstrap_engine != "direct":
        result["bootstrap_engine"] = bootstrap_engine
        result["bootstrap_precision"] = "float64"
    return result
