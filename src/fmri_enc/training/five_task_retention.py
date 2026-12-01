"""Opt-in VALID retention gates for a retrieval-focused five-task continuation."""

from collections.abc import Mapping
import math


RETAINED_TASKS = ("enc_image", "dec_caption", "xreg", "xreg_image")


def retention_definition(cfg):
    """Serialize explicit floors; never infer them from the current run's scores."""
    options = cfg.training.get("five_task_retention_floors")
    if options is None:
        return None
    if (cfg.training.get("val_metric") != "five_task"
            or cfg.training.get("core5_protocol") != "single_roi_nc_v1"
            or cfg.training.get("five_task_aggregation") != "minimum"
            or cfg.training.get("evaluate_initialization") is not True
            or not cfg.training.get("init_checkpoint")
            or cfg.training.get("preserve_init_selection", False)
            or cfg.training.get("exploratory_test_selection", False)
            or cfg.training.get("linear_residual_only", False)
            or cfg.training.get("ema_decay", 0)
            or not 0 < float(cfg.data.get("val_frac", 0)) < 1
            or cfg.evaluation.get("run_at_training_end") is not False):
        raise ValueError("five_task_retention_floors requires fresh raw joint "
                         "single_roi_nc_v1 minimum VALID selection, evaluated "
                         "initialization, and no automatic TEST evaluation")
    subjects = list(cfg.data.get("subjects", []))
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("retention floors require explicit unique subjects")
    if (not isinstance(options, Mapping)
            or set(options) != {"mean_over_subjects", "per_subject"}
            or not isinstance(options["per_subject"], Mapping)
            or set(options["per_subject"]) != set(subjects)):
        raise ValueError("retention floors require means and all configured subjects")

    def row(values):
        if not isinstance(values, Mapping) or set(values) != set(RETAINED_TASKS):
            raise ValueError("retention floors require all four non-retrieval tasks")
        result = {}
        for task in RETAINED_TASKS:
            value = values[task]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("retention floors must be finite numeric values")
            result[task] = float(value)
        return result

    return {"comparison": ">=", "split": "validation",
            "mean_over_subjects": row(options["mean_over_subjects"]),
            "per_subject": {subject: row(options["per_subject"][subject]) for subject in subjects}}


def check_retention(per_subject, means, definition):
    """Return an auditable gate independently of the finite ranking score."""
    if set(per_subject) != set(definition["per_subject"]):
        raise ValueError("retention score subjects differ from the declared floors")
    failed = []
    pairs = [("mean_over_subjects", means, definition["mean_over_subjects"])]
    pairs.extend((subject, per_subject[subject], floors)
                 for subject, floors in definition["per_subject"].items())
    for scope, scores, floors in pairs:
        for task, floor in floors.items():
            value = scores.get(task)
            if value is None or not math.isfinite(value):
                raise ValueError(f"{scope}/{task}: retention score must be finite")
            if value < floor:
                failed.append({"scope": scope, "task": task,
                               "score": float(value), "floor": floor,
                               "margin": float(value - floor)})
    return {"eligible": not failed, "failed_floors": failed}
