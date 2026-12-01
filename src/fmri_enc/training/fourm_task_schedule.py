"""Opt-in epoch-based task probabilities; no loss, model or RNG changes.

Phases replace all nine weights and keep the initial positive task support.
Epochs are one-based local training epochs, not source-checkpoint epochs.
Evaluation uses explicit task plans and never applies this schedule.
"""

from collections.abc import Mapping
import numbers

import numpy as np

from fmri_enc.models.fourm_brain import FourMBrain


def _weights(raw):
    names = [name for name, _ in FourMBrain._TASK_TEMPLATES]
    if not isinstance(raw, Mapping) or set(raw) != set(names):
        raise ValueError("task_weight_schedule requires explicit weights for all nine templates")
    values = {}
    for name in names:
        value = raw[name]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError("task_weight_schedule weights must be finite nonnegative numbers")
        values[name] = float(value)
    total = sum(values.values())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("task_weight_schedule weights need a finite positive sum")
    return values


def resolve_task_weight_schedule(cfg):
    """Return JSON-safe full phases, or None for the unchanged static path."""
    raw = cfg.training.get("task_weight_schedule")
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError("task_weight_schedule must be a nonempty list of phases")
    masking = cfg.model.get("masking", {})
    if masking.get("scheme") != "task_mixture":
        raise ValueError("task_weight_schedule requires task_mixture masking")
    horizon = cfg.training.get("num_epochs")
    if isinstance(horizon, bool) or not isinstance(horizon, numbers.Integral) or horizon < 2:
        raise ValueError("task_weight_schedule requires num_epochs >= 2")
    base = _weights(masking.get("task_weights"))
    support = {name for name, weight in base.items() if weight > 0}
    phases = [{"start_epoch": 1, "task_weights": base}]
    for phase in raw:
        if not isinstance(phase, Mapping) or set(phase) != {"start_epoch", "task_weights"}:
            raise ValueError("task_weight_schedule phases require start_epoch and task_weights")
        start = phase["start_epoch"]
        if (isinstance(start, (bool, np.bool_)) or not isinstance(start, numbers.Integral)
                or not phases[-1]["start_epoch"] < start <= horizon):
            raise ValueError("task_weight_schedule start_epoch must increase from 2 through num_epochs")
        weights = _weights(phase["task_weights"])
        if {name for name, weight in weights.items() if weight > 0} != support:
            raise ValueError("task_weight_schedule cannot enable or disable tasks between phases")
        phases.append({"start_epoch": int(start), "task_weights": weights})
    return {"version": 1, "epoch_semantics": "one_based_local_training_epoch",
            "application": "training_task_sampling_only", "phases": phases}


def apply_task_weight_schedule(model, cfg, epoch):
    """Set only sampler probabilities, consuming no randomness or model state."""
    schedule = resolve_task_weight_schedule(cfg)
    if schedule is None:
        return None
    if (isinstance(epoch, (bool, np.bool_)) or not isinstance(epoch, numbers.Integral)
            or not 1 <= epoch <= cfg.training.num_epochs):
        raise ValueError("task_weight_schedule applies only to one-based training epochs")
    phase = next(phase for phase in reversed(schedule["phases"])
                 if phase["start_epoch"] <= epoch)
    names = [name for name, weight in phase["task_weights"].items() if weight > 0]
    if (getattr(model, "masking_scheme", None) != "task_mixture"
            or list(model._task_names) != names):
        raise ValueError("task_weight_schedule requires the configured active task support/order")
    # Match the static model parser's float64 arithmetic exactly.
    probs = np.asarray([phase["task_weights"][name] for name in names], dtype=np.float64)
    probs = probs / probs.sum()
    if not np.array_equal(model._task_probs, probs):
        model._task_probs = probs
    return {"epoch": int(epoch), "phase_start_epoch": phase["start_epoch"],
            "probabilities": dict(zip(names, probs.tolist())),
            "task_weights": phase["task_weights"], "evaluation_sampling": False}
