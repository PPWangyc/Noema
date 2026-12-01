"""Optimizer and learning-rate schedule construction."""

import math
from collections import defaultdict

import torch
from torch import nn


_NORM_MODULES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


PER_VOXEL_PARAM_NAMES = ("read_w", "write_w", "subquery_pos")


def _per_voxel_options(cfg):
    """Optional AdamW settings for per-voxel read/write/query tables.

    These rows receive sparse gradients (a voxel's read row only when its ROI
    is visible, its write/query rows only when its parent is a sampled target),
    while decoupled decay shrinks the whole tensor every step. Omitted keys keep
    the legacy grouping exactly.
    """
    options = cfg.optimizer
    wd = options.get("per_voxel_weight_decay")
    mult = options.get("per_voxel_lr_multiplier")
    if wd is None and mult is None:
        return None
    if not options.get("selective_weight_decay", False):
        raise ValueError("per-voxel optimizer options require selective_weight_decay: true")
    wd = float(options.weight_decay if wd is None else wd)
    mult = 1.0 if mult is None else float(mult)
    if not (wd >= 0 and mult > 0) or wd != wd or mult != mult:
        raise ValueError("per_voxel_weight_decay must be >= 0 and per_voxel_lr_multiplier > 0")
    return {"weight_decay": wd, "lr_multiplier": mult}


def _selective_weight_decay_groups(model, weight_decay, per_voxel=None, lr=None):
    """Split trainable parameters into decay and no-decay groups.

    Matrix-valued projection/attention/MLP weights receive AdamW decay.
    Biases, normalization parameters, embedding tables, and learned structural
    tokens/positions do not. The latter mirrors 4M's model-declared skip list
    without coupling the generic optimizer helper to ``FourMBrain``.
    """
    no_decay_ids = set()
    structural_names = {"pos", "enc_pos", "mod_embed", "mask_token"}
    for module in model.modules():
        module_no_decay = isinstance(module, (nn.Embedding, *_NORM_MODULES))
        for name, param in module.named_parameters(recurse=False):
            if (module_no_decay or name == "bias" or param.ndim < 2
                    or name in structural_names):
                no_decay_ids.add(id(param))

    voxel_ids = set()
    if per_voxel is not None:
        voxel_ids = {id(param) for name, param in model.named_parameters()
                     if name.rsplit(".", 1)[-1] in PER_VOXEL_PARAM_NAMES}
        if not voxel_ids:
            raise ValueError("per-voxel optimizer options found no read_w/write_w/subquery_pos")
    decay, no_decay, voxel, seen = [], [], [], set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if id(param) in voxel_ids:
            voxel.append(param)
        else:
            (no_decay if id(param) in no_decay_ids else decay).append(param)

    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if voxel:
        groups.append({"params": voxel, "weight_decay": per_voxel["weight_decay"],
                       "lr": float(lr) * per_voxel["lr_multiplier"]})
    if not groups:
        raise ValueError("model has no trainable parameters")
    return groups


class PerTaskAdamW(torch.optim.AdamW):
    """AdamW with separate first/second moments and step counts per task.

    ``optimizer.per_task_state: true`` (AdaTask-style, Yang et al., AAAI 2023).
    The joint trains one task per batch; :meth:`set_task` swaps in that task's
    state before ``step``, so a task's update is preconditioned only by its own
    gradient history while parameters, parameter groups, learning rates and
    decoupled weight decay stay shared. With a single task it is exactly
    AdamW. Parameters without a gradient are skipped, as in AdamW.
    """

    STATE_VERSION = 1

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.task_states = {}
        self.active_task = None

    def set_task(self, task):
        if not isinstance(task, str) or not task:
            raise ValueError("per-task AdamW needs a nonempty task tag")
        if task == self.active_task:
            return
        if self.active_task is not None:
            self.task_states[self.active_task] = self.state
        self.state = self.task_states.pop(task, None) or defaultdict(dict)
        self.task_states[task] = self.state
        self.active_task = task

    def step(self, closure=None):
        if self.active_task is None:
            raise RuntimeError("per-task AdamW step before set_task")
        return super().step(closure)

    def state_dict(self):
        current = self.state
        tasks = {}
        try:
            for task, state in sorted(self.task_states.items()):
                self.state = state
                tasks[task] = super().state_dict()
        finally:
            self.state = current
        return {"per_task_adamw_version": self.STATE_VERSION, "active_task": self.active_task,
                "tasks": tasks}

    def load_state_dict(self, state_dict):
        if (not isinstance(state_dict, dict)
                or state_dict.get("per_task_adamw_version") != self.STATE_VERSION):
            raise ValueError("not a per-task AdamW state dict")
        loaded = {}
        for task, inner in state_dict["tasks"].items():
            self.state = defaultdict(dict)
            super().load_state_dict(inner)
            loaded[task] = self.state
        self.task_states = loaded
        self.active_task = state_dict["active_task"]
        self.state = (self.task_states.get(self.active_task) if self.active_task is not None
                      else None) or defaultdict(dict)


def per_task_optimizer_state(cfg):
    """Validate ``optimizer.per_task_state``; return True when enabled."""
    value = cfg.get("optimizer", {}).get("per_task_state", False)
    if not isinstance(value, bool):
        raise ValueError("optimizer.per_task_state must be a boolean")
    if value:
        if str(cfg.optimizer.get("type", "AdamW")).lower() != "adamw":
            raise ValueError("optimizer.per_task_state requires AdamW")
        if cfg.get("model", {}).get("masking", {}).get("scheme") != "task_mixture":
            raise ValueError("optimizer.per_task_state requires task_mixture one-task batches")
    return value


def build_optimizer(cfg, model):
    """Build AdamW with optional official-style selective weight decay."""
    opt_type = str(cfg.optimizer.get("type", "AdamW"))
    if opt_type.lower() != "adamw":
        raise ValueError(f"unsupported optimizer type: {opt_type}")

    weight_decay = float(cfg.optimizer.weight_decay)
    per_voxel = _per_voxel_options(cfg)
    if cfg.optimizer.get("selective_weight_decay", False):
        parameters = _selective_weight_decay_groups(
            model, weight_decay, per_voxel, lr=float(cfg.optimizer.lr))
    else:
        # Backward compatibility: old experiment configs decay every trainable
        # parameter exactly as before.
        parameters = model.parameters()

    betas = tuple(float(value) for value in
                  cfg.optimizer.get("betas", (0.9, 0.999)))
    if len(betas) != 2:
        raise ValueError(f"optimizer.betas must contain two values, got {betas}")
    optimizer_class = PerTaskAdamW if per_task_optimizer_state(cfg) else torch.optim.AdamW
    return optimizer_class(
        parameters,
        lr=float(cfg.optimizer.lr),
        betas=betas,
        eps=float(cfg.optimizer.get("eps", 1.0e-8)),
        weight_decay=weight_decay,
    )


def late_cosine_schedule_metadata(cfg, total_steps=None):
    """Validate the opt-in epoch-based hold/decay schedule without consuming RNG.

    Epochs are one-based; optimizer update indices are zero-based. The first
    update of ``decay_start_epoch`` still uses the base LR, and the final used
    update reaches ``min_lr_ratio``. Existing schedules keep their arithmetic.
    Without ``total_steps``, validate configuration before loading the dataset.
    """
    options = cfg.get("optimizer", {})
    if options.get("scheduler") != "constant_then_cosine":
        if any(key in options for key in ("decay_start_epoch", "min_lr_ratio")):
            raise ValueError("late decay options require scheduler: constant_then_cosine")
        return None
    if cfg.get("debug_overfit", {}).get("enabled", False):
        raise ValueError("constant_then_cosine requires epoch-based training, not debug_overfit")
    epochs = cfg.get("training", {}).get("num_epochs")
    start = options.get("decay_start_epoch")
    if type(epochs) is not int or epochs < 2:
        raise ValueError("constant_then_cosine requires integer num_epochs >= 2")
    if type(start) is not int or not 2 <= start <= epochs:
        raise ValueError("decay_start_epoch must be an integer in [2, num_epochs]")
    ratio = options.get("min_lr_ratio")
    warmup_pct = options.get("warmup_pct")
    for name, value in (("min_lr_ratio", ratio), ("warmup_pct", warmup_pct)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value < 1):
            raise ValueError(f"{name} must be finite and in [0, 1)")
    if warmup_pct >= (start - 1) / epochs:
        raise ValueError("warmup must end before late cosine decay starts")
    result = {"scheduler": "constant_then_cosine", "num_epochs": epochs,
              "decay_start_epoch": start, "min_lr_ratio": float(ratio),
              "warmup_pct": float(warmup_pct),
              "step_semantics": "zero_based_update_lr_before_optimizer_step"}
    if total_steps is None:
        return result
    if type(total_steps) is not int or total_steps <= 0 or total_steps % epochs:
        raise ValueError("total_steps must be a positive multiple of num_epochs")
    steps_per_epoch = total_steps // epochs
    start_step = (start - 1) * steps_per_epoch
    final_step = total_steps - 1
    if final_step <= start_step:
        raise ValueError("late decay needs at least two optimizer updates")
    result.update(steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                  warmup_steps=int(warmup_pct * total_steps),
                  decay_start_step=start_step, final_update_step=final_step)
    return result


def build_scheduler(cfg, optimizer, total_steps):
    """Linear warmup then cosine decay, constant, or an opt-in late cosine.

    ``cfg.optimizer.scheduler`` is ``cosine``, ``constant`` or
    ``constant_then_cosine`` (requires decay_start_epoch and min_lr_ratio);
    ``cfg.optimizer.warmup_pct`` is the warmup fraction of ``total_steps``.
    """
    late = late_cosine_schedule_metadata(cfg, total_steps)
    warmup = max(0, int(cfg.optimizer.warmup_pct * total_steps))
    cosine = cfg.optimizer.scheduler == "cosine"

    def lr_lambda(step):
        if warmup and step < warmup:
            return step / warmup
        if late is not None:
            prog = max(0.0, min(1.0, (step - late["decay_start_step"]) /
                       (late["final_update_step"] - late["decay_start_step"])))
            return (late["min_lr_ratio"] + (1.0 - late["min_lr_ratio"]) *
                    0.5 * (1.0 + math.cos(math.pi * prog)))
        if not cosine:
            return 1.0
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
