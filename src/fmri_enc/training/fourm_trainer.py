"""Training loop for the 4M-style brain model.

Differs from :mod:`fmri_enc.training.trainer` in three places:

* The dataset is the multimodal-plus-fMRI :class:`FourMDataset` and the
  model is :class:`FourMBrain` -- per step, modalities are randomly
  split into an encoder (input) set and a decoder (target) set; the
  model returns predictions only for the decoder set.
* The loss is a sum of per-modality MSE losses on the decoder set,
  weighted so each modality contributes equally (configurable via
  ``cfg.training.modality_weights``).
* Test evaluation runs two named framings:

  * **encoding** -- ``encoder_set = all image modalities, decoder_set =
    ['fmri']``: predict fMRI from images. This is the project's
    headline voxel-encoding R^2 and the per-ROI / NC-normalized
    breakdown via :func:`compute_metrics` is computed for it.
  * **by_source** -- for each modality m, run ``encoder_set = [m],
    decoder_set = <all other modalities>`` in a single forward pass.
    Reports mean / median R^2 per target modality. fMRI targets also
    carry NC-normalized metrics.

  Validation/checkpoint selection is controlled by ``training.val_metric``.
"""

import copy
import hashlib
import json
import math
import time
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import send_to_device, set_seed

from fmri_enc import viz
from fmri_enc.data.assemble import assemble_fourm_multi
from fmri_enc.data.brain import setup_subject
from fmri_enc.data.splits import laion_ood_table_mask, make_splits, resolve_split_seed
from fmri_enc.datasets.fourm import (FourMDataset, ImageAvgFourMDataset,
                                     SubjectBatchSampler)
from fmri_enc.models.fourm_brain import FourMBrain
from fmri_enc.rois import EARLY_VISUAL, STAGE_MAP, STAGE_OTHER
from fmri_enc.training.caption_metrics import (CAPTION_SCORER_VERSION,
                                               CAPTION_TOKENIZER,
                                               _tok, MpnetEmbedder,
                                               semantic_retrieval_metrics,
                                               text_caption_metrics)
from fmri_enc.training.metrics import (RETRIEVAL_SCORER_VERSION,
                                       compute_metrics, format_retrieval_table,
                                       nc_normalized_signed_r2,
                                       pearson_per_column,
                                       per_image_averaged_metrics,
                                       retrieval_chance, retrieval_metrics,
                                       signed_r2)
from fmri_enc.training.optim import (build_optimizer, build_scheduler,
                                     late_cosine_schedule_metadata)
from fmri_enc.training.exploratory_protocol import (
    exploratory_test_selection, exploratory_metadata, load_selection_reference,
    verify_selection_inputs,
)
from torch.utils.data import ConcatDataset, DataLoader


# ── Datasets / loaders ───────────────────────────────────────────────


def compute_loss(out, mod_weights, *, image_retrieval=None, image_ids=None, mixup=None,
                 mindeye_schedule=None,
                 fmri_correlation=None, fmri_mse_scale=None,
                 fmri_nc_loss=None, fmri_noise_ceiling=None):
    """Sum of per-modality MSE losses on the decoder set.

    Full predictions use all targets; partial fMRI predictions exclude padded
    voxel slots. An optional fMRI correlation term operates across batch images
    separately for each valid voxel, alongside response-scale MSE. Image
    patch tokens are fed RAW (no per-channel standardization) so the 4M
    trains and retrieves in the same token space as the ridge decoder;
    tune ``cfg.training.modality_weights`` if one modality's MSE
    dominates (e.g. raw DINOv3 vs z-scored betas).
    """
    token_masks = out.get("token_masks", {})
    # Optional per-voxel variance weights (== MSE on z-scored betas) for the
    # fMRI targets when `fmri.loss_var_norm` is on. Mean-normalized to ~1, so
    # the loss scale (and modality_weights) stays comparable to plain MSE.
    weights = out.get("fmri_loss_weight", {})
    losses = {}
    for name, pred in out["preds"].items():
        target = out["targets"][name]
        diff = (pred - target).float() ** 2
        tm = token_masks.get(name)
        w = weights.get(name)
        if tm is not None:
            # Partial-fMRI piece: (B, n, chunk) scored only on valid
            # (non-pad) slots of the masked tokens.
            m = tm.unsqueeze(0).float()                # (1, n, chunk)
            if w is not None:
                m = m * w.unsqueeze(0).float()         # variance-weighted
            denom = tm.float().sum().clamp(min=1) * pred.size(0)
            losses[name] = (diff * m).sum() / denom
        elif w is not None:
            # Whole-fMRI target: weight (V,) broadcasts over (B, V).
            losses[name] = (diff * w.to(diff.dtype)).mean()
        else:
            losses[name] = diff.mean()
    if fmri_mse_scale is not None:
        # Uniform parent sampling needs a valid-voxel correction because ROI
        # tail tokens have unequal sizes. Keep the full-target MSE estimand.
        if (isinstance(fmri_mse_scale, bool) or not np.isfinite(fmri_mse_scale)
                or fmri_mse_scale <= 0 or FourMBrain.FMRI not in losses):
            raise ValueError("fmri_mse_scale requires a finite positive scale and fMRI targets")
        if fmri_correlation and float(fmri_correlation.get("weight", 0.)) != 0.:
            raise ValueError("sampled fMRI targets do not support the correlation auxiliary")
        if fmri_mse_scale != 1.:
            losses[FourMBrain.FMRI] = losses[FourMBrain.FMRI] * fmri_mse_scale
    # Caption modality (v1): autoregressive token cross-entropy on the AR
    # head, PAD-masked. Separate from the per-modality MSE above; weighted
    # by mod_weights['caption'] (CE starts ~ln(vocab), so set this < 1).
    cap_logits = out.get("caption_logits")
    if cap_logits is not None:
        tgt = out["caption_tgt"]
        losses["caption"] = torch.nn.functional.cross_entropy(
            cap_logits.reshape(-1, cap_logits.size(-1)).float(),
            tgt.reshape(-1), ignore_index=int(out["caption_pad_id"]))
    image_mse_name = (image_retrieval or {}).get("modality", "dinov3")
    image_mse_weight = float((image_retrieval or {}).get("mse_weight", 1.0))
    if not np.isfinite(image_mse_weight) or image_mse_weight < 0:
        raise ValueError("image retrieval mse_weight must be finite and nonnegative")
    # Keep raw MSE in diagnostics, but allow its training weight to change
    # independently of the contrastive objective (shared or separate head).
    total = sum(mod_weights.get(n, 1.0) * l
                * (image_mse_weight if n == image_mse_name else 1.0)
                for n, l in losses.items())
    if fmri_nc_loss is not None and FourMBrain.FMRI in out['preds']:
        if fmri_noise_ceiling is None:
            raise ValueError('NC brain loss requires aligned fixed noise ceilings')
        if fmri_correlation and float(fmri_correlation.get('weight', 0.)):
            raise ValueError('NC brain loss cannot be combined with the legacy Pearson auxiliary')
        from fmri_enc.training.fmri_correlation_loss import fmri_correlation_loss
        name = FourMBrain.FMRI
        score_loss = fmri_correlation_loss(
            out['preds'][name], out['targets'][name], token_masks.get(name),
            noise_ceiling=fmri_noise_ceiling)
        # Unlike the legacy eligible-only Pearson mean, this objective uses
        # ALL valid target voxels, so the existing inverse-inclusion correction
        # applies to its sum. It does not remove minibatch-correlation bias.
        score_loss = score_loss * (fmri_mse_scale if fmri_mse_scale is not None else 1.)
        losses['fmri_nc_signed_r2'] = score_loss
        total = total + mod_weights.get(name, 1.) * (
            (float(fmri_nc_loss['mse_weight']) - 1.) * losses[name]
            + float(fmri_nc_loss['weight']) * score_loss)
    if image_retrieval:
        from fmri_enc.training.retrieval_loss import compute_image_retrieval_losses
        name = image_retrieval.get("modality", "dinov3")
        auxiliary_weights = {
            key: float(image_retrieval.get(f"{key}_weight", 0.0))
            for key in ("cosine", "contrastive")}
        if any(not np.isfinite(w) or w < 0 for w in auxiliary_weights.values()):
            raise ValueError("image retrieval loss weights must be finite and nonnegative")
        # Only whole absent-image targets: visible image patches must not
        # supply shortcut information to this brain-to-image objective.
        if (any(auxiliary_weights.values()) and name in out["preds"]
                and name not in out.get("encoder_set", [])):
            # Regression above always uses the raw head. Retrieval can use an
            # independent decoder-latent projection into the same raw gallery.
            prediction = out.get("retrieval_preds", {}).get(name, out["preds"][name])
            if image_retrieval.get("objective", "forward") == "mindeye":
                from fmri_enc.training.mindeye_retrieval import compute_mindeye_retrieval_loss
                if mindeye_schedule is None:
                    raise ValueError("MindEye retrieval requires its training schedule")
                if "retrieval_preds" in out and name not in out["retrieval_preds"]:
                    raise ValueError("configured retrieval head must provide a whole-image prediction")
                auxiliary = {"contrastive": compute_mindeye_retrieval_loss(
                    prediction, out["targets"][name], image_ids,
                    phase=mindeye_schedule["phase"], temperature=mindeye_schedule["temperature"],
                    mixup=mixup, modality=name)}
            else:
                mixup_arguments = ({} if mixup is None else {
                    "gallery_target": mixup.image_targets[name],
                    "mixup_permutation": mixup.permutation,
                    "mixup_coefficients": mixup.coefficients})
                auxiliary = compute_image_retrieval_losses(
                    prediction, out["targets"][name], image_ids,
                    temperature=image_retrieval.get("temperature", 0.1),
                    **mixup_arguments)
            for key, weight in auxiliary_weights.items():
                if weight:
                    losses[f"{name}_{key}"] = auxiliary[key]
                    total = total + mod_weights.get(name, 1.0) * weight * auxiliary[key]
    if fmri_correlation:
        weight = float(fmri_correlation.get("weight", 0.0))
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("fMRI correlation loss weight must be finite and nonnegative")
        if weight and FourMBrain.FMRI in out["preds"]:
            from fmri_enc.training.fmri_correlation_loss import fmri_correlation_loss
            name = FourMBrain.FMRI
            auxiliary = fmri_correlation_loss(
                out["preds"][name], out["targets"][name], token_masks.get(name),
                relative_std_floor=fmri_correlation.get("relative_std_floor", 0.1),
                target_variance_floor=fmri_correlation.get("target_variance_floor", 1e-8))
            losses["fmri_correlation"] = auxiliary
            total = total + mod_weights.get(name, 1.0) * weight * auxiliary
    return total, losses


# ── EMA (exponential moving average of weights) ──────────────────────

class EMA:
    """Exponential moving average of an (unwrapped) model's float params.

    Single-process only (the joint multi-subject 4M runs ``num_processes:
    1``), so no cross-rank gather is needed. Holds a detached shadow copy of
    every floating-point parameter; ``.update(model)`` blends it toward the
    current params after each optimizer step. ``.store`` / ``.copy_to`` /
    ``.restore`` swap the shadow into the live model for EMA evaluation and
    put the raw weights back. Integer params / buffers are left untouched,
    except MoE routing ``selection_bias`` buffers: they are not averaged but
    follow the latest update, so EMA weights are always evaluated and saved
    with the routing bias of the same (training-end) step.
    """

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters()
                       if p.is_floating_point()}
        self.latest = {n: b.detach().clone() for n, b in model.named_buffers()
                       if n.endswith("moe.selection_bias")}
        self._backup = {}
        self._buffer_backup = {}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for n, p in model.named_parameters():
            s = self.shadow.get(n)
            if s is not None:
                s.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for n, b in model.named_buffers():
            latest = self.latest.get(n)
            if latest is not None:
                latest.copy_(b)

    @torch.no_grad()
    def store(self, model):
        self._backup = {n: p.detach().clone()
                        for n, p in model.named_parameters()
                        if n in self.shadow}
        self._buffer_backup = {n: b.detach().clone()
                               for n, b in model.named_buffers()
                               if n in self.latest}

    @torch.no_grad()
    def copy_to(self, model):
        for n, p in model.named_parameters():
            s = self.shadow.get(n)
            if s is not None:
                p.copy_(s)
        for n, b in model.named_buffers():
            latest = self.latest.get(n)
            if latest is not None:
                b.copy_(latest)

    @torch.no_grad()
    def restore(self, model):
        for n, p in model.named_parameters():
            b = self._backup.get(n)
            if b is not None:
                p.copy_(b)
        for n, b in model.named_buffers():
            saved = self._buffer_backup.get(n)
            if saved is not None:
                b.copy_(saved)
        self._backup = {}
        self._buffer_backup = {}


# ── Train / eval steps ───────────────────────────────────────────────

def _clip_gradients(accelerator, model, max_norm):
    """Return the pre-clip gradient norm and whether clipping was applied.

    ``max_norm=None`` uses an infinite threshold: Accelerate still computes
    the norm for diagnostics but leaves gradients unchanged.
    """
    limit = float("inf") if max_norm is None else float(max_norm)
    if limit <= 0:
        raise ValueError(f"grad_clip_norm must be positive or null, got {max_norm}")
    norm = accelerator.clip_grad_norm_(model.parameters(), limit)
    clipped = torch.isfinite(norm) & (norm > limit)
    return norm, clipped


def _new_task_sample_counts(model):
    """Return a stable zeroed counter for active task-mixture templates.

    ``FourMBrain._task_names`` contains only positive-weight tasks, in config
    order.  Dirichlet/legacy masking returns an empty mapping so its logging
    remains unchanged.
    """
    if getattr(model, "masking_scheme", None) != "task_mixture":
        return {}
    return {str(name): 0 for name in getattr(model, "_task_names", ())}


def _record_task_sample(model, counts):
    """Increment ``counts`` from the task tag emitted by ``sample_split``."""
    mode = str(getattr(model, "_last_split_mode", ""))
    if not mode.startswith("task:"):
        return
    name = mode.removeprefix("task:")
    counts[name] = counts.get(name, 0) + 1


def _format_task_sample_counts(counts):
    """Format exact per-epoch task counts and percentages for the train log."""
    total = sum(counts.values())
    parts = []
    for name, count in counts.items():
        pct = 100.0 * count / total if total else 0.0
        parts.append(f"{name}={count}({pct:.1f}%)")
    return f"total={total} " + " ".join(parts)


def _fmri_target_sampling_budget(cfg):
    """Reject an unbounded fine-query training recipe before loading data."""
    fmri = cfg.get("model", {}).get("fmri", {})
    budget = cfg.training.get("fmri_target_parent_budget")
    if budget is None:
        if (fmri.get("decoder_attention", "standard") == "cross_only"
                and fmri.get("decoder_queries_per_token", 1) > 1):
            raise ValueError("cross_only fine queries require training.fmri_target_parent_budget")
        return None
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("training.fmri_target_parent_budget must be a positive integer or null")
    if fmri.get("decoder_attention", "standard") != "cross_only":
        raise ValueError("fmri_target_parent_budget requires the cross_only fMRI decoder")
    if cfg.model.get("masking", {}).get("scheme") != "task_mixture":
        raise ValueError("fmri_target_parent_budget requires task_mixture masking")
    correlation = cfg.training.get("fmri_correlation_loss") or {}
    if float(correlation.get("weight", 0.)) != 0.:
        raise ValueError("fmri_target_parent_budget does not support the correlation auxiliary")
    return budget


def _present_roi_sampling_enabled(cfg):
    """Opt in without changing the replay of legacy training recipes."""
    enabled = cfg.training.get("present_roi_sampling", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.present_roi_sampling must be a boolean")
    if enabled:
        fmri = cfg.model.get("fmri", {})
        masking = cfg.model.get("masking", {})
        if (cfg.training.get("core5_protocol") != "single_roi_nc_v1"
                or fmri.get("partial_k_dist") != "single"
                or masking.get("scheme") != "task_mixture"
                or masking.get("core_region_probability", 0.) != 0.):
            raise ValueError("present_roi_sampling requires single_roi_nc_v1, "
                             "single-region task_mixture and core_region_probability=0")
    return enabled


def _multi_source_options(cfg):
    """Optional multi-ROI training sources for single-ROI region recipes.

    With ``probability`` a region batch shows ``k`` whole present ROIs
    (``2 <= k <= n_present - 1``; ``k_dist`` uniform or loguniform) and predicts
    every other voxel; otherwise it keeps the single-ROI source. Evaluation is
    unchanged. Every visible ROI's per-voxel read rows then receive gradients,
    rather than one ROI per step. Optional ``tasks`` limits this to the listed
    region templates (default: both xreg and xreg_image). ``probability`` may
    instead map each region template to its own probability (for example
    ``{xreg: 1.0, xreg_image: 0.5}``); its keys are then the templates, and
    ``tasks`` must be omitted. Optional ``unit: token`` keeps the visible-token
    count of those k ROIs but scatters that many tokens uniformly over the
    subject's whole brain (MAE/4M-style random masking); single-ROI batches
    are unchanged. Default ``roi`` keeps whole ROIs and the legacy draws.
    Optional ``drop_tokens: {max_fraction: f}`` keeps whole-ROI selection but,
    in every region batch of the listed templates, hides
    ``min(floor(r * n), n - 1)`` random tokens of each visible n-token ROI
    (``r ~ U(0, f)`` per batch). Hidden tokens are neither input nor target,
    and every visible ROI keeps at least one token.
    """
    options = cfg.training.get("multi_source_roi")
    if options is None:
        return None
    if not _present_roi_sampling_enabled(cfg):
        raise ValueError("training.multi_source_roi requires present_roi_sampling: true")
    if (not isinstance(options, dict) or not {"probability", "k_dist"} <= set(options)
            <= {"probability", "k_dist", "tasks", "unit", "drop_tokens"}):
        raise ValueError("training.multi_source_roi requires probability and k_dist "
                         "(optional tasks, unit, drop_tokens)")
    if options["k_dist"] not in ("uniform", "loguniform"):
        raise ValueError("training.multi_source_roi.k_dist must be uniform or loguniform")
    if options.get("unit", "roi") not in ("roi", "token"):
        raise ValueError("training.multi_source_roi.unit must be roi or token")
    unit = {"unit": str(options["unit"])} if "unit" in options else {}
    if "drop_tokens" in options:
        drop = options["drop_tokens"]
        fraction = drop.get("max_fraction") if isinstance(drop, dict) else None
        if (not isinstance(drop, dict) or set(drop) != {"max_fraction"}
                or isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not np.isfinite(fraction) or not 0 < fraction < 1):
            raise ValueError("training.multi_source_roi.drop_tokens requires max_fraction in (0, 1)")
        if options.get("unit", "roi") != "roi":
            raise ValueError("training.multi_source_roi.drop_tokens requires unit: roi")
        unit["drop_tokens"] = {"max_fraction": float(fraction)}

    def checked(value):
        if isinstance(value, bool):
            raise ValueError("training.multi_source_roi.probability must be in (0, 1]")
        value = float(value)
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError("training.multi_source_roi.probability must be in (0, 1]")
        return value

    if isinstance(options["probability"], dict):
        per_task = options["probability"]
        if "tasks" in options or not per_task or not set(per_task) <= {"xreg", "xreg_image"}:
            raise ValueError("training.multi_source_roi.probability mapping must key xreg/xreg_image "
                             "(and replaces tasks)")
        tasks = [task for task in ("xreg", "xreg_image") if task in per_task]
        return {"probability": {task: checked(per_task[task]) for task in tasks},
                "k_dist": str(options["k_dist"]), "tasks": tasks, **unit}
    resolved = {"probability": checked(options["probability"]), "k_dist": str(options["k_dist"]), **unit}
    if "tasks" in options:
        tasks = options["tasks"]
        if (not isinstance(tasks, (list, tuple)) or not tasks or len(set(tasks)) != len(tasks)
                or not set(tasks) <= {"xreg", "xreg_image"}):
            raise ValueError("training.multi_source_roi.tasks must uniquely list xreg/xreg_image")
        resolved["tasks"] = [str(task) for task in tasks]
    return resolved


def _sample_present_roi_training_plan(model, batch, split, rng, multi_source=None):
    """Choose whole present ROIs, never a missing-ROI fallback token.

    The caller's independent RNG leaves the task/template stream unchanged.
    Synchronized subject-homogeneous ranks make the same source choice. Return
    concrete parent indices before MixUp and before independent target sampling.
    """
    mode = getattr(model, "_last_split_mode", "")
    if not mode.startswith("task:xreg"):
        return split, None
    subject = torch.as_tensor(batch["subject_idx"]).reshape(-1)
    if not subject.numel() or not bool((subject == subject[0]).all()):
        raise ValueError("present ROI sampling requires a subject-homogeneous batch")
    sid = int(subject[0].item())
    groups = model._roi_token_groups_list[sid]
    present = [rid for rid, tokens in enumerate(groups) if len(tokens)]
    if len(present) < 2:
        raise ValueError("single-source ROI training requires at least two present regions")
    if (not isinstance(split, dict) or len(split["dec"]) != 1
            or split["dec"][0][0] != FourMBrain.FMRI
            or sum(n == FourMBrain.FMRI for n, _ in split["enc"]) != 1):
        raise ValueError("present ROI sampling requires an explicit region task plan")
    original = next(idx for n, idx in split["enc"] if n == FourMBrain.FMRI)
    requested = original.get("vis_rois", []) if isinstance(original, dict) else []
    legacy_missing = bool(requested) and all(not len(groups[rid]) for rid in requested)
    # Without multi-source options (or for a template outside its tasks) the
    # RNG draws are exactly the legacy ones.
    task = mode.removeprefix("task:")
    token_source = None
    if (multi_source is not None and len(present) > 2
            and task in multi_source.get("tasks", ("xreg", "xreg_image"))
            and rng.random() < (multi_source["probability"][task]
                                if isinstance(multi_source["probability"], dict)
                                else multi_source["probability"])):
        high = len(present) - 1
        if multi_source["k_dist"] == "uniform":
            k = int(rng.integers(2, high + 1))
        else:
            k = int(np.clip(np.floor(np.exp(rng.uniform(np.log(2), np.log(high + 1)))), 2, high))
        rids = sorted(int(r) for r in rng.choice(present, size=k, replace=False))
        if multi_source.get("unit", "roi") == "token":
            # Keep the k ROIs' visible-token count; draw that many tokens
            # uniformly from the subject's whole present-ROI token set.
            count = int(sum(len(groups[rid]) for rid in rids))
            pool = np.concatenate([np.asarray(groups[rid], dtype=np.int64) for rid in present])
            token_source = np.sort(rng.choice(pool, size=count, replace=False))
    else:
        rids = [int(rng.choice(present))]
    selected = np.sort(np.concatenate([np.asarray(groups[rid], dtype=np.int64) for rid in rids]))
    source = token_source if token_source is not None else selected
    dropped = None
    if (multi_source is not None and "drop_tokens" in multi_source
            and task in multi_source.get("tasks", ("xreg", "xreg_image"))):
        # Hide part of each visible ROI from the input only: targets stay the
        # tokens outside the selected ROIs, and every ROI keeps >= 1 token.
        fraction = float(rng.uniform(0.0, multi_source["drop_tokens"]["max_fraction"]))
        hidden = []
        for rid in rids:
            tokens = np.asarray(groups[rid], dtype=np.int64)
            count = min(int(np.floor(fraction * len(tokens))), len(tokens) - 1)
            if count:
                hidden.append(rng.choice(tokens, size=count, replace=False))
        dropped = np.concatenate(hidden) if hidden else np.zeros(0, dtype=np.int64)
        source = np.setdiff1d(selected, dropped)
    # Hidden tokens are not targets; otherwise the targets are all non-visible tokens.
    target = np.setdiff1d(np.arange(model.fmri_embed.num_tokens_of(sid)),
                          selected if dropped is not None else source)
    result = {**split,
              "enc": [(n, source if n == FourMBrain.FMRI else idx) for n, idx in split["enc"]],
              "dec": [(FourMBrain.FMRI, target)]}
    info = {"subject_idx": sid, "source_roi": model.roi_names[rids[0]],
            "legacy_missing_source": legacy_missing}
    if len(rids) > 1:
        # source_rois sets the count; with unit: token they are not the visible set.
        info.update(source_roi="__multi__", source_rois=[model.roi_names[r] for r in rids])
    if token_source is not None:
        info.update(source_roi="__tokens__", source_tokens=int(len(token_source)))
    if dropped is not None:
        info.update(dropped_tokens=int(len(dropped)), source_tokens=int(len(source)))
    return result, info


def _sample_training_brain_targets(model, batch, split, budget, rng, layouts):
    """Resolve this subject's targets, then sample without changing visible inputs."""
    if budget is None:
        return split, None
    from fmri_enc.training.fmri_target_sampling import sample_fmri_target_parents
    subject = batch["subject_idx"]
    if torch.is_tensor(subject):
        subject = subject.reshape(-1)
        if subject.numel() == 0 or not torch.all(subject == subject[0]):
            raise ValueError("target sampling requires a subject-homogeneous batch")
        sid = int(subject[0].item())
    else:
        sid = int(subject)
    resolved = model._resolve_split_for_subject(split, sid)
    return sample_fmri_target_parents(resolved, layouts[sid], budget, rng)


def train_one_epoch(accelerator, model, loader, optimizer, scheduler,
                    cfg, epoch, rng, ema=None, nc_by_subject=None, repeat_input=None,
                    subject_batch=None):
    """One training epoch.

    The modality split is sampled once per batch via the model's
    ``sample_split`` helper using ``rng`` (a ``numpy`` Generator seeded
    identically across ranks), so every DDP process sees the same
    encoder/decoder partition each step -- otherwise different ranks
    would touch different parameters and gradient sync would deadlock.
    """
    if cfg.training.get("linear_residual_only", False):
        # Frozen shared features must stay deterministic, while the residual
        # still builds a gradient graph through the native output weights.
        model.eval()
    else:
        model.train()
    main = accelerator.is_main_process
    mod_w = dict(cfg.training.get("modality_weights", {}))
    from fmri_enc.training.fmri_nc_loss import resolve_fmri_nc_loss, nc_weights_for_output
    nc_options = resolve_fmri_nc_loss(cfg)
    if nc_options is not None and nc_by_subject is None:
        raise ValueError('NC brain loss requires fixed per-subject weights before training')
    unwrapped = accelerator.unwrap_model(model)
    from fmri_enc.training.fourm_input_dropout import resolve_input_dropout, VisibleInputDropout
    from fmri_enc.training.fourm_task_schedule import apply_task_weight_schedule
    task_schedule_report = apply_task_weight_schedule(unwrapped, cfg, epoch)
    if main and task_schedule_report is not None:
        print("[task_weight_schedule] " + json.dumps(task_schedule_report, sort_keys=True))
    input_dropout_options = resolve_input_dropout(cfg)
    input_dropout = (None if input_dropout_options is None else VisibleInputDropout(
        unwrapped, input_dropout_options, cfg.training.seed, epoch,
        getattr(accelerator, "process_index", 0)))
    from fmri_enc.training.fourm_token_masking import resolve_token_masking, ImageTokenMasking
    token_masking_options = resolve_token_masking(cfg)
    token_masking = (None if token_masking_options is None else ImageTokenMasking(
        unwrapped, token_masking_options, cfg.training.seed, epoch))
    grad_clip_norm = cfg.training.get("grad_clip_norm", None)
    loss_sum = None
    grad_norm_sum = None
    grad_norm_max = None
    clipped_sum = None
    n_batches = 0
    n_grad_steps = 0
    log_applied_lr = cfg.get("optimizer", {}).get("scheduler") == "constant_then_cosine"
    first_applied_lr = last_applied_lr = None
    latest_grad_norm = None
    task_counts = _new_task_sample_counts(unwrapped)
    moe_layers = (unwrapped.moe_layers() if hasattr(unwrapped, "moe_layers") else [])
    from fmri_enc.training.optim import per_task_optimizer_state
    per_task_state = per_task_optimizer_state(cfg)
    if per_task_state and getattr(accelerator, "num_processes", 1) != 1:
        raise ValueError("optimizer.per_task_state supports one process only")
    if moe_layers and getattr(accelerator, "num_processes", 1) != 1:
        raise ValueError("model.moe balancing bookkeeping supports one process only")
    from fmri_enc.training.fourm_repeat_input import resolve_repeat_input
    if resolve_repeat_input(cfg) != (repeat_input is not None):
        raise ValueError("configured repeat inputs require a TRAIN-only sampler")
    if repeat_input is not None:
        repeat_input.start_epoch(epoch)
    from fmri_enc.training.fourm_subject_batch import resolve_subject_batch
    if resolve_subject_batch(cfg) != (subject_batch is not None):
        raise ValueError("configured balanced retrieval requires its TRAIN sampler")
    if subject_batch is not None:
        if getattr(accelerator, "num_processes", 1) != 1:
            raise ValueError("balanced retrieval supports one process only")
        subject_batch.start_epoch(epoch)
    source_rng, source_counts, legacy_missing_sources = None, {}, 0
    multi_source = _multi_source_options(cfg)
    multi_source_ks, dropped_counts, visible_counts = [], [], []
    if _present_roi_sampling_enabled(cfg):
        source_rng = np.random.default_rng(np.random.SeedSequence([
            int(cfg.training.seed), int(epoch), 0x53524F49]))
    target_budget = _fmri_target_sampling_budget(cfg)
    target_rng, target_layouts = None, None
    sampled_counts = {"batches": 0, "original_parent_count": 0, "selected_parent_count": 0,
                      "original_voxel_count": 0, "selected_voxel_count": 0}
    if target_budget is not None:
        from fmri_enc.training.fmri_target_sampling import make_target_sampling_rng
        target_rng = make_target_sampling_rng(int(cfg.training.seed), int(epoch))
        target_layouts = [slot.gather_tok.detach().cpu().numpy()
                          for slot in unwrapped.fmri_embed.slots]
    from fmri_enc.training.mindeye_retrieval import resolve_mindeye_schedule, apply_mindeye_mixup
    mindeye_schedule = resolve_mindeye_schedule(cfg, epoch)
    mixup_rng = None
    mixup_config = None
    if cfg.training.get("mixup") is not None:
        from fmri_enc.training.mixup import maybe_mixup_batch, resolve_mixup_config
        mixup_config = resolve_mixup_config(cfg.training.mixup)
    if mindeye_schedule is not None or (mixup_config is not None and mixup_config["probability"] > 0):
        # Independent epoch/rank stream leaves task-mask sampling unchanged.
        mixup_rng = np.random.default_rng(np.random.SeedSequence([
            int(cfg.training.seed), int(epoch),
            int(getattr(accelerator, "process_index", 0)), 0x4D4958]))
    if main and mindeye_schedule is not None:
        prediction_source = ("retrieval_preds" if getattr(
            unwrapped, "image_retrieval_head_modality", None) is not None else "preds")
        print(f"[image_retrieval] epoch={epoch} phase={mindeye_schedule['phase']} "
              f"temperature={mindeye_schedule['temperature']:.7g} prediction_source={prediction_source}")
    mixed_batches = 0
    for step, batch in enumerate(loader):
        # The train loader is intentionally NOT accelerate-prepared (the
        # SubjectBatchSampler shards itself for DDP), so move the batch to
        # the train device here. No-op when it is already on device.
        batch = send_to_device(batch, accelerator.device)
        with accelerator.accumulate(model):
            split = unwrapped.sample_split(rng)
            _record_task_sample(unwrapped, task_counts)
            balanced_retrieval = (subject_batch is not None
                                  and unwrapped._last_split_mode == "task:dec_image")
            if repeat_input is not None and not balanced_retrieval:
                batch = repeat_input.apply(batch, split, unwrapped._last_split_mode)
            if source_rng is not None:
                split, source_info = _sample_present_roi_training_plan(
                    unwrapped, batch, split, source_rng, multi_source)
                if source_info is not None and "source_rois" in source_info:
                    multi_source_ks.append(len(source_info["source_rois"]))
                if source_info is not None and "dropped_tokens" in source_info:
                    dropped_counts.append(source_info["dropped_tokens"])
                    visible_counts.append(source_info["source_tokens"])
                if source_info is not None:
                    key = str(source_info["subject_idx"])
                    counts = source_counts.setdefault(key, {})
                    name = source_info["source_roi"]
                    counts[name] = counts.get(name, 0) + 1
                    legacy_missing_sources += int(source_info["legacy_missing_source"])
            mixup = None
            if mixup_rng is not None and getattr(unwrapped, "masking_scheme", None) == "task_mixture":
                mode = getattr(unwrapped, "_last_split_mode", "")
                if mindeye_schedule is not None and mode == "task:dec_image":
                    batch, mixup = apply_mindeye_mixup(batch, mixup_rng, mindeye_schedule)
                elif mixup_config is not None:
                    batch, mixup = maybe_mixup_batch(batch, split, mode, mixup_rng, **mixup_config)
                mixed_batches += int(mixup is not None)
            sampling = None
            if target_budget is not None:
                split, sampling = _sample_training_brain_targets(
                    unwrapped, batch, split, target_budget, target_rng, target_layouts)
                if sampling is not None:
                    sampled_counts["batches"] += 1
                    for key in sampled_counts.keys() - {"batches"}:
                        sampled_counts[key] += sampling[key]
            if balanced_retrieval:
                # The ordinary anchor's MixCo above consumes the unchanged RNG
                # stream, preserving other tasks' draws. It is NOT forwarded or
                # counted as a training example. Actual blocks use an isolated
                # RNG and all gradients enter one shared optimizer step.
                out, batch, mixup = subject_batch.forward(
                    model, split, repeat_input, mindeye_schedule, accelerator.device)
            else:
                if input_dropout is not None:
                    batch = input_dropout.apply(unwrapped, batch, split)
                if token_masking is not None:
                    split = token_masking.apply(unwrapped, batch, split)
                out = model(batch, split=split)
            nc_kwargs = ({} if nc_options is None else {
                'fmri_nc_loss': nc_options,
                'fmri_noise_ceiling': nc_weights_for_output(unwrapped, out, batch, nc_by_subject)})
            loss, per_mod = compute_loss(
                out, mod_w, image_retrieval=cfg.training.get("image_retrieval_loss"),
                image_ids=batch.get("image_id"), mixup=mixup,
                mindeye_schedule=mindeye_schedule,
                fmri_correlation=cfg.training.get("fmri_correlation_loss"),
                **nc_kwargs,
                **({"fmri_mse_scale": sampling["mse_scale"]} if sampling is not None else {}))
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_norm, clipped = _clip_gradients(
                    accelerator, model, grad_clip_norm)
                latest_grad_norm = grad_norm.detach()
                value = latest_grad_norm.float()
                grad_norm_sum = (value.clone() if grad_norm_sum is None
                                 else grad_norm_sum + value)
                grad_norm_max = (value.clone() if grad_norm_max is None
                                 else torch.maximum(grad_norm_max, value))
                clipped_value = clipped.detach().float()
                clipped_sum = (clipped_value.clone() if clipped_sum is None
                               else clipped_sum + clipped_value)
                n_grad_steps += 1
            if log_applied_lr:
                last_applied_lr = [float(group["lr"]) for group in optimizer.param_groups]
                if first_applied_lr is None:
                    first_applied_lr = list(last_applied_lr)
            if per_task_state:
                # The sampled template tags this one-task batch (e.g. "task:xreg").
                getattr(optimizer, "optimizer", optimizer).set_task(
                    getattr(unwrapped, "_last_split_mode", None))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if moe_layers and accelerator.sync_gradients:
                unwrapped.moe_after_optimizer_step(getattr(unwrapped, "_last_split_mode", "?"))
            if ema is not None and accelerator.sync_gradients:
                ema.update(unwrapped)
        loss_value = loss.detach().float()
        loss_sum = (loss_value.clone() if loss_sum is None
                    else loss_sum + loss_value)
        n_batches += 1
        if main and step % cfg.training.log_every == 0:
            parts = ", ".join(f"{n}={v.item():.3f}" for n, v in per_mod.items())
            # Per-modality visible (encoder) / masked (decoder) token counts.
            pieces = out.get("pieces", {"enc": [], "dec": []})
            vis, msk = {}, {}
            for n, c in pieces["enc"]:
                vis[n] = vis.get(n, 0) + c
            for n, c in pieces["dec"]:
                msk[n] = msk.get(n, 0) + c
            # The masking mode ACTUALLY sampled this step (dirichlet(a=..) /
            # region->region / whole:{encoding,decoding,mixed} / *(fixed) /
            # +cap:{in,tgt}), tagged by sample_split -- not inferred from the
            # resulting shape (which lumped the caption rider into "image" and
            # mislabeled clean enc/dec steps as "masking").
            mode = getattr(unwrapped, "_last_split_mode", "?")
            grad_text = ("" if latest_grad_norm is None else
                         f"  grad_norm={latest_grad_norm.item():.3f}")
            memory_text = (f"  cuda_peak_gib={torch.cuda.max_memory_allocated(accelerator.device) / 2**30:.3f}"
                           if target_budget is not None and accelerator.device.type == "cuda" else "")
            counts = "  ".join(
                f"{n} {vis.get(n, 0)}v/{msk.get(n, 0)}m"
                for n in (list(unwrapped.modality_order) + [unwrapped.CAPTION])
                if n in vis or n in msk)
            print(f"  epoch {epoch:3d} step {step:4d}  {mode:<28s} "
                  f"loss={loss.item():.4f} [{parts}]  {counts}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}{grad_text}{memory_text}")
    if main and first_applied_lr is not None:
        report = {"epoch": epoch, "batches": n_batches,
                  "first_applied_lr": first_applied_lr,
                  "last_applied_lr": last_applied_lr,
                  "next_lr": [float(group["lr"]) for group in optimizer.param_groups]}
        with (Path(cfg.output.dir) / "learning_rate.jsonl").open("a") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")
        print("[learning_rate] " + json.dumps(report, sort_keys=True))
    if main and n_batches and n_grad_steps:
        print(
            f"[train_stats] epoch={epoch} "
            f"mean_loss={(loss_sum / n_batches).item():.7g} "
            f"grad_norm_mean={(grad_norm_sum / n_grad_steps).item():.7g} "
            f"grad_norm_max={grad_norm_max.item():.7g} "
            f"clip_frac={(clipped_sum / n_grad_steps).item():.7g}")
    if main and task_counts:
        # Task choice is synchronized across DDP ranks, so the main process's
        # counter is the exact categorical draw history for this epoch.
        print(f"[task_counts] epoch={epoch} "
              f"{_format_task_sample_counts(task_counts)}")
    if moe_layers:
        moe_report = unwrapped.moe_epoch_report()
        if main:
            for name, layer in moe_report.items():
                print(f"[moe] epoch={epoch} layer={name} "
                      f"max_over_mean={layer['max_over_mean']:.3f} "
                      f"entropy_deficit={layer['entropy_deficit']:.4f} "
                      f"dead={layer['dead_experts']} nmi_task={layer['nmi_tag']:.4f}")
            with (Path(cfg.output.dir) / "moe_routing.jsonl").open("a") as stream:
                stream.write(json.dumps({"epoch": epoch, "layers": moe_report},
                                        sort_keys=True) + "\n")
    if main and source_rng is not None:
        print(f"[single_roi_sampling] epoch={epoch} distribution=uniform_present_roi "
              f"legacy_missing_source_draws_avoided={legacy_missing_sources} "
              f"counts={json.dumps(source_counts, sort_keys=True)}")
        if multi_source is not None:
            print(f"[multi_source_roi] epoch={epoch} options={json.dumps(multi_source, sort_keys=True)} "
                  f"multi_batches={len(multi_source_ks)} "
                  f"mean_k={float(np.mean(multi_source_ks)) if multi_source_ks else 0.:.2f}"
                  + (f" drop_batches={len(dropped_counts)} mean_dropped_tokens="
                     f"{float(np.mean(dropped_counts)):.2f} mean_visible_tokens="
                     f"{float(np.mean(visible_counts)):.2f}" if dropped_counts else ""))
    if main and mixup_rng is not None:
        settings = (f"dec_image={mindeye_schedule['phase']} other_tasks={mixup_config}"
                    if mindeye_schedule is not None else
                    f"alpha={mixup_config['alpha']:g} probability={mixup_config['probability']:g}")
        print(f"[mixup] epoch={epoch} mixed_batches={mixed_batches}/{n_batches} {settings}")
    if main and target_budget is not None:
        print(f"[fmri_target_sampling] epoch={epoch} parent_budget={target_budget} "
              f"counts={json.dumps(sampled_counts, sort_keys=True)} estimator=full_target_voxel_mse")
    if main and input_dropout is not None:
        report = {"epoch": epoch, **input_dropout.epoch_report()}
        with (Path(cfg.output.dir) / "input_dropout.jsonl").open("a") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")
        print("[input_dropout] " + json.dumps(report, sort_keys=True))
    if main and token_masking is not None:
        report = {"epoch": epoch, **token_masking.epoch_report()}
        with (Path(cfg.output.dir) / "token_masking.jsonl").open("a") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")
        print("[token_masking] " + json.dumps(report, sort_keys=True))
    if main and repeat_input is not None:
        report = {"epoch": epoch, **repeat_input.epoch_report()}
        with (Path(cfg.output.dir) / "retrieval_repeat_input.jsonl").open("a") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")
        print("[retrieval_repeat_input] " + json.dumps(report, sort_keys=True))
    if main and subject_batch is not None:
        report = {"epoch": epoch, **subject_batch.epoch_report()}
        with (Path(cfg.output.dir) / "retrieval_subject_batch.jsonl").open("a") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")
        print("[retrieval_subject_batch] " + json.dumps(report, sort_keys=True))
    return task_counts


@torch.no_grad()
def evaluate_split(accelerator, model, loader, encoder_set, decoder_set, *, use_retrieval_head=False):
    """Run one fixed ``(encoder_set, decoder_set)`` split over the loader.

    Returns ``{name: (pred, target)}`` as numpy arrays for every modality
    in ``decoder_set``. One call covers both headline framings:

    * encoding -- ``encoder_set=<all images>, decoder_set=['fmri']``
    * decoding -- ``encoder_set=['fmri'], decoder_set=<all images>``

    Retrieval callers opt into the declared image projector. The default
    remains raw feature regression for MSE/R-squared diagnostics.
    """
    model.eval()
    unwrapped = accelerator.unwrap_model(model)
    projected_modality = (getattr(unwrapped, "image_retrieval_head_modality", None)
                          if use_retrieval_head else None)
    buffers = {n: ([], []) for n in decoder_set}
    for batch in loader:
        out = unwrapped.predict(batch, encoder_set, decoder_set)
        for n in decoder_set:
            if n == projected_modality:
                if n not in out.get("retrieval_preds", {}):
                    raise ValueError("retrieval evaluation requires a whole absent-image projection")
                p = out["retrieval_preds"][n]
            else:
                p = out["preds"][n]
            t = out["targets"][n]
            p, t = accelerator.gather_for_metrics((p, t))
            buffers[n][0].append(p.float().cpu())
            buffers[n][1].append(t.float().cpu())
    return {n: (torch.cat(ps).numpy(), torch.cat(ts).numpy())
            for n, (ps, ts) in buffers.items()}


@torch.no_grad()
def evaluate_plan(accelerator, model, loader, plan):
    """Run a plan dict (``{"enc": [(name, idx)], "dec": [...]}``) over the
    loader. A partial-fMRI decoder piece is scattered from token space
    back to full ``(B, V)`` voxel space (non-target voxels = 0).

    Returns ``({name: (pred, target)}, covered_voxels)`` where
    ``covered_voxels`` is the held-out voxel index for the fMRI target
    (``None`` if fMRI is not a partial decoder piece)."""
    model.eval()
    unwrapped = accelerator.unwrap_model(model)
    dec_names = [n for n, _ in plan["dec"]]
    buffers = {n: ([], []) for n in dec_names}
    covered = None
    for batch in loader:
        out = unwrapped.predict_plan(batch, plan)
        for n, _ in plan["dec"]:
            if n == FourMBrain.FMRI and out["fmri_tgt_idx"] is not None:
                # Multi-subject head scatters via the active subject's slot
                # (uniform within a batch); single-subject head takes none.
                if getattr(unwrapped, "multi_subject", False):
                    si = batch["subject_idx"]
                    sid = int(si[0].item()) if torch.is_tensor(si) else int(si)
                    pv, cov = unwrapped.fmri_head.scatter_tokens(
                        out["preds"][n], out["fmri_tgt_idx"],
                        unwrapped.fmri_embed.slots[sid])
                else:
                    pv, cov = unwrapped.fmri_head.scatter_tokens(
                        out["preds"][n], out["fmri_tgt_idx"])
                covered = cov
                p, t = pv, batch["fmri"]
            else:
                p, t = out["preds"][n], out["targets"][n]
            p, t = accelerator.gather_for_metrics((p, t))
            buffers[n][0].append(p.float().cpu())
            buffers[n][1].append(t.float().cpu())
    raw = {n: (torch.cat(ps).numpy(), torch.cat(ts).numpy())
           for n, (ps, ts) in buffers.items()}
    return raw, (covered.cpu().numpy() if covered is not None else None)


def _flat_r2(pred, target):
    """Mean / median signed R^2 over columns of a (last-axis-flattened) array."""
    if pred.ndim > 2:
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)
    r = pearson_per_column(target, pred)
    r2 = signed_r2(r)
    return float(np.nanmean(r2)), float(np.nanmedian(r2))


def _fmri_metric_summary(m):
    """JSON-serializable subset of :func:`compute_metrics` for fmri targets."""
    return {
        "mean_r2": m["overall_mean_r2"],
        "median_r2": m["overall_median_r2"],
        "mean_r2_normalized": m["overall_mean_r2_normalized"],
        "median_r2_normalized": m["overall_median_r2_normalized"],
        "pooled_r2_normalized": m["overall_pooled_r2_normalized"],
        "per_roi_mean_r2": m["per_roi_mean"],
        "per_roi_median_r2": m["per_roi"],
        "per_roi_mean_r2_normalized": m["per_roi_mean_norm"],
        "per_roi_median_r2_normalized": m["per_roi_norm"],
        "per_roi_pooled_r2_normalized": m["per_roi_norm_pooled"],
    }


# ── NSD-style per-image-averaged test eval (shared with src/test_fourm.py) ──

def _fmri_summary_full(m):
    """``_fmri_metric_summary`` + the per-stim aggregates attached by
    :func:`_avg_metrics` (mean / median signed R^2 across stimuli and
    the NC-weighted variant).
    """
    s = _fmri_metric_summary(m)
    for k in ("per_stim_mean_r2", "per_stim_median_r2",
              "per_stim_mean_r2_nc_weighted", "per_stim_median_r2_nc_weighted"):
        if k in m:
            s[k] = m[k]
    return s


def _avg_metrics(raw, inverse, counts, bundle):
    """Per-image averaging then :func:`compute_metrics` / :func:`_flat_r2`
    per target.

    Within a group the model's predictions are constant when the input is
    image-conditional (constant per image), and ensemble across repeats
    when the input includes fMRI (varies per trial). Targets are constant
    for image-target columns and denoised across repeats for fMRI targets
    -- this denoising is the whole point of the per-image protocol.

    For fMRI targets we also attach per-stimulus aggregates: cross-voxel
    signed R^2 (and an NC-weighted variant) computed once per image, then
    averaged / median'd across images. Complementary to the standard
    voxel-encoding R^2 (which averages across voxels instead).
    """
    from fmri_enc.training.metrics import (group_by_image_mean,
                                           per_stimulus_signed_r2)
    out = {}
    for name, (pred, tgt) in raw.items():
        pred_img = group_by_image_mean(pred, inverse, counts)
        tgt_img = group_by_image_mean(tgt, inverse, counts)
        if name == FourMBrain.FMRI:
            m = compute_metrics(pred_img, tgt_img, bundle)
            r2_stim, r2_stim_nc = per_stimulus_signed_r2(
                pred_img, tgt_img, nc=bundle.nc)
            m["per_stim_r2"] = r2_stim
            m["per_stim_r2_nc_weighted"] = r2_stim_nc
            m["per_stim_mean_r2"] = float(np.nanmean(r2_stim))
            m["per_stim_median_r2"] = float(np.nanmedian(r2_stim))
            m["per_stim_mean_r2_nc_weighted"] = float(np.nanmean(r2_stim_nc))
            m["per_stim_median_r2_nc_weighted"] = float(
                np.nanmedian(r2_stim_nc))
            out[name] = m
        else:
            mean_r2, median_r2 = _flat_r2(pred_img, tgt_img)
            pred_flat = pred_img.reshape(pred_img.shape[0], -1)
            tgt_flat = tgt_img.reshape(tgt_img.shape[0], -1)
            r2_stim, _ = per_stimulus_signed_r2(pred_flat, tgt_flat)
            out[name] = {
                "mean_r2": mean_r2,
                "median_r2": median_r2,
                "per_stim_mean_r2": float(np.nanmean(r2_stim)),
                "per_stim_median_r2": float(np.nanmedian(r2_stim)),
            }
    return out


def run_retrieval_eval(by_source_raw, image_modalities, inverse, gcounts,
                       out_dir, cfg, prefix="[4m]", ks=(1, 5, 10),
                       image_ids=None, ckpt_info=None, image_retrieval_head=None):
    """Full-set retrieval from the fMRI -> image decode, two representations.

    Reuses the already-computed ``by_source_raw[fmri]`` predictions (fMRI
    as the SOLE encoder input -- the decoding direction); no extra forward
    pass. The decoded and ground-truth patch tokens (``(N, P, D)`` per
    modality, per-image averaged) are each scored two ways against the
    full test gallery:

    * ``pool`` -- mean over patches -> ``(N, D)`` global descriptor (the
      denoised representation; matches the pooled ridge decode target).
    * ``flat`` -- every patch flattened -> ``(N, P*D)`` (keeps spatial
      structure; tests whether pooling discards discriminative detail --
      the 4M model predicts full patch grids, unlike the pooled ridge
      decode which predicts the pooled vector directly).

    Each representation adds a ``concat`` row (every modality concatenated)
    when there is >1 modality. Prints one table per representation with
    chance levels, writes ``retrieval_summary.json``, returns the summary
    dict. Call from inside the main-process guard.
    """
    from fmri_enc.training.metrics import group_by_image_mean

    fmri_decode = by_source_raw.get(FourMBrain.FMRI)
    if fmri_decode is None:
        return None

    # Per-image-averaged (N, P, D) decoded + GT tokens per modality.
    tokens = {}
    for name in image_modalities:
        pred, tgt = fmri_decode[name]                    # (N, P, D)
        pred = group_by_image_mean(pred, inverse, gcounts)
        tgt = group_by_image_mean(tgt, inverse, gcounts)
        tokens[name] = (pred, tgt)

    primary_modality = cfg.get("evaluation", {}).get("image_modality", "dinov3")
    if primary_modality not in tokens:
        if len(tokens) != 1:
            raise ValueError("evaluation.image_modality must name the primary image target")
        primary_modality = next(iter(tokens))
    query_outcomes = {}

    def _retrieval_for(reduce, representation):
        """Score per modality + concat under one patch reduction fn."""
        feats = {name: (reduce(p), reduce(t)) for name, (p, t) in tokens.items()}
        order = list(image_modalities)
        res = {}
        for name in order:
            if representation == "flat" and name == primary_modality:
                res[name], outcomes = retrieval_metrics(
                    *feats[name], ks=ks, return_per_query=True)
                query_outcomes.update(outcomes["forward"])
            else:
                res[name] = retrieval_metrics(*feats[name], ks=ks)
        if len(order) > 1:
            pred_cat = np.concatenate([feats[n][0] for n in order], axis=1)
            tgt_cat = np.concatenate([feats[n][1] for n in order], axis=1)
            res["concat"] = retrieval_metrics(pred_cat, tgt_cat, ks=ks)
            order = order + ["concat"]
        return res, order

    reps = (
        ("pool", "mean-pooled patches", lambda a: a.mean(axis=1)),
        ("flat", "flattened patch tokens", lambda a: a.reshape(a.shape[0], -1)),
    )
    by_representation = {}
    for how, label, reduce in reps:
        res, order = _retrieval_for(reduce, how)
        n = res[order[0]]["n_gallery"]
        for line in format_retrieval_table(
                res, order, n, ks=ks,
                title=f"full-set retrieval  (fMRI -> image, {label})"):
            print(f"{prefix} {line}")
        print("")
        by_representation[how] = res

    n = by_representation["pool"][image_modalities[0]]["n_gallery"]
    summary = {
        "subject": cfg.subject,
        "split": cfg.data.split,
        "eval": "full_set_retrieval",
        "direction_decode": "fmri -> image",
        "representations": {
            "pool": "mean over patch tokens, L2-normalized, cosine sim",
            "flat": "all patch tokens flattened, L2-normalized, cosine sim",
        },
        "n_gallery": int(n),
        "chance": retrieval_chance(n, ks),
        "by_representation": by_representation,
        "scorer_version": RETRIEVAL_SCORER_VERSION,
        "checkpoint": _eval_checkpoint_metadata(ckpt_info),
        "image_retrieval_head": image_retrieval_head,
        "retrieval_prediction_source": "retrieval_preds" if image_retrieval_head else "preds",
        "retrieval_gallery": "raw_cached_image_tokens",
        "primary": {"modality": primary_modality, "representation": "flat",
                    "direction": "forward", "metric": "top1"},
    }
    if image_ids is not None:
        labels = np.asarray(image_ids).astype(str).tolist()
        if len(labels) != n or len(set(labels)) != n:
            raise ValueError("retrieval image IDs must be unique and match the gallery")
        summary["image_ids"] = labels
        rows = [{"image_id": label,
                 **{key: float(values[i]) for key, values in query_outcomes.items()}}
                for i, label in enumerate(labels)]
        with open(out_dir / "dec_image_per_image.json", "w") as f:
            json.dump(rows, f, indent=2)
        summary["per_image_artifact"] = "dec_image_per_image.json"
    if cfg.get("evaluation", {}).get("save_retrieval_similarity", False):
        if image_ids is None:
            raise ValueError("Saving retrieval similarity requires gallery image IDs.")
        from fmri_enc.training.metrics import cosine_similarity_matrix

        pred, target = (a.reshape(a.shape[0], -1) for a in tokens[primary_modality])
        similarity = cosine_similarity_matrix(pred, target)
        path = out_dir / "dec_image_similarity.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, similarity=similarity.astype(np.float32),
                                image_ids=np.asarray(image_ids).astype(str),
                                query="fmri_decoded", gallery=f"raw_{primary_modality}_flat")
        summary["similarity_artifact"] = path.name
    with open(out_dir / "retrieval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{prefix} wrote {out_dir / 'retrieval_summary.json'}")
    return summary


def _eval_checkpoint_metadata(info=None):
    """Small JSON-safe identity shared by every task from one weight snapshot."""
    info = info or {}
    metadata = {"path": str(info.get("path", "")), "epoch": info.get("epoch"),
                "weights": info.get("weights", "ema" if info.get("ema") else "raw")}
    for name in ("sha256", "val_metric", "best_val_score", "selection_definition",
                 "selection_tie_break_score", "selection_primary_scores", "selection_score_provenance", "selection_eligibility", "model_runtime",
                 "initialization", "epoch_provenance", "epoch_semantics", "data_split",
                 "readout_calibration", "raw_best_epoch", "ema_decay", "training_target_sampling",
                 "native_shared_linear_calibration",
                 "training_task_weight_schedule", "training_lr_schedule",
                 "training_input_dropout", "training_token_masking"):
        if name in info:
            metadata[name] = copy.deepcopy(info[name])
    return metadata


def _print_per_image_avg_results(prefix, fmri_metrics, by_source_metrics,
                                 modality_names, image_modalities,
                                 n_test_trials, n_unique, mean_reps):
    """Print the [A] / [B] / by_source blocks (same layout as test_fourm.py)."""
    fm = fmri_metrics
    print("")
    print(f"{prefix} ============================================================")
    print(f"{prefix}  encoding direction:  images -> fmri")
    print(f"{prefix}  preprocessing:  {n_test_trials} trials -> {n_unique} "
          f"stimuli (betas averaged across repeats per stimulus, "
          f"mean {mean_reps:.1f} reps/stim)")
    print(f"{prefix} ============================================================")
    print("")
    print(f"{prefix} [A] voxel-encoding R^2")
    print(f"{prefix}     how:  per voxel, Pearson r across stimuli  ->  "
          "signed R^2  ->  AGGREGATE OVER VOXELS")
    print(f"{prefix}     raw      :  mean = {fm['overall_mean_r2']:+.4f}   "
          f"median = {fm['overall_median_r2']:+.4f}")
    print(f"{prefix}     NC-norm  :  mean = {fm['overall_mean_r2_normalized']:+.4f}   "
          f"median = {fm['overall_median_r2_normalized']:+.4f}   "
          f"(per-voxel R^2 / NC, then aggregated)")
    print(f"{prefix}     per-ROI raw mean :  " + "   ".join(
        f"{g}={v:+.4f}" for g, v in fm["per_roi_mean"].items()))
    print(f"{prefix}     per-ROI pooled   :  " + "   ".join(
        f"{g}={v:+.4f}" for g, v in fm["per_roi_norm_pooled"].items())
          + "   (sum R^2 / sum NC inside ROI)")
    print("")
    print(f"{prefix} [B] per-stimulus pattern R^2")
    print(f"{prefix}     how:  per stimulus, Pearson r across voxels  ->  "
          "signed R^2  ->  AGGREGATE OVER STIMULI")
    print(f"{prefix}     raw          :  mean = {fm['per_stim_mean_r2']:+.4f}   "
          f"median = {fm['per_stim_median_r2']:+.4f}")
    print(f"{prefix}     NC-weighted  :  mean = {fm['per_stim_mean_r2_nc_weighted']:+.4f}   "
          f"median = {fm['per_stim_median_r2_nc_weighted']:+.4f}   "
          f"(voxels weighted by max(NC, 0) inside r)")
    print("")
    print(f"{prefix} ============================================================")
    print(f"{prefix}  cross-direction framings  (one modality as sole encoder input)")
    print(f"{prefix}    [A] = AGGREGATE OVER VOXELS (fmri target) or "
          "TOKEN FEATURES (img target)")
    print(f"{prefix}    [B] = AGGREGATE OVER STIMULI  "
          "(per-stim R^2 averaged across stimuli)")
    print(f"{prefix} ============================================================")
    for src in modality_names:
        role = "decoding   " if src == FourMBrain.FMRI else "partial-enc"
        a_parts, b_parts = [], []
        for tgt, m in by_source_metrics[src].items():
            if tgt == FourMBrain.FMRI:
                a_parts.append(
                    f"fmri R^2={m['overall_mean_r2']:+.4f} "
                    f"(NC-norm={m['overall_mean_r2_normalized']:+.4f})")
                b_parts.append(
                    f"fmri R^2={m['per_stim_mean_r2']:+.4f} "
                    f"(NC-w={m['per_stim_mean_r2_nc_weighted']:+.4f})")
            else:
                a_parts.append(f"{tgt} R^2={m['mean_r2']:+.4f}")
                b_parts.append(f"{tgt} R^2={m['per_stim_mean_r2']:+.4f}")
        print(f"{prefix}   {role}  input={src:<7} ->")
        print(f"{prefix}     [A]:  " + "   ".join(a_parts))
        print(f"{prefix}     [B]:  " + "   ".join(b_parts))
    print("")


def _build_eval_loader(accelerator, bundle, test_idx, cfg, subject_idx=None):
    """Build + device-prepare the input-side per-image test loader.

    Each stimulus's repeated betas are averaged into one denoised sample
    (:class:`ImageAvgFourMDataset`) and forwarded once -- the MindEye /
    MinD-Vis protocol. No single-trial forwarding. Returns
    ``(loader, grouping)`` where ``grouping`` is the identity grouping
    (already one row per image) that :func:`_avg_metrics` consumes.

    ``subject_idx`` tags every item for the multi-subject model (one
    subject per eval loader); ``None`` for the single-subject path."""
    mask = np.zeros(len(bundle.trials), dtype=bool)
    mask[test_idx] = True
    ds = ImageAvgFourMDataset(bundle, mask, subject_idx=subject_idx)
    grouping = (np.arange(len(ds)), np.ones(len(ds)))
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False,
                        num_workers=cfg.training.num_workers, drop_last=False,
                        pin_memory=True)
    return accelerator.prepare(loader), grouping


def run_per_image_avg_test_eval(accelerator, model, bundle,
                                test_idx, image_modalities, modality_names,
                                cfg, ckpt_info=None,
                                out_name="test_avg_summary.json",
                                prefix="[4m]", subject_idx=None):
    """NSD-style per-image-averaged test eval -- run + print + save.

    Runs the encoding direction plus all by_source framings, computes the
    [A]/[B] metrics, prints them, and writes ``test_avg_summary.json`` +
    per-voxel-avg / per-stim arrays + the per-image-avg brain map and
    per-ROI bar figure.

    Averaging is **input-side** (MindEye / MinD-Vis): each stimulus's
    repeated betas are averaged into one denoised sample, forwarded once
    (no single-trial forwarding). See :func:`_build_eval_loader`.

    Called automatically at end of :func:`train_and_evaluate_multi`.
    Returns the summary dict (or ``None`` on non-main processes).
    """
    main = accelerator.is_main_process
    out_dir = Path(cfg.output.dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # Per-image grouping (for reporting repeats/image).
    test_labels = bundle.trials["label"].astype(str).to_numpy()[test_idx]
    img_labels, _, counts = np.unique(
        test_labels, return_inverse=True, return_counts=True)
    n_unique = len(img_labels)

    # Input-side eval loader (one betas-averaged sample per stimulus) +
    # the identity grouping that _avg_metrics consumes.
    eval_loader, (inverse, gcounts) = _build_eval_loader(
        accelerator, bundle, test_idx, cfg, subject_idx=subject_idx)
    if main:
        print(f"{prefix} per-image-avg test (input-side): "
              f"{len(test_labels)} trials -> {n_unique} unique stimuli "
              f"(repeats/image: min={int(counts.min())} "
              f"max={int(counts.max())} mean={counts.mean():.1f})")

    # Run framings.
    if main:
        print(f"{prefix} eval (per-image avg): images -> fmri ...")
    enc_raw = evaluate_split(accelerator, model, eval_loader,
                             encoder_set=image_modalities,
                             decoder_set=[FourMBrain.FMRI])
    by_source_raw = {}
    for src in modality_names:
        targets = [m for m in modality_names if m != src]
        if main:
            print(f"{prefix} eval (per-image avg): {src} -> {targets} ...")
        by_source_raw[src] = evaluate_split(
            accelerator, model, eval_loader,
            encoder_set=[src], decoder_set=targets)

    retrieval_runtime = _image_retrieval_runtime(accelerator.unwrap_model(model))
    retrieval_sources = by_source_raw
    if retrieval_runtime:
        # Keep the raw-head feature diagnostics above. The extra projected
        # pass must run on all ranks before the main-process reporting guard.
        retrieval_sources = {FourMBrain.FMRI: evaluate_split(
            accelerator, model, eval_loader, encoder_set=[FourMBrain.FMRI],
            decoder_set=image_modalities, use_retrieval_head=True)}

    if not main:
        return None

    # Per-image averaging + metrics.
    enc_metrics_dict = _avg_metrics(enc_raw, inverse, gcounts, bundle)
    fmri_metrics = enc_metrics_dict[FourMBrain.FMRI]
    enc_error = enc_raw[FourMBrain.FMRI][0].astype(np.float64) - enc_raw[FourMBrain.FMRI][1]
    by_source_metrics = {
        src: _avg_metrics(by_source_raw[src], inverse, gcounts, bundle)
        for src in by_source_raw
    }

    _print_per_image_avg_results(
        prefix, fmri_metrics, by_source_metrics,
        modality_names, image_modalities,
        len(test_labels), n_unique, counts.mean())

    # Raw cached gallery; the prediction head follows checkpoint identity.
    retrieval = run_retrieval_eval(
        retrieval_sources, image_modalities, inverse, gcounts,
        out_dir, cfg, prefix=prefix, image_ids=img_labels, ckpt_info=ckpt_info,
        image_retrieval_head=retrieval_runtime.get("image_retrieval_head"))

    prediction_artifact = None
    if cfg.get("evaluation", {}).get("save_predictions", False):
        prediction_artifact = "enc_image_predictions.npz"
        pred, target = enc_raw[FourMBrain.FMRI]
        np.savez(out_dir / prediction_artifact, prediction=pred, target=target,
                 image_ids=img_labels.astype(str), nc=bundle.nc)

    if cfg.get("evaluation", {}).get("save_image_predictions", False):
        # Preserve the raw output coordinates for feature-fidelity analysis.
        # Retrieval may use another head; its scores do not replace these metrics.
        for name in image_modalities:
            pred, target = by_source_raw[FourMBrain.FMRI][name]
            if (pred.shape != target.shape or pred.ndim != 3
                    or len(pred) != n_unique):
                raise ValueError("image feature diagnostics require aligned (images, patches, channels)")
            geometry = _decoding_geometry_metrics(pred, target)
            patch_cosines = []
            for prediction_row, target_row in zip(pred, target):
                p, t = prediction_row.astype(np.float64), target_row.astype(np.float64)
                denom = np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1)
                cosines = np.divide(np.sum(p * t, axis=-1), denom,
                                    out=np.zeros_like(denom), where=denom > 0)
                patch_cosines.append(float(np.clip(cosines, -1., 1.).mean()))
            geometry["mean_patch_cosine"] = float(np.mean(patch_cosines))
            feature_artifact = f"dec_image_{name}_predictions.npz"
            np.savez(out_dir / feature_artifact, prediction=pred, target=target,
                     image_ids=img_labels.astype(str))
            with (out_dir / f"dec_image_{name}_geometry.json").open("w") as stream:
                json.dump({"checkpoint": _eval_checkpoint_metadata(ckpt_info),
                           "prediction_source": "preds", "modality": name,
                           "shape": list(pred.shape), "image_ids": img_labels.tolist(),
                           "features": feature_artifact, "metrics": geometry,
                           "patch_cosine_zero_norm_policy": "zero"},
                          stream, indent=2, allow_nan=False)
            print(f"{prefix} image feature geometry {name}: {json.dumps(geometry)}")

    # Save arrays + figures + brain map.
    np.save(out_dir / "r2_per_voxel_avg.npy", fmri_metrics["r2"])
    np.save(out_dir / "r2_normalized_avg.npy", fmri_metrics["r2_normalized"])
    np.save(out_dir / "r2_per_stim.npy", fmri_metrics["per_stim_r2"])
    np.save(out_dir / "r2_per_stim_nc_weighted.npy",
            fmri_metrics["per_stim_r2_nc_weighted"])
    np.save(out_dir / "r2_per_stim_labels.npy", img_labels.astype(str))

    viz.bar_r2_per_roi(
        fmri_metrics["per_roi"], fmri_metrics["per_roi_norm"],
        out_dir / "figures" / "r2_per_roi_avg.png", cfg.data.split)

    try:
        sub = setup_subject(cfg.data.data_dir, cfg.subject)
        sub.to_nifti(fmri_metrics["r2"],
                     str(out_dir / "r2_map_avg.nii.gz"),
                     mask=bundle.voxel_mask,
                     mask_source=cfg.data.get("mask_source", "rsquare"))
        print(f"{prefix} wrote r2_map_avg.nii.gz")
    except Exception as exc:
        print(f"{prefix} brain-map export skipped: {exc}")

    ev = np.zeros(bundle.betas.shape[1], bool)
    for g in EARLY_VISUAL:
        gm = bundle.group_voxel_masks.get(g)
        if gm is not None:
            ev |= gm
    frac_pos = float(np.nanmean(fmri_metrics["r2"][ev] > 0))
    print(f"{prefix} early-visual voxels with R^2 > 0: {frac_pos*100:.1f}%")

    info = ckpt_info or {}
    val_metric = info.get("val_metric")
    best_val_score = info.get("best_val_score")
    legacy_enc_score = info.get("best_val_fmri_mean_r2")
    if val_metric is None and legacy_enc_score is not None:
        val_metric = "encoding"
    if best_val_score is None:
        best_val_score = legacy_enc_score
    selection_metadata = _selection_summary_metadata(
        val_metric, best_val_score,
        legacy_encoding_key="best_val_fmri_mean_r2")
    summary = {
        "subject": cfg.subject,
        "model": "fourm_brain",
        "ckpt": str(info.get("path", "")) or None,
        "ckpt_epoch": (info.get("epoch")
                       if isinstance(info.get("epoch"), int) else None),
        **selection_metadata,
        "split": cfg.data.split,
        "eval_mode": "per_image_averaged",
        "avg_mode": "input",
        "image_ids": img_labels.astype(str).tolist(),
        "checkpoint": _eval_checkpoint_metadata(ckpt_info),
        "prediction_artifact": prediction_artifact,
        "n_test_trials": int(len(test_labels)),
        "n_test_images": int(n_unique),
        "repeats_per_image": {
            "min": int(counts.min()),
            "max": int(counts.max()),
            "mean": float(counts.mean()),
        },
        "encoding": {
            "encoder_set": list(image_modalities),
            "decoder_set": ["fmri"],
            "fmri": {
                **_fmri_summary_full(fmri_metrics),
                "early_visual_frac_r2_positive": frac_pos,
                "mse": float(np.mean(enc_error ** 2)),
                "mae": float(np.mean(np.abs(enc_error))),
                "n_finite_voxel_scores": int(np.isfinite(fmri_metrics["r2"]).sum()),
            },
        },
        "by_source": {
            src: {
                "encoder_set": [src],
                "decoder_set": list(by_source_metrics[src].keys()),
                **{tgt: (_fmri_summary_full(m)
                         if tgt == FourMBrain.FMRI else m)
                   for tgt, m in by_source_metrics[src].items()},
            }
            for src in by_source_metrics
        },
        "retrieval": retrieval,
    }
    with open(out_dir / out_name, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{prefix} wrote {out_dir / out_name}")
    return summary


def build_caption_eval_tools(cfg, accelerator, semantic=True):
    """Caption-eval plumbing shared by the trainer's end-of-run eval and
    ``test_fourm``: a tokenizer (to decode generated ids) + an mpnet sentence
    embedder (for the semantic-retrieval metric). Returns ``(tokenizer,
    embedder)``; ``embedder`` is ``None`` when its weights are unavailable
    (offline)."""
    from fmri_enc.data.captions import build_tokenizer
    ccfg = cfg.data.modalities.get("caption", {})
    tokenizer, _ = build_tokenizer(ccfg.get(
        "tokenizer_name", "sentence-transformers/all-mpnet-base-v2"))
    embedder = None
    if not semantic:
        return tokenizer, embedder
    try:
        embedder = MpnetEmbedder(name=ccfg.get(
            "tokenizer_name", "sentence-transformers/all-mpnet-base-v2"),
            device=str(accelerator.device))
    except Exception as exc:                       # offline / weights absent
        if accelerator.is_main_process:
            print(f"[4m] semantic-retrieval embedder unavailable: {exc}")
    return tokenizer, embedder


def write_caption_aggregate(caption_summaries, out_dir, prefix="[4m-multi]",
                            extra=None):
    """Mean-over-subjects caption metrics -> ``caption_summary.json`` + a
    printed headline; returns the mean dict. ``extra`` adds top-level JSON
    fields (e.g. ``ckpt``). Shared by the trainer and ``test_fourm``."""
    keys = sorted({k for c in caption_summaries.values() for k in c["metrics"]})
    cap_mean = {k: float(np.mean([c["metrics"][k]
                                  for c in caption_summaries.values()
                                  if k in c["metrics"]])) for k in keys}
    doc = {"model": "fourm_brain", "decoding": "fmri->caption",
           "subjects": list(caption_summaries), **(extra or {}),
           "mean_over_subjects": cap_mean,
           "per_subject": {s: caption_summaries[s]["metrics"]
                           for s in caption_summaries}}
    with open(out_dir / "caption_summary.json", "w") as f:
        json.dump(doc, f, indent=2)
    print(f"{prefix} caption aggregate (mean over {len(caption_summaries)} "
          "subjects): " + "  ".join(
              f"{k}={cap_mean[k]:.4f}" for k in
              ["Bleu_4", "ROUGE_L", "CIDEr", "sbert_sim_mean", "R@1", "R@5"]
              if k in cap_mean))
    return cap_mean


def _decode_caption(tokenizer, ids):
    """Token ids -> text, skipping BOS/EOS/PAD."""
    return tokenizer.decode([int(x) for x in ids],
                            skip_special_tokens=True).strip()


def run_caption_eval(accelerator, model, bundle, test_idx, cfg, tokenizer,
                     embedder=None, subject_idx=None,
                     out_name="caption_eval_summary.json", prefix="[4m]",
                     n_samples=40, temperature=0.0, ckpt_info=None,
                     write_outputs=True):
    """fMRI->caption decode eval (the 4M text path).

    Generates one caption per held-out image from the fMRI-only encoder
    (``encoder_set=[fmri]``, greedy by default), gathers each image's
    reference captions from the caption cache, and scores BLEU-1..4 /
    ROUGE-L / CIDEr-D (multi-reference) plus -- if ``embedder`` is given --
    mpnet semantic retrieval (generated->own-image). Writes
    ``caption_eval_summary.json`` + a ``caption_samples.json`` of
    generated-vs-reference examples. Main-process only; returns the
    summary dict (or ``None`` off-main / if the model has no caption head).

    Per-image averaging is input-side (betas averaged per stimulus), same
    protocol as :func:`run_per_image_avg_test_eval`, so the image set
    matches the encoding/decoding tables exactly."""
    main = accelerator.is_main_process
    unwrapped = accelerator.unwrap_model(model)
    if not getattr(unwrapped, "has_caption", False):
        return None
    out_dir = Path(cfg.output.dir)
    device = accelerator.device

    mask = np.zeros(len(bundle.trials), dtype=bool)
    mask[test_idx] = True
    ds = ImageAvgFourMDataset(bundle, mask, subject_idx=subject_idx)
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False,
                        num_workers=0, drop_last=False)

    # Validate reference coverage on every rank before main-only generation.
    refs_list = []
    for label, t in zip(ds.img_labels, ds.rep_trial):
        r = int(bundle.caption_trial_row[int(t)])
        refs = ([_decode_caption(tokenizer, bundle.caption_ids[r, c])
                 for c in np.where(bundle.caption_valid[r])[0]] if r >= 0 else [])
        refs = [ref for ref in refs if _tok(ref)]
        if not refs:
            raise ValueError(f"caption evaluation has no human references for image {label}")
        refs_list.append(refs)
    if not len(ds):
        raise ValueError("caption evaluation requires at least one image")
    if not main:
        return None

    unwrapped.eval()
    gen_texts = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            gen = unwrapped.generate_caption(
                batch, encoder_set=[unwrapped.FMRI], temperature=temperature)
            gen_texts.extend(_decode_caption(tokenizer, row)
                             for row in gen.cpu().tolist())

    metrics, per_image = text_caption_metrics(
        gen_texts, refs_list, return_per_image=True)
    if embedder is not None:
        semantic_metrics, semantic_rows = semantic_retrieval_metrics(
            gen_texts, refs_list, embedder, return_per_image=True)
        metrics.update(semantic_metrics)
        per_image.update(semantic_rows)
    metrics["gen_len_mean"] = float(np.mean([len(_tok(t)) for t in gen_texts]))
    metrics["ref_len_mean"] = float(np.mean(
        [np.mean([len(_tok(r)) for r in refs]) for refs in refs_list]))
    metrics["empty_gen_frac"] = float(np.mean([len(_tok(t)) == 0 for t in gen_texts]))

    summary = {
        "subject": bundle.subject, "model": "fourm_brain",
        "decoding": "fmri->caption", "encoder_set": ["fmri"],
        "decode": "greedy" if temperature == 0.0 else f"temp={temperature}",
        "n_test_images": len(gen_texts), "metrics": metrics,
        "image_ids": ds.img_labels.astype(str).tolist(),
        "checkpoint": _eval_checkpoint_metadata(ckpt_info),
        "scorer_version": CAPTION_SCORER_VERSION,
        "scorer_tokenizer": CAPTION_TOKENIZER,
        "reference_cache": cfg.data.get("modalities", {}).get("caption", {}).get("cache_path"),
        "semantic_retrieval_status": "computed" if embedder is not None else "unavailable",
        "prediction_artifact": "caption_predictions.json" if write_outputs else None,
    }
    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / out_name, "w") as f:
            json.dump(summary, f, indent=2)
        rows = [{"image_id": str(ds.img_labels[i]), "gen": text,
                 "refs": refs_list[i],
                 "metrics": {key: float(values[i]) for key, values in per_image.items()}}
                for i, text in enumerate(gen_texts)]
        with open(out_dir / "caption_predictions.json", "w") as f:
            json.dump(rows, f, indent=2)
        with open(out_dir / "caption_samples.json", "w") as f:
            json.dump(rows[:n_samples], f, indent=2)

    head = ["Bleu_1", "Bleu_4", "ROUGE_L", "CIDEr"]
    if embedder is not None:
        head += ["sbert_sim_mean", "R@1", "R@5"]
    print(f"{prefix} caption (fMRI->caption, {summary['decode']}): " +
          "  ".join(f"{k}={metrics[k]:.4f}" for k in head if k in metrics) +
          f"  (gen_len={metrics['gen_len_mean']:.1f}, "
          f"empty={metrics['empty_gen_frac']*100:.1f}%)")
    if write_outputs:
        print(f"{prefix} wrote {out_dir / out_name} + caption_predictions.json")
    return summary


def _roi_voxel_masks(unwrapped, n_vox, subject_idx=None):
    """Per-ROI boolean voxel masks (the token-layout partition; each voxel
    in exactly one ROI), from the output head's token->voxel gather.

    In multi-subject mode the gather buffers + ROI token groups live on
    the subject's slot, selected by ``subject_idx``."""
    if getattr(unwrapped, "multi_subject", False):
        slot = unwrapped.fmri_embed.slots[subject_idx]
        gather_tok = slot.gather_tok.cpu().numpy()
        valid_tok = slot.valid_tok.cpu().numpy()
        roi_groups = unwrapped._roi_token_groups_list[subject_idx]
    else:
        head = unwrapped.fmri_head
        gather_tok = head.gather_tok.cpu().numpy()      # (T, chunk)
        valid_tok = head.valid_tok.cpu().numpy()        # (T, chunk)
        roi_groups = unwrapped._roi_token_groups
    masks = []
    for rid in range(unwrapped._n_rois):
        toks = np.asarray(roi_groups[rid], dtype=np.int64)
        mask = np.zeros(n_vox, bool)
        if toks.size:
            vox = gather_tok[toks][valid_tok[toks]]
            mask[vox] = True
        masks.append(mask)
    return masks


def _core_region_plan(unwrapped, subject_idx, conditioned=False):
    """Fixed even-ROI source / odd-ROI target plan, with fMRI-only queries."""
    if not getattr(unwrapped, "fmri_partial_ok", False):
        raise ValueError("Core region evaluation requires partial-fMRI support.")
    source = unwrapped.fmri_tokens_for_rois(
        list(range(0, unwrapped._n_rois, 2)), subject_idx)
    target = unwrapped.fmri_tokens_for_rois(
        list(range(1, unwrapped._n_rois, 2)), subject_idx)
    if not len(source) or not len(target):
        raise ValueError(
            f"Core region partition has an empty source or target for subject {subject_idx}.")
    if np.intersect1d(source, target).size:
        raise ValueError("Core region source and target tokens overlap.")
    enc = [(FourMBrain.FMRI, source)]
    if conditioned:
        if not unwrapped.image_order:
            raise ValueError("xreg_image requires an image modality.")
        enc += [(name, None) for name in unwrapped.image_order]
    return {"enc": enc, "dec": [(FourMBrain.FMRI, target)]}


def _region_eval_metadata(cfg, ckpt_info=None):
    """Small common provenance block for core and diagnostic region results."""
    return {
        "subject": cfg.subject, "split": cfg.data.split,
        "avg_mode": "input", "decoder_modalities": [FourMBrain.FMRI],
        "checkpoint": {key: str(value) if isinstance(value, Path) else value
                       for key, value in (ckpt_info or {}).items()},
        "selection_uses_test": float(cfg.data.get("val_frac", 0)) == 0,
        "scorer_version": "region_fmri_queries_v1",
    }


def run_core_region_eval(accelerator, model, bundle, test_idx, cfg,
                         subject_idx=None, ckpt_info=None, write_outputs=True,
                         prefix="[4m]"):
    """Evaluate xreg and xreg_image on identical hidden targets and image means.

    Neural arrays are scored and optionally saved as ``(N_images, V_target)``;
    visible voxels never enter a metric or its NC denominator. The recorded
    ROI masks use the model's non-overlapping token-layout partition.
    """
    unwrapped = accelerator.unwrap_model(model)
    plans = {name: _core_region_plan(unwrapped, subject_idx, conditioned)
             for name, conditioned in (("xreg", False), ("xreg_image", True))}
    n_voxels = bundle.betas.shape[1]
    roi_masks = _roi_voxel_masks(unwrapped, n_voxels, subject_idx)
    source_mask = np.zeros(n_voxels, bool)
    target_mask = np.zeros(n_voxels, bool)
    source_names, target_names = [], []
    for rid, mask in enumerate(roi_masks):
        if not mask.any():
            continue
        if rid % 2:
            target_mask |= mask
            target_names.append(unwrapped.roi_names[rid])
        else:
            source_mask |= mask
            source_names.append(unwrapped.roi_names[rid])
    source_voxels, target_voxels = np.flatnonzero(source_mask), np.flatnonzero(target_mask)
    if not len(source_voxels) or not len(target_voxels) or np.any(source_mask & target_mask):
        raise ValueError("Core region source/target voxel partition is empty or overlaps.")
    image_ids = np.unique(bundle.trials["label"].astype(str).to_numpy()[test_idx]).astype(str)
    if len(image_ids) < 2:
        raise ValueError("Core region correlation requires at least two evaluation images.")
    eval_cfg = cfg.get("evaluation", {})
    save_predictions = bool(eval_cfg.get("save_predictions", False)) and write_outputs
    out_dir = Path(cfg.output.dir)
    output_paths = ([out_dir / "core_region_summary.json"] if write_outputs else [])
    if save_predictions:
        output_paths += [out_dir / f"{task}_predictions.npz" for task in plans]
    # All ranks inspect the shared destination before any collective forward.
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite region evaluation artifact: {path}")
    if accelerator.is_main_process and output_paths:
        out_dir.mkdir(parents=True, exist_ok=True)

    loader, _ = _build_eval_loader(
        accelerator, bundle, test_idx, cfg, subject_idx=subject_idx)
    metric_bundle = copy.copy(bundle)
    metric_bundle.nc = np.asarray(bundle.nc)[target_voxels]
    metric_bundle.group_voxel_masks = {
        unwrapped.roi_names[rid]: mask[target_voxels]
        for rid, mask in enumerate(roi_masks) if rid % 2 and mask.any()}
    summary = {
        **_region_eval_metadata(cfg, ckpt_info),
        "eval": "core_even_source_odd_target", "image_ids": image_ids.tolist(),
        "image_modalities": list(unwrapped.image_order),
        "source_roi_names": source_names, "target_roi_names": target_names,
        "source_voxel_indices": source_voxels.tolist(),
        "target_voxel_indices": target_voxels.tolist(), "tasks": {},
    }
    for task, plan in plans.items():
        raw, covered = evaluate_plan(accelerator, model, loader, plan)
        if not accelerator.is_main_process:
            continue
        if covered is None or not np.array_equal(np.sort(covered), target_voxels):
            raise ValueError(f"{task} decoder coverage differs from the fixed target voxels.")
        prediction, target = (array[:, target_voxels] for array in raw[FourMBrain.FMRI])
        if prediction.shape != target.shape or prediction.shape != (len(image_ids), len(target_voxels)):
            raise ValueError(f"{task} prediction/target shape does not match image and voxel layout.")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError(f"{task} prediction/target arrays contain nonfinite values.")
        metrics = compute_metrics(prediction, target, metric_bundle)
        error = prediction.astype(np.float64) - target
        task_summary = {
            **_fmri_metric_summary(metrics),
            "per_roi_mean_r2_normalized": metrics["per_roi_mean_norm"],
            "per_roi_median_r2_normalized": metrics["per_roi_norm"],
            "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error))),
            "n_images": len(image_ids), "n_source_voxels": len(source_voxels),
            "n_target_voxels": len(target_voxels),
            "n_finite_voxel_scores": int(np.isfinite(metrics["r2"]).sum()),
        }
        if save_predictions:
            path = out_dir / f"{task}_predictions.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, prediction=prediction, target=target,
                                    image_ids=image_ids, target_voxel_indices=target_voxels)
            task_summary["prediction_artifact"] = path.name
        summary["tasks"][task] = task_summary
    if not accelerator.is_main_process:
        return None
    summary["joint_minus_brain_only_mean_r2"] = (
        summary["tasks"]["xreg_image"]["mean_r2"] - summary["tasks"]["xreg"]["mean_r2"])
    if write_outputs:
        with (out_dir / "core_region_summary.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
        print(f"{prefix} wrote {out_dir / 'core_region_summary.json'}")
    return summary


def _plot_region_connectivity(mat, names, order, out_path,
                              cbar_label="signed R^2", metric="R^2",
                              diverging=False, title_extra=""):
    """Heatmap of the directed source->target matrix (rows = source/input
    region, cols = target/predicted region; diagonal = self, blank).

    ``diverging=True`` switches to a zero-centered RdBu_r colormap with a
    symmetric range -- used for residual matrices (signed differences,
    where blue/red = the conditioning hurt/helped held-out prediction)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mat[np.ix_(order, order)]
    lab = [names[i] for i in order]
    n = len(order)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.42), max(7, n * 0.40)))
    if diverging:
        absmax = (float(np.nanpercentile(np.abs(m), 98))
                  if np.isfinite(m).any() else 1.0)
        absmax = max(absmax, 1e-6)
        im = ax.imshow(m, cmap="RdBu_r", vmin=-absmax, vmax=absmax,
                       aspect="auto")
    else:
        vmax = float(np.nanpercentile(m, 98)) if np.isfinite(m).any() else 1.0
        im = ax.imshow(m, cmap="magma", vmin=0.0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(n)); ax.set_xticklabels(lab, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(lab, fontsize=7)
    ax.set_xlabel("target (predicted) region")
    ax.set_ylabel("source (input) region")
    ax.set_title(f"Directed cross-region predictability  ({metric}; row = "
                 f"source -> col = target){title_extra}\nrow V1 = V1 -> others"
                 f" ; col V1 = others -> V1", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _print_region_source_table(prefix, rows, image_targets, title):
    """Print a sorted ``source ROI -> held-out-brain R^2`` table with a
    final ``mean`` row (mean over all source ROIs). Returns that mean held
    R^2 -- the single scalar used to compare conditions.

    ``image_targets`` are decoder image modalities whose per-target mean
    R^2 columns appear in ``rows`` (pass ``[]`` for none)."""
    print(f"{prefix} {title}")
    img_hdr = " ".join(f"{m:>8}" for m in image_targets)
    print(f"  {'source ROI':<14}{'held R^2':>9}{'held med':>9}  {img_hdr}")
    if not rows:
        print(f"  (no source ROIs)")
        return float("nan")
    ordered = sorted(rows.items(), key=lambda kv: -kv[1]["fmri_held_mean_r2"])
    for name, r in ordered:
        imgs = " ".join(f"{r[f'{m}_mean_r2']:>8.4f}" for m in image_targets)
        print(f"  {name:<14}{r['fmri_held_mean_r2']:>9.4f}"
              f"{r['fmri_held_median_r2']:>9.4f}  {imgs}")
    vals = list(rows.values())
    mean_held = float(np.mean([r["fmri_held_mean_r2"] for r in vals]))
    mean_med = float(np.mean([r["fmri_held_median_r2"] for r in vals]))
    mean_imgs = " ".join(
        f"{np.mean([r[f'{m}_mean_r2'] for r in vals]):>8.4f}"
        for m in image_targets)
    print(f"  {'mean':<14}{mean_held:>9.4f}{mean_med:>9.4f}  {mean_imgs}")
    return mean_held


def _directed_region_conn(accelerator, model, bundle, eval_loader, inverse,
                          gcounts, enc_images, dec_images, prefix="[4m]",
                          subject_idx=None):
    """Core directed source->target conn builder (one pass per source ROI).

    For each source ROI ``s`` -- the only visible fMRI region -- plus the
    image modalities in ``enc_images`` as visible encoder context, predict
    the held-out fMRI ROIs (decoder) plus the image modalities in
    ``dec_images`` (decoder co-targets). Per-image-averaged (input-side).

    Returns ``(conn, conn_nc, rows)``:

    *  ``conn   [s, t]`` -- mean signed R^2 over target ROI ``t``'s voxels
       (raw, == headline mean_r2 scale).
    *  ``conn_nc[s, t]`` -- pooled NC-normalized R^2 ``sum(r2)/sum(nc)``
       over ``t``'s voxels (== headline pooled_r2_normalized scale).
       Both asymmetric; diagonal (self) left NaN.
    *  ``rows[name]`` -- per-source held-out-brain metrics (+ each
       ``dec_images`` modality's mean R^2). Filled on the main process
       only; non-main ranks still run every ``evaluate_plan`` so the
       gather calls stay balanced across DDP ranks.
    """
    unwrapped = accelerator.unwrap_model(model)
    main = accelerator.is_main_process
    roi_names = unwrapped.roi_names
    n_rois = unwrapped._n_rois
    multi = getattr(unwrapped, "multi_subject", False)
    n_all_tok = (unwrapped.fmri_embed.num_tokens_of(subject_idx) if multi
                 else unwrapped.fmri_embed.num_tokens)
    all_tok = np.arange(n_all_tok)
    n_vox = bundle.betas.shape[1]
    roi_vox_masks = _roi_voxel_masks(unwrapped, n_vox, subject_idx)
    nc_pos = np.maximum(bundle.nc, 0.0)                  # for NC normalization
    conn = np.full((n_rois, n_rois), np.nan, np.float32)
    conn_nc = np.full((n_rois, n_rois), np.nan, np.float32)
    rows = {}
    for rid in range(n_rois):
        vis_idx = unwrapped.fmri_tokens_for_rois([rid], subject_idx)
        tgt_idx = np.setdiff1d(all_tok, vis_idx)
        if len(vis_idx) == 0 or len(tgt_idx) == 0:
            continue
        plan = {"enc": [(FourMBrain.FMRI, vis_idx)]
                       + [(m, None) for m in enc_images],
                "dec": [(FourMBrain.FMRI, tgt_idx)]
                       + [(m, None) for m in dec_images]}
        raw, covered = evaluate_plan(accelerator, model, eval_loader, plan)
        if not main:
            continue
        metrics = _avg_metrics(raw, inverse, gcounts, bundle)
        r2 = metrics[FourMBrain.FMRI]["r2"]
        held = np.zeros(n_vox, bool)
        held[covered] = True
        for tid in range(n_rois):
            if tid == rid:
                continue
            mt = roi_vox_masks[tid]
            vt = r2[mt]
            if vt.size and np.isfinite(vt).any():
                conn[rid, tid] = float(np.nanmean(vt))
                den = float(np.nansum(nc_pos[mt]))
                conn_nc[rid, tid] = (float(np.nansum(vt)) / den
                                     if den > 1e-8 else np.nan)
        held_den = float(np.nansum(nc_pos[held]))
        row = {
            "n_source_voxels": int(n_vox - held.sum()),
            "n_held_voxels": int(held.sum()),
            "fmri_held_mean_r2": float(np.nanmean(r2[held])),
            "fmri_held_median_r2": float(np.nanmedian(r2[held])),
            "fmri_held_pooled_r2_normalized": (
                float(np.nansum(r2[held])) / held_den
                if held_den > 1e-8 else float("nan")),
            "fmri_held_mean_nc_signed_r2": float(np.nanmean(
                r2[held] / np.maximum(np.asarray(bundle.nc)[held], 0.01))),
        }
        for m in dec_images:
            row[f"{m}_mean_r2"] = metrics[m]["mean_r2"]
        rows[roi_names[rid]] = row
    return conn, conn_nc, rows


def run_region_source_eval(accelerator, model, bundle, test_idx,
                           cfg, prefix="[4m]", subject_idx=None, ckpt_info=None):
    """Region->region eval (single-region source). For each ROI as the
    ONLY visible input, predict every other brain region with fMRI-only
    decoder queries. Reports, per source ROI, per-image-averaged mean/median
    signed R^2 over the held-out brain voxels and NC normalization, and
    saves ``region_source_summary.json``.

    Averaging is **input-side** (the source/target betas are averaged per
    stimulus before the forward; no single-trial forwarding).

    Returns ``{"conn", "conn_nc", "rows", "roi_names", "order"}`` on the
    main process (``None`` elsewhere / when unsupported); the conn
    matrices are reused as the *baseline* by
    :func:`run_modality_conditioned_region_eval`.

    No-op unless the model supports partial-fMRI (ROI tokenizer)."""
    unwrapped = accelerator.unwrap_model(model)
    if not getattr(unwrapped, "fmri_partial_ok", False):
        return None
    main = accelerator.is_main_process
    image_ids = np.unique(
        bundle.trials["label"].astype(str).to_numpy()[test_idx]).astype(str)
    eval_loader, (inverse, gcounts) = _build_eval_loader(
        accelerator, bundle, test_idx, cfg, subject_idx=subject_idx)
    roi_names = unwrapped.roi_names
    n_rois = unwrapped._n_rois
    if main:
        print(f"{prefix} region-source eval (input-side): {n_rois} "
              "source ROIs -> held-out brain (fMRI-only decoder queries)")
    # Query the same hidden brain tokens in the baseline and conditioned plans.
    conn, conn_nc, rows = _directed_region_conn(
        accelerator, model, bundle, eval_loader, inverse, gcounts,
        enc_images=[], dec_images=[], prefix=prefix,
        subject_idx=subject_idx)

    # Non-main ranks still return a dict (not None) so the downstream
    # `base is not None` reuse check in run_modality_conditioned_region_eval
    # is identical across ranks -- otherwise non-main would recompute the
    # baseline while main reuses it, desyncing the collective gathers.
    if not main:
        return {"conn": None, "conn_nc": None, "rows": {},
                "roi_names": list(roi_names), "order": None,
                "image_ids": image_ids.tolist()}
    _print_region_source_table(
        prefix, rows, [],
        "region-source: given ONE region -> mean R^2 on held-out brain "
        "(sorted; final 'mean' row = mean over all source ROIs)")
    out_dir = Path(cfg.output.dir)
    with open(out_dir / "region_source_summary.json", "w") as f:
        json.dump({**_region_eval_metadata(cfg, ckpt_info),
                   "eval": "single_region_source",
                   "image_ids": image_ids.tolist(),
                   "by_source_roi": rows}, f, indent=2)
    print(f"{prefix} wrote {out_dir / 'region_source_summary.json'}")

    # Directed cross-region predictability matrices + heatmaps. ROIs
    # ordered by ventral stage so the heatmap blocks are interpretable.
    order = sorted(range(n_rois),
                   key=lambda r: (STAGE_MAP.get(roi_names[r], STAGE_OTHER),
                                  roi_names[r]))

    def _jsonify(mat):
        return [[None if not np.isfinite(mat[s, t]) else round(float(mat[s, t]), 5)
                 for t in range(n_rois)] for s in range(n_rois)]

    np.save(out_dir / "region_connectivity_matrix.npy", conn)
    np.save(out_dir / "region_connectivity_matrix_ncnorm.npy", conn_nc)
    with open(out_dir / "region_connectivity.json", "w") as f:
        json.dump({**_region_eval_metadata(cfg, ckpt_info),
                   "roi_names": list(roi_names),
                   "note": "M[s][t] = target ROI t voxels predicted from "
                           "source ROI s only (rows=source, cols=target; "
                           "diagonal=NaN). signed_r2 = mean sign(r)*r^2; "
                           "ncnorm_r2 = pooled sum(r2)/sum(nc).",
                   "signed_r2": _jsonify(conn),
                   "ncnorm_r2": _jsonify(conn_nc)}, f, indent=2)
    _plot_region_connectivity(
        conn, list(roi_names), order,
        out_dir / "figures" / "region_connectivity_matrix.png",
        cbar_label="signed R^2", metric="R^2")
    _plot_region_connectivity(
        conn_nc, list(roi_names), order,
        out_dir / "figures" / "region_connectivity_matrix_ncnorm.png",
        cbar_label="NC-normalized R^2", metric="NC-norm R^2")
    print(f"{prefix} wrote region_connectivity_matrix{{,_ncnorm}}.npy + "
          f"figures/region_connectivity_matrix{{,_ncnorm}}.png")
    return {"conn": conn, "conn_nc": conn_nc, "rows": rows,
            "roi_names": list(roi_names), "order": order,
            "image_ids": image_ids.tolist()}


def run_modality_conditioned_region_eval(accelerator, model, bundle, test_idx,
                                         cfg, base=None, prefix="[4m]",
                                         subject_idx=None, ckpt_info=None):
    """Modality-conditioned cross-region prediction + residual-vs-baseline.

    On top of the pure region->region eval (:func:`run_region_source_eval`),
    this adds *image modalities to the encoder* and measures how that
    conditioning changes held-out-region predictability. For each
    conditioning set ``C`` (each single image modality, then all images
    together) and each source ROI ``s``::

        encoder = {source ROI s} + C            (visible)
        decoder = {held-out fMRI ROIs}         (identical target queries)

    Every plan uses fMRI-only decoder queries so only visible encoder context
    changes. The residual measures image's added value over brain-only
    prediction in signed correlation squared, not a squared-error gain.

    Builds, per ``C``:

    * ``conn_C[s, t]`` -- mean signed R^2 over target ROI ``t``'s voxels;
    * ``residual_C = conn_C - conn_base`` (red = conditioning helped).

    Saves ``.npy`` matrices, ``region_conn_modality_conditioned.json``, and
    a heatmap per ``conn_C`` / ``residual_C`` under ``figures/``. Reuses the
    ``base`` dict returned by :func:`run_region_source_eval` when given (so
    the baseline is byte-identical and not recomputed); otherwise computes
    its own baseline. No-op unless partial-fMRI is supported and >=1 image
    modality exists."""
    unwrapped = accelerator.unwrap_model(model)
    if not getattr(unwrapped, "fmri_partial_ok", False):
        return None
    image_order = list(unwrapped.image_order)
    if not image_order:
        return None
    main = accelerator.is_main_process
    eval_loader, (inverse, gcounts) = _build_eval_loader(
        accelerator, bundle, test_idx, cfg, subject_idx=subject_idx)
    roi_names = list(unwrapped.roi_names)
    n_rois = unwrapped._n_rois

    # Conditioning sets to add to the ENCODER: each single image modality,
    # then all images together. (Baseline C = {} is the region->region
    # matrix, reused from `base` or computed below.)
    cond_sets = [(m, [m]) for m in image_order]
    if len(image_order) > 1:
        cond_sets.append(("+".join(image_order), list(image_order)))
    if main:
        print(f"{prefix} modality-conditioned region eval: encoder += "
              f"[{', '.join(lbl for lbl, _ in cond_sets)}] (residual vs "
              f"region->region base)")

    # Baseline conn (source ROI alone in encoder; hidden fMRI queries only).
    # The reuse decision keys on `base is not None` ONLY -- which
    # is rank-symmetric (run_region_source_eval returns a dict on every
    # rank) -- so every rank agrees on whether to recompute. base_conn is
    # the filled matrix on main and None on non-main (non-main exits before
    # using it).
    if base is not None:
        base_conn, base_nc, base_rows = (
            base.get("conn"), base.get("conn_nc"), base.get("rows"))
    else:
        base_conn, base_nc, base_rows = _directed_region_conn(
            accelerator, model, bundle, eval_loader, inverse, gcounts,
            enc_images=[], dec_images=[], prefix=prefix,
            subject_idx=subject_idx)

    conns = {}
    for label, enc_images in cond_sets:
        dec_images = []
        conn, conn_nc, rows_c = _directed_region_conn(
            accelerator, model, bundle, eval_loader, inverse, gcounts,
            enc_images=enc_images, dec_images=dec_images, prefix=prefix,
            subject_idx=subject_idx)
        conns[label] = (conn, conn_nc, rows_c, dec_images)

    if not main:
        return None

    # ── Per-condition x-region tables (same layout as the baseline table)
    #    + a compact comparison of the mean held-out R^2 over source ROIs.
    held_means = {"base": (
        float(np.mean([r["fmri_held_mean_r2"] for r in base_rows.values()]))
        if base_rows else float("nan"))}
    for label, _ in cond_sets:
        _, _, rows_c, dec_images = conns[label]
        held_means[label] = _print_region_source_table(
            prefix, rows_c, dec_images,
            f"x-region [+{label}]: source ROI + {label} -> mean R^2 on "
            f"held-out brain (sorted; 'mean' row = mean over all source ROIs)")
    base_hm = held_means["base"]
    print(f"{prefix} x-region held-out R^2, mean over ALL source ROIs "
          f"(compare conditions; held-out = brain minus the source ROI):")
    print(f"    {'base':<16}= {base_hm:+.4f}")
    for label, _ in cond_sets:
        hm = held_means[label]
        print(f"    {'+' + label:<16}= {hm:+.4f}  (Δ vs base {hm - base_hm:+.4f})")

    out_dir = Path(cfg.output.dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    order = sorted(range(n_rois),
                   key=lambda r: (STAGE_MAP.get(roi_names[r], STAGE_OTHER),
                                  roi_names[r]))

    def _jsonify(mat):
        return [[None if not np.isfinite(mat[s, t])
                 else round(float(mat[s, t]), 5)
                 for t in range(n_rois)] for s in range(n_rois)]

    summary = {
        **_region_eval_metadata(cfg, ckpt_info),
        "eval": "modality_conditioned_region_source",
        "roi_names": roi_names,
        "conditioning_sets": ["base"] + [lbl for lbl, _ in cond_sets],
        "note": "conn[label][s][t] = target ROI t voxels predicted from "
                "source ROI s with image modality(ies) `label` added to the "
                "encoder (identical fMRI-only decoder queries in all conditions; "
                "base = no image in encoder). residual[label] = "
                "conn[label] - conn[base]; >0 means conditioning on that "
                "image improved held-out-region prediction. rows=source, "
                "cols=target, diagonal=NaN.",
        "conn": {"base": _jsonify(base_conn)},
        "conn_ncnorm": {"base": _jsonify(base_nc)},
        "residual": {}, "residual_ncnorm": {},
        "by_source_roi": {"base": base_rows},
    }
    np.save(out_dir / "region_conn_cond-base.npy", base_conn)
    np.save(out_dir / "region_conn_cond-base_ncnorm.npy", base_nc)
    _plot_region_connectivity(
        base_conn, roi_names, order,
        out_dir / "figures" / "region_conn_cond-base.png",
        cbar_label="signed R^2", metric="R^2",
        title_extra="  (encoder: source ROI only)")

    summary["held_brain_mean_r2"] = held_means

    for label, _ in cond_sets:
        conn, conn_nc, rows_c, _ = conns[label]
        summary["by_source_roi"][label] = rows_c
        flabel = label.replace("+", "_")
        summary["conn"][label] = _jsonify(conn)
        summary["conn_ncnorm"][label] = _jsonify(conn_nc)
        np.save(out_dir / f"region_conn_cond-{flabel}.npy", conn)
        np.save(out_dir / f"region_conn_cond-{flabel}_ncnorm.npy", conn_nc)
        _plot_region_connectivity(
            conn, roi_names, order,
            out_dir / "figures" / f"region_conn_cond-{flabel}.png",
            cbar_label="signed R^2", metric="R^2",
            title_extra=f"  (encoder: source ROI + {label})")

        res, res_nc = conn - base_conn, conn_nc - base_nc
        summary["residual"][label] = _jsonify(res)
        summary["residual_ncnorm"][label] = _jsonify(res_nc)
        np.save(out_dir / f"region_conn_residual-{flabel}.npy", res)
        np.save(out_dir / f"region_conn_residual-{flabel}_ncnorm.npy", res_nc)
        _plot_region_connectivity(
            res, roi_names, order,
            out_dir / "figures" / f"region_conn_residual-{flabel}.png",
            cbar_label="Δ signed R^2", metric="Δ R^2",
            diverging=True, title_extra=f"  ({label} − base)")
        _plot_region_connectivity(
            res_nc, roi_names, order,
            out_dir / "figures" / f"region_conn_residual-{flabel}_ncnorm.png",
            cbar_label="Δ NC-norm R^2", metric="Δ NC-norm R^2",
            diverging=True, title_extra=f"  ({label} − base)")

    with open(out_dir / "region_conn_modality_conditioned.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{prefix} wrote region_conn_modality_conditioned.json + "
          f"figures/region_conn_cond-*.png + region_conn_residual-*.png")
    return summary


def aggregate_region_conn_across_subjects(per_subject, out_dir, prefix="[4m]"):
    """Average per-subject directed region->region R^2 matrices into ONE
    cross-subject matrix, so the connectivity result rests on all subjects.

    ``per_subject`` is the list of dicts returned by
    :func:`run_region_source_eval` (one per subject), all sharing the global
    ROI vocabulary (same ``roi_names`` / ``order``). Each subject's matrix is
    over the 39 global ROI ids with NaN where that subject lacks the source
    or target ROI; cross-subject averaging is a ``nanmean`` over subjects, so
    every cell is the mean over the subjects that actually have both ROIs
    (a coverage count is saved alongside). Writes
    ``region_connectivity_matrix_mean{,_ncnorm}.npy`` + ``.json`` + heatmaps
    at the top-level ``out_dir``. Returns the mean matrices (main process)."""
    vals = [d for d in per_subject
            if d is not None and d.get("conn") is not None]
    if not vals:
        return None
    roi_names = list(vals[0]["roi_names"])
    order = vals[0]["order"]
    n = len(roi_names)
    conn = np.stack([np.asarray(d["conn"], np.float32) for d in vals])   # (S,n,n)
    conn_nc = np.stack([np.asarray(d["conn_nc"], np.float32) for d in vals])
    with np.errstate(invalid="ignore"):
        mean_conn = np.nanmean(conn, axis=0)
        mean_nc = np.nanmean(conn_nc, axis=0)
    count = np.isfinite(conn).sum(axis=0).astype(np.int32)   # subjects per cell

    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "region_connectivity_matrix_mean.npy", mean_conn)
    np.save(out_dir / "region_connectivity_matrix_mean_ncnorm.npy", mean_nc)
    np.save(out_dir / "region_connectivity_matrix_subject_count.npy", count)

    def _jsonify(m):
        return [[None if not np.isfinite(m[s, t]) else round(float(m[s, t]), 5)
                 for t in range(n)] for s in range(n)]
    with open(out_dir / "region_connectivity_mean.json", "w") as f:
        json.dump({"roi_names": roi_names,
                   "n_subjects": len(vals),
                   "note": "M[s][t] = target ROI t voxels predicted from source "
                           "ROI s only, MEAN over subjects (nanmean; rows=source, "
                           "cols=target, diagonal=NaN). signed_r2 = mean sign(r)*r^2; "
                           "ncnorm_r2 = pooled sum(r2)/sum(nc). subject_count[s][t] = "
                           "# subjects with both ROIs.",
                   "signed_r2_mean": _jsonify(mean_conn),
                   "ncnorm_r2_mean": _jsonify(mean_nc),
                   "subject_count": [[int(count[s, t]) for t in range(n)]
                                     for s in range(n)]}, f, indent=2)
    _plot_region_connectivity(
        mean_conn, roi_names, order,
        out_dir / "figures" / "region_connectivity_matrix_mean.png",
        cbar_label="signed R^2 (mean over subjects)", metric="R^2",
        title_extra=f"  (mean over {len(vals)} subjects)")
    _plot_region_connectivity(
        mean_nc, roi_names, order,
        out_dir / "figures" / "region_connectivity_matrix_mean_ncnorm.png",
        cbar_label="NC-norm R^2 (mean over subjects)", metric="NC-norm R^2",
        title_extra=f"  (mean over {len(vals)} subjects)")
    print(f"{prefix} cross-subject region connectivity: averaged over "
          f"{len(vals)} subjects -> region_connectivity_matrix_mean{{,_ncnorm}}.npy "
          f"+ figures/region_connectivity_matrix_mean{{,_ncnorm}}.png")
    return {"conn": mean_conn, "conn_nc": mean_nc, "count": count,
            "roi_names": roi_names, "order": order}


def _aggregate_multi_summaries(per_subject):
    """Mean over subjects of the headline encoding / decoding scalars.

    ``per_subject`` maps subject id -> the dict returned by
    :func:`run_per_image_avg_test_eval`. Missing keys are skipped (so a
    subject with a partial summary doesn't break the aggregate)."""
    def _mean(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else None

    enc_keys = ["mean_r2", "median_r2", "mean_r2_normalized",
                "median_r2_normalized", "per_stim_mean_r2"]
    enc = {}
    for k in enc_keys:
        enc[k] = _mean([s.get("encoding", {}).get("fmri", {}).get(k)
                        for s in per_subject.values()])

    # Decoding direction (fmri -> each image modality), from by_source.
    dec = {}
    img_names = set()
    for s in per_subject.values():
        bsrc = s.get("by_source", {}).get(FourMBrain.FMRI, {})
        img_names.update(k for k in bsrc
                         if k not in ("encoder_set", "decoder_set"))
    for img in sorted(img_names):
        dec[img] = _mean([
            s.get("by_source", {}).get(FourMBrain.FMRI, {})
             .get(img, {}).get("mean_r2")
            for s in per_subject.values()])
    if dec:
        dec["all_images_mean"] = _mean(list(dec.values()))
    return {"encoding_fmri": enc, "decoding_images": dec}


def _build_multi_loaders(cfg, msb, accelerator):
    """Per-subject train subsets (-> subject-homogeneous batched train
    loader) + per-subject early-stop loaders + per-subject test indices.

    Returns ``(train_loader, sampler, es_specs, sub_test_idx)``. Each
    ``es_specs`` entry retains a trial-level ``loader`` for legacy callers and
    an input-side per-image-averaged ``avg_loader`` for core task metrics."""
    main = accelerator.is_main_process
    use_val = cfg.data.val_frac > 0
    train_subsets, es_specs, sub_test_idx = [], [], {}
    for s in msb.subjects:
        view = msb.views[s]
        sidx = view.subject_idx
        cfg_s = copy.deepcopy(cfg)
        cfg_s.subject = s
        train_m, val_m, test_m = make_splits(cfg_s, view.trials)
        labels = view.trials["label"].astype(str).to_numpy()
        split_image_ids = {
            name: sorted(set(labels[mask]))
            for name, mask in (("train", train_m), ("validation", val_m), ("test", test_m))
        }
        if cfg.training.get("average_repeats", False):
            train_ds = ImageAvgFourMDataset(
                view, train_m, subject_idx=sidx, sample_captions=True)
            train_betas = train_ds.avg_betas
        else:
            train_ds = FourMDataset(view, train_m, subject_idx=sidx)
            train_betas = view.betas[train_m]
        train_subsets.append(train_ds)
        sub_test_idx[s] = np.where(test_m)[0]
        es_mask = val_m if use_val else test_m
        es_loader = DataLoader(
            FourMDataset(view, es_mask, subject_idx=sidx),
            batch_size=cfg.training.batch_size, shuffle=False,
            num_workers=cfg.training.num_workers, pin_memory=True)
        es_labels = (None if use_val else
                     view.trials["label"].astype(str).to_numpy()[
                         np.where(es_mask)[0]])
        # Input-side per-image-averaged loader (MindEye protocol: average the
        # repeated betas per stimulus, forward ONCE). This is used for both a
        # train-derived validation split and test-as-validation so decoding
        # selection always matches the final decoding evaluation protocol.
        avg_loader = DataLoader(
            ImageAvgFourMDataset(view, es_mask, subject_idx=sidx),
            batch_size=cfg.training.batch_size, shuffle=False,
            num_workers=cfg.training.num_workers, pin_memory=True)
        # Per-voxel TRAIN std (no leakage) for the variance-normalized fMRI
        # loss; consumed only when `model.fmri.loss_var_norm` is on.
        voxel_std = train_betas.std(0).astype(np.float32)
        es_specs.append({"s": s, "view": view, "loader": es_loader,
                         "labels": es_labels, "voxel_std": voxel_std,
                         "split_image_ids": split_image_ids, "n_train_trials": int(train_m.sum()),
                         "avg_loader": avg_loader, "eval_idx": np.where(es_mask)[0]})
        if main:
            print(f"[4m-multi] {s}: train={int(train_m.sum())} "
                  f"training_samples={len(train_ds)} "
                  f"average_repeats={bool(cfg.training.get('average_repeats', False))} "
                  f"{'val' if use_val else 'test(avg)'}={int(es_mask.sum())} "
                  f"test={int(test_m.sum())}")

    train_ds = ConcatDataset(train_subsets)
    # DDP: shard subject-homogeneous batches so every rank processes the
    # same subject on each step (per-subject params -> matched all-reduce).
    # The sampler shards itself; the loader must NOT be accelerate-prepared.
    sampler = SubjectBatchSampler(
        [len(d) for d in train_subsets], cfg.training.batch_size,
        shuffle=True, drop_last=True, seed=cfg.training.seed,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index)
    train_loader = DataLoader(
        train_ds, batch_sampler=sampler,
        num_workers=cfg.training.num_workers, pin_memory=True)
    return train_loader, sampler, es_specs, sub_test_idx


def _multi_encoding_score(accelerator, model, es_specs, image_modalities,
                          use_val):
    """Per-subject encoding (images->fMRI) signed R^2 -- the multi-subject
    early-stop signal. Uses image-averaged targets on both carved validation
    and exploratory test-as-validation, matching final evaluation. ``use_val``
    is retained for caller compatibility; it no longer changes metric semantics.

    Returns ``[(subject, mean_r2, mean_r2_normalized), ...]`` on the main
    process: the raw mean signed R^2 (the legacy ``encoding`` / ``composite``
    signal) plus the NC-normalized mean (the encoding term of the ``omni``
    signal, scale-matched to the decoding 2-AFC retrieval)."""
    main = accelerator.is_main_process
    per_sub = []
    for spec in es_specs:
        out = evaluate_split(accelerator, model, spec["avg_loader"],
                             encoder_set=image_modalities,
                             decoder_set=[FourMBrain.FMRI])
        if not main:
            continue
        pred, tgt = out[FourMBrain.FMRI]
        m = compute_metrics(pred, tgt, spec["view"])
        per_sub.append((spec["s"], float(m["overall_mean_r2"]),
                        float(m["overall_mean_r2_normalized"])))
    return per_sub


def _has_region_completion_tasks(model):
    """Whether this model was trained on any region-completion objective.

    Legacy masking exposes region completion through ``partial_fmri_prob``.
    Explicit task-mixture masking instead keeps that knob at zero and stores
    only positive-weight templates in ``_task_names``; inspect those names so
    decoding-only mixtures do not accidentally trigger the expensive region
    evaluation.
    """
    if float(getattr(model, "partial_fmri_prob", 0.0)) > 0:
        return True
    if getattr(model, "masking_scheme", None) != "task_mixture":
        return False
    return any(str(name).startswith("xreg")
               for name in getattr(model, "_task_names", ()))


def _multi_region_score(accelerator, model, es_specs, conditioned=False):
    """Mean over subjects of a held-out **region->region** completion R^2 --
    the second term of the composite early-stop signal.

    Uses a fixed, deterministic ROI split (even global-ROI ids visible ->
    odd ids masked) so the signal is (a) cheap (one extra forward per
    subject), (b) generic region->region completion (NOT the V1->IT
    recurrence plan, so selecting on it does not target the recurrence
    quantity directly), and (c) identical across DDP ranks. Predicts the
    masked ROIs' voxels from the visible ones, optionally with image context,
    and scores per-voxel signed R^2 across input-side image means.

    Returns ``[(subject, mean_signed_r2), ...]`` on the main process
    (empty on non-main ranks). Empty partitions are explicit errors."""
    main = accelerator.is_main_process
    unwrapped = accelerator.unwrap_model(model)
    per_sub = []
    for spec in es_specs:
        sidx = spec["view"].subject_idx
        plan = _core_region_plan(unwrapped, sidx, conditioned)
        raw, covered = evaluate_plan(accelerator, model, spec["avg_loader"], plan)
        if not main:
            continue
        pv, tv = raw[FourMBrain.FMRI]                 # (n, V) scattered
        r = pearson_per_column(tv[:, covered], pv[:, covered])
        per_sub.append((spec["s"], float(np.nanmean(signed_r2(r)))))
    return per_sub


def _multi_single_source_region_score(accelerator, model, es_specs,
                                      conditioned=False, return_by_source=False):
    """Score the directed 1-ROI -> all-other-ROIs completion protocol.

    Each global ROI present in a subject is used once as the *only* visible
    fMRI source.  The decoder queries every remaining fMRI token; image tokens
    are additionally visible when ``conditioned`` is true.  The subject score
    is the unweighted mean over source ROIs of each source's held-out-voxel
    mean NC-normalized signed R².  Raw signed R² is returned as a diagnostic
    third tuple field.  This is exactly the scalar summarized by the exhaustive
    region-source evaluator, but without writing its diagnostic matrices.
    """
    main = accelerator.is_main_process
    unwrapped = accelerator.unwrap_model(model)
    per_sub = []
    for spec in es_specs:
        subject_idx = spec["view"].subject_idx
        n_tokens = (unwrapped.fmri_embed.num_tokens_of(subject_idx)
                    if getattr(unwrapped, "multi_subject", False)
                    else unwrapped.fmri_embed.num_tokens)
        all_tokens = np.arange(n_tokens, dtype=np.int64)
        source_scores = []
        source_raw_scores = []
        by_source = {}
        for roi_id in range(unwrapped._n_rois):
            visible = unwrapped.fmri_tokens_for_rois([roi_id], subject_idx)
            target = np.setdiff1d(all_tokens, visible)
            if not len(visible) or not len(target):
                continue
            enc = [(FourMBrain.FMRI, visible)]
            if conditioned:
                if not unwrapped.image_order:
                    raise ValueError("single-source xreg_image requires an image modality")
                enc += [(name, None) for name in unwrapped.image_order]
            plan = {"enc": enc, "dec": [(FourMBrain.FMRI, target)]}
            raw, covered = evaluate_plan(
                accelerator, model, spec["avg_loader"], plan)
            if not main:
                continue
            if covered is None or not len(covered):
                raise ValueError(
                    f"single-source region query has no covered voxels for ROI {roi_id}")
            prediction, truth = raw[FourMBrain.FMRI]
            correlation = pearson_per_column(
                truth[:, covered], prediction[:, covered])
            raw_score = float(np.nanmean(signed_r2(correlation)))
            score = float(np.nanmean(nc_normalized_signed_r2(
                correlation, np.asarray(spec["view"].nc)[covered])))
            if not np.isfinite(score) or not np.isfinite(raw_score):
                raise ValueError(
                    f"single-source region score is nonfinite for ROI {roi_id}")
            source_scores.append(score)
            source_raw_scores.append(raw_score)
            if return_by_source:
                roi_name = spec["view"].fmri_token_layout.roi_names[roi_id]
                if roi_name in by_source:
                    raise ValueError(f"duplicate source ROI name: {roi_name}")
                by_source[roi_name] = {
                    "source_roi_id": int(roi_id),
                    "mean_nc_signed_r2": score,
                    "mean_signed_r2": raw_score,
                }
        if main:
            if not source_scores:
                raise ValueError(
                    f"single-source region evaluation has no valid source ROI for {spec['s']}")
            row = (spec["s"], float(np.mean(source_scores)),
                   float(np.mean(source_raw_scores)))
            if return_by_source:
                row += (by_source,)
            per_sub.append(row)
    return per_sub


def _caption_skill(per_sub_cap, model, accelerator):
    """Mean-over-subjects caption CE -> bounded skill ``1 - CE/ln(vocab)``
    in [0,1] (0 = random init, 1 = perfect), comparable to enc R^2 /
    retrieval. ``per_sub_cap`` = ``[(subject, mean_CE), ...]``."""
    mean_ce = float(np.nanmean([v for _, v in per_sub_cap]))
    ln_v = float(np.log(accelerator.unwrap_model(model).caption_head.vocab_size))
    return max(0.0, 1.0 - mean_ce / ln_v)


@torch.no_grad()
def _multi_caption_score(accelerator, model, es_specs, batch_size=128):
    """Mean **fMRI->caption** token CE per subject for checkpoint selection.

    DETERMINISTIC and MULTI-REFERENCE: for every held-out image, encode its per-image-
    averaged betas once (``encoder_set=[fmri]``) and teacher-force the AR
    head against EACH of its valid reference captions (one cheap parallel
    pass per reference, sharing the fMRI memory). The CE is token-weighted
    (summed over non-PAD targets across all references, then / token count),
    per-image-averaged like the encoding/decoding val terms.

    **DDP-sharded.** Each subject's held-out images are split across ranks
    (``images[rank::world]``); each rank teacher-forces its slice and the
    ``(ce_sum, tok_sum)`` partials are all-reduced (SUM). Because the CE is
    a token-sum, the reduced totals are bit-for-bit the single-GPU result
    (no averaging-of-averages), so every rank ends with the exact global
    mean CE. The all-reduce is once per subject on every rank, matching the
    (deterministic) per-subject skip below -> no collective mismatch.

    Returns ``[(subject, mean_CE), ...]`` (identical on every rank; lower CE
    = better; the caller maps it to ``1 - CE/ln(vocab)`` skill)."""
    unwrapped = accelerator.unwrap_model(model)
    if not getattr(unwrapped, "has_caption", False):
        return [(spec["s"], float("nan")) for spec in es_specs]
    model.eval()
    device = accelerator.device
    world, rank = accelerator.num_processes, accelerator.process_index
    pad = unwrapped.caption_head.pad_id
    V = unwrapped.caption_head.vocab_size
    per_sub = []
    for spec in es_specs:
        s, view = spec["s"], spec["view"]
        if view.caption_ids is None:
            per_sub.append((s, float("nan")))
            continue                    # same on every rank -> no lost all-reduce
        sid = view.subject_idx
        # Per-image-averaged held-out betas (denoised, one row per image) +
        # each image's caption-cache row -> all its reference slots.
        es_idx = spec["loader"].dataset.idx
        mask = np.zeros(len(view.trials), bool)
        mask[es_idx] = True
        ds = ImageAvgFourMDataset(view, mask, subject_idx=sid)
        rows = np.array([int(view.caption_trial_row[int(t)])
                         for t in ds.rep_trial])            # (n_img,) cache rows
        avg_betas = torch.from_numpy(ds.avg_betas)
        C = view.caption_ids.shape[1]
        # This rank's shard of the images (CE is a sum -> exact when reduced).
        my_imgs = np.arange(rank, len(rows), world)
        ce_sum, tok_sum = 0.0, 0
        for b0 in range(0, len(my_imgs), batch_size):
            idxs = my_imgs[b0:b0 + batch_size]
            rb = rows[idxs]
            fb = avg_betas[idxs].to(device)
            batch = {"fmri": fb,
                     "subject_idx": torch.full((fb.size(0),), sid, device=device)}
            memory, _ = unwrapped.caption_memory(batch, [unwrapped.FMRI])
            valid_row = rb >= 0
            for c in range(C):                              # each reference slot
                vmask = valid_row & view.caption_valid[np.clip(rb, 0, None), c]
                if not vmask.any():
                    continue
                sel = np.where(vmask)[0]
                ref = torch.from_numpy(
                    view.caption_ids[rb[sel], c].astype(np.int64)).to(device)
                mem_c = memory[torch.from_numpy(sel).to(device)]
                logits = unwrapped.caption_logits(ref[:, :-1], mem_c)
                tgt = ref[:, 1:]
                ce_sum += float(torch.nn.functional.cross_entropy(
                    logits.reshape(-1, V).float(), tgt.reshape(-1),
                    ignore_index=pad, reduction="sum"))
                tok_sum += int((tgt != pad).sum())
        # All-reduce the per-rank partials -> exact global mean CE on all ranks
        # (no-op at world==1, so the single-GPU result is unchanged).
        stats = accelerator.reduce(
            torch.tensor([ce_sum, float(tok_sum)], device=device),
            reduction="sum")
        per_sub.append((s, float(stats[0]) / max(float(stats[1]), 1.0)))
    return per_sub


def _multi_recurrence_score(accelerator, model, es_specs, image_modalities):
    """Early-stop signal for the focused recurrence-only model: mean over
    subjects of [R²(V1→IT) + R²(V1+image→IT)] / 2 on the held-out IT voxels
    (per-voxel signed R^2). These are exactly the two completions the mission
    gates on, so the checkpoint is selected for the head-to-head vs ridge."""
    main = accelerator.is_main_process
    unwrapped = accelerator.unwrap_model(model)
    early = unwrapped._recur_early_ids
    tgt = unwrapped._recur_target_ids
    per_sub = []
    for spec in es_specs:
        sidx = spec["view"].subject_idx
        early_tok = unwrapped.fmri_tokens_for_rois(early, sidx)
        it_tok = unwrapped.fmri_tokens_for_rois(tgt, sidx)
        if len(early_tok) == 0 or len(it_tok) == 0:
            if main:
                per_sub.append((spec["s"], float("nan")))
            continue
        plans = [
            {"enc": [(FourMBrain.FMRI, early_tok)],
             "dec": [(FourMBrain.FMRI, it_tok)]},                       # V1→IT
            {"enc": [(FourMBrain.FMRI, early_tok)]
                    + [(m, None) for m in image_modalities],
             "dec": [(FourMBrain.FMRI, it_tok)]},                       # V1+img→IT
        ]
        scores = []
        for plan in plans:
            raw, covered = evaluate_plan(accelerator, model, spec["loader"], plan)
            if not main:
                continue
            pv, tv = raw[FourMBrain.FMRI]
            r = pearson_per_column(tv[:, covered], pv[:, covered])
            scores.append(float(np.nanmean(signed_r2(r))))
        if main:
            per_sub.append((spec["s"], float(np.mean(scores)) if scores else float("nan")))
    return per_sub


def _decoding_geometry_metrics(pred, target, row_batch_size=32):
    """Return raw-space diagnostics for ``(N, tokens, dim)`` predictions.

    The cosine and norms use the same per-image flattened vectors as retrieval.
    Rows are processed in bounded chunks because a full five-subject DINOv3
    validation array is large enough that float64 temporaries can exhaust host
    memory.
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError(
            f"decoding prediction/target shape mismatch: {pred.shape} vs "
            f"{target.shape}")
    if pred.ndim < 2 or pred.shape[0] == 0:
        raise ValueError(
            f"expected a non-empty batch of decoding vectors, got {pred.shape}")
    row_batch_size = int(row_batch_size)
    if row_batch_size < 1:
        raise ValueError("row_batch_size must be positive")

    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    squared_error_sum = 0.0
    cosine_sum = 0.0
    pred_norm_sum = 0.0
    target_norm_sum = 0.0
    eps = np.finfo(np.float64).eps
    for start in range(0, pred_flat.shape[0], row_batch_size):
        stop = min(start + row_batch_size, pred_flat.shape[0])
        p = pred_flat[start:stop].astype(np.float64, copy=False)
        t = target_flat[start:stop].astype(np.float64, copy=False)
        diff = p - t
        squared_error_sum += float(np.einsum("ij,ij->", diff, diff))
        dot = np.einsum("ij,ij->i", p, t)
        pred_norm = np.sqrt(np.einsum("ij,ij->i", p, p))
        target_norm = np.sqrt(np.einsum("ij,ij->i", t, t))
        cosine_sum += float(np.sum(dot / np.maximum(
            pred_norm * target_norm, eps)))
        pred_norm_sum += float(np.sum(pred_norm))
        target_norm_sum += float(np.sum(target_norm))

    n_rows = pred_flat.shape[0]
    return {
        "mse": squared_error_sum / pred.size,
        "flat_cosine": cosine_sum / n_rows,
        "pred_norm": pred_norm_sum / n_rows,
        "target_norm": target_norm_sum / n_rows,
    }


def _multi_decoding_score(accelerator, model, es_specs, image_modalities,
                           *, per_image_output=None, spatial_component_output=None):
    """Per-subject fMRI->image retrieval for decoding-based selection signals.

    Decodes one image modality (``dinov3`` if present, else the first) from
    fMRI on the **input-side per-image-averaged** held-out set (either carved
    validation or test-as-validation). Repeated betas per stimulus are averaged
    into one denoised voxel vector and forwarded ONCE via
    ``spec["avg_loader"]``, so selection matches the final decoding eval -- no
    output-side averaging of noisy single-trial predictions. Flattens the
    predicted/target patch tokens and scores full-set forward (brain->image)
    retrieval. Returns ``[(subject, top1, top5, two_way)]`` on the main process
    (NaN where the modality is absent). The ``omni`` score uses **raw top1**
    (user choice -- the
    interpretable metric); top5 and two_way are returned for logging only.
    NB: raw top1 is empirically small (~0.07 vs enc_nc ~0.78), so the decoding
    term contributes only ~10% of the 50/50 selection signal -- an accepted
    tradeoff."""
    main = accelerator.is_main_process
    dec_mod = "dinov3" if "dinov3" in image_modalities else image_modalities[0]
    prediction_source = ("retrieval_preds" if getattr(accelerator.unwrap_model(model),
                          "image_retrieval_head_modality", None) == dec_mod else "preds")
    per_sub = []
    geometry = []
    for subject_position, spec in enumerate(es_specs):
        loader = spec.get("avg_loader")
        if loader is None:                 # defensive: malformed legacy spec
            per_sub.append((spec["s"], float("nan"), float("nan"), float("nan")))
            continue
        out = evaluate_split(accelerator, model, loader,
                             encoder_set=[FourMBrain.FMRI], decoder_set=[dec_mod],
                             use_retrieval_head=True)
        if not main:
            continue
        if dec_mod not in out:
            per_sub.append((spec["s"], float("nan"), float("nan"), float("nan")))
            continue
        pred, tgt = out[dec_mod]                   # (n_img, P, D) -- pre-averaged
        spatial_arrays = (pred, tgt) if spatial_component_output is not None else None
        diag = _decoding_geometry_metrics(pred, tgt)
        geometry.append(diag)
        print(
            f"[dec_geometry] subject={spec['s']} modality={dec_mod} "
            f"prediction_source={prediction_source} "
            f"mse={diag['mse']:.7g} flat_cosine={diag['flat_cosine']:.7g} "
            f"pred_norm={diag['pred_norm']:.7g} "
            f"target_norm={diag['target_norm']:.7g}")
        pred = pred.reshape(pred.shape[0], -1)     # flat
        tgt = tgt.reshape(tgt.shape[0], -1)
        if per_image_output is None:
            res = retrieval_metrics(pred, tgt, ks=(1, 5))
        else:
            from fmri_enc.training.five_task_report import _json_value
            image_ids = loader.dataset.img_labels.tolist()
            if len(image_ids) != len(pred) or len(set(image_ids)) != len(pred):
                raise ValueError("saved retrieval outcomes require aligned unique image IDs")
            res, outcomes = retrieval_metrics(pred, tgt, ks=(1, 5), return_per_query=True)
            with (Path(per_image_output) / f"subject_{subject_position:02d}.json").open("x") as stream:
                json.dump(_json_value({
                    "subject": spec["s"], "image_ids": image_ids, "gallery_image_ids": image_ids,
                    "averaging": "input_per_image", "representation": "flat",
                    "image_modality": dec_mod, "gallery": "raw_cached_image_tokens",
                    "scorer": RETRIEVAL_SCORER_VERSION, "prediction_source": prediction_source,
                    "summary": res, "outcomes": outcomes,
                }), stream, allow_nan=False)
        f = res["forward"]
        per_sub.append((spec["s"], float(f["top1"]), float(f["top5"]),
                        float(f["two_way"])))
        if spatial_arrays is not None:
            from fmri_enc.training.five_task_report import _json_value
            from fmri_enc.training.retrieval_spatial_diagnostic import spatial_component_report
            report = spatial_component_report(*spatial_arrays,
                loader.dataset.img_labels.tolist(), reference=res)
            report.update(subject=spec["s"], image_modality=dec_mod,
                          averaging="input_per_image", prediction_source=prediction_source)
            destination = Path(spatial_component_output) / f"subject_{subject_position:02d}.json"
            with destination.open("x") as stream:
                json.dump(_json_value(report), stream, allow_nan=False)
    if geometry:
        mean_diag = {
            key: float(np.nanmean([item[key] for item in geometry]))
            for key in geometry[0]
        }
        print(
            f"[dec_geometry] subject=mean modality={dec_mod} "
            f"prediction_source={prediction_source} "
            f"mse={mean_diag['mse']:.7g} "
            f"flat_cosine={mean_diag['flat_cosine']:.7g} "
            f"pred_norm={mean_diag['pred_norm']:.7g} "
            f"target_norm={mean_diag['target_norm']:.7g}")
    return per_sub


def _mean_decoding_top1(per_sub_dec):
    """Mean full-gallery fMRI->image top-1 across subjects."""
    return float(np.nanmean([top1 for _, top1, _, _ in per_sub_dec]))


_VALID_VAL_METRICS = {
    "encoding", "composite", "recurrence", "decoding", "omni", "caption",
    "omni_caption", "five_task",
}


CORE5_SINGLE_ROI_NC_PROTOCOL = "single_roi_nc_v1"
CORE5_SINGLE_ROI_NC_PRIMARY_METRICS = {
    "enc_image": "mean_nc_signed_r2",
    "dec_image": "top1",
    "dec_caption": "CIDEr",
    "xreg": "mean_nc_signed_r2",
    "xreg_image": "mean_nc_signed_r2",
}


def _core5_protocol(cfg, *, validate=False):
    """Return the opt-in paper contract without changing legacy checkpoints.

    Historical ``five_task`` runs used raw brain R² and an even/odd multi-ROI
    query. New experiments must name this protocol explicitly so their saved
    selection definition cannot be confused with those artifacts.
    """
    training = getattr(cfg, "training", None)
    if training is None:
        if validate:
            raise ValueError("core5 protocol validation requires cfg.training")
        return None
    protocol = training.get("core5_protocol")
    if protocol is None:
        return None
    if protocol != CORE5_SINGLE_ROI_NC_PROTOCOL:
        raise ValueError(
            f"unknown training.core5_protocol {protocol!r}; expected "
            f"{CORE5_SINGLE_ROI_NC_PROTOCOL!r}")
    if not validate:
        return protocol

    prefix = f"{CORE5_SINGLE_ROI_NC_PROTOCOL} requires "
    if cfg.training.get("val_metric") != "five_task":
        raise ValueError(prefix + "training.val_metric=five_task")
    # Scoring always averages repeats input-side; training may use single
    # trials (false) or legacy TRAIN image means (true), declared explicitly.
    if not isinstance(cfg.training.get("average_repeats"), bool):
        raise ValueError(prefix + "an explicit boolean training.average_repeats")
    fraction = float(cfg.data.get("val_frac", 0.0))
    if not np.isfinite(fraction) or not (0 < fraction < 1 or (
            fraction == 0 and exploratory_test_selection(cfg))):
        raise ValueError(prefix + "0 < data.val_frac < 1")
    modalities = cfg.data.get("modalities", {})
    if [name for name in modalities if name != "caption"] != ["dinov3"]:
        raise ValueError(prefix + "the single frozen dinov3 image modality")
    if "caption" not in modalities:
        raise ValueError(prefix + "human caption data")
    masking = cfg.model.get("masking", {})
    if masking.get("scheme") != "task_mixture":
        raise ValueError(prefix + "model.masking.scheme=task_mixture")
    weights = masking.get("task_weights") or {}
    all_tasks = {name for name, _ in FourMBrain._TASK_TEMPLATES}
    if set(weights) != all_tasks:
        raise ValueError(prefix + "all nine task_weights explicitly specified")
    core_tasks = set(CORE5_SINGLE_ROI_NC_PRIMARY_METRICS)
    active = set()
    for name, value in weights.items():
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(prefix + "finite nonnegative task weights")
        if value > 0:
            active.add(name)
    residual_only = cfg.training.get("linear_residual_only", False)
    if residual_only:
        # A frozen residual adapter still selects and reports one checkpoint on
        # all five tasks.  Only the three brain-output templates need updates;
        # image/caption validation is cached from the exactly frozen parent and
        # rechecked in full for the selected checkpoint at training end.
        if (not cfg.training.get("reuse_frozen_validation_tasks", False)
                or not active or not active <= {"enc_image", "xreg", "xreg_image"}):
            raise ValueError(
                prefix + "linear_residual_only with frozen validation reuse and "
                "a nonempty subset of enc_image/xreg/xreg_image")
    elif active != core_tasks:
        raise ValueError(prefix + "exactly the five core tasks have positive weight")
    fmri = cfg.model.get("fmri", {})
    if fmri.get("partial_k_dist") != "single":
        raise ValueError(prefix + "model.fmri.partial_k_dist=single")
    if float(masking.get("core_region_probability", 0.0)) != 0.0:
        raise ValueError(prefix + "model.masking.core_region_probability=0")
    return protocol


def _five_task_selection_definition_for_cfg(cfg, reference):
    """Build the serialized selector, including the active metric contract."""
    from fmri_enc.training.five_task_report import five_task_selection_definition
    from fmri_enc.training.five_task_retention import retention_definition

    definition = five_task_selection_definition(
        cfg.training.get("five_task_scales"),
        aggregation=cfg.training.get("five_task_aggregation", "mean"))
    if _core5_protocol(cfg) == CORE5_SINGLE_ROI_NC_PROTOCOL:
        definition.update({
            "metric_contract": CORE5_SINGLE_ROI_NC_PROTOCOL,
            "primary_metrics": dict(CORE5_SINGLE_ROI_NC_PRIMARY_METRICS),
            "region_protocol": "single_roi_to_all_others",
            "source_aggregation": "unweighted_mean_over_present_source_ROIs",
            "brain_target_aggregation": "unweighted_mean_over_held_out_voxels",
            "noise_ceiling_normalization": "per_voxel_signed_r2/max(noise_ceiling,0.01)",
        })
    definition.update(exploratory_metadata(cfg))
    floors = retention_definition(cfg)
    if floors is not None:
        definition["retention_floors"] = floors
    saved = reference["selection_definition"]
    definition["baseline_report"] = saved["baseline_report"]
    definition["baseline_report_sha256"] = saved["baseline_report_sha256"]
    if definition != saved:
        raise ValueError("Five-task selector differs from the original experiment")
    return definition


def _validate_val_metric(val_metric):
    """Return a supported checkpoint-selection metric or fail explicitly."""
    val_metric = str(val_metric)
    if val_metric not in _VALID_VAL_METRICS:
        raise ValueError(
            f"unsupported training.val_metric {val_metric!r}; expected one of "
            f"{sorted(_VALID_VAL_METRICS)}")
    return val_metric


def _selection_checkpoint_metadata(val_metric, val_score):
    """Selection metadata for a newly written checkpoint.

    The legacy ``val_fmri_mean_r2`` key is retained only when it is true:
    checkpoints selected by raw encoding R². Other objectives use only the
    generic metric/score fields.
    """
    metadata = {
        "val_metric": _validate_val_metric(val_metric),
        "val_score": float(val_score),
    }
    if metadata["val_metric"] == "encoding":
        metadata["val_fmri_mean_r2"] = metadata["val_score"]
    return metadata


def _read_selection_checkpoint_metadata(state, fallback_metric=None):
    """Read selection metadata, using config context for legacy checkpoints."""
    if not isinstance(state, dict):
        return None, None
    val_metric = state.get("val_metric")
    val_score = state.get("val_score")
    if val_score is None and state.get("val_fmri_mean_r2") is not None:
        val_metric = val_metric or fallback_metric or "encoding"
        val_score = state["val_fmri_mean_r2"]
    if val_metric is not None:
        val_metric = _validate_val_metric(val_metric)
    return (val_metric,
            float(val_score) if val_score is not None else None)


def _selection_summary_metadata(val_metric, val_score,
                                legacy_encoding_key=None):
    """Generic summary fields plus an optional, truthful encoding alias."""
    if val_metric is not None:
        val_metric = _validate_val_metric(val_metric)
    metadata = {
        "val_metric": val_metric,
        "best_val_score": (float(val_score) if val_score is not None else None),
    }
    if (val_metric == "encoding" and val_score is not None
            and legacy_encoding_key is not None):
        metadata[legacy_encoding_key] = float(val_score)
    return metadata


def _native_shared_linear_runtime(model):
    """Serialize the enabled branch's numerical contract; legacy models omit it."""
    rank = getattr(model, "fmri_native_shared_linear_rank", 0)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= 1024:
        raise ValueError("configured native shared-linear rank must be an integer in [0, 1024]")
    if rank == 0:
        return {}
    version = getattr(model, "fmri_native_shared_linear_version", None)
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("configured native shared-linear version must be integer 1")
    result = {"native_shared_linear_rank": rank,
              "native_shared_linear_version": version}
    for name in ("neural_weight", "joint_image_weight"):
        value = getattr(model, "fmri_native_shared_linear_" + name, None)
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not 0 <= value <= 1 or not math.isfinite(value)
                or (name == "joint_image_weight" and value != 0)):
            raise ValueError("invalid configured native shared-linear " + name)
        result["native_shared_linear_" + name] = float(value)
    return result


def _validate_native_shared_linear_state(model, state=None):
    """Require saved scalar buffers to equal the configured values in FP32."""
    native = _native_shared_linear_runtime(model)
    if not native:
        return
    if state is None:
        state = model.state_dict()
    branches = getattr(model, "fmri_native_shared_linear")
    prefixes = ([f"fmri_native_shared_linear.{index}."
                 for index in range(len(branches))]
                if isinstance(branches, torch.nn.ModuleList)
                else ["fmri_native_shared_linear."])
    for prefix in prefixes:
        for name in ("neural_weight", "joint_image_weight"):
            key = prefix + name
            value = state.get(key)
            expected = torch.tensor(
                native["native_shared_linear_" + name], dtype=torch.float32)
            if (not isinstance(value, torch.Tensor) or value.ndim != 0
                    or value.dtype != torch.float32
                    or not torch.equal(value.detach().cpu(), expected)):
                raise ValueError("checkpoint native shared-linear scalar buffer differs "
                                 "from configuration: " + key)


def _image_retrieval_runtime(model):
    """Identity needed to reproduce the declared brain-to-image prediction."""
    modality = getattr(model, "image_retrieval_head_modality", None)
    if modality is None:
        return {}
    contract = getattr(model, "image_retrieval_head_contract", None)
    if contract is None:
        contract = {"modality": modality,
                    "version": model.image_retrieval_head_version}
    return {"image_retrieval_head": copy.deepcopy(contract)}


def _image_output_runtime(model):
    """Record the opt-in shared nonlinear head without changing retrieval routing."""
    modality = getattr(model, "image_output_head_modality", None)
    return ({} if modality is None else {"image_output_head": {
        "modality": modality, "architecture": "mlp3", "version": model.image_output_head_version}})


def _fmri_output_runtime(model):
    """Record the opt-in shared fMRI output MLP; the linear readout omits it."""
    contract = getattr(model, "fmri_output_head_contract", None)
    return {} if contract is None else {"fmri_output_head": copy.deepcopy(contract)}


def _fmri_input_runtime(model):
    """Record the opt-in shared fMRI input MLP and read/write tying; defaults omit them."""
    contract = getattr(model, "fmri_input_head_contract", None)
    runtime = {} if contract is None else {"fmri_input_head": copy.deepcopy(contract)}
    if getattr(model, "fmri_tie_read_write", False):
        runtime["fmri_tie_read_write"] = True
    summary = getattr(model, "fmri_roi_summary_contract", None)
    if summary is not None:
        runtime["fmri_roi_summary_tokens"] = copy.deepcopy(summary)
    return runtime


def _caption_decoder_runtime(model):
    """Record captions decoded by the shared Transformer decoder and the 4M
    decoder context; the defaults (private caption decoder, raw memory) omit them."""
    runtime = ({"caption_shared_decoder": True}
               if getattr(model, "caption_shared_decoder", False) else {})
    if getattr(model, "decoder_fourm_context", False):
        runtime["decoder_fourm_context"] = True
    return runtime


def _task_conditioning_runtime(model):
    """Record task-row semantics, not merely a shape-compatible embedding."""
    contract = getattr(model, "task_conditioning_contract", None)
    return {} if contract is None else {"task_conditioning": copy.deepcopy(contract)}


def _moe_runtime(model):
    """Record the opt-in token-routed MoE FFNs; dense models omit it."""
    contract = getattr(model, "moe_contract", None)
    return {} if contract is None else {"moe": copy.deepcopy(contract)}


def _validate_image_retrieval_config(cfg):
    """Validate shared-head MindEye loss or an optional retrieval projector."""
    from fmri_enc.training.mindeye_retrieval import resolve_mindeye_schedule

    schedule = resolve_mindeye_schedule(cfg, 1)
    head = cfg.get("model", {}).get("image_retrieval_head")
    adapter = cfg.get("model", {}).get("mindeye2_retrieval_adapter")
    if head is not None and adapter is not None:
        raise ValueError("image_retrieval_head and mindeye2_retrieval_adapter are mutually exclusive")
    if adapter is not None:
        if (not isinstance(adapter, dict)
                or adapter.get("modality") != "dinov3"):
            raise ValueError(
                "optional mindeye2_retrieval_adapter must target dinov3")
    if head is None and adapter is None and schedule is None:
        return
    if head is not None and (not isinstance(head, dict) or set(head) != {"modality"}
                             or head["modality"] != "dinov3"):
        raise ValueError("optional image_retrieval_head must be {modality: dinov3}")
    modalities = [name for name in cfg.data.modalities if name != "caption"]
    if modalities != ["dinov3"]:
        raise ValueError("image retrieval training requires the single frozen dinov3 modality")
    masking = cfg.model.get("masking", {})
    if masking.get("scheme") != "task_mixture":
        raise ValueError("image retrieval training requires whole-image task_mixture masks")
    if float((masking.get("task_weights") or {}).get("dec_image", 1.)) <= 0:
        raise ValueError("image retrieval training requires positive dec_image task weight")
    retrieval = cfg.training.get("image_retrieval_loss") or {}
    mse_weight = float(retrieval.get("mse_weight", 1.0))
    if not np.isfinite(mse_weight) or mse_weight < 0:
        raise ValueError("image retrieval mse_weight must be finite and nonnegative")
    if retrieval.get("modality", "dinov3") != "dinov3":
        raise ValueError("image retrieval loss must use the dinov3 prediction")
    weights = [float(retrieval.get(key + "_weight", 0.)) for key in ("cosine", "contrastive")]
    if not all(np.isfinite(w) and w >= 0 for w in weights) or not any(weights):
        raise ValueError("image retrieval requires finite nonnegative weights and an active loss")
    if schedule is not None and (weights[0] != 0 or weights[1] <= 0):
        raise ValueError("MindEye retrieval requires cosine_weight=0 and positive contrastive_weight")


def _validate_fmri_decoder_runtime(model, runtime):
    """Validate inference settings that tensor shapes alone cannot establish."""
    if not isinstance(runtime, dict):
        raise ValueError("checkpoint model_runtime must be a mapping")
    expected_conditioning = _task_conditioning_runtime(model).get("task_conditioning")
    saved_conditioning = runtime.get("task_conditioning")
    if expected_conditioning is None:
        if "task_conditioning" in runtime:
            raise ValueError("disabled task_conditioning must omit checkpoint runtime metadata")
    elif (not isinstance(saved_conditioning, dict)
          or saved_conditioning != expected_conditioning
          or type(saved_conditioning.get("version")) is not int):
        raise ValueError("checkpoint task_conditioning differs from the configured model")
    adaptive_budget = runtime.get("fmri_adaptive_input_token_budget", 0)
    if (isinstance(adaptive_budget, bool) or not isinstance(adaptive_budget, int)
            or adaptive_budget != getattr(getattr(model, "fmri_embed", None),
                                          "adaptive_input_token_budget", 0)):
        raise ValueError("checkpoint adaptive input token budget differs from the configured model")
    expected_output = _image_output_runtime(model).get("image_output_head")
    saved_output = runtime.get("image_output_head")
    if expected_output is None:
        if "image_output_head" in runtime:
            raise ValueError("default image output head must omit its runtime metadata")
    elif (not isinstance(saved_output, dict) or saved_output != expected_output
          or isinstance(saved_output.get("version"), bool)
          or not isinstance(saved_output.get("version"), int)):
        raise ValueError("checkpoint image output head differs from the configured model")
    expected_fmri_output = _fmri_output_runtime(model).get("fmri_output_head")
    if expected_fmri_output is None:
        if "fmri_output_head" in runtime:
            raise ValueError("default fMRI readout must omit fmri_output_head runtime metadata")
    elif runtime.get("fmri_output_head") != expected_fmri_output:
        raise ValueError("checkpoint fMRI output head differs from the configured model")
    expected_fmri_input = _fmri_input_runtime(model).get("fmri_input_head")
    if expected_fmri_input is None:
        if "fmri_input_head" in runtime:
            raise ValueError("default fMRI read must omit fmri_input_head runtime metadata")
    elif runtime.get("fmri_input_head") != expected_fmri_input:
        raise ValueError("checkpoint fMRI input head differs from the configured model")
    if runtime.get("fmri_tie_read_write", False) is not bool(getattr(model, "fmri_tie_read_write", False)):
        raise ValueError("checkpoint fMRI read/write tying differs from the configured model")
    if runtime.get("fmri_roi_summary_tokens") != getattr(model, "fmri_roi_summary_contract", None):
        raise ValueError("checkpoint fMRI ROI summary tokens differ from the configured model")
    if (runtime.get("caption_shared_decoder", False)
            is not bool(getattr(model, "caption_shared_decoder", False))):
        raise ValueError("checkpoint caption decoder sharing differs from the configured model")
    if (runtime.get("decoder_fourm_context", False)
            is not bool(getattr(model, "decoder_fourm_context", False))):
        raise ValueError("checkpoint 4M decoder context differs from the configured model")
    expected_moe = _moe_runtime(model).get("moe")
    if expected_moe is None:
        if "moe" in runtime:
            raise ValueError("dense checkpoint must omit moe runtime metadata")
    elif runtime.get("moe") != expected_moe:
        raise ValueError("checkpoint MoE FFN differs from the configured model")
    expected_head = _image_retrieval_runtime(model).get("image_retrieval_head")
    saved_head = runtime.get("image_retrieval_head")
    if expected_head is None:
        if "image_retrieval_head" in runtime:
            raise ValueError("disabled checkpoint image retrieval head must omit its runtime metadata")
    elif (not isinstance(saved_head, dict) or saved_head != expected_head
          or isinstance(saved_head.get("version"), bool)
          or not isinstance(saved_head.get("version"), int)):
        raise ValueError("checkpoint image retrieval head differs from the configured model")
    native = _native_shared_linear_runtime(model)
    rank = runtime.get("native_shared_linear_rank", 0)
    if (isinstance(rank, bool) or not isinstance(rank, int)
            or rank != native.get("native_shared_linear_rank", 0)):
        raise ValueError("checkpoint native shared-linear rank differs from the configured model")
    for name in ("version", "neural_weight", "joint_image_weight"):
        key = "native_shared_linear_" + name
        if rank == 0:
            if key in runtime:
                raise ValueError("disabled checkpoint native shared-linear branch must omit " + name)
            continue
        value = runtime.get(key)
        numeric_type = int if name == "version" else Real
        if (isinstance(value, bool) or not isinstance(value, numeric_type)
                or value != native[key] or not math.isfinite(value)):
            raise ValueError("checkpoint native shared-linear " + name + " differs from the configured model")
    isolated = runtime.get("encoder_isolate_modalities", False)
    if (not isinstance(isolated, bool)
            or isolated != getattr(model, "encoder_isolate_modalities", False)):
        raise ValueError("checkpoint encoder modality isolation differs from the configured model")
    attention = runtime.get("fmri_decoder_attention", "standard")
    expected = getattr(model, "fmri_decoder_attention", "standard")
    if not isinstance(attention, str) or attention not in ("standard", "cross_only") or attention != expected:
        raise ValueError("checkpoint fMRI decoder attention differs from the configured model")
    if attention == "cross_only":
        chunk = runtime.get("fmri_decoder_eval_parent_chunk_size", 32)
        expected_chunk = getattr(model, "fmri_decoder_eval_parent_chunk_size", 32)
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1 or chunk != expected_chunk:
            raise ValueError("checkpoint fMRI decoder evaluation chunk differs from the frozen runtime")


def _load_model_initialization(model, checkpoint_path, *,
                               allow_zero_linear_residual_init=False):
    """Strictly initialize ``model`` from a local model-only checkpoint.

    Optimizer, scheduler, RNG, and EMA state are intentionally not restored:
    this is a fresh fine-tuning run, not an interrupted-run resume. PyTorch's
    restricted weights-only loader avoids unpickling arbitrary checkpoint
    objects. An explicit opt-in can add only a newly configured, zero-valued
    linear residual module; every existing tensor and runtime setting must
    remain compatible. Evaluation loading never performs this migration.
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"initialization checkpoint not found: {path}")
    original_stat = path.stat()
    state = torch.load(path, map_location="cpu", weights_only=True)
    with path.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    final_stat = path.stat()
    if ((original_stat.st_ino, original_stat.st_size, original_stat.st_mtime_ns)
            != (final_stat.st_ino, final_stat.st_size, final_stat.st_mtime_ns)):
        raise ValueError("initialization checkpoint changed while loading")
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError(
            f"initialization checkpoint must contain a model state dict: {path}")
    if not isinstance(allow_zero_linear_residual_init, bool):
        raise ValueError("allow_zero_linear_residual_init must be a boolean")
    runtime = state.get("model_runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("initialization model_runtime must be a mapping")
    _validate_fmri_decoder_runtime(model, runtime)
    _validate_native_shared_linear_state(model, state["model"])
    saved_groups = runtime.get("fmri_linear_residual_groups", 0)
    groups = getattr(model, "fmri_linear_residual_groups", 0)
    if (not isinstance(saved_groups, int) or isinstance(saved_groups, bool)
            or saved_groups < 0):
        raise ValueError("invalid checkpoint fMRI linear residual group count")
    saved_joint_gates = runtime.get("fmri_linear_residual_joint_gates", False)
    joint_gates = getattr(model, "fmri_linear_residual_joint_gates", False)
    adding_zero_residual = (allow_zero_linear_residual_init
                            and saved_groups == 0 and groups > 0)
    if (not isinstance(saved_joint_gates, bool)
            or (saved_joint_gates and saved_groups == 0)
            or (saved_joint_gates != joint_gates and not adding_zero_residual)):
        raise ValueError("initialization fMRI linear residual joint gates differ; "
                         "only a complete zero-residual migration may add gates")
    weights = state["model"]
    # Shape-compatible tensors can still describe different inference or ROI
    # layouts. Check every initialization before copying buffers or allowing a
    # source validation score to seed the new run's epoch-zero candidate.
    embed = getattr(model, "fmri_embed", None)
    for key, attribute, default in (
            ("fmri_readout_normalization", "readout_normalization", "mean"),
            ("fmri_decoder_queries_per_token", "decoder_queries_per_token", 1),
            ("fmri_independent_decoder_queries", "independent_decoder_queries", False)):
        value = runtime.get(key, default)
        if type(value) is not type(default) or value != getattr(embed, attribute, default):
            raise ValueError(f"initialization runtime differs: {key}")
    expected = model.state_dict()
    for key, target in expected.items():
        fixed_layout = (not target.is_floating_point() and not target.is_complex())
        # Floating counts are fixed tokenizer layout, unlike fitted loss weights.
        fixed_layout |= key.startswith("fmri_embed.slots.") and key.endswith(".tok_counts")
        if fixed_layout:
            value = weights.get(key)
            if (not torch.is_tensor(value) or value.dtype != target.dtype
                    or not torch.equal(value.cpu(), target.cpu())):
                raise ValueError(f"initialization tokenizer layout differs: {key}")
    migration = None
    if saved_groups != groups:
        module = getattr(model, "fmri_linear_residual", None)
        if (not allow_zero_linear_residual_init or saved_groups != 0
                or groups <= 0 or module is None):
            raise ValueError("initialization fMRI linear residual groups differ; "
                             "only an explicit zero-residual migration is supported")
        new_weights = {f"fmri_linear_residual.{key}": value
                       for key, value in module.state_dict().items()}
        if (not new_weights or set(expected) - set(weights) != set(new_weights)
                or set(weights) - set(expected)):
            raise ValueError("zero-residual initialization may add only the complete new mixer module")
        if any(not torch.isfinite(value).all() or torch.count_nonzero(value)
               for value in new_weights.values()):
            raise ValueError("new linear residual weights must all be exactly zero")
        for key, value in weights.items():
            target = expected[key]
            if not isinstance(value, torch.Tensor) or value.shape != target.shape:
                raise ValueError(f"zero-residual initialization tensor shape differs: {key}")
        weights = {**weights, **new_weights}
        migration = {"kind": "add_zero_fmri_linear_residual", "from_groups": 0,
                     "to_groups": groups, "added_keys": sorted(new_weights)}
        if joint_gates:
            migration["to_joint_gates"] = True
    elif allow_zero_linear_residual_init:
        raise ValueError("allow_zero_linear_residual_init requires a new 0-to-enabled migration")
    model.load_state_dict(weights, strict=True)
    _validate_native_shared_linear_state(model)
    source_val_metric, source_val_score = _read_selection_checkpoint_metadata(
        state)
    source_epoch = state.get("epoch")
    provenance = {
        "checkpoint": str(path),
        "source_sha256": source_sha256,
        "source_epoch": (int(source_epoch) if source_epoch is not None else None),
        "source_weights": "ema" if state.get("ema", False) else "raw",
        "source_epoch_provenance": state.get("epoch_provenance"),
        "source_val_metric": source_val_metric,
        "source_val_score": source_val_score,
        "source_selection_definition": state.get("selection_definition"),
        "source_selection_tie_break_score": state.get("selection_tie_break_score"),
    }
    for name in ("selection_primary_scores", "selection_score_provenance",
                 "native_shared_linear_calibration"):
        if state.get(name) is not None:
            provenance["source_" + name] = copy.deepcopy(state[name])
    if migration is not None:
        provenance["migration"] = migration
    return provenance


def _evaluate_initialization_enabled(cfg):
    """Opt in to fresh five-task validation before any fine-tuning update.

    Residual-only training already evaluates epoch zero; explicitly enabling
    this flag there is redundant and still uses the same single evaluation.
    """
    enabled = cfg.training.get("evaluate_initialization", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.evaluate_initialization must be a boolean")
    if not enabled:
        return False
    prefix = "training.evaluate_initialization requires "
    if not cfg.training.get("init_checkpoint"):
        raise ValueError(prefix + "training.init_checkpoint")
    if cfg.training.get("preserve_init_selection", False) is not False:
        raise ValueError(prefix + "preserve_init_selection=false; source scores are not reused")
    fraction = float(cfg.data.get("val_frac", 0.))
    if (cfg.training.get("val_metric") != "five_task"
            or not np.isfinite(fraction) or fraction <= 0):
        raise ValueError(prefix + "five_task selection and positive image-disjoint validation")
    return True


def _frozen_native_residual_enabled(cfg):
    """Fail closed before assembly for the first anchored joint-SGD protocol."""
    enabled = cfg.training.get("frozen_native_residual", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.frozen_native_residual must be a boolean")
    if not enabled:
        return False
    prefix = "training.frozen_native_residual requires "
    native = cfg.model.get("fmri", {}).get("native_shared_linear", {})
    if (not cfg.training.get("init_checkpoint") or not native
            or not 0 < float(native.get("neural_weight", 0.)) < 1):
        raise ValueError(prefix + "an initialized native branch with 0 < neural_weight < 1")
    if (cfg.training.get("linear_residual_only", False)
            or cfg.training.get("ema_decay", 0)
            or not cfg.optimizer.get("selective_weight_decay", False)):
        raise ValueError(prefix + "shared-model SGD, EMA disabled and trainable-only optimizer groups")
    if (cfg.training.get("core5_protocol") != "single_roi_nc_v1"
            or cfg.training.get("evaluate_initialization") is not True
            or cfg.training.get("average_repeats") is not True):
        raise ValueError(prefix + "single_roi_nc_v1, averaged inputs and fresh epoch-zero validation")
    masking = cfg.model.get("masking", {})
    tasks = masking.get("task_weights", {})
    core = {"enc_image", "dec_image", "dec_caption", "xreg", "xreg_image"}
    extensions = {"enc_caption", "enc_image_caption", "xreg_caption", "xreg_image_caption"}
    if (masking.get("scheme") != "task_mixture"
            or any(not np.isfinite(tasks.get(t, 1.)) or tasks.get(t, 1.) <= 0 for t in core)
            or any(tasks.get(t, 1.) != 0 for t in extensions)):
        raise ValueError(prefix + "all five core tasks active and caption-conditioned tasks explicitly zero")
    return True


def _freeze_native_residual_base(model):
    if getattr(model, "mindeye2_retrieval_adapter", None) is not None:
        raise ValueError("frozen native residual training starts from the joint parent, not an external adapter")
    model.enable_frozen_native_residual_training()
    branch = model.fmri_native_shared_linear
    return {
        "kind": "shared_4m_sgd_with_frozen_train_fit_native_base",
        "frozen_native_sha256": _non_residual_state_sha256(branch.state_dict(), ()),
        "frozen_params": sum(p.numel() for p in branch.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epoch_zero_validation": True, "frozen_state_verified": False,
        "prediction": "eta * shared_neural + (1 - eta) * frozen_native",
        "augmentation": "same visible-input and target MixUp; affine base commutes with MixUp",
    }


def _verify_frozen_native_residual(model, metadata):
    branch = model.fmri_native_shared_linear
    if (any(p.requires_grad or p.grad is not None for p in branch.parameters())
            or _non_residual_state_sha256(branch.state_dict(), ()) != metadata["frozen_native_sha256"]):
        raise ValueError("frozen native residual training changed its fitted base")
    metadata["frozen_state_verified"] = True


def _linear_residual_only_enabled(cfg):
    """Validate the opt-in training protocol before expensive data assembly."""
    enabled = cfg.training.get("linear_residual_only", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.linear_residual_only must be a boolean")
    if not enabled:
        return False
    prefix = "training.linear_residual_only requires "
    if not cfg.training.get("init_checkpoint"):
        raise ValueError(prefix + "training.init_checkpoint")
    if cfg.training.get("ema_decay"):
        raise ValueError(prefix + "EMA disabled")
    if cfg.training.get("preserve_init_selection", False) is not False:
        raise ValueError(prefix + "preserve_init_selection=false; epoch 0 is evaluated in the current runtime")
    fraction = float(cfg.data.get("val_frac", 0.))
    if (cfg.training.get("val_metric") != "five_task"
            or not np.isfinite(fraction) or fraction <= 0):
        raise ValueError(prefix + "five_task selection and positive image-disjoint validation")
    groups = cfg.model.get("fmri", {}).get("linear_residual_groups", 0)
    if (isinstance(groups, (bool, np.bool_)) or not isinstance(groups, (int, np.integer))
            or groups <= 0):
        raise ValueError(prefix + "a positive model.fmri.linear_residual_groups")
    masking = cfg.model.get("masking", {})
    if masking.get("scheme") != "task_mixture":
        raise ValueError(prefix + "task_mixture masking")
    weights = masking.get("task_weights") or {}
    active = set()
    for name, _ in FourMBrain._TASK_TEMPLATES:
        value = float(weights.get(name, 1.))
        if not np.isfinite(value) or value < 0:
            raise ValueError(prefix + "finite nonnegative task weights")
        if value > 0:
            active.add(name)
    if not active or not active <= {"enc_image", "xreg", "xreg_image"}:
        raise ValueError(prefix + "a nonempty active subset of enc_image/xreg/xreg_image only")
    return True


def _non_residual_state_sha256(state, residual_state_keys):
    """Hash sorted names, dtypes, shapes and exact bytes of frozen tensors.

    Byte views support BF16 and scalar buffers without converting their values.
    Exclusion uses exact module state keys, never a substring match.
    """
    excluded = set(residual_state_keys)
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if name in excluded:
            continue
        header = json.dumps([name, str(value.dtype), list(value.shape)],
                            separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def _freeze_linear_residual_only(model):
    """Freeze the shared model, leaving only the exact residual module trainable."""
    module = getattr(model, "fmri_linear_residual", None)
    active = set(getattr(model, "_task_names", ()))
    if (getattr(model, "fmri_linear_residual_groups", 0) <= 0
            or not isinstance(module, torch.nn.Module)
            or not list(module.parameters())
            or getattr(model, "masking_scheme", None) != "task_mixture"
            or not active or not active <= {"enc_image", "xreg", "xreg_image"}):
        raise ValueError("linear_residual_only needs an existing residual module and active brain-output tasks only")
    model.requires_grad_(False)
    module.requires_grad_(True)
    model.eval()
    keys = sorted(f"fmri_linear_residual.{name}" for name in module.state_dict())
    return {
        "train_mode": "eval_with_autograd", "epoch_zero_validation": True,
        "trainable_parameter_keys": sorted(name for name, p in model.named_parameters() if p.requires_grad),
        "residual_state_keys": keys,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "initial_non_residual_sha256": _non_residual_state_sha256(model.state_dict(), keys),
        "selected_non_residual_sha256": None, "frozen_state_verified": False,
    }


def _verify_linear_residual_only_state(state, metadata):
    """Verify the selected state's frozen tensors before reporting any result."""
    selected_hash = _non_residual_state_sha256(state, metadata["residual_state_keys"])
    if selected_hash != metadata["initial_non_residual_sha256"]:
        raise ValueError("linear_residual_only selected checkpoint changed frozen non-residual state")
    return {**metadata, "selected_non_residual_sha256": selected_hash,
            "frozen_state_verified": True}


def _reuse_frozen_validation_enabled(cfg, linear_residual_only):
    enabled = cfg.training.get("reuse_frozen_validation_tasks", False)
    if not isinstance(enabled, bool) or (enabled and not linear_residual_only):
        raise ValueError("training.reuse_frozen_validation_tasks must be a boolean "
                         "and requires validated linear_residual_only mode when enabled")
    return enabled


def _check_validation_on_all_ranks(accelerator, valid, message):
    """Refuse collectively before any rank enters subsequent scorer collectives."""
    failed = torch.tensor([not valid], dtype=torch.int32, device=accelerator.device)
    if getattr(accelerator, "num_processes", 1) > 1:
        failed = accelerator.gather(failed)
    if bool(failed.sum().item()):
        raise ValueError(message)


def _verify_frozen_validation_state(accelerator, model, metadata):
    digest = _non_residual_state_sha256(
        accelerator.unwrap_model(model).state_dict(), metadata["residual_state_keys"])
    _check_validation_on_all_ranks(
        accelerator, digest == metadata["initial_non_residual_sha256"],
        "reuse_frozen_validation_tasks: frozen non-residual state changed before validation reuse/recheck")
    return digest


def _collect_five_task_validation(accelerator, model, es_specs, image_modalities,
                                  cfg, tokenizer, *, encoding=None, reused=None):
    """Keep the normal five-scorer order; optional rows come only from this run."""
    protocol = _core5_protocol(cfg)
    encoding_rows = (encoding if encoding is not None else _multi_encoding_score(
        accelerator, model, es_specs, image_modalities, True))
    if protocol == CORE5_SINGLE_ROI_NC_PROTOCOL:
        # Encoding scorer returns (subject, raw, NC); put the active primary
        # in column one, consistently with every other task row.
        encoding_rows = [(subject, nc_score, raw_score)
                         for subject, raw_score, nc_score in encoding_rows]
    rows = {"enc_image": encoding_rows}
    rows["dec_image"] = (copy.deepcopy(reused["dec_image"]) if reused is not None
                         else _multi_decoding_score(accelerator, model, es_specs, image_modalities))
    region_scorer = (_multi_single_source_region_score
                     if protocol == CORE5_SINGLE_ROI_NC_PROTOCOL
                     else _multi_region_score)
    region_options = ({"return_by_source": True}
                      if (protocol == CORE5_SINGLE_ROI_NC_PROTOCOL
                          and getattr(cfg, "training", {}).get("fit_monitor") is not None)
                      else {})
    rows["xreg"] = region_scorer(accelerator, model, es_specs, **region_options)
    rows["xreg_image"] = region_scorer(
        accelerator, model, es_specs, conditioned=True, **region_options)
    rows["dec_caption"] = (copy.deepcopy(reused["dec_caption"]) if reused is not None
                           else _multi_generated_caption_score(accelerator, model, es_specs, cfg, tokenizer))
    return rows


def _five_task_validation_primaries(subjects, rows, definition):
    from fmri_enc.training.five_task_report import FIVE_TASKS, five_task_selection_score

    for task in FIVE_TASKS:
        if [row[0] for row in rows[task]] != list(subjects):
            raise ValueError(f"Five-task validation subject rows differ for {task}")
    per_subject = {}
    for i, subject in enumerate(subjects):
        per_subject[subject] = {task: rows[task][i][1] for task in FIVE_TASKS}
        five_task_selection_score(per_subject[subject], definition["scales"],
                                  aggregation=definition["aggregation"])
    means = {task: float(np.mean([value[task] for value in per_subject.values()])) for task in FIVE_TASKS}
    return per_subject, means


def _seed_best_from_initialization(model, initialization, val_metric, *,
                                   selection_definition=None):
    """Use a compatible source score as the epoch-0 fine-tuning baseline."""
    if not initialization:
        return -np.inf, None, 0
    source_metric = initialization.get("source_val_metric")
    source_score = initialization.get("source_val_score")
    if (source_metric != _validate_val_metric(val_metric)
            or source_score is None or not np.isfinite(source_score)):
        return -np.inf, None, 0
    if val_metric == "five_task":
        if (selection_definition is None
                or initialization.get("source_selection_definition") != selection_definition):
            return -np.inf, None, 0
        if selection_definition["aggregation"] == "minimum":
            secondary = initialization.get("source_selection_tie_break_score")
            if secondary is None or not np.isfinite(secondary):
                return -np.inf, None, 0
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    return float(source_score), state, 0


def _multi_generated_caption_score(accelerator, model, es_specs, cfg, tokenizer):
    """Deterministic image-averaged validation generation, without test writes."""
    scores = []
    for spec in es_specs:
        cfg_s = copy.deepcopy(cfg)
        cfg_s.subject = spec["s"]
        summary = run_caption_eval(
            accelerator, model, spec["view"], spec["eval_idx"], cfg_s, tokenizer,
            subject_idx=spec["view"].subject_idx, write_outputs=False,
            prefix=f"[{'exploratory TEST' if exploratory_test_selection(cfg) else 'validation'} {spec['s']}]")
        scores.append((spec["s"], summary["metrics"]["CIDEr"] if summary else float("nan")))
    return scores


def run_checkpoint_test_evaluation(accelerator, model, msb, cfg, ckpt_info,
                                   out_name="test_avg_summary.json", evaluation_split="test"):
    """Evaluate one snapshot on TEST, validation, or a frozen LAION OOD benchmark block.

    Historical leaf field names retain ``test`` for compatibility. The common
    scorecard protocol and returned summary identify the actual evaluation split.
    """
    from fmri_enc.training.five_task_report import build_five_task_report

    if evaluation_split not in ("test", "validation", "ood", "test_4rep"):
        raise ValueError(f"Unknown evaluation split: {evaluation_split}")
    if evaluation_split == "validation" and cfg.data.val_frac <= 0:
        raise ValueError("Validation-only evaluation requires positive data.val_frac")
    main = accelerator.is_main_process
    out_dir = Path(cfg.output.dir)
    evaluation = cfg.get("evaluation", {})
    reserved_names = {"retrieval_summary.json", "caption_eval_summary.json",
                      "caption_samples.json", "caption_predictions.json",
                      "dec_image_per_image.json", "core_region_summary.json",
                      "region_source_summary.json", "region_conn_modality_conditioned.json",
                      "region_connectivity_matrix.json", "five_task_summary.json",
                      "multi_summary.json", "caption_summary.json"}
    if (not isinstance(out_name, str) or Path(out_name).name != out_name
            or Path(out_name).suffix != ".json" or out_name in reserved_names):
        raise ValueError("out_name must be a plain .json filename distinct from other evaluation artifacts")
    unwrapped = accelerator.unwrap_model(model)
    has_regions = _has_region_completion_tasks(unwrapped)
    has_caption = bool(getattr(unwrapped, "has_caption", False))
    core5_protocol = _core5_protocol(cfg)
    single_roi_contract = core5_protocol == CORE5_SINGLE_ROI_NC_PROTOCOL
    require_complete = bool(evaluation.get("require_five_tasks", False))
    identity = _eval_checkpoint_metadata(ckpt_info)
    known_epoch = (isinstance(identity["epoch"], (int, np.integer))
                   and not isinstance(identity["epoch"], (bool, np.bool_))
                   and identity["epoch"] >= 0)
    if require_complete and (not identity["path"] or not known_epoch
                             or identity["weights"] not in ("raw", "ema")):
        raise ValueError("five-task evaluation requires checkpoint path, actual weight epoch and raw/EMA identity")
    if require_complete and (not has_regions or not has_caption):
        raise ValueError("five-task evaluation requires caption and region-completion support")
    image_modalities = list(msb.modality_names)
    modality_names = [FourMBrain.FMRI] + image_modalities
    compatible_modalities = image_modalities == ["dinov3"]
    if require_complete and not compatible_modalities:
        raise ValueError("five-task evaluation requires the single frozen dinov3 image modality")
    # Check the whole checkpoint destination before the first task can write.
    conflicts = [str(out_dir / s) for s in msb.subjects
                 if (out_dir / s).exists() and any((out_dir / s).iterdir())]
    conflicts += [str(out_dir / name) for name in ("multi_summary.json", "five_task_summary.json", "caption_summary.json")
                  if (out_dir / name).exists()]
    if getattr(accelerator, "num_processes", 1) > 1:
        conflict_count = accelerator.gather(torch.tensor([len(conflicts)], device=accelerator.device))
        any_conflict = bool(conflict_count.sum().item())
    else:
        any_conflict = bool(conflicts)
    if any_conflict:
        raise FileExistsError(f"Evaluation requires fresh output destinations; existing artifacts: {conflicts}")
    cap_tokenizer, cap_embedder = (build_caption_eval_tools(cfg, accelerator)
                                  if has_caption else (None, None))
    summaries, captions, core_tasks, region_results = {}, {}, {}, []
    for subject in msb.subjects:
        view = msb.views[subject]
        cfg_s = copy.deepcopy(cfg)
        cfg_s.subject = subject
        cfg_s.output.dir = str(out_dir / subject)
        train_mask, validation_mask, test_mask = make_splits(cfg_s, view.trials)
        selected_mask = validation_mask if evaluation_split == "validation" else test_mask
        if evaluation_split in ("ood", "test_4rep"):
            selected_mask = laion_ood_table_mask(
                cfg_s, view.trials, evaluation_split, train_mask, validation_mask, test_mask)
        if evaluation_split == "validation":
            labels = view.trials["label"].astype(str).to_numpy()
            valid_ids = set(labels[validation_mask])
            if (len(valid_ids) < 2 or valid_ids.intersection(labels[train_mask])
                    or valid_ids.intersection(labels[test_mask])):
                raise ValueError("VALID evaluation requires at least two image IDs disjoint from TRAIN and TEST")
        indices = np.flatnonzero(selected_mask)
        summary = run_per_image_avg_test_eval(
            accelerator, model, view, indices, image_modalities, modality_names,
            cfg_s, ckpt_info=ckpt_info, out_name=out_name, subject_idx=view.subject_idx,
            prefix=f"[{evaluation_split}_4m {subject}]")
        regions = None
        base = None
        conditioned_regions = None
        if has_regions and single_roi_contract:
            # These exhaustive one-source-ROI queries are the two paper tasks,
            # not optional connectivity diagnostics under the active contract.
            base = run_region_source_eval(
                accelerator, model, view, indices, cfg_s,
                subject_idx=view.subject_idx, ckpt_info=ckpt_info)
            conditioned_regions = run_modality_conditioned_region_eval(
                accelerator, model, view, indices, cfg_s, base=base,
                subject_idx=view.subject_idx, ckpt_info=ckpt_info)
            if main and base is not None:
                region_results.append(base)
        elif has_regions:
            regions = run_core_region_eval(
                accelerator, model, view, indices, cfg_s, subject_idx=view.subject_idx,
                ckpt_info=ckpt_info)
            if evaluation.get("region_matrices", False):
                base = run_region_source_eval(
                    accelerator, model, view, indices, cfg_s,
                    subject_idx=view.subject_idx, ckpt_info=ckpt_info)
                run_modality_conditioned_region_eval(
                    accelerator, model, view, indices, cfg_s, base=base,
                    subject_idx=view.subject_idx, ckpt_info=ckpt_info)
                if main and base is not None:
                    region_results.append(base)
        caption = (run_caption_eval(
            accelerator, model, view, indices, cfg_s, cap_tokenizer, cap_embedder,
            subject_idx=view.subject_idx, ckpt_info=ckpt_info) if has_caption else None)
        if not main:
            continue
        summaries[subject] = summary
        image_ids = summary["image_ids"]

        def entry(primary, metrics, ids=image_ids, artifact=None):
            return {"primary": float(primary), "metrics": metrics, "image_ids": ids,
                    "checkpoint": _eval_checkpoint_metadata(ckpt_info),
                    "artifacts": ({"predictions": str((Path(cfg_s.output.dir) / artifact).resolve())}
                                  if artifact else {})}

        encoding_primary = summary["encoding"]["fmri"][
            "mean_r2_normalized" if single_roi_contract else "mean_r2"]
        tasks = {"enc_image": entry(encoding_primary,
                                    summary["encoding"]["fmri"],
                                    artifact=summary.get("prediction_artifact"))}
        retrieval = summary.get("retrieval")
        if retrieval is not None:
            modality = retrieval["primary"]["modality"]
            metrics = retrieval["by_representation"]["flat"][modality]["forward"]
            tasks["dec_image"] = entry(metrics["top1"], metrics,
                                       artifact=retrieval.get("per_image_artifact"))
        if caption is not None:
            captions[subject] = caption
            tasks["dec_caption"] = entry(caption["metrics"]["CIDEr"], caption["metrics"],
                                         caption["image_ids"], caption.get("prediction_artifact"))
        if regions is not None:
            for task, metrics in regions["tasks"].items():
                tasks[task] = entry(metrics["mean_r2"], metrics, regions["image_ids"],
                                    metrics.get("prediction_artifact"))
                tasks[task]["region_protocol"] = {
                    k: regions[k] for k in ("source_roi_names", "target_roi_names",
                                            "source_voxel_indices", "target_voxel_indices")}
        if single_roi_contract and base is not None and conditioned_regions is not None:
            condition = image_modalities[0]
            directed = {
                "xreg": base["rows"],
                "xreg_image": conditioned_regions["by_source_roi"][condition],
            }
            for task, by_source in directed.items():
                values = [row["fmri_held_mean_nc_signed_r2"]
                          for row in by_source.values()]
                if not values or not np.isfinite(values).all():
                    raise ValueError(f"{task}: incomplete single-source ROI NC scores")
                metrics = {
                    "mean_nc_signed_r2": float(np.mean(values)),
                    "source_aggregation": "unweighted_mean_over_present_source_ROIs",
                    "target_aggregation": "unweighted_mean_over_held_out_voxels",
                    "by_source_roi": by_source,
                }
                tasks[task] = entry(
                    metrics["mean_nc_signed_r2"], metrics, base["image_ids"])
                tasks[task]["region_protocol"] = "single_roi_to_all_others"
        core_tasks[subject] = tasks
    if not main:
        return None
    if captions:
        write_caption_aggregate(captions, out_dir,
                                extra={"checkpoint": _eval_checkpoint_metadata(ckpt_info)})
    if region_results:
        aggregate_region_conn_across_subjects(region_results, out_dir)
    report = build_five_task_report(
        core_tasks, checkpoint=_eval_checkpoint_metadata(ckpt_info),
        protocol={**exploratory_metadata(cfg),
                  "split": cfg.data.split, "val_frac": float(cfg.data.val_frac),
                  **({"core5_protocol": core5_protocol} if core5_protocol else {}),
                  "evaluation_split": evaluation_split, "test_evaluated": evaluation_split in ("test", "test_4rep"),
                  "selection_split": "train_derived_validation" if cfg.data.val_frac > 0 else "test_as_validation",
                  "shared_test_previously_used_for_development": (
                      cfg.data.split == "unique_train_shared_test" or exploratory_test_selection(cfg)),
                  "averaging": "input_per_image", "caption_decode": "greedy",
                  "image_modalities": image_modalities,
                  "image_modality": next(iter(summaries.values()))["retrieval"]["primary"]["modality"],
                  "retrieval_scorer": RETRIEVAL_SCORER_VERSION,
                  **_image_retrieval_runtime(accelerator.unwrap_model(model)),
                  **_image_output_runtime(accelerator.unwrap_model(model)),
                  **_fmri_output_runtime(accelerator.unwrap_model(model)),
                  **_fmri_input_runtime(accelerator.unwrap_model(model)),
                  **_caption_decoder_runtime(accelerator.unwrap_model(model)),
                  **_moe_runtime(accelerator.unwrap_model(model)),
                  "retrieval_prediction_source":("retrieval_preds" if _image_retrieval_runtime(
                      accelerator.unwrap_model(model)) else "preds"),
                  "retrieval_gallery": "raw_cached_image_tokens",
                  "caption_scorer": CAPTION_SCORER_VERSION,
                  "caption_tokenizer": CAPTION_TOKENIZER,
                  "config": cfg},
        expected_subjects=msb.subjects, require_complete=require_complete)
    if not compatible_modalities:
        report["complete"] = False
        report["incomplete_reasons"].append("image modalities differ from the fixed single-DINOv3 contract")
    with open(out_dir / "five_task_summary.json", "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    # Retain historical field meanings and expose the complete report separately.
    summary = {
        "model": "fourm_brain", "multi_subject": True, "subjects": msb.subjects,
        "split": cfg.data.split, "n_subjects": len(msb.subjects),
        "evaluation_split": evaluation_split, "test_evaluated": evaluation_split in ("test", "test_4rep"),
        "checkpoint": _eval_checkpoint_metadata(ckpt_info),
        "mean_over_subjects": _aggregate_multi_summaries(summaries),
        "per_subject": {s: {"encoding_fmri": v["encoding"]["fmri"],
                             "n_test_images": v["n_test_images"]} for s, v in summaries.items()},
        "five_tasks": report["mean_over_subjects"], "five_task_report": "five_task_summary.json",
    }
    with open(out_dir / "multi_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[4m] five-task report complete={report['complete']}: "
          f"{out_dir / 'five_task_summary.json'}")
    return summary


def _training_end_evaluation(accelerator, model, msb, cfg, ckpt_info):
    """Optionally report VALID for each selected/raw and saved/EMA checkpoint."""
    if cfg.get("evaluation", {}).get("run_at_training_end", True):
        split = cfg.get("evaluation", {}).get("training_end_split", "test")
        if split not in ("validation", "test"):
            raise ValueError("evaluation.training_end_split must be 'test' or 'validation'")
        if split == "validation":
            cfg_eval = copy.deepcopy(cfg)
            cfg_eval.output.dir = str(Path(cfg.output.dir) / "validation")
            summary = run_checkpoint_test_evaluation(accelerator, model, msb, cfg_eval, ckpt_info,
                                                     evaluation_split="validation")
            if summary is not None:
                # The trainer writes its outer summary beside checkpoints.
                summary["five_task_report"] = "validation/five_task_summary.json"
            return summary
        return run_checkpoint_test_evaluation(accelerator, model, msb, cfg, ckpt_info)
    if accelerator.is_main_process:
        print("[4m-multi] shared-test evaluation deferred by configuration")
    return {"model": "fourm_brain", "subjects": list(msb.subjects),
            "checkpoint": _eval_checkpoint_metadata(ckpt_info),
            "test_evaluated": False, "five_task_report": None}


def train_and_evaluate_multi(cfg):
    """Joint multi-subject 4M training on a shared stimulus pool.

    Every subject in ``cfg.data.subjects`` contributes its trials for the
    pool's images (use ``cfg.data.pool = 'shared'`` for the 1,121
    cross-subject images). The model shares one ROI-tokenizer backbone
    across subjects and adds a learned per-subject embedding to the fMRI
    tokens; each subject keeps its own voxel space. Batches are
    subject-homogeneous (one subject per batch). Early stopping watches the
    configuration-selected mean-over-subjects score; the final per-image-averaged
    test eval (encoding / decoding / by-source / retrieval / brain maps)
    runs once per subject under ``<output.dir>/<subject>/`` and a
    cross-subject aggregate is written to ``multi_summary.json``."""
    test_selection = exploratory_test_selection(cfg)
    reference = load_selection_reference(cfg)
    selection_definition = _five_task_selection_definition_for_cfg(cfg, reference)
    _validate_image_retrieval_config(cfg)
    core5_protocol = _core5_protocol(cfg, validate=True)
    evaluate_initialization = _evaluate_initialization_enabled(cfg)
    frozen_native_residual = _frozen_native_residual_enabled(cfg)
    present_roi_sampling = _present_roi_sampling_enabled(cfg)
    multi_source_options = _multi_source_options(cfg)  # Validate before data I/O.
    target_sampling_budget = _fmri_target_sampling_budget(cfg)
    from fmri_enc.training.fmri_nc_loss import resolve_fmri_nc_loss, build_nc_loss_weights
    nc_options = resolve_fmri_nc_loss(cfg)
    from fmri_enc.training.five_task_retention import retention_definition, check_retention
    retention_floors = retention_definition(cfg)
    from fmri_enc.training.fourm_repeat_input import resolve_repeat_input, RetrievalRepeatInput
    repeat_input_enabled = resolve_repeat_input(cfg)
    from fmri_enc.training.fourm_subject_batch import resolve_subject_batch, RetrievalSubjectBatch
    subject_batch_enabled = resolve_subject_batch(cfg)
    from fmri_enc.training.fourm_input_dropout import resolve_input_dropout
    resolve_input_dropout(cfg)  # Fail incompatible opt-ins before loading data.
    from fmri_enc.training.fourm_token_masking import resolve_token_masking, token_masking_metadata
    resolve_token_masking(cfg)
    from fmri_enc.training.fourm_task_schedule import resolve_task_weight_schedule
    task_weight_schedule = resolve_task_weight_schedule(cfg)
    late_cosine_schedule_metadata(cfg)  # Reject malformed opt-ins before data I/O.
    # Device capacity and actual peaks are logged in the allocated process;
    # host-memory requests do not describe available CUDA memory.
    linear_residual_only = _linear_residual_only_enabled(cfg)
    reuse_frozen_validation = _reuse_frozen_validation_enabled(cfg, linear_residual_only)
    # find_unused_parameters: subject-homogeneous batches mean each step
    # touches only the current subject's per-subject params; the other
    # subjects' params get no gradient, so DDP must be told to expect that.
    # (Harmless single-GPU: no DDP wrapper is created for num_processes==1.)
    accelerator = Accelerator(
        mixed_precision=cfg.training.mixed_precision,
        kwargs_handlers=[DistributedDataParallelKwargs(
            find_unused_parameters=True)])
    if frozen_native_residual and accelerator.num_processes != 1:
        raise ValueError("frozen native residual training currently supports one process only")
    if repeat_input_enabled and accelerator.num_processes != 1:
        raise ValueError("retrieval repeat inputs currently support one process only")
    if subject_batch_enabled and accelerator.num_processes != 1:
        raise ValueError("balanced retrieval currently supports one process only")
    from fmri_enc.training.fourm_fit_monitor import resolve_fit_monitor, run_fit_monitor
    fit_monitor = resolve_fit_monitor(cfg)
    if fit_monitor is not None and accelerator.num_processes != 1:
        raise ValueError("fit_monitor currently supports one process only")
    set_seed(cfg.training.seed)
    main = accelerator.is_main_process
    out_dir = Path(cfg.output.dir)
    if main and target_sampling_budget is not None and accelerator.device.type == "cuda":
        properties = torch.cuda.get_device_properties(accelerator.device)
        print(f"[fmri_target_sampling] device={properties.name} "
              f"total_gpu_gib={properties.total_memory / 2**30:.3f} "
              f"parent_budget={target_sampling_budget}; CUDA peak logs include allocator history")
    val_metric = _validate_val_metric(
        cfg.training.get("val_metric", "encoding"))
    if val_metric == "five_task" and cfg.data.val_frac <= 0 and not test_selection:
        raise ValueError("five_task selection requires data.val_frac > 0 (image-disjoint validation)")
    occupied = out_dir.exists() and any(out_dir.iterdir())
    if getattr(accelerator, "num_processes", 1) > 1:
        occupied = bool(accelerator.gather(torch.tensor(
            [int(occupied)], device=accelerator.device)).sum().item())
    if occupied:
        raise FileExistsError(
            f"Training requires an empty output.dir; preserve existing results at {out_dir}. "
            "For fine-tuning, use training.init_checkpoint and a new output.dir.")
    if main:
        (out_dir / "figures").mkdir(parents=True, exist_ok=True)
        print("[4m-multi] assembling multi-subject dataset ...")

    msb = assemble_fourm_multi(cfg)
    nc_by_subject, nc_loss_provenance = None, None
    if nc_options is not None:
        nc_by_subject, nc_loss_provenance = build_nc_loss_weights(msb, cfg, accelerator.device)
        if main:
            print('[fmri_nc_loss] ' + json.dumps(nc_loss_provenance))
    subjects = msb.subjects
    image_modalities = list(msb.modality_names)
    modality_names = [FourMBrain.FMRI] + image_modalities
    if val_metric == "five_task" and image_modalities != ["dinov3"]:
        raise ValueError("five_task selection currently requires the single frozen dinov3 image modality")
    validation_tokenizer = build_caption_eval_tools(cfg, accelerator, semantic=False)[0]

    layouts = [msb.views[s].fmri_token_layout for s in subjects]
    any_view = msb.views[subjects[0]]
    image_specs = [{"name": n, "in_dim": mf.embed_dim,
                    "num_patches": mf.num_patches}
                   for n, mf in any_view.modalities.items()]

    train_loader, sampler, es_specs, sub_test_idx = _build_multi_loaders(
        cfg, msb, accelerator)
    repeat_input = (RetrievalRepeatInput(es_specs, cfg.training.seed)
                    if repeat_input_enabled else None)
    subject_batch = (RetrievalSubjectBatch(
        train_loader.dataset.datasets, es_specs, seed=cfg.training.seed,
        batch_size=cfg.training.batch_size) if subject_batch_enabled else None)
    if main and repeat_input is not None:
        print("[retrieval_repeat_input] " + json.dumps(repeat_input.metadata, sort_keys=True))
    if main and subject_batch is not None:
        print("[retrieval_subject_batch] " + json.dumps(subject_batch.metadata, sort_keys=True))
    verify_selection_inputs(reference, es_specs)
    split_provenance = {
        "split_seed": resolve_split_seed(cfg), "training_seed": int(cfg.training.seed),
        "split": cfg.data.split, "val_frac": float(cfg.data.val_frac),
    }
    if main:
        with (out_dir / "training_split_ids.json").open("x") as stream:
            json.dump({**split_provenance, "per_subject": {
                spec["s"]: spec["split_image_ids"] for spec in es_specs}}, stream, indent=2)
            stream.write("\n")
        print(f"[data_split] split_seed={split_provenance['split_seed']} "
              f"training_seed={split_provenance['training_seed']} "
              "image_ids=training_split_ids.json")
    use_val = cfg.data.val_frac > 0
    # Early-stop / checkpoint-selection signal:
    #   "encoding"  (default) -- mean-over-subjects image->fMRI R^2 (legacy).
    #   "composite" -- 0.5*encoding + 0.5*region->region completion R^2, so
    #     the omni-model is selected for being a good region-reader too (the
    #     encoding-only signal plateaus early and froze a weak V1->IT path).
    #   "decoding"  -- mean-over-subjects fMRI->image top-1 retrieval.
    #   "omni"      -- 0.5*encoding_NCnorm + 0.5*decoding top-1 retrieval.
    #   "caption"   -- fMRI->caption-focused: the multi-reference caption skill
    #     1-CE/ln(vocab); requires the caption modality. Text path only.
    #   "omni_caption" -- 3-way: we*enc_NCnorm + wd*dec_top1 + wc*caption_skill
    #     (wc = cfg.training.omni_caption_weight, default 0.2; we=wd=(1-wc)/2).
    #     Selects a checkpoint balanced across encoding, decoding AND caption.
    # Validate / select / early-stop only every ``val_every`` epochs (plus the
    # final epoch). The omni decoding eval is the dominant per-epoch cost, so
    # spacing it out is the cheapest way to cut wall time; note early-stop
    # patience then counts validations, i.e. ``early_stop_patience * val_every``
    # epochs without improvement.
    val_every = max(1, int(cfg.training.get("val_every", 1)))

    # Per-subject per-voxel train std (subject order == layouts/coords order),
    # for the optional variance-normalized fMRI loss.
    voxel_std_list = [spec["voxel_std"] for spec in es_specs]
    model = FourMBrain(
        image_specs=image_specs, n_voxels=None, mcfg=cfg.model,
        fmri_layouts=layouts, n_subjects=len(subjects), n_rois=msb.n_rois,
        voxel_std_list=voxel_std_list, caption_spec=msb.caption_spec)
    initialization = None
    init_checkpoint = cfg.training.get("init_checkpoint", None)
    allow_zero_residual = cfg.training.get("allow_zero_linear_residual_init", False)
    if allow_zero_residual and not init_checkpoint:
        raise ValueError("allow_zero_linear_residual_init requires training.init_checkpoint")
    if init_checkpoint:
        initialization = _load_model_initialization(
            model, init_checkpoint, allow_zero_linear_residual_init=allow_zero_residual)
    if frozen_native_residual:
        initialization["frozen_native_residual"] = _freeze_native_residual_base(model)
    residual_only_metadata = None
    if linear_residual_only:
        residual_only_metadata = _freeze_linear_residual_only(model)
        if reuse_frozen_validation:
            residual_only_metadata["validation_reuse"] = {
                "tasks": ["dec_image", "dec_caption"], "source_epoch": 0,
                "cache_scope": "current_run_validation_only",
                "state_guard": "exact_non_residual_sha256_before_every_reuse",
                "final_recheck": {"verified": False},
            }
        initialization["linear_residual_only"] = residual_only_metadata
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if main:
        print(f"[4m-multi] {len(subjects)} subjects "
              f"({', '.join(subjects)}), {msb.n_rois} global ROIs, "
              f"{n_params/1e6:.2f}M params; voxels/subject="
              f"{[v.betas.shape[1] for v in msb.ordered_views()]}")
        if linear_residual_only:
            print(f"[linear_residual_only] trainable_params={n_params} "
                  f"total_params={residual_only_metadata['total_params']}; "
                  "eval mode with autograd; full five-task validation before the first update.")
        es_mode = "val (per-image avg)" if use_val else "test-as-val (per-image avg)"
        print(f"[4m-multi] early stop watches mean-over-subjects "
              f"{val_metric} score [{es_mode}].")
        if val_every > 1:
            print(f"[4m-multi] validating every {val_every} epochs "
                  f"(+ final epoch).")
        if initialization is not None:
            print(
                "[4m-multi] initialized model weights from "
                f"{initialization['checkpoint']} "
                f"(source_epoch={initialization['source_epoch']}, "
                f"source_{initialization['source_val_metric']}="
                f"{initialization['source_val_score']}).")
        if frozen_native_residual:
            print("[frozen_native_residual] " + json.dumps(initialization["frozen_native_residual"]))

    optimizer = build_optimizer(cfg, model.fmri_linear_residual if linear_residual_only else model)
    total_steps = cfg.training.num_epochs * max(1, len(train_loader))
    lr_schedule_metadata = late_cosine_schedule_metadata(cfg, total_steps)
    if lr_schedule_metadata is not None:
        lr_schedule_metadata["base_lrs"] = [float(group["lr"]) for group in optimizer.param_groups]
        if accelerator.num_processes != 1:
            raise ValueError("constant_then_cosine currently supports one process only")
        if main:
            print("[lr_schedule] " + json.dumps(lr_schedule_metadata, sort_keys=True))
    scheduler = build_scheduler(cfg, optimizer, total_steps)
    if main and initialization is not None:
        print("[4m-multi] optimizer, scheduler, RNG, and EMA are initialized "
              "fresh for fine-tuning.")

    # train_loader is deliberately excluded: its SubjectBatchSampler already
    # shards per rank, and accelerate.prepare would re-shard it. Batches are
    # moved to device inside train_one_epoch. len(train_loader) therefore
    # stays the per-rank step count, so total_steps above is already correct.
    model, optimizer, scheduler = accelerator.prepare(
        model, optimizer, scheduler)
    for spec in es_specs:
        spec["loader"] = accelerator.prepare(spec["loader"])
        if spec.get("avg_loader") is not None:
            spec["avg_loader"] = accelerator.prepare(spec["avg_loader"])

    rng = np.random.default_rng(cfg.training.seed)

    # Optional EMA of the weights (off unless cfg.training.ema_decay is set).
    # Built from the unwrapped model AFTER prepare so the shadow lives on the
    # train device. Updated once per optimizer step inside train_one_epoch.
    ema_decay = cfg.training.get("ema_decay", None)
    ema = (EMA(accelerator.unwrap_model(model), ema_decay)
           if ema_decay else None)
    # Optional per-task best checkpoints (off unless save_per_task_best).
    # Tracks the best encoding / decoding / caption / region-completion signal
    # independently of the val_metric-driven best_model.pt + early stop.
    save_per_task = bool(cfg.training.get("save_per_task_best", False))
    per_task_best = {}                       # metric_key -> best value so far
    init_provenance = ({"initialization": initialization}
                       if initialization is not None else {})
    init_provenance["data_split"] = split_provenance
    from fmri_enc.training.optim import per_task_optimizer_state
    if per_task_optimizer_state(cfg):
        init_provenance["training_optimizer_state"] = {"mode": "per_task_adamw", "version": 1}
        if main:
            print("[optimizer] per-task AdamW: separate first/second moments and step counts per "
                  "sampled task; shared parameters, LR schedule and weight decay")
    if lr_schedule_metadata is not None:
        init_provenance["training_lr_schedule"] = lr_schedule_metadata
    input_dropout_metadata = resolve_input_dropout(cfg)
    if input_dropout_metadata is not None and "tasks" in input_dropout_metadata:
        init_provenance["training_input_dropout"] = {
            **input_dropout_metadata, "application": "visible_inputs_after_mixup",
            "evaluation_dropout": False, "targets_modified": False,
            "patch_positions_retained": True,
        }
    token_masking_options = resolve_token_masking(cfg)
    if token_masking_options is not None:
        init_provenance["training_token_masking"] = token_masking_metadata(token_masking_options)
    if repeat_input is not None:
        init_provenance["training_retrieval_repeat_input"] = repeat_input.metadata
    if subject_batch is not None:
        init_provenance["training_retrieval_subject_batch"] = subject_batch.metadata
    if nc_loss_provenance is not None:
        init_provenance['training_fmri_nc_loss'] = nc_loss_provenance
    if core5_protocol is not None:
        init_provenance["core5_protocol"] = core5_protocol
    init_provenance["model_runtime"] = {
        "fmri_readout_normalization": cfg.model.get("fmri", {}).get("readout_normalization", "mean")}
    adaptive_budget = cfg.model.get("fmri", {}).get("adaptive_input_token_budget", 0)
    if adaptive_budget:
        init_provenance["model_runtime"]["fmri_adaptive_input_token_budget"] = adaptive_budget
        if main:
            print(f"[adaptive_input] budget={adaptive_budget} grouping=ROI/native_index "
                  "parameters_added=0 normalization=unchanged output_layout=unchanged")
    init_provenance["model_runtime"].update(
        _native_shared_linear_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _image_retrieval_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _image_output_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _task_conditioning_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _fmri_output_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _fmri_input_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _caption_decoder_runtime(accelerator.unwrap_model(model)))
    init_provenance["model_runtime"].update(
        _moe_runtime(accelerator.unwrap_model(model)))
    if main and _moe_runtime(accelerator.unwrap_model(model)):
        print("[moe] " + json.dumps(_moe_runtime(accelerator.unwrap_model(model))["moe"],
                                    sort_keys=True)
              + " (shared encoder/decoder FFNs; token-only router; selection-bias balancing)")
    if main and _caption_decoder_runtime(accelerator.unwrap_model(model)).get("caption_shared_decoder"):
        print("[caption_decoder] shared: caption targets use the spatial Transformer decoder")
    if main and _caption_decoder_runtime(accelerator.unwrap_model(model)).get("decoder_fourm_context"):
        print("[decoder_context] 4M: decoder_proj_context(memory) + input embeddings; "
              "per-layer context_norm")
    if main and _fmri_output_runtime(accelerator.unwrap_model(model)):
        print("[fmri_output_head] architecture=mlp3 (shared MLP before per-voxel write)")
    if main and _fmri_input_runtime(accelerator.unwrap_model(model)).get("fmri_input_head"):
        print("[fmri_input_head] architecture=mlp3 (shared MLP after per-voxel read)")
    if main and getattr(accelerator.unwrap_model(model), "fmri_tie_read_write", False):
        print("[fmri_tie_read_write] per-voxel read and write vectors are one parameter")
    if main and getattr(accelerator.unwrap_model(model), "fmri_roi_summary_contract", None):
        print("[fmri_roi_summary_tokens] one extra encoder input token per visible ROI "
              "(sum of read_w-weighted betas; shared read weights; summary-type embedding)")
    if main and _image_output_runtime(accelerator.unwrap_model(model)):
        print("[image_output_head] architecture=mlp3 prediction_source=preds "
              "independent_retrieval_head=False")
    if cfg.model.get("encoder", {}).get("isolate_modalities", False):
        init_provenance["model_runtime"]["encoder_isolate_modalities"] = True
    decoder_queries = cfg.model.get("fmri", {}).get("decoder_queries_per_token", 1)
    if decoder_queries != 1:
        init_provenance["model_runtime"]["fmri_decoder_queries_per_token"] = decoder_queries
    if cfg.model.get("fmri", {}).get("independent_decoder_queries", False):
        init_provenance["model_runtime"]["fmri_independent_decoder_queries"] = True
    residual_groups = cfg.model.get("fmri", {}).get("linear_residual_groups", 0)
    if residual_groups:
        init_provenance["model_runtime"]["fmri_linear_residual_groups"] = residual_groups
    if cfg.model.get("fmri", {}).get("linear_residual_joint_gates", False):
        init_provenance["model_runtime"]["fmri_linear_residual_joint_gates"] = True
    if cfg.model.get("fmri", {}).get("decoder_attention", "standard") == "cross_only":
        init_provenance["model_runtime"]["fmri_decoder_attention"] = "cross_only"
        init_provenance["model_runtime"]["fmri_decoder_eval_parent_chunk_size"] = (
            cfg.model.fmri.get("decoder_eval_parent_chunk_size", 32))
    if target_sampling_budget is not None:
        init_provenance["training_target_sampling"] = {
            "parent_budget": target_sampling_budget, "distribution": "uniform_without_replacement",
            "mse_scale": "original_parents / selected_parents * selected_voxels / original_voxels",
            "rng": "separate_seed_epoch_stream_shared_across_ranks", "validation_sampling": False}
    if task_weight_schedule is not None:
        init_provenance["training_task_weight_schedule"] = task_weight_schedule
    if present_roi_sampling:
        init_provenance["training_source_sampling"] = {
            "version": 1, "distribution": "uniform_over_present_subject_rois",
            "source": "complete_single_roi", "target": "all_other_parents_before_target_sampling",
            "rng": "separate_seed_epoch_stream_shared_across_ranks", "validation_sampling": False}
        if multi_source_options is not None:
            init_provenance["training_source_sampling"]["multi_source_roi"] = dict(multi_source_options)
            init_provenance["training_source_sampling"]["source"] = (
                "complete_present_rois_single_or_multi")
    from fmri_enc.training.five_task_report import five_task_selection_score
    init_provenance["selection_definition"] = selection_definition
    minimum_selection = (selection_definition is not None
                         and selection_definition["aggregation"] == "minimum")

    best_score, best_state, since_best, best_epoch = -np.inf, None, 0, 0
    best_tie_break_score = -np.inf
    best_primary_scores = None
    # Selected-score metadata belongs to the raw best state, never the shared
    # initialization metadata that is also written into an unscored EMA.
    best_selection_metadata = {}
    frozen_validation_cache = None
    frozen_validation_best_subjects = None
    preserve_init = bool(cfg.training.get("preserve_init_selection", False))
    if preserve_init:
        best_score, best_state, best_epoch = _seed_best_from_initialization(
            accelerator.unwrap_model(model), initialization, val_metric,
            selection_definition=selection_definition)
        if best_state is None:
            raise ValueError(
                "training.preserve_init_selection requires init_checkpoint "
                "with a finite score and matching selection definition "
                "(aggregation and scales for five_task)")
        if minimum_selection:
            best_tie_break_score = initialization["source_selection_tie_break_score"]
        if val_metric == "five_task":
            best_primary_scores = copy.deepcopy(initialization.get("source_selection_primary_scores"))
            best_selection_metadata = {"selection_score_provenance": {
                "kind": "inherited_checkpoint_validation", "epoch": 0,
                "evaluated_in_this_run": False,
                "source_checkpoint": initialization["checkpoint"],
                "source_sha256": initialization["source_sha256"],
                "source_epoch": initialization["source_epoch"],
                "source_weights": initialization["source_weights"],
            }}
            # Legacy parents may have only a scalar selection score. Keep that
            # compatible without inventing an unavailable task vector.
            if best_primary_scores is not None:
                best_selection_metadata["selection_primary_scores"] = best_primary_scores
        if main:
            torch.save({
                "model": best_state,
                "epoch": 0,
                **_selection_checkpoint_metadata(val_metric, best_score),
                **({"selection_tie_break_score": best_tie_break_score}
                   if minimum_selection else {}),
                **best_selection_metadata,
                **init_provenance,
            }, out_dir / "best_model.pt")
            print(f"[4m-multi] seeded best_model.pt at fine-tune epoch 0 "
                  f"with {val_metric}={best_score:+.4f}.")
    initial_validation = linear_residual_only or evaluate_initialization
    for epoch in range(0 if initial_validation else 1, cfg.training.num_epochs + 1):
        if epoch == 0:
            model.eval()
        if epoch > 0:
            sampler.set_epoch(epoch)
            _t_train = time.perf_counter()
            train_one_epoch(accelerator, model, train_loader, optimizer,
                            scheduler, cfg, epoch, rng, ema=ema,
                            **({'repeat_input': repeat_input} if repeat_input is not None else {}),
                            **({'subject_batch': subject_batch} if subject_batch is not None else {}),
                            **({'nc_by_subject': nc_by_subject} if nc_options is not None else {}))
            train_secs = time.perf_counter() - _t_train
            if main:
                print(f"[timing] epoch {epoch:3d}  train={train_secs:.1f}s "
                      f"({train_secs/60:.2f} min)")

        # Validate/select/early-stop only on scheduled epochs (+ the last one).
        if epoch % val_every != 0 and epoch != cfg.training.num_epochs:
            continue
        if frozen_native_residual:
            _verify_frozen_native_residual(
                accelerator.unwrap_model(model), initialization["frozen_native_residual"])
        _t_val = time.perf_counter()
        validation_reuse = None
        if reuse_frozen_validation:
            model.eval()
            digest = _verify_frozen_validation_state(accelerator, model, residual_only_metadata)
            validation_reuse = {"reused_tasks": ([] if epoch == 0 else ["dec_image", "dec_caption"]),
                                "source_epoch": 0, "frozen_non_residual_sha256": digest}
            if epoch > 0 and frozen_validation_cache is None:
                raise ValueError("Frozen validation reuse requires this run's complete epoch-zero scores")

        if val_metric == "recurrence":
            # Focused ceiling model: select on the V1->IT / V1+image->IT
            # completions directly (encoding/region are not trained here).
            per_sub_rec = _multi_recurrence_score(
                accelerator, model, es_specs, image_modalities)
            score = (float(np.nanmean([v for _, v in per_sub_rec]))
                     if main else float("nan"))
            if main:
                parts = ", ".join(f"{s}={v:+.4f}" for s, v in per_sub_rec)
                print(f"[4m-multi] epoch {epoch:3d}  mean recur R^2={score:+.4f}"
                      f"  ({parts})")
                print(f"[timing] epoch {epoch:3d}  val="
                      f"{time.perf_counter() - _t_val:.1f}s")
            score = accelerator.gather(torch.tensor(
                [score if main else 0.0], device=accelerator.device))[0].item()
            if score > best_score:
                best_score, since_best, best_epoch = score, 0, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in
                              accelerator.unwrap_model(model).state_dict().items()}
                if main:
                    torch.save({
                        "model": best_state,
                        "epoch": epoch,
                        **_selection_checkpoint_metadata(
                            val_metric, best_score),
                        **init_provenance,
                    }, out_dir / "best_model.pt")
            else:
                since_best += 1
            if main:
                torch.save({
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "best_score": best_score,
                    "val_metric": val_metric,
                    "since_best": since_best,
                    "rng_state": rng.bit_generator.state,
                    **init_provenance,
                }, out_dir / "last_model.pt")
            if since_best >= cfg.training.early_stop_patience:
                if main:
                    print(f"[4m-multi] early stop at epoch {epoch} "
                          f"(best mean recur R^2={best_score:+.4f})")
                break
            continue

        _t_enc = time.perf_counter()
        per_sub = _multi_encoding_score(
            accelerator, model, es_specs, image_modalities, use_val)
        enc_secs = time.perf_counter() - _t_enc
        dec_secs = None
        # Reset per-validation so the per-task block never reuses a stale
        # (previous-epoch) decoding/caption/region result; the val_metric branch
        # below repopulates whichever it needs.
        per_sub_dec = None
        per_sub_cap = None
        per_sub_reg = None
        five_task_means = None
        tie_break_score = None
        retention_result = None
        selection_eligible = True
        if main and per_sub:
            enc_score = float(np.mean([raw for _, raw, _ in per_sub]))
            enc_ncnorm = float(np.mean([nc for _, _, nc in per_sub]))
        else:
            enc_score = enc_ncnorm = float("nan")
        if val_metric == "five_task":
            task_rows = _collect_five_task_validation(
                accelerator, model, es_specs, image_modalities, cfg, validation_tokenizer,
                encoding=per_sub, reused=frozen_validation_cache if reuse_frozen_validation else None)
            per_sub_dec, per_sub_reg = task_rows["dec_image"], task_rows["xreg"]
            if reuse_frozen_validation and epoch == 0:
                # Dict presence, not truthiness of main-only score lists, keeps
                # all DDP ranks on the same later scorer/collective path.
                frozen_validation_cache = {task: copy.deepcopy(task_rows[task])
                                           for task in ("dec_image", "dec_caption")}
            score = float("nan")
            if main:
                per_subject_primary, five_task_means = _five_task_validation_primaries(
                    subjects, task_rows, selection_definition)
                score = five_task_selection_score(
                    five_task_means, selection_definition["scales"],
                    aggregation=selection_definition["aggregation"])
                if minimum_selection:
                    tie_break_score = five_task_selection_score(
                        five_task_means, selection_definition["scales"])
                if retention_floors is not None:
                    retention_result = check_retention(
                        per_subject_primary, five_task_means, retention_floors)
                    selection_eligible = retention_result["eligible"]
                score_filename = ("test_selection_five_tasks.jsonl" if test_selection
                                  else "validation_five_tasks.jsonl")
                with open(out_dir / score_filename, "a") as f:
                    f.write(json.dumps({"epoch": epoch, "selection_score": score,
                                        **exploratory_metadata(cfg),
                                        "selection_definition": selection_definition,
                                        "selection_tie_break_score": tie_break_score,
                                        "per_subject": per_subject_primary,
                                        "mean_over_subjects": five_task_means,
                                        **({"selection_eligibility": retention_result}
                                           if retention_result is not None else {}),
                                        **({"raw_brain_per_subject": {
                                            subject: {task: float(task_rows[task][i][2])
                                                      for task in ("enc_image", "xreg", "xreg_image")}
                                            for i, subject in enumerate(subjects)}}
                                           if core5_protocol == CORE5_SINGLE_ROI_NC_PROTOCOL else {}),
                                        **({"validation_reuse": validation_reuse}
                                           if reuse_frozen_validation else {})}) + "\n")
                print(f"[4m-multi] epoch {epoch:3d} five_task={score:+.4f} {five_task_means}")
                if retention_result is not None:
                    print(f"[retention] epoch={epoch} " + json.dumps(retention_result))
                if reuse_frozen_validation:
                    print(f"[validation_reuse] epoch={epoch} source_epoch=0 "
                          f"tasks={validation_reuse['reused_tasks']} frozen_sha256={digest}")
            if fit_monitor is not None:
                run_fit_monitor(accelerator, model, es_specs, cfg, epoch, task_rows)
        elif val_metric == "composite":
            per_sub_reg = _multi_region_score(accelerator, model, es_specs)
            reg_score = (float(np.nanmean([v for _, v in per_sub_reg]))
                         if main else float("nan"))
            score = 0.5 * enc_score + 0.5 * reg_score if main else float("nan")
            if main:
                print(f"[4m-multi] epoch {epoch:3d}  composite={score:+.4f}  "
                      f"(enc={enc_score:+.4f}  region={reg_score:+.4f})")
        elif val_metric == "decoding":
            _t_dec = time.perf_counter()
            per_sub_dec = _multi_decoding_score(
                accelerator, model, es_specs, image_modalities)
            dec_secs = time.perf_counter() - _t_dec
            score = (_mean_decoding_top1(per_sub_dec)
                     if main else float("nan"))
            if main:
                print(f"[4m-multi] epoch {epoch:3d}  "
                      f"mean decoding top-1={score:+.4f}")
        elif val_metric == "omni":
            _t_dec = time.perf_counter()
            per_sub_dec = _multi_decoding_score(
                accelerator, model, es_specs, image_modalities)
            dec_secs = time.perf_counter() - _t_dec
            if main:
                dec_top1 = _mean_decoding_top1(per_sub_dec)
            else:
                dec_top1 = float("nan")
            # Selection term = raw top1 (user choice).
            score = (0.5 * enc_ncnorm + 0.5 * dec_top1
                     if main else float("nan"))
            if main:
                print(f"[4m-multi] epoch {epoch:3d}  omni={score:+.4f}  "
                      f"(enc_nc={enc_ncnorm:+.4f}  dec_top1={dec_top1:+.4f})")
        elif val_metric == "caption":
            # fMRI->caption-focused: select on the multi-reference caption
            # skill = 1 - CE/ln(vocab) in [0,1] (deterministic, fMRI-only
            # encoder). enc R^2 logged so the encoding cost stays visible.
            per_sub_cap = _multi_caption_score(accelerator, model, es_specs)
            score = (_caption_skill(per_sub_cap, model, accelerator)
                     if main else float("nan"))
            if main:
                mean_ce = float(np.nanmean([v for _, v in per_sub_cap]))
                print(f"[4m-multi] epoch {epoch:3d}  caption skill={score:+.4f}  "
                      f"(CE={mean_ce:.3f}  enc={enc_score:+.4f})")
        elif val_metric == "omni_caption":
            # 3-way omni: encoding + decoding + captioning. Caption enters as
            # the bounded skill 1-CE/ln(vocab) so it's on the same [0,1] scale
            # as enc NC-norm R^2 and the 2-AFC retrieval; weight wc keeps
            # enc/dec primary (wc default 0.2 -> enc=dec=0.4).
            _t_dec = time.perf_counter()
            per_sub_dec = _multi_decoding_score(
                accelerator, model, es_specs, image_modalities)
            per_sub_cap = _multi_caption_score(accelerator, model, es_specs)
            dec_secs = time.perf_counter() - _t_dec
            if main:
                dec_top1 = float(np.nanmean([t1 for _, t1, _, _ in per_sub_dec]))
                cap_skill = _caption_skill(per_sub_cap, model, accelerator)
                wc = float(cfg.training.get("omni_caption_weight", 0.2))
                we = wd = (1.0 - wc) / 2.0
                score = we * enc_ncnorm + wd * dec_top1 + wc * cap_skill
                mean_ce = float(np.nanmean([v for _, v in per_sub_cap]))
                print(f"[4m-multi] epoch {epoch:3d}  omni+cap={score:+.4f}  "
                      f"(enc_nc={enc_ncnorm:+.4f}  dec_top1={dec_top1:+.4f}  "
                      f"cap_skill={cap_skill:+.4f} [CE={mean_ce:.3f}]  wc={wc})")
            else:
                score = float("nan")
        else:
            score = enc_score
            if main:
                parts = ", ".join(f"{s}={v:+.4f}" for s, v, _ in per_sub)
                print(f"[4m-multi] epoch {epoch:3d}  mean enc R^2={score:+.4f}  "
                      f"({parts})")

        if main:
            breakdown = f"  (enc={enc_secs:.1f}s"
            breakdown += f"  dec={dec_secs:.1f}s)" if dec_secs is not None else ")"
            print(f"[timing] epoch {epoch:3d}  val="
                  f"{time.perf_counter() - _t_val:.1f}s{breakdown}")

        # ── Per-task best checkpoints (in ADDITION to best_model.pt) ──────
        # Compute all available task-family signals (reusing what the
        # val_metric branch already produced) and save each running best
        # independently. Region completion adds one deterministic forward per
        # subject only when the active mixture contains a positive xreg task.
        # Deterministic eval helpers only -- no training RNG is touched.
        if save_per_task:
            unwrapped_m = accelerator.unwrap_model(model)
            # decoding top-1: reuse per_sub_dec if the branch already built it.
            if per_sub_dec is None:
                per_sub_dec = _multi_decoding_score(
                    accelerator, model, es_specs, image_modalities)
            # caption skill: reuse per_sub_cap if built, else compute it.
            cap_skill_v = None
            if val_metric != "five_task" and getattr(unwrapped_m, "has_caption", False):
                if per_sub_cap is None:
                    per_sub_cap = _multi_caption_score(
                        accelerator, model, es_specs)
                cap_skill_v = _caption_skill(per_sub_cap, model, accelerator)
            xreg_r2_v = None
            if _has_region_completion_tasks(unwrapped_m):
                if per_sub_reg is None:
                    per_sub_reg = _multi_region_score(
                        accelerator, model, es_specs)
                if main:
                    finite_xreg = [value for _, value in per_sub_reg
                                   if np.isfinite(value)]
                    if finite_xreg:
                        xreg_r2_v = float(np.mean(finite_xreg))
            if main:
                dec_top1_v = _mean_decoding_top1(per_sub_dec)
                # Save each family's running best (skip unavailable signals).
                candidates = (
                        ("enc_ncnorm", enc_ncnorm, "best_enc.pt"),
                        ("dec_top1", dec_top1_v, "best_dec.pt"),
                        ("caption_skill", cap_skill_v, "best_caption.pt"),
                        ("xreg_r2", xreg_r2_v, "best_xreg.pt"))
                if five_task_means is not None:
                    candidates = tuple((task, five_task_means[task], filename) for task, filename in (
                        ("enc_image", "best_enc.pt"), ("dec_image", "best_dec.pt"),
                        ("dec_caption", "best_caption.pt"), ("xreg", "best_xreg.pt"),
                        ("xreg_image", "best_xreg_image.pt")))
                for key, val, fname in candidates:
                    if val is None or not np.isfinite(val) or val <= per_task_best.get(key, -np.inf):
                        continue
                    per_task_best[key] = val
                    torch.save({"model": unwrapped_m.state_dict(),
                                "epoch": epoch, key: val,
                                **init_provenance}, out_dir / fname)
                    print(f"[per-task] new best {key}={val:+.4f} "
                          f"@epoch {epoch} -> {fname}")

        if minimum_selection:
            # Preserve exact minimum ties before applying the secondary mean.
            # Legacy mean selection retains its existing float32 gather below.
            gathered = accelerator.gather(torch.tensor(
                [[score, tie_break_score] if main else [0.0, 0.0]],
                dtype=torch.float64, device=accelerator.device))[0]
            score, tie_break_score = gathered.tolist()
        else:
            score = accelerator.gather(torch.tensor(
                [score if main else 0.0], device=accelerator.device))[0].item()

        if retention_floors is not None:
            selection_eligible = bool(accelerator.gather(torch.tensor(
                [int(selection_eligible) if main else 0],
                device=accelerator.device))[0].item())
            if epoch == 0 and not selection_eligible:
                raise ValueError("initialization fails predeclared VALID retention floors; "
                                 "refusing to train without an eligible fallback")
        improved = selection_eligible and (
            score > best_score or (minimum_selection and score == best_score
                                   and tie_break_score > best_tie_break_score))
        if improved:
            best_score, since_best, best_epoch = score, 0, epoch
            if val_metric == "five_task":
                best_primary_scores = copy.deepcopy(five_task_means)
                best_selection_metadata = {
                    "selection_primary_scores": best_primary_scores,
                    **({"selection_eligibility": copy.deepcopy(retention_result)}
                       if retention_result is not None else {}),
                    "selection_score_provenance": {
                        "kind": ("current_run_exploratory_test" if test_selection
                                 else "current_run_validation"), "epoch": epoch,
                        **exploratory_metadata(cfg),
                        "evaluated_in_this_run": True,
                    },
                }
                if validation_reuse is not None:
                    best_selection_metadata["selection_score_provenance"]["validation_reuse"] = (
                        copy.deepcopy(validation_reuse))
            if reuse_frozen_validation:
                if main:
                    frozen_validation_best_subjects = copy.deepcopy(per_subject_primary)
                residual_only_metadata["validation_reuse"].update({
                    "selected_epoch": epoch,
                    "selected_reused_tasks": list(validation_reuse["reused_tasks"]),
                })
            if minimum_selection:
                best_tie_break_score = tie_break_score
            best_state = {k: v.detach().cpu().clone() for k, v in
                          accelerator.unwrap_model(model).state_dict().items()}
            if main:
                torch.save({
                    "model": best_state,
                    "epoch": epoch,
                    **_selection_checkpoint_metadata(val_metric, best_score),
                    "selection_primary_scores": five_task_means,
                    **({"selection_tie_break_score": best_tie_break_score}
                       if minimum_selection else {}),
                    **best_selection_metadata,
                    **init_provenance,
                }, out_dir / "best_model.pt")
        else:
            since_best += 1

        if main:
            torch.save({
                "model": accelerator.unwrap_model(model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch, "best_score": best_score,
                "val_metric": val_metric,
                "since_best": since_best,
                "rng_state": rng.bit_generator.state,
                **init_provenance,
            }, out_dir / "last_model.pt")

        if since_best >= cfg.training.early_stop_patience:
            if main:
                print(f"[4m-multi] early stop at epoch {epoch} "
                      f"(best {val_metric} score={best_score:+.4f})")
            break

    if linear_residual_only:
        if best_state is None:
            raise ValueError("linear_residual_only requires a finite epoch-zero validation candidate")
        verified = _verify_linear_residual_only_state(best_state, residual_only_metadata)
        if reuse_frozen_validation:
            accelerator.unwrap_model(model).load_state_dict(best_state)
            model.eval()
            _verify_frozen_validation_state(accelerator, model, residual_only_metadata)
            print_prefix = "[validation_reuse] selected-checkpoint full five-task recheck"
            if main:
                print(f"{print_prefix} begins at selected epoch {best_epoch}")
            recheck_rows = _collect_five_task_validation(
                accelerator, model, es_specs, image_modalities, cfg, validation_tokenizer)
            _verify_frozen_validation_state(accelerator, model, residual_only_metadata)
            matches = True
            if main:
                try:
                    recheck_subjects, recheck_means = _five_task_validation_primaries(
                        subjects, recheck_rows, selection_definition)
                    recheck_score = five_task_selection_score(
                        recheck_means, selection_definition["scales"],
                        aggregation=selection_definition["aggregation"])
                    recheck_tie = (five_task_selection_score(recheck_means, selection_definition["scales"])
                                   if minimum_selection else None)
                    if not minimum_selection:
                        recheck_score = float(torch.tensor(recheck_score, dtype=torch.float32))
                    matches = (recheck_subjects == frozen_validation_best_subjects
                               and recheck_means == best_primary_scores
                               and recheck_score == best_score
                               and (not minimum_selection or recheck_tie == best_tie_break_score))
                except (KeyError, IndexError, TypeError, ValueError):
                    # Malformed/nonfinite main-rank rows must fail on every rank.
                    matches = False
            _check_validation_on_all_ranks(
                accelerator, matches,
                "Frozen validation full recheck differs from selected per-subject primary scores or selection score")
            if main:
                verified["validation_reuse"]["final_recheck"] = {
                    "verified": True, "epoch": best_epoch, "weights": "raw",
                    "reused_tasks": [], "per_subject": recheck_subjects,
                    "mean_over_subjects": recheck_means, "selection_score": recheck_score,
                    "selection_tie_break_score": recheck_tie,
                    "comparison": "exact_primary_score_equality", "rtol": 0., "atol": 0.,
                }
                print(f"{print_prefix} passed exact primary-score equality")
        initialization["linear_residual_only"] = verified
        if main:
            # Only this fresh run's selected file is updated. Even an epoch-0
            # winner must carry final proof that its shared state stayed fixed.
            torch.save({
                "model": best_state, "epoch": best_epoch,
                **_selection_checkpoint_metadata(val_metric, best_score),
                "selection_primary_scores": best_primary_scores,
                **({"selection_tie_break_score": best_tie_break_score} if minimum_selection else {}),
                **best_selection_metadata,
                **init_provenance,
            }, out_dir / "best_model.pt")
            print("[linear_residual_only] selected frozen-state SHA-256 verified.")

    if best_state is not None and not reuse_frozen_validation:
        accelerator.unwrap_model(model).load_state_dict(best_state)

    ckpt_info = {**init_provenance, **best_selection_metadata,
                 "path": out_dir / "best_model.pt", "epoch": best_epoch,
                 "weights": "raw", "val_metric": val_metric,
                 "best_val_score": best_score}
    if selection_definition is not None:
        ckpt_info["selection_definition"] = selection_definition
    if minimum_selection:
        ckpt_info["selection_tie_break_score"] = best_tie_break_score
    if linear_residual_only:
        ckpt_info["initialization"] = initialization
    summary = _training_end_evaluation(accelerator, model, msb, cfg, ckpt_info)

    # Evaluate the training-end EMA through exactly the same five-task path.
    if ema is not None:
        unwrapped = accelerator.unwrap_model(model)
        ema.store(unwrapped)
        ema.copy_to(unwrapped)
        try:
            ema_info = {**init_provenance, "path": out_dir / "ema_model.pt", "epoch": epoch,
                        "weights": "ema", "epoch_provenance": "training_end",
                        "raw_best_epoch": best_epoch, "ema_decay": float(ema.decay)}
            if main:
                torch.save({"model": unwrapped.state_dict(), "epoch": epoch,
                            "raw_best_epoch": best_epoch, "ema": True,
                            "ema_decay": float(ema.decay),
                            "epoch_provenance": "training_end", **init_provenance},
                           out_dir / "ema_model.pt")
            ema_cfg = copy.deepcopy(cfg)
            ema_cfg.output.dir = str(out_dir / "ema")
            _training_end_evaluation(accelerator, model, msb, ema_cfg, ema_info)
        finally:
            ema.restore(unwrapped)

    if main:
        summary.update({"trainable_params": int(n_params), "best_epoch": int(best_epoch),
                        "n_global_rois": msb.n_rois, **init_provenance, **best_selection_metadata,
                        **_selection_summary_metadata(
                            val_metric, best_score,
                            legacy_encoding_key="best_val_mean_enc_r2")})
        if linear_residual_only:
            summary["total_params"] = residual_only_metadata["total_params"]
        with open(out_dir / "multi_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    return summary
