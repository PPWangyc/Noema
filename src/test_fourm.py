"""Evaluate one saved 4M checkpoint with the shared five-task evaluator.

Repeated brain inputs are averaged by image before inference. Raw and EMA
checkpoints use the same task definitions. Results go to a fresh directory
under the training run's evaluations/ folder, or an explicitly empty
--output_dir. Missing tasks remain visible in five_task_summary.json;
--require_five_tasks makes incomplete coverage/provenance an error.

Usage::

    python src/test_fourm.py --config configs/laion.yaml --ckpt checkpoints/laion/ema_model.pt
    python src/test_fourm.py --config configs/nsd.yaml --ckpt checkpoints/nsd/best_model.pt
"""

import argparse
import copy
import hashlib
import tempfile
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list

from fmri_enc.config import load_config
from fmri_enc.data.assemble import assemble_fourm_multi
from fmri_enc.models.fourm_brain import FourMBrain
from fmri_enc.training.fourm_trainer import (
    _read_selection_checkpoint_metadata, _validate_fmri_decoder_runtime,
    _validate_native_shared_linear_state,
    run_checkpoint_test_evaluation)


def _prepare_variance_loss_buffers(model, state_dict):
    """Restore only the model-defined loss buffers, without reading train data.

    Training creates these buffers from training-only voxel variances. The test
    constructor deliberately has no training statistics, so reserve their exact
    shapes after validating the saved weights and native tokenizer layout; the
    subsequent strict load supplies their values with every other model tensor.
    """
    if not isinstance(model, FourMBrain):
        return
    names = ("inv_var_vox", "inv_var_tok")
    slots = list(model.fmri_embed.slots)
    keys = [f"fmri_embed.slots.{sid}.{name}" for sid in range(len(slots)) for name in names]
    present = [key in state_dict for key in keys]
    if not model.loss_var_norm:
        if any(present):
            raise ValueError("Checkpoint has variance loss weights but config fmri.loss_var_norm is false")
        return
    if not all(present):
        missing = [key for key, found in zip(keys, present) if not found]
        raise ValueError(f"Checkpoint is missing variance loss buffers: {missing}")

    validated = []
    for sid, slot in enumerate(slots):
        prefix = f"fmri_embed.slots.{sid}."
        # Include floating tok_counts: these are layout counts, not fitted
        # weights, and must also retain their assembled values.
        for name, expected in slot.named_buffers(recurse=False):
            if name in names:
                continue
            saved = state_dict.get(prefix + name)
            if (not torch.is_tensor(saved) or saved.dtype != expected.dtype
                    or not torch.equal(saved.cpu(), expected.cpu())):
                raise ValueError(f"Checkpoint tokenizer layout differs from assembled config: {prefix + name}")
        voxel = state_dict[prefix + "inv_var_vox"]
        token = state_dict[prefix + "inv_var_tok"]
        for name, values, shape in (("inv_var_vox", voxel, (slot.n_voxels,)),
                                     ("inv_var_tok", token, tuple(slot.gather_tok.shape))):
            if (not torch.is_tensor(values) or not values.is_floating_point()
                    or tuple(values.shape) != shape or not torch.isfinite(values).all()):
                raise ValueError(f"Invalid variance loss buffer {prefix + name}: expected finite floating shape {shape}")
        valid = slot.valid_tok.cpu()
        if (not (voxel > 0).all() or not (token[valid] > 0).all()
                or not (token[~valid] == 0).all()):
            raise ValueError(f"Invalid variance loss buffers for subject {sid}: weights must be positive with zero padding")
        expected_token = model._build_inv_var_tok(voxel, slot.gather_tok.cpu(), valid)
        if not torch.equal(token, expected_token):
            raise ValueError(f"Checkpoint variance token weights disagree with native voxel layout for subject {sid}")
        validated.append((slot, voxel, token))

    # Do not partially install when a later subject's saved weights are invalid.
    for slot, voxel, token in validated:
        for name, saved in zip(names, (voxel, token)):
            if name not in slot._buffers:
                slot.register_buffer(name, torch.empty_like(saved, device=slot.read_w.device))


def _load_ckpt(model, ckpt_path, accelerator, fallback_metric=None):
    print(f"[test_4m] loading ckpt: {ckpt_path}")
    with Path(ckpt_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    # This configuration changes numerical inference without changing tensor
    # shapes. Old checkpoints used mean normalization; new ones declare it.
    runtime = state.get("model_runtime", {}) if isinstance(state, dict) else {}
    _validate_fmri_decoder_runtime(model, runtime)
    _validate_native_shared_linear_state(model, sd)
    saved_normalization = runtime.get("fmri_readout_normalization", "mean")
    expected_normalization = getattr(
        getattr(model, "fmri_embed", None), "readout_normalization", "mean")
    if saved_normalization != expected_normalization:
        raise ValueError(
            "Checkpoint fMRI normalization differs from config: "
            f"saved={saved_normalization}, configured={expected_normalization}. "
            "Rebuild evaluation using the frozen training config.")
    saved_query_count = runtime.get("fmri_decoder_queries_per_token", 1)
    expected_query_count = getattr(
        getattr(model, "fmri_embed", None), "decoder_queries_per_token", 1)
    if (not isinstance(saved_query_count, int) or isinstance(saved_query_count, bool)
            or saved_query_count < 1 or saved_query_count != expected_query_count):
        raise ValueError(
            "Checkpoint fMRI decoder query count differs from config: "
            f"saved={saved_query_count}, configured={expected_query_count}. "
            "Use the frozen training config; query subdivisions require matching checkpoints.")
    saved_independent = runtime.get("fmri_independent_decoder_queries", False)
    expected_independent = getattr(
        getattr(model, "fmri_embed", None), "independent_decoder_queries", False)
    if not isinstance(saved_independent, bool) or saved_independent != expected_independent:
        raise ValueError(
            "Checkpoint independent fMRI query setting differs from config: "
            f"saved={saved_independent}, configured={expected_independent}. "
            "Use the frozen training config and matching query parameters.")
    saved_residual_groups = runtime.get("fmri_linear_residual_groups", 0)
    expected_residual_groups = getattr(model, "fmri_linear_residual_groups", 0)
    if (not isinstance(saved_residual_groups, int) or isinstance(saved_residual_groups, bool)
            or saved_residual_groups < 0 or saved_residual_groups != expected_residual_groups):
        raise ValueError(
            "Checkpoint fMRI linear residual groups differ from config: "
            f"saved={saved_residual_groups}, configured={expected_residual_groups}. "
            "Evaluation requires the matching model; zero-module migration is training-only.")
    saved_joint_gates = runtime.get("fmri_linear_residual_joint_gates", False)
    expected_joint_gates = getattr(model, "fmri_linear_residual_joint_gates", False)
    if (not isinstance(saved_joint_gates, bool)
            or (saved_joint_gates and saved_residual_groups == 0)
            or saved_joint_gates != expected_joint_gates):
        raise ValueError(
            "Checkpoint fMRI linear residual joint gates differ from config: "
            f"saved={saved_joint_gates}, configured={expected_joint_gates}. "
            "Evaluation requires matching conditional gains and parameters.")
    # Fixed integer/bool buffers encode the tokenizer's voxel/ROI layout.
    # Shape-compatible layouts must also agree in value before load_state_dict
    # replaces buffers while Python ROI groups remain configuration-derived.
    for name, expected in model.named_buffers():
        if expected.is_floating_point() or expected.is_complex() or name not in sd:
            continue
        if not torch.equal(expected.cpu(), sd[name].cpu()):
            raise ValueError(f"Checkpoint tokenizer layout differs from assembled config: {name}")
    _prepare_variance_loss_buffers(model, sd)
    model.load_state_dict(sd, strict=True)
    _validate_native_shared_linear_state(model)
    epoch = state.get("epoch") if isinstance(state, dict) else None
    val_metric, val_score = _read_selection_checkpoint_metadata(
        state, fallback_metric=fallback_metric)
    if val_score is not None:
        print(f"[test_4m] ckpt epoch={epoch} {val_metric}={val_score:.4f}")
    is_ema = bool(state.get("ema", False)) if isinstance(state, dict) else False
    if is_ema and state.get("epoch_provenance") != "training_end":
        print("[test_4m] legacy EMA epoch is the raw best epoch; actual weight epoch is unknown")
        epoch = None
    info = {"path": str(ckpt_path), "sha256": digest, "epoch": epoch, "weights": "ema" if is_ema else "raw",
            "val_metric": val_metric, "best_val_score": val_score}
    if isinstance(state, dict):
        for name in ("selection_definition", "selection_tie_break_score",
                     "selection_primary_scores", "selection_score_provenance", "selection_eligibility", "model_runtime", "initialization",
                     "epoch_provenance", "epoch_semantics", "readout_calibration",
                     "raw_best_epoch", "ema_decay", "training_target_sampling",
                     "native_shared_linear_calibration",
                     "mindeye2_retrieval_adapter", "native_neural_control", "data_split"):
            if name in state:
                info[name] = copy.deepcopy(state[name])
    return accelerator.prepare(model), info


def prepare_evaluation_output_dir(run_dir, checkpoint_name, requested=None):
    """Choose a fresh test destination without overwriting training results."""
    if requested is not None:
        destination = Path(requested).resolve()
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"Evaluation output directory is not empty: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        return destination
    parent = Path(run_dir).resolve() / "evaluations"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{checkpoint_name}-", dir=parent))


def _test_multi(cfg, args, accelerator):
    """Rebuild one checkpoint and use the trainer's shared five-task evaluator."""
    run_dir = Path(cfg.output.dir)
    ckpt_path = (Path(args.ckpt) if args.ckpt else run_dir / "best_model.pt").resolve()
    msb = assemble_fourm_multi(cfg)
    any_view = msb.views[msb.subjects[0]]
    image_specs = [{"name": name, "in_dim": mf.embed_dim,
                    "num_patches": mf.num_patches}
                   for name, mf in any_view.modalities.items()]
    model = FourMBrain(
        image_specs=image_specs, n_voxels=None, mcfg=cfg.model,
        fmri_layouts=[msb.views[s].fmri_token_layout for s in msb.subjects],
        n_subjects=len(msb.subjects), n_rois=msb.n_rois, caption_spec=msb.caption_spec)
    model, ckpt_info = _load_ckpt(
        model, ckpt_path, accelerator,
        fallback_metric=cfg.training.get("val_metric", "encoding"))
    model.eval()
    # All ranks use the same fresh destination; only main creates it.
    destination = [None]
    if accelerator.is_main_process:
        destination[0] = str(prepare_evaluation_output_dir(
            run_dir, ckpt_path.stem, args.output_dir))
    broadcast_object_list(destination)
    cfg_eval = copy.deepcopy(cfg)
    cfg_eval.output.dir = destination[0]
    if args.require_five_tasks:
        if "evaluation" not in cfg_eval:
            cfg_eval.evaluation = {}
        cfg_eval.evaluation.require_five_tasks = True
    if args.save_predictions:
        if "evaluation" not in cfg_eval:
            cfg_eval.evaluation = {}
        cfg_eval.evaluation.save_predictions = True
    return run_checkpoint_test_evaluation(
        accelerator, model, msb, cfg_eval, ckpt_info, out_name=args.out_name,
        evaluation_split=args.evaluation_split)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True,
                    help="Path to the same YAML used to train the model.")
    ap.add_argument("--ckpt", default=None,
                    help="Checkpoint path. Defaults to <output.dir>/best_model.pt.")
    ap.add_argument("--out_name", default="test_avg_summary.json",
                    help="Per-subject encoding/decoding summary filename.")
    ap.add_argument("--output_dir", default=None,
                    help="Empty output directory; default creates a fresh directory under <run>/evaluations/.")
    ap.add_argument("--require_five_tasks", action="store_true",
                    help="Fail if any required task, subject, or checkpoint provenance is missing.")
    ap.add_argument("--save_predictions", action="store_true",
                    help="Save neural predictions/targets for later paired image-bootstrap comparisons.")
    ap.add_argument("--evaluation-split", choices=("test", "ood", "test_4rep"), default="test",
                    help="Score standard TEST or a LAION-fMRI OOD benchmark block.")
    ap.add_argument("--paper-artifacts", action="store_true",
                    help="Save subject-level retrieval similarities for the paper's 300-way Top-1 scorer.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.paper_artifacts:
        cfg.evaluation.save_retrieval_similarity = True
    accelerator = Accelerator(mixed_precision=cfg.training.mixed_precision)
    print(f"[test_4m] device={accelerator.device}, config={args.config} "
          f"(multi-subject: {', '.join(cfg.data.subjects)})")
    _test_multi(cfg, args, accelerator)

if __name__ == "__main__":
    main()
