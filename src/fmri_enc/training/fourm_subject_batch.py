"""Balanced multi-subject TRAIN retrieval, with homogeneous model forwards.

Only the retrieval loss sees concatenated subjects. Each forward and each
BiMixCo permutation still uses one subject's native voxel layout. No model
parameters, evaluation batches or non-retrieval examples are changed.

TRAIN rows are either legacy image means, whose visible input is replaced by
one real repeat through the repeat sampler, or single-trial presentations
(``training.average_repeats: false``), which are used as they are.
"""

import hashlib

import numpy as np
import torch

from fmri_enc.datasets.fourm import FourMDataset, ImageAvgFourMDataset
from fmri_enc.training.fourm_repeat_input import resolve_repeat_input
from fmri_enc.training.mindeye_retrieval import apply_mindeye_mixup
from fmri_enc.training.mixup import MixupContext


RETRIEVAL_PLAN = {"enc": [("fmri", None)], "dec": [("dinov3", None)]}


def resolve_subject_batch(cfg):
    options = cfg.training.get("retrieval_subject_batch")
    if options is None:
        return False
    if not isinstance(options, dict) or options != {"mode": "balanced"}:
        raise ValueError("retrieval_subject_batch requires mode: balanced")
    average_repeats = cfg.training.get("average_repeats")
    if not isinstance(average_repeats, bool):
        raise ValueError("balanced retrieval requires an explicit boolean training.average_repeats")
    loss = cfg.training.get("image_retrieval_loss", {})
    # Image-mean TRAIN rows need the repeat sampler for single-trial inputs;
    # single-trial TRAIN rows must not be resampled again.
    if (resolve_repeat_input(cfg) != average_repeats or loss.get("objective") != "mindeye"
            or loss.get("modality", "dinov3") != "dinov3"
            or cfg.model.get("masking", {}).get("scheme") != "task_mixture"
            or cfg.model.get("image_retrieval_head") is not None
            or cfg.model.get("mindeye2_retrieval_adapter") is not None):
        raise ValueError("balanced retrieval requires single-trial inputs (the repeat sampler for "
                         "image-mean TRAIN rows), task_mixture, MindEye loss and no expert/head")
    size = cfg.training.batch_size
    if (isinstance(size, bool) or not isinstance(size, int)
            or len(cfg.data.subjects) < 2 or size < 2 * len(cfg.data.subjects)):
        raise ValueError("balanced retrieval needs at least two images per subject")
    return True


def join_retrieval_outputs(outputs, batches, contexts, *, repeated_ids_within_subject=False):
    """Join (B_s,P,D) predictions without detaching any subject's gradients.

    Subjects never share a TRAIN image. Single-trial blocks may hold two
    presentations of one image; the MindEye loss gives repeated IDs shared
    positive mass, as in homogeneous single-trial batches.
    """
    if not outputs or not (len(outputs) == len(batches) == len(contexts)):
        raise ValueError("balanced retrieval output coverage differs")
    predictions, targets, galleries, permutations, coefficients, ids, subjects = [], [], [], [], [], [], []
    owners = {}
    offset = 0
    for out, batch, context in zip(outputs, batches, contexts):
        if (set(out["preds"]) != {"dinov3"} or set(out["targets"]) != {"dinov3"}
                or out.get("retrieval_preds") or out.get("caption_logits") is not None):
            raise ValueError("balanced retrieval only combines shared DINOv3 output predictions")
        pred, target = out["preds"]["dinov3"], out["targets"]["dinov3"]
        size = len(batch["image_id"])
        sid = batch["subject_idx"].reshape(-1)
        if (pred.shape != target.shape or len(pred) != size or sid.numel() != size
                or not bool((sid == sid[0]).all())):
            raise ValueError("balanced retrieval needs aligned homogeneous subject forwards")
        for image_id in batch["image_id"]:
            if owners.setdefault(image_id, int(sid[0])) != int(sid[0]):
                raise ValueError("balanced retrieval requires subject-disjoint TRAIN image IDs")
        predictions.append(pred)
        targets.append(target)
        ids.extend(batch["image_id"])
        subjects.append(sid)
        galleries.append(target if context is None else context.image_targets["dinov3"])
        permutations.append(offset + (torch.arange(size, device=pred.device) if context is None
                                      else context.permutation))
        coefficients.append(torch.ones(size, device=pred.device) if context is None else context.coefficients)
        offset += size
    if not repeated_ids_within_subject and len(set(ids)) != len(ids):
        raise ValueError("balanced retrieval requires disjoint unique TRAIN image IDs")
    out = {"preds": {"dinov3": torch.cat(predictions)},
           "targets": {"dinov3": torch.cat(targets)},
           "encoder_set": ["fmri"], "decoder_set": ["dinov3"]}
    context = (None if all(c is None for c in contexts) else MixupContext(
        torch.cat(permutations), torch.cat(coefficients), {"dinov3": torch.cat(galleries)}))
    return out, {"image_id": ids, "subject_idx": torch.cat(subjects)}, context


class RetrievalSubjectBatch:
    """Reference existing TRAIN rows; draw shuffled subject-balanced streams.

    Rows are all image means (legacy, paired with the repeat sampler) or all
    single-trial presentations; the latter keep one row per TRAIN trial.
    """

    def __init__(self, datasets, specs, *, seed, batch_size):
        if len(datasets) != len(specs) or len(datasets) < 2 or batch_size < 2 * len(datasets):
            raise ValueError("balanced retrieval TRAIN subject coverage/batch size differs")
        self.datasets, self.seed, self.batch_size = list(datasets), int(seed), int(batch_size)
        if all(isinstance(d, ImageAvgFourMDataset) for d in self.datasets):
            self.single_trial = False
        elif all(isinstance(d, FourMDataset) for d in self.datasets):
            self.single_trial = True
        else:
            raise ValueError("balanced retrieval TRAIN rows must all be image means or all single trials")
        seen, heldout = set(), set()
        for sid, (dataset, spec) in enumerate(zip(datasets, specs)):
            splits = spec["split_image_ids"]
            if self.single_trial:
                # One row per TRAIN presentation, covering exactly the TRAIN images.
                labels = dataset.image_ids[dataset.idx]
                matches = sorted(set(labels.tolist())) == sorted(splits["train"])
            else:
                labels = dataset.img_labels
                matches = dataset.img_labels.tolist() == splits["train"]
            if (not matches or dataset.subject_idx != sid
                    or spec["view"].subject_idx != sid
                    or set(dataset.modalities) != {"dinov3"}
                    or len(dataset) < (batch_size + len(datasets) - 1) // len(datasets)):
                raise ValueError("balanced retrieval datasets must match the exact TRAIN image/layout order")
            ids = set(labels.tolist())
            if ids & seen:
                raise ValueError("balanced retrieval requires disjoint subject TRAIN images")
            seen.update(ids)
            heldout.update(splits["validation"])
            heldout.update(splits["test"])
        if seen & heldout:
            raise ValueError("balanced retrieval TRAIN overlaps held-out images")
        self.metadata = {
            "version": 1, "mode": "balanced", "task": "dec_image",
            "batch_size": self.batch_size, "subjects": [s["s"] for s in specs],
            "rows": "floor(B/S) each; rotating remainder subjects",
            "image_sampling": "per_subject_shuffled_TRAIN_stream; drop_short_tail; reset_each_epoch",
            "mixco": "within_subject_permutations; offset_block_diagonal_positives",
            "loss": "one_bidirectional_loss_over_all_B_predictions_and_targets",
            "forward": "one_homogeneous_forward_per_subject; one_optimizer_step",
            "other_tasks_and_evaluation": "unchanged",
            "rng": "independent_SeedSequence(seed,epoch,0x53554242/0x5355424D)",
        }
        if self.single_trial:
            # Legacy image-mean metadata stays byte-identical; this row type is new.
            self.metadata.update({
                "version": 2, "train_rows": "single_trial_TRAIN_presentations",
                "image_sampling": "per_subject_shuffled_TRAIN_trial_stream; drop_short_tail; reset_each_epoch",
                "repeated_image_ids": "allowed_within_subject; MindEye loss shares positive mass",
            })
        self.rng = None

    def start_epoch(self, epoch):
        if epoch < 1:
            raise ValueError("balanced retrieval is TRAIN-only")
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 0x53554242]))
        self.mix_rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 0x5355424D]))
        self.orders = [self.rng.permutation(len(d)) for d in self.datasets]
        self.positions = [0] * len(self.datasets)
        self.rows = [0] * len(self.datasets)
        self.dropped = [0] * len(self.datasets)
        self.steps = 0
        self.digest = hashlib.sha256()

    def batches(self, device):
        if self.rng is None:
            raise ValueError("balanced retrieval epoch was not initialized")
        count = len(self.datasets)
        base, remainder = divmod(self.batch_size, count)
        extras = {(self.steps + j) % count for j in range(remainder)}
        result = []
        for sid, dataset in enumerate(self.datasets):
            size = base + int(sid in extras)
            if self.positions[sid] + size > len(dataset):
                self.dropped[sid] += len(dataset) - self.positions[sid]
                self.orders[sid] = self.rng.permutation(len(dataset))
                self.positions[sid] = 0
            start = self.positions[sid]
            indices = self.orders[sid][start:start + size]
            self.positions[sid] += size
            self.rows[sid] += size
            self.digest.update(np.asarray([sid, size, *indices], dtype="<i8").tobytes())
            mf = dataset.modalities["dinov3"]
            if self.single_trial:
                trials = dataset.idx[indices]                     # TRAIN trial rows
                brain = np.asarray(dataset.betas[trials], dtype=np.float32)   # (size, V_s)
                feature_rows = mf.trial_img_row[trials]
                image_ids = dataset.image_ids[trials].tolist()
            else:
                brain = dataset.avg_betas[indices]
                feature_rows = mf.trial_img_row[dataset.rep_trial[indices]]
                image_ids = dataset.img_labels[indices].tolist()
            # Do not call __getitem__: retrieval needs no random human-caption draw.
            result.append({
                "fmri": torch.as_tensor(brain, device=device),
                "subject_idx": torch.full((size,), sid, dtype=torch.long, device=device),
                "image_id": image_ids,
                "modalities": {"dinov3": {
                    "tokens": torch.as_tensor(np.asarray(mf.patch_tokens[feature_rows], dtype=np.float32), device=device),
                    "cls": torch.as_tensor(np.asarray(mf.cls_tokens[feature_rows], dtype=np.float32), device=device),
                }},
            })
        self.steps += 1
        return result

    def forward(self, model, split, repeat_input, schedule, device):
        if (split != RETRIEVAL_PLAN or schedule is None
                or (repeat_input is None) != self.single_trial):
            raise ValueError("balanced retrieval needs whole-fMRI image decoding and repeat/loss policies")
        outputs, batches, contexts = [], [], []
        for batch in self.batches(device):
            if repeat_input is not None:
                batch = repeat_input.apply(batch, split, "task:dec_image")
            batch, context = apply_mindeye_mixup(batch, self.mix_rng, schedule)
            outputs.append(model(batch, split=split))
            batches.append(batch)
            contexts.append(context)
        return join_retrieval_outputs(outputs, batches, contexts,
                                      repeated_ids_within_subject=self.single_trial)

    def epoch_report(self):
        return {"optimizer_updates": self.steps, "input_rows": sum(self.rows),
                "per_subject_rows": dict(zip(self.metadata["subjects"], self.rows)),
                "dropped_stream_tail_rows": dict(zip(self.metadata["subjects"], self.dropped)),
                "sampled_image_sequence_sha256": self.digest.hexdigest()}
