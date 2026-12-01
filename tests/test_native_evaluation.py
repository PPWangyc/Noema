"""Check that all five tasks keep the same weight snapshot and held-out images."""

import copy
import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import easydict
import numpy as np
import torch

from fmri_enc.training.five_task_report import FIVE_TASKS, five_task_selection_definition
from fmri_enc.training.fourm_trainer import run_checkpoint_test_evaluation
from test_fourm import _load_ckpt


class CheckpointEvaluationIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.subjects = ["sub-01", "sub-03"]
        self.ids = ["image-a", "image-b"]
        self.msb = SimpleNamespace(
            subjects=self.subjects, modality_names=["dinov3"],
            views={subject: SimpleNamespace(subject_idx=i, trials=object())
                   for i, subject in enumerate(self.subjects)})
        self.model = SimpleNamespace(has_caption=True, offset=0.)
        self.acc = SimpleNamespace(is_main_process=True, num_processes=1,
                                   unwrap_model=lambda model: model)
        self.cfg = easydict.EasyDict({
            "data": {"split": "unique_train_shared_test", "val_frac": .1},
            "output": {"dir": str(self.root / "raw")},
            "evaluation": {"require_five_tasks": True, "region_matrices": False},
        })
        self.ckpt = {"path": "checkpoints/best_model.pt", "epoch": 15, "weights": "raw"}
        self.calls = []
        stack = self.enterContext(ExitStack())
        prefix = "fmri_enc.training.fourm_trainer."
        stack.enter_context(patch(prefix + "_has_region_completion_tasks", return_value=True))
        stack.enter_context(patch(prefix + "build_caption_eval_tools", return_value=(object(), None)))
        stack.enter_context(patch(prefix + "make_splits", return_value=(
            np.array([False, False, True]), np.zeros(3, bool),
            np.array([True, True, False]))))
        self.enc = stack.enter_context(patch(prefix + "run_per_image_avg_test_eval",
                                             side_effect=self.encoding))
        self.reg = stack.enter_context(patch(prefix + "run_core_region_eval",
                                             side_effect=self.regions))
        self.cap = stack.enter_context(patch(prefix + "run_caption_eval",
                                             side_effect=self.caption))

    def record(self, task, model, cfg, kwargs):
        self.assertIs(model, self.model)
        self.calls.append((task, cfg.subject, copy.deepcopy(kwargs["ckpt_info"])))
        leaf_dir = Path(cfg.output.dir)
        leaf_dir.mkdir(parents=True, exist_ok=True)
        (leaf_dir / f"{task}_leaf.json").write_text("{}")
        return self.subjects.index(cfg.subject) * .1 + model.offset

    def encoding(self, accelerator, model, view, indices, images, modalities, cfg, **kwargs):
        delta = self.record("encoding", model, cfg, kwargs)
        np.testing.assert_array_equal(indices, [0, 1])
        return {
            "image_ids": self.ids, "n_test_images": 2,
            "encoding": {"fmri": {"mean_r2": .2 + delta}},
            "by_source": {"fmri": {"dinov3": {"mean_r2": .99}}},
            "prediction_artifact": "enc_image_predictions.npz",
            "retrieval": {
                "primary": {"modality": "dinov3", "representation": "flat", "direction": "forward"},
                "by_representation": {
                    "flat": {"dinov3": {"forward": {"top1": .4 + delta},
                                             "backward": {"top1": .9}}},
                    "pool": {"dinov3": {"forward": {"top1": .95}}},
                },
                "per_image_artifact": "dec_image_per_image.json",
            },
        }

    def regions(self, accelerator, model, view, indices, cfg, **kwargs):
        delta = self.record("regions", model, cfg, kwargs)
        return {
            "image_ids": self.ids,
            "source_roi_names": ["V1"], "target_roi_names": ["V2"],
            "source_voxel_indices": [0, 1], "target_voxel_indices": [2, 3],
            "tasks": {
                "xreg": {"mean_r2": .1 + delta, "prediction_artifact": "xreg_predictions.npz"},
                "xreg_image": {"mean_r2": .3 + delta,
                               "prediction_artifact": "xreg_image_predictions.npz"},
            },
        }

    def caption(self, accelerator, model, view, indices, cfg, tokenizer, embedder, **kwargs):
        delta = self.record("caption", model, cfg, kwargs)
        return {"image_ids": self.ids, "n_test_images": 2,
                "metrics": {"CIDEr": 2. + delta},
                "prediction_artifact": "caption_predictions.json"}

    def run_evaluation(self, **kwargs):
        return run_checkpoint_test_evaluation(
            self.acc, self.model, self.msb, self.cfg, self.ckpt, **kwargs)

    def test_ood_block_identity_survives_exploratory_checkpoint_metadata(self):
        self.cfg.data.val_frac = 0
        self.cfg.training = {"exploratory_test_selection": True}
        with patch("fmri_enc.training.fourm_trainer.laion_ood_table_mask",
                   return_value=np.array([True, True, False])):
            for split in ("ood", "test_4rep"):
                self.cfg.output.dir = str(self.root / split)
                self.run_evaluation(evaluation_split=split)
                report = json.loads((self.root / split / "five_task_summary.json").read_text())
                self.assertEqual(report["protocol"]["evaluation_split"], split)
                self.assertEqual(report["protocol"]["selection_split"], "test_as_validation")
                self.assertEqual(report["protocol"]["test_evaluated"], split == "test_4rep")

    def test_nsd_shared_test_records_development_exposure(self):
        self.cfg.data.split = "nsd_shared1000"
        self.cfg.data.val_frac = 0
        self.cfg.training = {"exploratory_test_selection": True}
        self.run_evaluation()
        report = json.loads((self.root / "raw" / "five_task_summary.json").read_text())
        self.assertTrue(report["protocol"]["shared_test_previously_used_for_development"])
        self.assertEqual(report["protocol"]["selection_split"], "test_as_validation")

    def test_raw_and_ema_use_same_five_task_pipeline_and_distinct_weight_identity(self):
        expected = {"enc_image": .25, "dec_image": .45, "dec_caption": 2.05,
                    "xreg": .15, "xreg_image": .35}
        for weights, epoch, offset in (("raw", 15, 0.), ("ema", 60, .2)):
            self.cfg.output.dir = str(self.root / weights)
            self.ckpt = {"path": f"checkpoints/{weights}.pt", "epoch": epoch, "weights": weights}
            self.model.offset = offset
            result = self.run_evaluation()
            report = json.loads((self.root / weights / "five_task_summary.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["checkpoint"], self.ckpt)
            self.assertEqual(report["protocol"]["selection_split"], "train_derived_validation")
            self.assertEqual(result["five_tasks"], report["mean_over_subjects"])
            for task, score in expected.items():
                self.assertAlmostEqual(report["mean_over_subjects"][task]["primary"], score + offset)
            for subject in self.subjects:
                self.assertEqual(set(report["per_subject"][subject]), set(FIVE_TASKS))
                for task in FIVE_TASKS:
                    entry = report["per_subject"][subject][task]
                    self.assertEqual(entry["checkpoint"], self.ckpt)
                    self.assertEqual(entry["image_ids"], self.ids)
                    self.assertEqual(Path(entry["artifacts"]["predictions"]).parent,
                                     self.root / weights / subject)
        self.assertEqual(len(self.calls), 12)
        self.assertTrue(all(info["weights"] == "raw" for _, _, info in self.calls[:6]))
        self.assertTrue(all(info["weights"] == "ema" for _, _, info in self.calls[6:]))

    def test_saved_selection_and_runtime_provenance_reach_every_final_task(self):
        self.model = torch.nn.Linear(2, 1)
        self.model.has_caption, self.model.offset = True, 0.
        self.model.fmri_embed = SimpleNamespace(readout_normalization='sqrt_count')
        saved = {
            'model': copy.deepcopy(self.model.state_dict()), 'epoch': 40,
            'val_metric': 'five_task', 'val_score': .9,
            'model_runtime': {'fmri_readout_normalization': 'sqrt_count'},
            'selection_definition': five_task_selection_definition(aggregation='minimum'),
            'selection_tie_break_score': 1.2,
            'selection_primary_scores': dict.fromkeys(FIVE_TASKS, .9),
            'epoch_semantics': 'closed_form_shared_readout_fit_has_no_sgd_epochs',
            'readout_calibration': {'source_checkpoint': 'source.pt', 'source_epoch': 70,
                                    'brain_alpha': 1.0, 'image_alpha': 10.0},
        }
        self.acc.prepare = lambda model: model
        checkpoint_path = self.root / 'selected_raw.pt'
        torch.save(saved, checkpoint_path)
        self.model, self.ckpt = _load_ckpt(self.model, checkpoint_path, self.acc)
        self.run_evaluation()
        report = json.loads((Path(self.cfg.output.dir) / 'five_task_summary.json').read_text())
        identities = [report['checkpoint']] + [entry['checkpoint']
            for tasks in report['per_subject'].values() for entry in tasks.values()]
        for identity in identities:
            self.assertEqual(identity['path'], str(checkpoint_path))
            self.assertEqual(identity['sha256'], hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())
            self.assertEqual(identity['epoch'], 40)
            self.assertEqual(identity['weights'], 'raw')
            for key in ('model_runtime', 'selection_definition', 'selection_tie_break_score',
                        'selection_primary_scores', 'val_metric', 'epoch_semantics',
                        'readout_calibration'):
                self.assertEqual(identity[key], saved[key])
            self.assertEqual(identity['best_val_score'], saved['val_score'])

    def test_existing_artifact_preflight_prevents_any_task_or_new_write(self):
        root = Path(self.cfg.output.dir)
        for relative in (Path("sub-03") / "old_result.json", Path("five_task_summary.json")):
            with self.subTest(relative=relative):
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text("preserve me")
                before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
                with self.assertRaises(FileExistsError):
                    self.run_evaluation()
                self.assertEqual(destination.read_text(), "preserve me")
                self.assertEqual(sorted(str(path.relative_to(root)) for path in root.rglob("*")), before)
                self.enc.assert_not_called()
                self.reg.assert_not_called()
                self.cap.assert_not_called()
                destination.unlink()

    def test_summary_filename_cannot_escape_or_collide_with_task_artifacts(self):
        for out_name in ("../best_model.pt", "/outside/summary.json", "retrieval_summary.json"):
            with self.subTest(out_name=out_name):
                self.cfg.output.dir = str(self.root / str(len(self.calls)))
                with self.assertRaises(ValueError):
                    self.run_evaluation(out_name=out_name)
                self.enc.assert_not_called()

    def test_unknown_weight_epoch_is_rejected_before_strict_evaluation(self):
        self.ckpt.update(epoch=None, weights="ema")
        with self.assertRaisesRegex(ValueError, "epoch|checkpoint"):
            self.run_evaluation()
        self.enc.assert_not_called()
        self.assertFalse(Path(self.cfg.output.dir).exists())

    def test_mismatched_task_image_sets_cannot_write_a_complete_report(self):
        original_caption = self.caption
        def wrong_images(*args, **kwargs):
            summary = original_caption(*args, **kwargs)
            summary["image_ids"] = ["image-a", "different-image"]
            return summary
        self.cap.side_effect = wrong_images
        with self.assertRaisesRegex(ValueError, "image set"):
            self.run_evaluation()
        self.assertFalse((Path(self.cfg.output.dir) / "five_task_summary.json").exists())
