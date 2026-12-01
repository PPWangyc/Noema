"""Verify checkpoint selection against its fixed scales and data bindings."""

import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from fmri_enc.config import PROJECT_ROOT, load_config
from fmri_enc.training.exploratory_protocol import (
    image_ids_sha256, layout_sha256, load_selection_reference, verify_selection_inputs,
)
from fmri_enc.training.five_task_report import FIVE_TASKS
from fmri_enc.training.fourm_trainer import _five_task_selection_definition_for_cfg


class SelectionReferenceTests(unittest.TestCase):
    def test_both_paper_selectors_and_split_manifests(self):
        split_manifest = json.loads((PROJECT_ROOT / "configs/precompute/paper_image_ids.json").read_text())
        expected = {
            "laion": (0.7807696223258972, 0.16271186440677968, 0.04043083712739991,
                      1.0350112588000504, 1.0336304395332996),
            "nsd": (0.39979925751686096, 0.39525, 0.3652706950114888,
                    1.15602454529051, 0.7983357382253704),
        }
        for dataset, scales in expected.items():
            with self.subTest(dataset=dataset):
                cfg = load_config(PROJECT_ROOT / f"configs/{dataset}.yaml")
                reference = load_selection_reference(cfg)
                self.assertEqual(dict(zip(FIVE_TASKS, scales)), cfg.training.five_task_scales)
                definition = _five_task_selection_definition_for_cfg(cfg, reference)
                self.assertEqual(definition, reference["selection_definition"])
                for subject, row in reference["subjects"].items():
                    for split in ("train", "test"):
                        self.assertEqual(row[split + "_ids_sha256"],
                                         split_manifest[dataset]["subjects"][subject][split])
                cfg.training.five_task_aggregation = "mean"
                with self.assertRaisesRegex(ValueError, "selector differs"):
                    _five_task_selection_definition_for_cfg(cfg, reference)

    def test_config_guards(self):
        cfg = load_config(PROJECT_ROOT / "configs/laion.yaml")
        for key, value in (("average_repeats", True), ("exploratory_test_selection", False)):
            wrong = copy.deepcopy(cfg)
            setattr(wrong.training, key, value)
            with self.assertRaises(ValueError):
                load_selection_reference(wrong)
        wrong = copy.deepcopy(cfg)
        wrong.data.split_seed += 1
        with self.assertRaises(ValueError):
            load_selection_reference(wrong)
        cfg.training.selection_reference.sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_selection_reference(cfg)

    def test_bound_loader_rejects_drift(self):
        layout = SimpleNamespace(roi_names=["V1", "V2"], n_voxels=3, num_tokens=2, chunk=2,
                                 gather_idx=np.array([0, 2, 1, -1]), token_roi=np.array([0, 1]))
        reference = {"subjects": {"s1": {"train_trials": 4, "train_ids_sha256": image_ids_sha256(["a", "b"]),
                                        "test_ids_sha256": image_ids_sha256(["z"]),
                                        "voxel_layout_sha256": layout_sha256(layout)}}}
        spec = {"s": "s1", "n_train_trials": 4, "view": SimpleNamespace(fmri_token_layout=layout),
                "split_image_ids": {"train": ["b", "a"], "test": ["z"], "validation": []}}
        verify_selection_inputs(reference, [spec])
        changes = [("train", ["a"]), ("test", ["y"]), ("test", ["a"]), ("validation", ["w"])]
        for split, value in changes:
            with self.subTest(split=split, value=value):
                wrong = copy.deepcopy(spec)
                wrong["split_image_ids"][split] = value
                with self.assertRaises(ValueError):
                    verify_selection_inputs(reference, [wrong])
        with self.assertRaisesRegex(ValueError, "row count"):
            verify_selection_inputs(reference, [{**spec, "n_train_trials": 3}])
        for attr, value in (("gather_idx", [1, 2, 0, -1]), ("token_roi", [1, 0]),
                            ("roi_names", ["V2", "V1"])):
            with self.subTest(attr=attr):
                wrong = copy.deepcopy(spec)
                setattr(wrong["view"].fmri_token_layout, attr, value)
                with self.assertRaisesRegex(ValueError, "voxel target"):
                    verify_selection_inputs(reference, [wrong])
