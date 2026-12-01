"""Explicit TEST-selection guards and evaluation-only averaging."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from easydict import EasyDict
import numpy as np
import pandas as pd

from fmri_enc.config import load_config
from fmri_enc.data.splits import make_splits
from fmri_enc.training.exploratory_protocol import exploratory_test_selection
from fmri_enc.datasets.fourm import FourMDataset, ImageAvgFourMDataset
from fmri_enc.training.fourm_trainer import _build_multi_loaders, _core5_protocol


class ExploratoryProtocolTests(unittest.TestCase):
    def test_explicit_opt_in_and_unchanged_formal_guard(self):
        cfg = load_config(Path(__file__).resolve().parents[1] /
                          "configs/laion.yaml")
        self.assertTrue(exploratory_test_selection(cfg))
        self.assertEqual(_core5_protocol(cfg, validate=True), "single_roi_nc_v1")
        cfg.training.exploratory_test_selection = False
        with self.assertRaises(ValueError):
            _core5_protocol(cfg, validate=True)
        cfg.training.exploratory_test_selection = "true"
        with self.assertRaises(ValueError):
            exploratory_test_selection(cfg)
        cfg.training.exploratory_test_selection = True
        cfg.data.val_frac = .1
        with self.assertRaises(ValueError):
            exploratory_test_selection(cfg)

    def test_val_merge_keeps_test_and_repeat_groups_unchanged(self):
        cfg = EasyDict(data={"val_frac": .25, "split_seed": 0})
        trials = pd.DataFrame({"label": np.repeat([f"i{i}" for i in range(12)], 2)})
        original_train = np.repeat(np.arange(12) < 8, 2)
        original_test = ~original_train
        with patch("fmri_enc.data.splits.train_test_masks", return_value=(original_train, original_test)):
            train, valid, test = make_splits(cfg, trials)
            cfg.data.val_frac = 0.
            full, empty, test2 = make_splits(cfg, trials)
        np.testing.assert_array_equal(full, train | valid)
        np.testing.assert_array_equal(test, test2)
        self.assertFalse(empty.any())
        self.assertFalse(set(trials.label[full]) & set(trials.label[test2]))

    def test_training_keeps_single_trials_and_test_averages_before_forward(self):
        cfg = EasyDict(subject="sub-01", data={"val_frac": 0}, training={
            "batch_size": 2, "num_workers": 0, "seed": 0, "average_repeats": False})
        labels = ["train-a", "test-b", "train-a", "test-b", "test-c"]
        view = SimpleNamespace(subject_idx=0, modalities={},
                               trials=pd.DataFrame({"label": labels}),
                               betas=np.array([[1, 3], [12, 4], [5, 7], [20, 8],
                                               [30, 4]], dtype=np.float32))
        train_mask = np.array([True, False, True, False, False])
        masks = (train_mask, np.zeros_like(train_mask), ~train_mask)
        bundle = SimpleNamespace(subjects=["sub-01"], views={"sub-01": view})
        accelerator = SimpleNamespace(is_main_process=False, num_processes=1, process_index=0)
        with patch("fmri_enc.training.fourm_trainer.make_splits", return_value=masks):
            train, _, specs, _ = _build_multi_loaders(cfg, bundle, accelerator)
        single = train.dataset.datasets[0]
        self.assertIsInstance(single, FourMDataset)
        self.assertEqual([single[i]["image_id"] for i in range(len(single))], ["train-a", "train-a"])
        np.testing.assert_allclose([single[i]["fmri"].numpy() for i in range(len(single))],
                                   [[1, 3], [5, 7]])
        averaged = specs[0]["avg_loader"].dataset
        self.assertIsInstance(averaged, ImageAvgFourMDataset)
        self.assertEqual(averaged.img_labels.tolist(), ["test-b", "test-c"])
        np.testing.assert_allclose(averaged.avg_betas, [[16, 6], [30, 4]])
        self.assertEqual(specs[0]["split_image_ids"]["validation"], [])
