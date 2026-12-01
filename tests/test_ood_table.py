"""Keep both OOD table blocks disjoint from training and preserve their galleries."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from easydict import EasyDict

from fmri_enc.data.splits import laion_ood_table_mask

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paper_scores import score_retrieval


class OODTableTest(unittest.TestCase):
    def test_official_images_repeats_and_disjoint_training(self):
        cfg = EasyDict(subject="sub-03", data={"split": "unique_train_shared_test"})
        ood = [f"ood_{i}" for i in range(371)]
        test4 = [f"shared_4rep_{i}" for i in range(240)]
        labels = np.repeat(ood + test4, 4)[1:].tolist() + ["train", "other_test"]
        trials = pd.DataFrame({"label": labels})
        train = trials.label.eq("train").to_numpy()
        test = trials.label.isin([*test4, "other_test"]).to_numpy()
        valid = np.zeros_like(train)
        with patch("fmri_enc.data.splits.get_train_test_ids", return_value=([], ood)):
            for scope, expected in (("ood", set(ood)), ("test_4rep", set(test4))):
                m = laion_ood_table_mask(cfg, trials, scope, train, valid, test)
                self.assertEqual(set(trials.label[m]), expected)
            with self.assertRaisesRegex(ValueError, "overlap TEST"):
                laion_ood_table_mask(cfg, trials, "ood", train, valid, test | trials.label.eq(ood[0]))
            with self.assertRaisesRegex(ValueError, "training"):
                laion_ood_table_mask(cfg, trials, "ood", train | trials.label.eq(ood[0]), valid, test)
            cfg.subject = "sub-01"
            with self.assertRaisesRegex(ValueError, "repeat counts"):
                laion_ood_table_mask(cfg, trials, "ood", train, valid, test)

    def test_repeat_matched_retrieval_uses_all_240_candidates(self):
        ids = [str(i) for i in range(240)]
        with TemporaryDirectory() as output:
            p = Path(output) / "sim.npz"
            np.savez(p, similarity=np.ones((240, 240)), image_ids=ids,
                     gallery="raw_dinov3_flat", query="fmri_decoded")
            self.assertAlmostEqual(score_retrieval(p, ids, full_gallery=True), 100/240)
            with self.assertRaisesRegex(ValueError, "at least 300"):
                score_retrieval(p, ids)
