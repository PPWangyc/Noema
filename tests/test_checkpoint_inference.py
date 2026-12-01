"""Run against the two local paper checkpoints when available."""

from pathlib import Path
import unittest

import numpy as np
import torch

from noema import load_checkpoint, predict_region, source_voxels

ROOT = Path(__file__).resolve().parents[1]


class CheckpointInferenceTest(unittest.TestCase):
    def test_paper_checkpoints_on_cpu(self):
        cases = [
            ("laion", "checkpoints/laion/ema_model.pt", "sub-01", 587, 14692,
             [-.304753, -.077282, .208630], [-.332534, -.026001, .257949]),
            ("nsd", "checkpoints/nsd/best_model.pt", "subj01", 1350, 14374,
             [.296530, .153670, .217823], [.625833, .493172, .218088]),
        ]
        for dataset, path, subject, n_source, n_target, image, joint in cases:
            with self.subTest(dataset=dataset):
                if not (ROOT / path).is_file():
                    self.skipTest(f"Local {dataset} paper checkpoint required")
                model, subjects = load_checkpoint(dataset, ROOT)
                self.assertEqual(subjects[0], subject)
                src = source_voxels(model, 0)
                self.assertEqual(len(src), n_source)
                rng = np.random.default_rng(0)
                patches = rng.standard_normal((196, 384), dtype=np.float32)
                values = rng.standard_normal(n_source, dtype=np.float32)
                result = predict_region(model, 0, patches, values)
                target = result["target_indices"]
                self.assertEqual(len(target), n_target)
                self.assertTrue((np.diff(target) > 0).all())
                self.assertEqual(np.intersect1d(src, target).size, 0)
                np.testing.assert_allclose(result["image_only"][:3], image, rtol=0, atol=2e-4)
                np.testing.assert_allclose(result["image_and_roi"][:3], joint, rtol=0, atol=2e-4)
                changed = predict_region(model, 0, patches, -values)
                np.testing.assert_array_equal(result["image_only"], changed["image_only"])
                self.assertFalse(np.allclose(result["image_and_roi"], changed["image_and_roi"]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
