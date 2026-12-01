"""Check native voxel order and the source/target boundary without trained weights."""

from pathlib import Path
import unittest

import numpy as np
import torch

from fmri_enc.config import load_config
from fmri_enc.models.fourm_brain import FourMBrain
from fmri_enc.rois import build_fmri_token_layout
from noema import predict_region, source_voxels


class RegionQueryTest(unittest.TestCase):
    def test_query_matches_native_decoder_with_unobserved_targets(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/laion.yaml")
        cfg.model.hidden_dim = 12
        vox = np.arange(7)
        layout = build_fmri_token_layout({"V1": vox % 2 == 0, "FFA": vox % 2 == 1},
                                         len(vox), voxels_per_token=3)
        torch.manual_seed(19)
        model = FourMBrain([{"name": "dinov3", "num_patches": 2, "in_dim": 4}], None,
                           cfg.model, fmri_layouts=[layout], n_subjects=1, n_rois=layout.n_rois,
                           caption_spec={"vocab_size": 7, "seq_len": 4, "pad_id": 1, "bos_id": 0, "eos_id": 2}).eval()
        src = source_voxels(model, 0)
        np.testing.assert_array_equal(src, [0, 2, 4, 6])
        image = np.arange(8, dtype=np.float32).reshape(2, 4)
        response = np.array([.2, -.1, .5, .7], dtype=np.float32)
        output = predict_region(model, 0, image, response)
        np.testing.assert_array_equal(output["target_indices"], [1, 3, 5])

        # Put deliberately different values in every hidden target. The reference
        # decoder reads only V1. Its native scatter reconstructs the voxel order.
        full_brain = torch.full((1, 7), 1000.0)
        full_brain[0, src] = torch.from_numpy(response)
        slot = model.fmri_embed.slots[0]
        visible = model.fmri_tokens_for_rois([model.roi_names.index("V1")], 0)
        held = np.setdiff1d(np.arange(slot.num_tokens), visible)
        batch = {"fmri": full_brain, "subject_idx": 0, "modalities": {"dinov3": {"tokens": torch.from_numpy(image)[None]}}}
        pred = model.predict_plan(batch, {"enc": [("fmri", visible), ("dinov3", None)], "dec": [("fmri", held)]})
        native, _ = model.fmri_head.scatter_tokens(pred["preds"]["fmri"], pred["fmri_tgt_idx"], slot)
        np.testing.assert_allclose(output["image_and_roi"], native[0, [1, 3, 5]].numpy(), rtol=1e-6)

        with self.assertRaises(ValueError):
            predict_region(model, 0, image, full_brain[0].numpy())
        with self.assertRaises(ValueError):
            predict_region(model, 0, image, np.full(len(src), np.nan))


if __name__ == "__main__":
    unittest.main()
