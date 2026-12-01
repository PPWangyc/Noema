"""Exercise the joint trainer's gradient path with small CPU tensors."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from accelerate import Accelerator
import numpy as np
import torch

from fmri_enc.config import PROJECT_ROOT, load_config
from fmri_enc.models.fourm_brain import FourMBrain
from fmri_enc.rois import build_fmri_token_layout
from fmri_enc.training.five_task_report import FIVE_TASKS
from fmri_enc.training.fourm_trainer import train_one_epoch
from fmri_enc.training.optim import build_optimizer, build_scheduler


class JointUpdateTests(unittest.TestCase):
    def test_native_epoch_updates_shared_weights_with_all_five_tasks(self):
        # Retain each released recipe's loss, masking, optimizer and scheduler.
        # Reduce only tensor sizes and the number of batches for the CPU test.
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        for dataset in ("nsd", "laion"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(2)
                cfg = load_config(PROJECT_ROOT / f"configs/{dataset}.yaml")
                cfg.output.dir = tmp
                cfg.training.log_every = 100
                cfg.model.hidden_dim = 12
                for stack in (cfg.model.encoder, cfg.model.decoder, cfg.model.caption):
                    stack.num_layers, stack.num_heads = 1, 2
                masks = {name: np.arange(12) // 3 == idx
                         for idx, name in enumerate(("V1", "V2", "V3", "V4"))}
                layout = build_fmri_token_layout(masks, 12, voxels_per_token=2)
                model = FourMBrain(
                    [{"name": "dinov3", "in_dim": 4, "num_patches": 3}], None, cfg.model,
                    fmri_layouts=[layout], n_subjects=1, n_rois=layout.n_rois,
                    caption_spec={"vocab_size": 12, "seq_len": 5, "pad_id": 0, "bos_id": 1, "eos_id": 2})
                batch = {"image_id": ["a", "b", "c"], "subject_idx": torch.zeros(3, dtype=torch.long),
                         "fmri": torch.randn(3, 12), "caption": torch.tensor([[1, 3, 4, 2, 0]] * 3),
                         "modalities": {"dinov3": {"tokens": torch.randn(3, 3, 4)}}}
                accelerator = Accelerator(cpu=True, mixed_precision="no")
                optimizer = build_optimizer(cfg, model)
                batches = [batch] * 32
                scheduler = build_scheduler(cfg, optimizer, len(batches) * cfg.training.num_epochs)
                shared = next(model.encoder.parameters())
                before = shared.detach().clone()
                with contextlib.redirect_stdout(io.StringIO()):
                    train_one_epoch(accelerator, model, batches, optimizer, scheduler, cfg,
                                    epoch=1, rng=np.random.default_rng(2))
                self.assertEqual(set(optimizer.task_states), {"task:" + name for name in FIVE_TASKS})
                self.assertFalse(torch.equal(before, shared))
                self.assertTrue(torch.isfinite(shared).all())
                for state in optimizer.task_states.values():
                    self.assertTrue(torch.isfinite(state[shared]["exp_avg"]).all())
                self.assertTrue((Path(tmp) / "learning_rate.jsonl").is_file())
