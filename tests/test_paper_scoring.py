"""Paper scoring contracts for image retrieval and paired OOD image draws."""

from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "analyses"))
from ood_draws import DrawRegistry, bootstrap_scores, direct_signed_r2
from ood_report import compare_report
from paper_scores import CHECKPOINTS, reference_rows, score_retrieval


class PaperScoringTest(unittest.TestCase):
    def test_ood_report_detects_a_changed_participant_and_a_changed_ci(self):
        root = SCRIPTS.parent
        paper = json.loads((root / "reference/analyses/ood_categories.json").read_text())
        report = json.loads((root / "reproductions/ood/conditional.json").read_text())
        category = paper["categories"][0]
        subjects = list(category["participants"])
        checkpoint = json.loads((root / "reference/analyses/ood_bindings.json").read_text())["checkpoint"]
        compare_report(report, paper, subjects, checkpoint)
        row = report["scopes"][category["key"]]
        row["participants"][subjects[0]]["raw"]["gain"]["point"] += .01
        with self.assertRaisesRegex(ValueError, subjects[0]):
            compare_report(report, paper, subjects, checkpoint)
        row["participants"][subjects[0]]["raw"]["gain"]["point"] = category["participants"][subjects[0]]["raw"]["gain"]
        row["metrics"]["raw"]["gain"]["ci95"][0] += .01
        with self.assertRaisesRegex(ValueError, "ci95"):
            compare_report(report, paper, subjects, checkpoint)

    def score_document(self, dataset):
        rows = [{k: v if k in ("subject", "dataset") else float(v) for k, v in row.items()}
                for row in reference_rows(dataset)]
        epoch, weights, _ = CHECKPOINTS[dataset]
        return {"dataset": dataset, "checkpoint": {"epoch": epoch, "weights": weights}, "participants": rows}

    def compare_documents(self, *documents, command="compare-table1"):
        with TemporaryDirectory() as directory:
            paths = []
            for i, document in enumerate(documents):
                path = Path(directory) / f"scores-{i}.json"
                path.write_text(json.dumps(document))
                paths.append(path)
            return subprocess.run([sys.executable, str(SCRIPTS / "paper_scores.py"), command, *paths],
                                  capture_output=True, text=True)

    def test_both_paper_rows_match_at_independent_printed_precision(self):
        nsd, vif = self.score_document("nsd"), self.score_document("vif")
        # A change can exceed the strict per-participant tolerance and still round to Table 1.
        vif["participants"][0]["enc_image_raw"] -= .0001
        result = self.compare_documents(nsd, vif)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("20/20 means and sample SDs match", result.stdout)
        self.assertIn("| dec_image | 98.0 | 98.0 | yes | 2.3 | 2.3 | yes |", result.stdout)

    def test_table_mismatches_report_each_statistic_and_all_tasks(self):
        nsd = self.score_document("nsd")
        rows = nsd["participants"]
        for row in rows:
            row["enc_image_raw"] += .01
        rows[0]["dec_caption_cider_x100"] += 5
        rows[1]["dec_caption_cider_x100"] -= 5
        result = self.compare_documents(nsd)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("| enc_image | .174 | .184 | NO | .041 | .041 | yes |", result.stdout)
        self.assertRegex(result.stdout, r"\| dec_caption \| 58\.9 \| 58\.9 \| yes \| 2\.6 \| [\d.]+ \| NO \|")
        self.assertIn("| xreg_image |", result.stdout)
        self.assertIn("8/10 means and sample SDs match", result.stdout)

    def test_table_comparison_requires_selected_checkpoint_and_complete_cohort(self):
        nsd = self.score_document("nsd")
        repeated = self.compare_documents(nsd, nsd)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn("appears twice", repeated.stderr)
        nsd["checkpoint"]["weights"] = "ema"
        result = self.compare_documents(nsd)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checkpoint differs from release nsd-table1", result.stderr)
        nsd["checkpoint"]["weights"] = "raw"
        nsd["participants"][0] = nsd["participants"][1]
        result = self.compare_documents(nsd)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("participant set", result.stderr)

    def test_ablation_tables_require_the_matching_full_model_replicate(self):
        # LAION has two different epoch-300 EMA snapshots: identify the actual weights.
        main = self.score_document("vif")
        manifest = json.loads((SCRIPTS.parent / "checkpoints.json").read_text())["laion-fmri"]
        for digest in (None, manifest["source_sha256"]):
            if digest:
                main["checkpoint"]["sha256"] = digest
            result = self.compare_documents(main, command="compare-tables23")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 differs", result.stderr)
        main["checkpoint"]["sha256"] = manifest["tables23"]["source_sha256"]
        result = self.compare_documents(main)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 differs", result.stderr)

    def test_300_way_retrieval_preserves_exact_ties_and_image_order(self):
        ids = [str(i) for i in range(302)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.npz"
            for similarity, expected in ((np.eye(302), 100.), (np.ones((302, 302)), 100 / 300)):
                np.savez(path, image_ids=ids, query="fmri_decoded", gallery="raw_dinov3_flat",
                         similarity=similarity)
                self.assertAlmostEqual(score_retrieval(path, ids), expected)
            with self.assertRaisesRegex(ValueError, "image order"):
                score_retrieval(path, ids[::-1])

    def test_paired_voxel_bootstrap_matches_literal_resampling(self):
        rng = np.random.default_rng(23)
        ids = [str(i) for i in range(12)]
        target = rng.normal(size=(len(ids), 6))
        pred = rng.normal(size=target.shape)
        nc = np.array([0., .3, .6, .4, .7, .8])
        pred[:, 1] = 10.
        target[:, 2] = 0.
        pred[:-1, 3] = 5.  # Some draws omit the only image that changes this voxel.
        registry = DrawRegistry.sample(ids, rng, draws=80)
        expected = []
        for sampled in [np.arange(len(ids)), *registry.indices]:
            per_voxel = direct_signed_r2(target[sampled], pred[sampled])
            expected.append([np.nanmean(per_voxel), np.nanmean(per_voxel / np.maximum(nc, .01))])
        for block in (2, 16):
            actual = bootstrap_scores(target, pred, nc, registry, voxel_chunk=block)
            np.testing.assert_allclose(actual, np.array(expected).T, atol=1e-10, rtol=0)
