# What was verified

## Table 1 from the released checkpoints

We rebuilt the DINOv3 image features from the authorized source images and ran each dataset’s released checkpoint in bf16. All ten task means and ten sample standard deviations matched the Noema row at the precision printed in Table 1. All 72 participant measurements matched the archived scores at full precision. A separate inference run on the original paper features produced identical score files. [NSD scores](../reproductions/table1/nsd.json) · [LAION-fMRI scores](../reproductions/table1/laion.json)

```bash
python scripts/paper_scores.py compare-table1 \
  reproductions/table1/nsd.json reproductions/table1/laion.json
```

To generate your own score files, use the checkpoint-to-table commands. [Evaluation instructions](evaluation.md)

### Rebuilding the input features

For LAION-fMRI, the release extractor reproduced every DINOv3 patch and CLS token across 25,052 authorized stimulus images. Running the evaluation with these newly extracted features and the Hub fMRI dataset reproduced the same 40 participant scores.

For NSD, DINOv3-S in bf16 with batches of 64 reproduced every patch and CLS token across all 70,566 MindEye2 images. The rebuilt COCO caption tokens and valid-reference masks also matched for every image. Fresh inference using those inputs reproduced all 32 scores for the four participants.

A separate numerical setup for the full NSD feature-extraction and inference workflow gave slightly different results. All five Table 1 means and four of the five sample SDs matched. The 300-way retrieval SD was 2.2427 percentage points (printed 2.2) versus the paper's 2.2870 (printed 2.3).

## Full Noema rows in Tables 2 and 3

Fresh inference from the two released ablation-reference checkpoints matched all 72 participant metrics in the original evaluations exactly. Each table prints the same 20 numbers for full Noema across NSD and LAION-fMRI. All ten means and ten sample SDs matched. The inference command checks the weight file’s SHA-256 to distinguish the released checkpoints. [Rerun on NSD](../reproductions/tables23/nsd.json) · [Rerun on LAION-fMRI](../reproductions/tables23/laion.json) · [Run Tables 2 and 3](evaluation.md#reproduce-the-full-noema-row-in-tables-2-and-3)

## OOD conditional queries in Figure 4

Fresh inference with the Table 1 LAION-fMRI checkpoint reproduced all 15 prediction matrices across five participants and three input conditions. All 90,388,956 predicted values matched the archived matrices. We then recomputed the nine category gains, their paired 95% bootstrap intervals, and the pooled image-only, V1-only and joint scores. The largest difference from the figure source across the checked scores and interval endpoints was below 6 × 10⁻¹⁶. The single-command workflow also produced the same score file on a separate run. [Rerun scores](../reproductions/ood/conditional.json) · [Run Figure 4](analyses.md)

## OOD five-task scores in supplementary Table 7

The same LAION-fMRI checkpoint ran all five tasks on 371 OOD images and separately on 240 natural-image TEST stimuli with four repeats. All 20 printed means and sample SDs matched. The 80 participant metrics, including NC scores, differed from the archive by at most 4.1 × 10⁻⁸. All 3,055 generated captions matched exactly. [Rerun scores](../reproductions/ood/five_tasks.json) · [Run the OOD table](analyses.md)

## Other checks

| Component | Check |
| --- | --- |
| Checkpoints | Downloaded both Table 1 weights and both Tables 2 and 3 weights from the private model repository into empty checkpoint directories. Verified all four SHA-256 hashes, voxel layouts and CPU image-only and image-plus-V1 forward passes. [Checkpoint manifest](../checkpoints.json) |
| Prepared data | Compared all 159,280 serialized LAION-fMRI trial responses with the acquisition arrays, matched the five voxel layouts to the checkpoint, and checked both datasets' image IDs and cache alignment. The training loader reproduced a sub-01 single trial and the TEST loader reproduced a repeat mean from the original betas and features. [Data guide and pinned download](data.md) |
| Training recipe | Matched all 120 archived five-task checkpoint-selection scores and their tie-breakers. Verified image splits, trial counts and voxel layouts for all nine participants. On reduced-size CPU inputs, both recipes ran optimizer updates for all five tasks and changed the shared model weights. [Training and selection](training.md) |

The Table 1 runs used the released weights and single-trial training protocol’s development-exposed TEST splits. A full training run from random initialization was outside this verification pass.

Run the local regression suite from the installed checkout. Installing both checkpoints enables the CPU prediction tests.

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests
```
