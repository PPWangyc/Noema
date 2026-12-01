# Train and evaluate the two joint models

Each dataset has its own participants, optimizer schedule, and checkpoint. Use one GPU per run. The data loader holds the image features and participant responses in host memory. Prepare the environment and the dataset you plan to use first. [Data preparation](data.md)

## Train from scratch

Run from the repository root in a GPU compute allocation. Each command creates a fresh output directory.

```bash
python src/fourm.py --config configs/laion.yaml
python src/fourm.py --config configs/nsd.yaml
```

| Dataset | Participants and TEST set | Training budget | Configuration |
| --- | --- | --- | --- |
| LAION-fMRI (ViF) | sub-01, 03, 05, 06 and 07. Each saw 1,121 shared TEST images. | 300 epochs × 1,470 optimizer updates = 441,000 | [LAION-fMRI](../configs/laion.yaml) |
| NSD | subj01, 02, 05 and 07. Each saw 9,000 TRAIN and 1,000 shared TEST images. | 600 epochs × 1,684 optimizer updates = 1,010,400 | [NSD](../configs/nsd.yaml) |

Use `--output-dir outputs/nsd/repeat01` to repeat an experiment. A change in GPU, numerical kernels or library version can change the selected epoch. The released configs preserve the original subject order, task weights, training schedule and selection frequency. [LAION config](../configs/laion.yaml) · [NSD config](../configs/nsd.yaml)

## How the checkpoint was chosen

The joint model trains on individual trials. At each development check, the evaluator averages the repeated brain responses for each TEST image **before** model inference. TRAIN and TEST images are disjoint. TEST was development-exposed.

The development selector computes five scores at one checkpoint. Image encoding, held-out region prediction and image-conditioned region prediction use noise-ceiling-normalized signed R². Image retrieval uses full-gallery Top-1, and caption generation uses the native CIDEr-D score. For each task, the selector averages participants with equal weight and divides by the corresponding frozen reference score. It selects the epoch with the highest minimum across these five ratios and breaks exact ties with their mean. ViF evaluates this selector every five epochs, and NSD every ten.

The five denominators for each dataset come from the original matched single-trial ridge report. They are included in the release, so training starts directly from the prepared dataset. Each YAML pins the SHA-256 of its reference. At startup the trainer verifies the data configuration, subject order, TRAIN and TEST image-ID digests, number of single-trial TRAIN rows and each participant's ordered ROI and voxel-token layout. It also checks the complete selector definition saved in the source checkpoint. The reference records a portable baseline identifier and the original report checksum for provenance. [ViF reference](../configs/selection/laion.json) · [NSD reference](../configs/selection/nsd.json) · [Matching checks](../src/fmri_enc/training/exploratory_protocol.py)

## Score the trained checkpoint

Use a joint checkpoint from your training output directory as the input to the native evaluator. The evaluation guide provides both commands and explains how to calculate the paper's 300-way retrieval and human-reference caption metrics. [Evaluate both checkpoints](evaluation.md)

## Implementation and provenance

| Component | Implementation |
| --- | --- |
| Align stimulus IDs, frozen tokens, captions and trial responses | [Data assembly](../src/fmri_enc/data/assemble.py) |
| Preserve single trials for training and average repeats for evaluation | [Datasets](../src/fmri_enc/datasets/fourm.py) |
| Shared Transformer, participant-specific voxel projections and five task masks | [Model](../src/fmri_enc/models/fourm_brain.py) |
| Five-task batch schedule, training, evaluation and checkpoint selection | [Trainer](../src/fmri_enc/training/fourm_trainer.py) |
| Per-task AdamW state on the shared model parameters | [Optimizer](../src/fmri_enc/training/optim.py) |

The release uses the model and optimizer from the frozen training snapshots for `laion-table1` and `nsd-table1`. The two snapshots used the same joint trainer and model. The NSD snapshot added its loader and split. The release uses portable output paths and replaces the large training-time report with its frozen selection constants.

The lightweight tests run the native training loop on small CPU tensors with each recipe, check both selectors and reject changed trial splits or voxel order. [Verification tests](../tests/test_selection_reference.py)
