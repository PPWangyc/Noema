# Evaluate Noema on five tasks

Within each experiment, all five tasks and all participants in a dataset use one complete checkpoint. Training used individual fMRI trials. At TEST, the evaluator averages all available repeats of each image before one forward pass. These natural-image TEST sets informed development and checkpoint selection.

| Dataset | Participants | TEST images | Checkpoint | Optimizer updates |
| --- | --- | ---: | --- | ---: |
| ViF (LAION-fMRI) | sub-01, 03, 05, 06, 07 | 1,121 | `laion-table1` | 441,000 |
| NSD | subj01, 02, 05, 07 | 1,000 | `nsd-table1` | 993,560 |

## Reproduce the Noema row of Table 1

Use the full experiment environment and prepare one dataset. Use the supplied DINOv3 feature-extraction configuration. NSD preparation downloads the BrainHub caption references. LAION-fMRI preparation installs the human captions. If the GPU machine is offline, run `python scripts/checkpoint.py nsd --download` or `python scripts/checkpoint.py laion --download` on a connected machine first. The two models are available to users with access to the private repositories. [Setup](../README.md) · [Prepare the inputs](data.md) · [Verified runs](verification.md)

```bash
bash scripts/reproduce_table1.sh nsd
bash scripts/reproduce_table1.sh laion
```

Each command checks the checkpoint and prepared inputs, runs inference, writes fresh participant measurements to `outputs/table1/<dataset>/scores.json`, and compares all five means and five sample SDs with the paper. Supply a new directory as the second argument to repeat a run. You can also compare two existing score files directly.

```bash
python scripts/paper_scores.py compare-table1 \
  outputs/table1/nsd/scores.json outputs/table1/laion/scores.json
```

The check uses the precision printed in Table 1 and returns a nonzero exit code on a difference. The participant-by-participant check below uses a tighter absolute tolerance. [Table 1 reference](../reference/table1_noema.json)

If a cluster worker reports `AF_UNIX path too long`, set `export TMPDIR=/tmp` on the compute node and rerun with a fresh output directory. PyTorch uses this path for worker sockets.

## Reproduce the full Noema row in Tables 2 and 3

Both ablation tables use the same independently trained full model as their reference. Use `nsd-tables23` for NSD and `laion-tables23` for LAION-fMRI. Inputs and scoring follow Table 1. The commands select the matching weights from the private model repository, run inference and compare all five means and five sample SDs per dataset. [Checkpoint manifest](../checkpoints.json)

```bash
bash scripts/reproduce_tables.sh 23 nsd
bash scripts/reproduce_tables.sh 23 laion
```

The new scores are written to `outputs/tables23/<dataset>/scores.json`. To inspect both verified reruns with Python alone, run the following.

```bash
python scripts/paper_scores.py compare-tables23 reproductions/tables23/nsd.json reproductions/tables23/laion.json
```

## View the stored Table 1 measurements

Run this from the checkout with Python 3.11. It reads the nine stored participant rows and prints a separate mean and sample standard deviation for each dataset. Each brain task has both raw and noise-ceiling-normalized (NC) signed R². [Participant scores](../reference/participants.csv) · [Original run fingerprints](../reference/provenance.json)

```bash
python scripts/paper_scores.py reference
```

## Generate predictions from the checkpoints

Follow the README to install the environment and download both checkpoints. Prepare the dataset you plan to evaluate. Run its command from the checkout on a GPU compute node, using a fresh output directory. The evaluator writes a five-task JSON report and each participant's generated captions and ordered image-similarity matrix. [Setup and checkpoints](../README.md) · [Data preparation](data.md)

```bash
python src/test_fourm.py --config configs/laion.yaml \
  --ckpt "$(python -c 'import json; print(json.load(open("checkpoints.json"))["laion-fmri"]["path"])')" --output_dir outputs/evaluate/vif \
  --require_five_tasks --paper-artifacts

python src/test_fourm.py --config configs/nsd.yaml \
  --ckpt "$(python -c 'import json; print(json.load(open("checkpoints.json"))["nsd"]["path"])')" --output_dir outputs/evaluate/nsd \
  --require_five_tasks --paper-artifacts
```

## Score the predictions

ViF uses the raw human reference captions in the prepared data. Both the provider CSV and the human-only Hub copy contain identical human references. NSD uses BrainHub's 982-image reference set for captioning. If you already prepared NSD before the references were included, use the download command below. The project environment includes Java, the Stanford PTB tokenizer and the COCO CIDEr-D implementation. [BrainHub reference revision](https://github.com/weihaox/BrainHub/blob/4838666f1a04d0521c2184fa50b5b77e7e7ac5ee/data/caption/fmri_cococap.json)

```bash
mkdir -p data/references
curl --fail --location \
  https://raw.githubusercontent.com/weihaox/BrainHub/4838666f1a04d0521c2184fa50b5b77e7e7ac5ee/data/caption/fmri_cococap.json \
  -o data/references/fmri_cococap.json

python scripts/paper_scores.py score --dataset vif --evaluation outputs/evaluate/vif \
  --references data/stimuli/task-images_desc-captions.csv --output outputs/evaluate/vif/scores.json

python scripts/paper_scores.py score --dataset nsd --evaluation outputs/evaluate/nsd \
  --references data/references/fmri_cococap.json --output outputs/evaluate/nsd/scores.json
```

The scorer checks the split, ordered TEST IDs, shared checkpoint and caption reference digest. Add `--check-reference` to compare every participant value with the original checkpoint evaluation at an absolute tolerance of 1e-5. Different inference hardware or numerical precision can change the predictions. The released scorer reproduces all 72 participant metrics from the original saved evaluator outputs.

| Task | How the paper scores each participant |
| --- | --- |
| Image → brain (`enc_image`) | Correlate predicted and measured responses across TEST images for each modeled voxel. Average sign(r) × r² over voxels. For the NC companion, divide each voxel score by its noise ceiling floored at 0.01 before averaging. |
| Brain → image (`dec_image`) | Use the cosine similarities between predicted and measured DINOv3 features. Sample 300 unique images without replacement for both queries and gallery, 30 times with NumPy seed 0. Report mean forward Top-1 in percent, sharing credit equally among exact ties. |
| Brain → caption (`dec_caption`) | Generate one caption per TEST image, PTB-tokenize the text and human references, then report CIDEr-D ×100. ViF scores all 1,121 images. NSD matches the BrainHub entries to 982 of the 1,000 images by reference-caption overlap and verifies their order. |
| Region → brain (`xreg`) | Give the model one source ROI at a time. Score signed R² across images in every voxel outside that source, then average equally across source ROIs. Report raw and NC-normalized scores. |
| Region + image → brain (`xreg_image`) | Supply the same source ROI together with DINOv3 image patches. Use the same held-out voxels and aggregation as the region-only query. |

ViF's supplied noise ceiling and the evaluation repeat mean use different repeat counts, so NC-normalized scores can exceed one. Each participant receives equal weight within a dataset. The dedicated ViF OOD analysis uses additional images and a fixed V1 source. [ViF OOD protocol](analyses.md)
