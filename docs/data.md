# Prepare the two datasets

Run the commands from the Noema repository root with the project environment activated. Use a transfer host for source downloads and a GPU compute allocation for feature extraction. The steps write to `data/` and `outputs/` under the checkout. The source files and model weights are large. To keep downloaded model assets in the checkout, set the following variables in each shell.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PWD/data/huggingface/hub-cache"
export XDG_CONFIG_HOME="$PWD/data/local-config"
umask 077
```

## Shared models

Use an account with access to Meta's DINOv3-S. Run `hf auth login` under the same `HF_HOME` before downloading the models. The script fetches the pinned DINOv3-S backbone plus the MPNet tokenizer and sentence encoder. Noema's caption head uses the tokenizer's vocabulary and special tokens. [DINOv3-S model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) · [MPNet model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)

```bash
bash scripts/prepare_sources.sh models
```

## ViF (LAION-fMRI) prepared dataset

The private Noema dataset provides the five cleaned single-trial response matrices with the exact voxel ordering, noise ceilings, ROI masks, token layout, trial-to-image mapping and TRAIN/TEST/OOD assignments. It also contains the complete public human-caption text and the model's cached caption tokens. Download it into the checkout, then verify the files and install the two caption files at their configured paths. [Noema-data](https://huggingface.co/datasets/PPWangyc/Noema-data) · [Dataset card and file schema](dataset_card.md)

```bash
hf download PPWangyc/Noema-data --repo-type dataset \
  --revision f69a3967e620c005b27e7f390d700de69a53bbf9 --local-dir data/noema
python scripts/prepare_data.py vif install
```

Each participant can be read independently using NumPy. The full installation checks SHA-256 for every response matrix and metadata file. The training and evaluation loaders find the prepared arrays under `data/noema/vif/`. With the shared models already staged, request the original stimulus images from the provider and compute the DINOv3 patch features locally. These commands use the public trial IDs in the snapshot to select the exact image set.

```bash
laion-fmri config --data-dir "$PWD/data"
laion-fmri request-access
laion-fmri download-stimuli
python scripts/prepare_data.py vif features
python scripts/prepare_data.py vif check
```

This route supplies the human captions at `data/stimuli/task-images_desc-captions.csv` for paper scoring and needs no ViF NIfTI downloads. The upstream CC0 release covers brain derivatives and public annotations. The original images and the accompanying gated stimulus metadata have their own access terms. [ViF data access](https://laion-fmri.hebartlab.com/data_access.html) · [Stimulus terms](https://laion-fmri.hebartlab.com/terms)

## Rebuild ViF from the acquisition release

1. Stage the GLMsingle derivatives, ROI masks, per-session trial tables, whole-subject noise ceilings, and public human captions. Use the LAION-fMRI package revision from the project environment (`cfd41f7c7a48d254ce9d59241d878f0f8462b15f`). Its CLI may ask you to acknowledge the CC0 data license.
2. Request access to the raw stimulus images through the provider. Once approved, download them directly. Use the same data directory and local config for both commands. [Data access](https://laion-fmri.hebartlab.com/data_access.html) · [Stimulus agreement](https://laion-fmri.hebartlab.com/terms)
3. Build the caption and feature caches, then run the read-only check.

```bash
bash scripts/prepare_sources.sh vif
laion-fmri request-access
laion-fmri download-stimuli

python scripts/prepare_data.py vif captions
python scripts/prepare_data.py vif features
python scripts/prepare_data.py vif check
```

For each participant, the loader reads GLMsingle single-trial betas in session order, applies the R2mean-derived brain mask, z-scores each voxel within its session, and retains `NoiseceilingAllrep` ≥ 0.2. All eligible voxels contribute, including voxels outside the named ROIs. Preserve the resulting voxel order for each participant. All 25,052 images seen across five participants have feature and caption rows. Each participant's TRAIN split has 4,712 unique images and TEST has 1,121 shared images. The other 371 images in the cache belong to the separate OOD set. The pinned upstream split package supplies the exact group memberships.

## NSD

Run the `features` command below with the supplied bf16 configuration and batch size of 64. The verification pass reproduced all 70,566 image feature rows from the paper cache. Exact agreement can depend on numerical kernels; a separate setup reproduced all five printed Table 1 means with a retrieval standard deviation of 2.2 percentage points versus the paper’s 2.3. [Verification record](verification.md)

Read and complete the NSD Data Access Agreement before staging these inputs. Its redistribution restriction covers the dataset and its components. The Hub snapshot supplies the reconstruction recipe and split fingerprints for NSD. [NSD sharing terms](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions)

The script obtains MindEye2 beta files and images at a pinned revision, the trial tables from its WebDataset shards, the official NSD ROI volumes and label tables, and the NSD-to-COCO image mapping. It extracts human captions from the original COCO 2017 train and validation annotations, preserving annotation order for each image ID. The precompute code uses every available reference, including images with more than five captions. The download script verifies SHA-256 hashes of both caption JSON files and the mapping CSV. [NSD access](https://naturalscenesdataset.org/) · [MindEye2 data revision](https://huggingface.co/datasets/pscotti/mindeyev2/tree/26421f100e4c6012a35ecadb272a0ec1d999202d) · [COCO downloads](https://cocodataset.org/#download)

```bash
bash scripts/prepare_sources.sh nsd
python scripts/prepare_data.py nsd captions
python scripts/prepare_data.py nsd features
python scripts/prepare_data.py nsd check
```

| Path below `data/nsd/source/` | Role |
| --- | --- |
| `mindeyev2/betas_all_subjNN_fp32_renorm.hdf5` | Single-trial b3 betas in original nsdgeneral voxel order. MindEye2 applied train-only global z-scoring. |
| `mindeyev2/wds/subjNN/{train,new_test}/` | Trial-to-image mapping and TRAIN/TEST assignment. The global trial index identifies the beta row. |
| `mindeyev2/coco_images_224_float16.hdf5` | The precise 224 × 224 image view used by the feature extractor. |
| `mindeyev2/brain_region_masks.hdf5`, `nsddata/` | Original masks, ROI volumes and color tables. The loader checks C-order nsdgeneral voxel indexing against the published V1–V4 vectors. |
| `coco/` | `nsd_stim_info_merged.csv` and `captions_{train,val}2017.json` for linking COCO references to 0-based NSD image indices. |

The model uses participants 01, 02, 05 and 07, each with 9,000 TRAIN and 1,000 shared TEST images. The historical feature and caption caches span 70,566 images seen by any of the eight original NSD participants. Cache construction therefore needs trial tables from all eight. Only the four modeled participants need beta and ROI files.

## What the check verifies

The preflight compares the float16 patch tokens of the first, middle and last image with the paper cache. A different numerical fingerprint is reported before evaluation. The Table 1 command continues and measures the effect on the five reported tasks. [Run the paper comparison](evaluation.md)

The check compares cache image IDs and per-participant split IDs with fingerprints from the paper runs. It checks cache shape, selected feature rows, human-reference coverage, tokenizer special IDs and cross-cache row order. For a source-built ViF installation it also checks the correspondence between every session's beta-volume length and its TSV, including within-run row order. For NSD it checks the packaged beta array dimensions, ROI voxel order, required trial shard paths and split membership from the source mapping. The full NSD loader verifies the WebDataset trial indices at training and evaluation. To inspect another prepared data directory, pass `--data-dir /path/to/data` to either `check` command.

The feature file contains float16 final-layer DINOv3-S spatial tokens (`196 × 384` per image), the CLS token and image IDs. The caption file contains token IDs with shape `(image, reference, 34)`, a valid-reference mask, and the image IDs. A row holds BOS, at most 32 content tokens, EOS, then padding. The two inputs join to single-trial brain data by stimulus ID. Evaluation averages available repeated brain inputs per image before the forward pass. Training uses individual trials.

## Build the Hub snapshot from an authorized local acquisition

Run the builder on a CPU compute machine with a prepared source directory, including the paper's human-caption cache. The output directory must be new. The builder reuses the acquisition-session reader and single-trial cleaning rules, compares every serialized response value with the original, and binds OOD repeat averages and NC arrays to the archived study.

```bash
python scripts/build_dataset.py --data-dir /path/to/prepared/data --output runs/Noema-data-new
```

For the authors' local conversion from already validated legacy brain caches, add `--cached`. This reads local legacy metadata via Python pickle. Use that option only for your own trusted caches. The published dataset and its loader use NumPy, CSV and JSON.
