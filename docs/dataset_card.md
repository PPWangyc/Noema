---
pretty_name: Noema single-trial fMRI data
language:
  - en
license: cc0-1.0
tags:
  - fmri
  - neuroscience
  - vision
  - brain-decoding
configs:
  - config_name: vif_trial_index
    data_files:
      - split: trials
        path: "vif/*/trials.csv"
---

# Noema single-trial fMRI data

This dataset contains the brain responses, voxel layouts, trial indices and human-caption references used to train and evaluate Noema on five known ViF (LAION-fMRI) participants. The four NSD participants can be reconstructed from the original providers using the included recipe. Noema's two checkpoints use separate participant spaces. [Code and reproduction guide](https://github.com/PPWangyc/Noema) · [Model checkpoints](https://huggingface.co/PPWangyc/Noema)

## Inspect one participant

```python
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

snapshot = Path(snapshot_download(
    "PPWangyc/Noema-data", repo_type="dataset",
    allow_patterns=["vif/sub-01/*"],
))
subject = snapshot / "vif/sub-01"
trials = pd.read_csv(subject / "trials.csv")
betas = np.load(subject / "betas.npy", mmap_mode="r", allow_pickle=False)
with np.load(subject / "voxels.npz", allow_pickle=False) as space:
    ceilings = space["noise_ceiling"]
    gather = space["gather_idx"]
print(betas.shape, trials.groupby("split").label.nunique())
assert len(trials) == betas.shape[0] and len(ceilings) == betas.shape[1]
example = trials.query("split == 'train'").iloc[0]
response = betas[example.row]
```

Each participant has 4,712 subject-specific TRAIN images, 1,121 shared TEST images and 371 separately analyzed shared OOD images. The `split` column assigns each trial. The data viewer’s `trials` split contains the searchable trial index. The root manifest gives the exact trial and voxel counts. Training uses single presentations. Evaluation averages available repetitions of a given stimulus before one forward pass. The TEST set was repeatedly used for model development and checkpoint selection. OOD was excluded from gradient training and selection and exposed to label-free preprocessing.

## Files and coordinate system

| File | Contents |
| --- | --- |
| `vif/sub-NN/betas.npy` | Float32 array with one cleaned GLMsingle trial per row and one modeled voxel per column. NumPy memory mapping supports individual-trial reads. |
| `vif/sub-NN/trials.csv` | Participant, zero-based matrix row, original concatenated acquisition-trial index, session, run, within-run beta index, public stimulus ID (`label`) and assigned split. |
| `vif/sub-NN/voxels.npz` | Per-voxel noise ceiling, public ROI group masks, selected voxel mask and checkpoint tokenizer map. The mask is indexed **within the upstream R2mean-derived base-mask vector**. Obtain the original spatial grid from the provider for volume projection. |
| `vif/sub-NN/manifest.json` | Shape, split counts, ROI parcel names, configuration identity and individual file sizes and SHA-256 hashes. |
| `vif/captions.h5` | Human-only MPNet token IDs, valid-reference mask and 25,052 image identifiers. Each reference has BOS, at most 32 content tokens, EOS and padding to length 34. |
| `vif/human_captions.csv` | Original public human-caption text, ordered as in the acquisition release, retaining only stimulus ID, reference index, source type and text. |
| `nsd/reconstruction.json` | Pinned MindEye2 data revision, Noema split counts and image-ID hashes, upstream sources and build commands. |

The ViF betas were z-scored per voxel within each acquisition session using population standard deviation, replacing zero standard deviations with one. Noise ceilings are fractions. The modeled set uses the R2mean-derived mask, released `NoiseceilingAllrep` ≥ 0.2, and removes columns with missing values. Anatomical ROI membership masks may overlap. The checkpoint tokenizer applies a fixed ROI priority, assigns remaining voxels to `other`, and chunks each region into groups of 80. `gather_idx` maps each token slot to a modeled-voxel column and uses −1 for padding. `token_roi` indexes the shared `roi_names` vocabulary. Each real voxel occurs exactly once in `gather_idx`.

## Train or evaluate Noema

Run these commands from a configured Noema checkout. Obtain stimulus access from the provider for the DINO feature step. That step needs an approved local copy of the original stimuli. The private Hub repositories require your authorized Hugging Face account. [Environment and checkpoints](https://github.com/PPWangyc/Noema) · [Data preparation](https://github.com/PPWangyc/Noema/blob/main/docs/data.md) · [ViF stimulus agreement](https://laion-fmri.hebartlab.com/terms)

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PWD/data/huggingface/hub-cache"
export XDG_CONFIG_HOME="$PWD/data/local-config"
umask 077
hf download PPWangyc/Noema-data --repo-type dataset --local-dir data/noema
python scripts/prepare_data.py laion install
bash scripts/prepare_sources.sh models
laion-fmri config --data-dir "$PWD/data"
laion-fmri request-access
laion-fmri download-stimuli
python scripts/prepare_data.py laion features
python scripts/prepare_data.py laion check
```

The official downloadable CC0 data include brain derivatives, annotations and public trial records. This preparation packages that material. The stimulus images and their gated metadata are obtained directly from the provider. The Noema-specific DINOv3 patch features are rebuilt in the user's authorized workspace. [ViF data access and license](https://laion-fmri.hebartlab.com/data_access.html) · [Public stimulus annotations](https://laion-fmri.hebartlab.com/stimulus_derivatives.html)

For NSD, each user completes the NSD Data Access Agreement before downloading components directly from the original providers. The agreement restricts redistribution of the dataset and its components. This distribution provides Noema's reconstruction recipe and split fingerprints. [NSD access agreement](https://www.naturalscenesdataset.org/) · [NSD sharing terms](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions) · [MindEye2 data revision](https://huggingface.co/datasets/pscotti/mindeyev2/tree/26421f100e4c6012a35ecadb272a0ec1d999202d)

Credit the ViCCo Group / Hebart Lab for acquisition, GLMsingle derivatives, ROI masks and public annotations, and cite their dataset as requested by the provider. NSD and MindEye2 are the sources of the separate NSD preparation. These data describe responses from the study participants. They support evaluation within each dataset's known-participant protocol. [ViF project and citation](https://laion-fmri.hebartlab.com/) · [NSD study](https://www.nature.com/articles/s41593-021-00962-x) · [MindEye2](https://github.com/MedARC-AI/MindEyeV2)
