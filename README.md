<div align="center">

# Noema

**Toward a Digital Visual Brain with One Promptable Model**

[![arXiv](https://img.shields.io/badge/arXiv-2612.01183-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.01183)
[![Project page](https://img.shields.io/badge/Noema-project%20page-2ea44f)](https://ppwangyc.github.io/projects/noema/)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-model-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/PPWangyc/Noema)
[![Hugging Face dataset](https://img.shields.io/badge/Hugging%20Face-dataset-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/PPWangyc/Noema-data)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

Noema uses a shared Transformer encoder and decoder to answer five questions about visual cortex. It can predict brain activity from an image, retrieve an image or generate a caption from brain activity, and predict activity in held-out voxels given a measured region, with or without the image. [How the model works](docs/model.md)

<p align="center">
  <img src="docs/images/noema_overview.webp" width="95%" alt="Noema overview: one model predicts fMRI responses from an image, retrieves images and generates captions from fMRI, and completes unobserved voxels from measured V1">
</p>
<p align="center">
  <em>Encoding, decoding and completion with a single model. The same weights predict the fMRI
  response to an image, retrieve the image or write a caption from fMRI, and complete unobserved
  voxels from measured V1, with or without the image.</em>
</p>

## News

* **[2026/12]** The Noema preprint is on [arXiv](https://arxiv.org/abs/2612.01183). The code, the
  [checkpoints](https://huggingface.co/PPWangyc/Noema) and the
  [data](https://huggingface.co/datasets/PPWangyc/Noema-data) are released, with a
  [project page](https://ppwangyc.github.io/projects/noema/) that runs the model in your browser.

## Contents

* [Which checkpoint should I use?](#which-checkpoint-should-i-use)
* [First prediction on CPU](#first-prediction-on-cpu)
* [Reproduce the experiments](#reproduce-the-experiments)
* [Documentation](#documentation)
* [Citation](#citation)
* [Acknowledgements](#acknowledgements)
* [License](#license)

## Which checkpoint should I use?

All five tasks in a row use the same weights for that dataset. Tables 2 and 3 reuse one full Noema training run per dataset as the reference for both sets of ablations. The `vif/` directory in the data release contains LAION-fMRI.

| Dataset | Participants | Table 1 | Tables 2 and 3, full Noema row |
| --- | --- | --- | --- |
| LAION-fMRI (`laion`) | sub-01, sub-03, sub-05, sub-06, sub-07 | `laion-table1` (also used for OOD) | `laion-tables23` |
| Natural Scenes Dataset (`nsd`) | subj01, subj02, subj05, subj07 | `nsd-table1` | `nsd-tables23` |

## First prediction on CPU

Run the following with Python 3.11.

```bash
git clone https://github.com/PPWangyc/Noema.git
cd Noema
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python scripts/checkpoint.py laion --download
OMP_NUM_THREADS=2 python examples/predict_region.py --dataset laion
```

The example uses a fixed synthetic input. It predicts the same 14,692 held-out voxels twice for sub-01, first from the image alone and then with the participant’s 587 V1 measurements added. To try NSD, use `nsd` in both commands. Each download checks the released file’s SHA-256. [Use your own inputs](docs/model.md#work-with-your-own-prepared-example) · [Checkpoint manifest](checkpoints.json)

## Reproduce the experiments

To check the natural-image tables without downloading data, compare the included checkpoint reruns with the paper. These commands use only Python and show the paper value and the rerun value for each mean and standard deviation.

```bash
python scripts/paper_scores.py compare-table1 reproductions/table1/nsd.json reproductions/table1/laion.json
python scripts/paper_scores.py compare-tables23 reproductions/tables23/nsd.json reproductions/tables23/laion.json
```

For a new evaluation or training run, create the full environment on a Linux GPU machine.

```bash
conda env create -f environment.yml
conda activate noema
python -m pip install --no-deps -e .
```

1. **Prepare the inputs.** Download the LAION-fMRI responses and captions from the Hub dataset, or build NSD from the pinned MindEye2 release and official NSD files. Use the supplied DINOv3-S extraction configuration; numerical differences across environments can affect exact reproduction. [Prepare the data](docs/data.md)
2. **Reproduce the natural-image tables.** Choose your dataset and the paper row. Each command loads the matching checkpoint, runs all five tasks and compares their means and sample standard deviations with the printed values. One run per dataset covers the full Noema row in both Tables 2 and 3. [Data, outputs and exact comparison](docs/evaluation.md)

   ```bash
   bash scripts/reproduce_table1.sh nsd
   bash scripts/reproduce_table1.sh laion
   bash scripts/reproduce_tables.sh 23 nsd
   bash scripts/reproduce_tables.sh 23 laion
   ```
3. **Reproduce the OOD results.** The supplementary five-task table compares 371 OOD images with a 240-image repeat-matched TEST reference. Figure 4 uses the same LAION-fMRI checkpoint to measure what the image adds to a measured V1 response across nine OOD categories. [OOD methods and expected outputs](docs/analyses.md)

   ```bash
   bash scripts/reproduce_ood_table.sh
   bash scripts/reproduce_ood_figure.sh
   ```
4. **Train from scratch.** With the prepared inputs, run `python src/fourm.py --config configs/laion.yaml` or `python src/fourm.py --config configs/nsd.yaml`. Each recipe trains all five tasks on single trials. Natural-image TEST scores average repeats at input and were used during development. [Training budgets and checkpoint selection](docs/training.md)

## Documentation

* [How the model works](docs/model.md)
* [Prepare the data](docs/data.md)
* [Training budgets and checkpoint selection](docs/training.md)
* [Evaluation and exact comparison](docs/evaluation.md)
* [OOD experiments](docs/analyses.md)
* [Verification record](docs/verification.md): the release checks and their scope

## Citation

If you find Noema useful in your research, please cite:

```bibtex
@article{wang2026noema,
  title   = {Noema: Toward a Digital Visual Brain with One Promptable Model},
  author  = {Wang, Yanchen and Xu, Yunlong and Wilson, Josh and Zhang, Ruohan and
             Hsu, Joy and Adeli, Ehsan},
  journal = {arXiv preprint arXiv:2612.01183},
  year    = {2026}
}
```

## Acknowledgements

Noema is trained and evaluated on [LAION-fMRI](https://laion-fmri.hebartlab.com/), acquired and
released by the ViCCo Group / Hebart Lab, and on the
[Natural Scenes Dataset](https://naturalscenesdataset.org/), prepared from the
[MindEye2](https://github.com/MedARC-AI/MindEyeV2) release. Image inputs are frozen
[DINOv3](https://github.com/facebookresearch/dinov3) features. We thank the authors of these
projects for releasing their data and code. Please cite the datasets and follow their terms when
you use them.

Stimulus images are not part of this repository or of the Hub releases. Obtain them from the
providers under their agreements. The photographs on the project page are
[THINGSplus](https://doi.org/10.3758/s13428-023-02110-8) object images, which their authors
released as public-domain examples, taken from the LAION-fMRI shared test set.

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets keep their
own terms: the LAION-fMRI brain data and annotations are CC0 1.0, its stimulus images fall under
the provider's terms of use, and NSD falls under the NSD Data Access Agreement.
[Data sources and terms](docs/data.md)
