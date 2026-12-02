# Noema

**Toward a Digital Visual Brain with One Promptable Model**

Noema uses a shared Transformer encoder and decoder to answer five questions about visual cortex. It can predict brain activity from an image, retrieve an image or generate a caption from brain activity, and predict activity in held-out voxels given a measured region, with or without the image. [How the model works](docs/model.md)

[Paper on arXiv](https://arxiv.org/abs/2612.01183) · [Project page](https://ppwangyc.github.io/projects/noema/) · [Model checkpoints on Hugging Face](https://huggingface.co/PPWangyc/Noema) · [Dataset on Hugging Face](https://huggingface.co/datasets/PPWangyc/Noema-data) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [OOD experiments](docs/analyses.md)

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

For the release checks and their scope, see the [verification record](docs/verification.md).
