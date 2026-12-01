# Noema on out-of-distribution images

## Supplementary Table 7 · five tasks

Prepare the LAION-fMRI data and run the following in the experiment environment. The command evaluates the Table 1 checkpoint on both blocks of the table. It reports each task’s mean and sample standard deviation over the five participants, checks them against the paper, and saves `outputs/ood-table/scores.json`. [Prepare LAION-fMRI](data.md) · [Expected values and image-set fingerprints](../reference/analyses/ood_table.json)

```bash
bash scripts/reproduce_ood_table.sh
```

The upper block uses 371 OOD images, with 300-way retrieval. The lower block uses the 240 natural-image TEST stimuli with four repeats, with retrieval against the full 240-image gallery. In each block, the caption score uses that block’s human references. The three brain tasks report raw and NC-normalized signed R² in the participant score file. To compare the included run without a GPU or data, use the following.

```bash
python scripts/ood_table.py compare reproductions/ood/five_tasks.json
```

## Figure 4 · conditional predictions outside V1

How much does the matching image add when Noema already knows a participant's measured V1 response? Use the `laion-table1` checkpoint on the 371 official OOD images. Each of the five participants contributes the same stimuli. The images were excluded from gradient training and checkpoint selection and were exposed to label-free preprocessing.

Prepare LAION-fMRI as for Table 1. From the experiment environment, run the following on one GPU. It generates the three Noema predictions for each of the five participants, computes the 2,000 paired image-bootstrap draws on CPU, and checks the results against the paper. The supplied configuration uses bf16 inference and batches of 64. [Data preparation](data.md)

```bash
bash scripts/reproduce_ood_figure.sh
```

The command writes `outputs/ood-figure/scores.json` and `outputs/ood-figure/conditional.pdf`. To run it again, pass a new output directory. To check the included rerun without downloading data or installing model dependencies, use Python 3.11.

```bash
python scripts/analyses/ood_panel.py compare reproductions/ood/conditional.json
```

### Read the measured results

The following command uses Python's standard library to print pooled estimates and all nine category gains, with raw and NC-normalized signed R² and paired 95% intervals. It checks each category's group point estimate against the five participant scores. The optional figure uses Matplotlib. [OOD measurements](../reference/analyses/ood_categories.json)

```bash
python scripts/analyses/ood_panel.py reference
python scripts/analyses/ood_panel.py reference --plot outputs/ood-reference.pdf
```

| Source supplied to Noema | Decoder query | Pooled raw signed R² | Pooled NC signed R² |
| --- | --- | ---: | ---: |
| Image only | Decode every modeled fMRI token, score the V1 complement | 0.2348 | 0.6196 |
| V1 only | Decode every fMRI token outside V1 | 0.3207 | 0.9209 |
| Image + V1 | Decode the same tokens outside V1 | 0.4221 | 1.1994 |

The pooled gain from adding the image is 0.1014 raw signed R² (95% interval 0.0918–0.1100). All nine raw category gains have positive point estimates. The interval for Gabor patches includes zero. The Gabor and natural-illusion categories have only 10 and 8 images.

### Run the three checkpoint queries and score them

To run inference and scoring on separate machines, use the individual commands below. The five local prediction files contain measured responses and stimulus identifiers. Keep them in your private workspace. [Data preparation](data.md) · [Checkpoints](../README.md)

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
umask 077
for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
    python scripts/analyses/ood_panel.py forward --subject "$subject" \
        --output "outputs/ood-predictions/${subject}.npz" || exit 1
done
python scripts/analyses/ood_panel.py score --predictions outputs/ood-predictions \
    --output outputs/ood-scores.json --plot outputs/ood-rerun.pdf
python scripts/analyses/ood_panel.py compare outputs/ood-scores.json
```

The forward pass checks disjoint TRAIN, TEST and OOD image membership. It averages all surviving repeats before inference and verifies the target responses, noise ceilings and held-out voxel order against the original study. One sub-03 image has three repeats. All other participant–image pairs have four. The paper used CUDA bfloat16 and batches of 64. Use `--batch-size` to reduce memory usage or `--device cpu` for float32 inference. [Checkpoint and input fingerprints](../reference/analyses/ood_bindings.json)

The scorer computes signed squared Pearson correlation across images for each held-out voxel. The NC companion divides by that voxel's ceiling floored at 0.01. The group mean gives participants equal weight. Scoring all 371 images together gives the pooled estimate. Each category is scored independently on its own images.

Each interval uses 2,000 image bootstrap draws paired across conditions and participants. The pooled images use a dedicated NumPy seed-0 stream. Category draws share another seed-0 stream in the displayed category order, with lexicographically sorted images inside each category. The scorer verifies the draw indices, computes the gain within each draw and takes the 2.5th and 97.5th percentiles. The intervals condition on the five participants.

`ood-scores.json` contains every group and participant estimate and interval, plus the largest difference from the stored group points and interval endpoints. The reference command uses the archived measurements. The forward and score commands regenerate the measurements from prepared data and the checkpoint.

Fresh inference from the Hub checkpoint and rebuilt LAION-fMRI features reproduced all 15 original prediction matrices exactly. The largest difference across 996 group and individual values in the figure source, including confidence interval endpoints, was 5.6 × 10⁻¹⁶. The standalone comparison checks the 186 group values and 270 participant category points included in the release reference at an absolute tolerance of 10⁻⁸. [Fresh scores and intervals](../reproductions/ood/conditional.json) · [Original run fingerprints](../reference/provenance.json)
