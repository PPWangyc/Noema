# How Noema answers a query

The caller chooses a participant, the observations available to the encoder, and the quantity to predict. The same encoder and decoder serve all five tasks for that dataset. Subject-specific voxel read and write vectors let the shared network work with different voxel counts and anatomical layouts. LAION-fMRI and NSD each have a separately trained model.

| Task | Encoder input | Decoder output |
| --- | --- | --- |
| Image encoding | Frozen image patch features | Activity at each modeled voxel |
| Image retrieval | Measured brain response | Image patch features for gallery search |
| Caption generation | Measured brain response | Caption tokens generated left to right |
| Regional completion | Measured activity in source regions | Activity in the complementary voxels |
| Image-conditioned regional completion | Measured activity in source regions and image patches | Activity in the complementary voxels |

DINOv3-S produces a 14 × 14 grid with 384 features per patch. The fMRI tokenizer assigns a voxel to one ROI, groups up to 80 voxels from that ROI, and combines their responses using learned voxel-specific read vectors. Dividing by the square root of the group size keeps token scale comparable across groups. A target query identifies a voxel group using its position, ROI, participant and modality. Each target voxel has its own learned write vector. Both Transformer stacks have two layers, six attention heads, and hidden width 384. [Model implementation](../src/fmri_enc/models/fourm_brain.py) · [ROI layout](../src/fmri_enc/rois.py)

A training batch comes from one participant and one task. Brain prediction trains on continuous responses, image decoding uses a contrastive retrieval objective, and caption generation uses token cross-entropy. Tasks share parameters and maintain separate AdamW optimizer moments. The YAML files specify the task sampling schedule, losses and update budget. [LAION-fMRI configuration](../configs/laion.yaml) · [NSD configuration](../configs/nsd.yaml)

## Work with your own prepared example

Call the following from the checkout after installing the package. Supply final-layer DINOv3 patch features in raster order and one response in the selected participant's cleaned voxel order. For a TEST image, first average all available repeats of that image. The two calls inside `predict_region` query exactly the same target tokens, so their difference isolates the effect of providing the source measurements to this model.

```python
from noema import load_checkpoint, predict_region, source_voxels

model, subjects = load_checkpoint("nsd")
sid = subjects.index("subj01")
v1_indices = source_voxels(model, sid, "V1")
result = predict_region(model, sid, image_tokens, averaged_betas[v1_indices])
target = result["target_indices"]
delta = result["image_and_roi"] - result["image_only"]
```

The target indices refer to columns of the prepared participant vector. The predicted values use the dataset's normalized fMRI units. This comparison measures conditional prediction for an observed participant. Evaluating whether the extra input helps accuracy also requires the participant's measured held-out responses. [Data preparation](data.md) · [CPU example](../examples/predict_region.py)
