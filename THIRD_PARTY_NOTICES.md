# Third-party notices

The AGT code in this repository is licensed under the Apache License, Version 2.0 (see `LICENSE`).
The released AGT model weights (reconstruction checkpoint and completion LoRA) are distributed separately under
CC BY-NC 4.0; they are fine-tuned from the DGGT Waymo checkpoint, on data derived from the Waymo Open Dataset, and
the LoRA adapts FLUX.1-Fill-dev, so the terms of those sources also apply.

## Vendored code

| Component | Location | Upstream | Licence |
|---|---|---|---|
| DGGT (model, heads, layers, sky model, `utils/interplation.py`) | `third_party/dggt/` | https://xiaomi-research.github.io/dggt/ (commit a3276d2) | Apache-2.0, `third_party/dggt/LICENSE` and `NOTICE`; parts derived from VGGT (facebookresearch/vggt), see the DGGT `NOTICE` |
| TAPIP3D (as shipped inside DGGT) | `third_party/dggt/third_party/TAPIP3D/` | https://github.com/zbw001/TAPIP3D | Apache-2.0, `third_party/dggt/third_party/TAPIP3D/LICENSE` |
| CoTracker utilities (as shipped inside DGGT and TAPIP3D) | `third_party/dggt/third_party/cotracker/` | https://github.com/facebookresearch/co-tracker | CC BY-NC 4.0, `third_party/dggt/third_party/cotracker/LICENSE.md` |
| pointops2 (as shipped inside DGGT and TAPIP3D) | `third_party/dggt/third_party/pointops2/` | Stratified Transformer, https://github.com/dvlab-research/Stratified-Transformer (`lib/pointops2`) | MIT, `third_party/dggt/third_party/pointops2/LICENSE.md` |

The three licence files are copied from the upstream repositories (TAPIP3D at commit 4cb7e69, co-tracker at commit
82e02e8, Stratified-Transformer at commit 140783d). The vendored `cotracker/` and `pointops2/` files are identical to
the copies in TAPIP3D's `third_party/`; the pointops2 functions are identical to Stratified Transformer's
`lib/pointops2`. The DGGT repository does not ship licence files for these three directories, so the exact upstream
commit they were taken from is not recorded.

Changes to vendored files: only `third_party/dggt/third_party/TAPIP3D/models/encoders/cotracker_cnn.py`, see
`third_party/dggt/CHANGES.patch`. Files of the DGGT repository that this code does not use are not included.

Code ported from DGGT into the `agt` package (Apache-2.0): the render of DGGT `train.py` used at the
target cameras (`agt/recon/reconstruct.py`), the attention forward of `dggt/layers/attention.py` and the global
attention loop of `dggt/models/aggregator.py` (`agt/model/mask_attention.py`), a vectorized copy of `interp_all`
(`agt/recon/interp.py`), the image preprocessing of `datasets/dataset.py` (`agt/recon/preprocess.py`) and the
SegFormer sky masks of `datasets/tools/extract_masks.py` (`agt/recon/sky.py`).

## Models and weights loaded at run time (not included; obtain them under their own terms)

| Model | Used for | Source |
|---|---|---|
| FLUX.1-Fill-dev | generative completion | https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev (FLUX.1 [dev] Non-Commercial License) |
| SegFormer-B5 Cityscapes | sky masks | https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024 (NVIDIA licence) |
| TAPIP3D checkpoint | dynamic-object tracking between input frames | https://huggingface.co/zbww/tapip3d (`tapip3d_final.pth`) |
| CoTracker3 (torch.hub) | feature encoder initialisation inside TAPIP3D | https://github.com/facebookresearch/co-tracker |
| SAM 3 | occluder proposals for new clips | https://github.com/facebookresearch/sam3 (SAM License) |
| Qwen3.5 | occluder verification for new clips | https://huggingface.co/Qwen/Qwen3.5-35B-A3B (Apache-2.0) |
| LPIPS (AlexNet), DISTS, Inception (FID/KID) | evaluation metrics | `lpips`, `DISTS_pytorch`, `torchmetrics` / `torch-fidelity` packages |

## Data

The evaluation reads the Waymo Open Dataset (not redistributed; users download it under the Waymo licence) and
the AmodalDrive files (https://huggingface.co/datasets/MRBSTUDIO/AmodalDrive, CC BY-NC 4.0).
