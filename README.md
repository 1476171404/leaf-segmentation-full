# Structure-aware plant leaf instance segmentation

This repository contains the Full (D) configuration from *Structure-aware plant leaf instance segmentation from RGB images via geometry-discrimination collaborative learning*. The model uses a MambaVision-B backbone, stage-specific directional scanning with adaptive fusion, PPM–FPN, and geometry and seed decoders. A discriminative embedding head provides auxiliary supervision during the first training stage. Validation uses the archived Gaussian instance clustering and COCO and count metrics.

## Repository layout

- `models/` contains the Full network.
- `criterions/` contains the geometry and discriminative losses.
- `datasets/` and `utils/` provide data loading, clustering, and evaluation.
- `train.py` is the training and evaluation entry point.

## Environment

Use Python 3.10 on Linux with one NVIDIA CUDA GPU. The release uses the official MambaVision 1.2.0 package and Mamba's CUDA selective-scan extension. Install a CUDA toolkit if the extension must build from source. Choose a toolkit and PyTorch build with matching CUDA versions.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation mamba-ssm==2.2.4
python -m pip install mambavision==1.2.0
```

## Data

The input layout matches the archived experiments. Use a dataset root with aligned PNG RGB images, binary foreground masks (0/255), and instance labels (0 for background and one nonzero label per leaf).

```text
dataset/
  images/{train,val}/<sample>_rgb.png
  images/{train,val}/<sample>_fg.png
  annos/{train,val}/<sample>_label.png
```

The loader applies the foreground mask to the RGB image before inference. The paper's evaluations use 12 local CVPPP A1 validation images and 25 MSU-PID frames from held-out plant 2. The CVPPP A1 and MSU-PID inputs are resized to 512 × 512 and 224 × 224, respectively.

## Train and evaluate

Phase 1 trains the encoder and geometry/embedding decoder with the seed decoder frozen. Phase 2 loads the first-stage best-IoU checkpoint and trains the seed decoder. Set `--dataset msu` and use the MSU-PID dataset root for the second dataset.

```bash
python train.py --dataset cvppp --data ./data/cvppp --phase 1 --output ./runs/cvppp/phase1
python train.py --dataset cvppp --data ./data/cvppp --phase 2 --output ./runs/cvppp/phase2 \
  --checkpoint ./runs/cvppp/phase1/best_iou_model.pth
python train.py --dataset cvppp --data ./data/cvppp --phase 2 --eval-only --output ./runs/cvppp/eval \
  --checkpoint ./runs/cvppp/phase2/best_sbd_model.pth
```

The first stage defaults to 512 epochs. Phase 2 defaults to 90 epochs for CVPPP A1 and 50 for MSU-PID. Use `--seed`, `--epochs`, `--batch-size`, and `--workers` to select another run. For the five-run CVPPP A1 ablation series, use 50 second-stage epochs and run seeds 3407 through 3411 from the same first-stage checkpoint. The validation reports include `table1_coco_parts.json` and `table2_phenotyping.csv` under the run's `logs/reports/val/` directory.

## Paper results and checkpoints

The archived experiments used these local validation sets.

| Dataset | Training inputs after augmentation | Validation set |
| --- | --- | --- |
| CVPPP A1 | 696 images | 12 images with plant IDs 113, 114, 115, 116, 118, 119, 120, 121, 123, 124, 126, and 127 |
| MSU-PID | 540 images from 15 plants | 25 frames from the held-out plant 2 |

The paper reports metrics from the following Full-model runs. All runs below use 512 first-stage epochs. Each listed second-stage run uses its highest-SBD checkpoint.

| Reported Full result | First-stage seed | Second-stage seeds | Second-stage epochs | Reported metrics |
| --- | ---: | --- | ---: | --- |
| CVPPP A1, main SBD and counting result | 3601 | 3408 | 90 | SBD 94.32%, aDiC 0.33 |
| CVPPP A1, component-ablation AP | 3407 | 3407, 3408, 3409, 3410, 3411 | 50 | Mean AP 86.03% |
| MSU-PID, selected Full run | 3512 | 3411 | 50 | SBD 97.90%, aDiC 0.04, AP 94.64% |

For the five-run mean, reuse the first-stage checkpoint trained with seed 3407 and run stage 2 once per listed seed, writing each run to a separate output directory. Use the first-stage and second-stage seeds in the table to train a new checkpoint. Evaluation of a pre-existing run requires its checkpoint and the prepared validation data. The repository contains source code and instructions. Trained checkpoints and datasets are distributed separately, if made available by the authors.


## Third-party code

- [MambaVision](https://github.com/NVlabs/MambaVision) provides the backbone and mixer as an installed dependency. Its [upstream license](https://github.com/NVlabs/MambaVision/blob/main/LICENSE) applies to that dependency.
- The ERFNet blocks are adapted from [Eduardo Romera's ERFNet implementation](https://github.com/Eromera/erfnet_pytorch). The spatial embedding training and transform code builds on [SpatialEmbeddings](https://github.com/davyneven/SpatialEmbeddings) by Davy Neven and colleagues. Both upstream projects use CC BY-NC 4.0. The local adaptations implement the single-plant pipeline, the new backbone, and the two-stage training setup. See [the upstream license text](licenses/CC-BY-NC-4.0.txt).
- `criterions/lovasz_losses.py` includes code by [Maxim Berman](https://github.com/bermanmaxim/LovaszSoftmax), distributed under the [MIT license](licenses/LovaszSoftmax-MIT.txt).
- `utils/coco_eval.py`, `utils/coco_utils.py`, `utils/transforms.py`, and `utils/utils.py` include adapted [Torchvision detection references](https://github.com/pytorch/vision/tree/main/references/detection), distributed under the [BSD 3-Clause license](licenses/Torchvision-BSD-3-Clause.txt).
