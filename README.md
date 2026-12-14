# Structure-aware plant leaf instance segmentation

This repository provides the **Full model (configuration D)** from *Structure-aware plant leaf instance segmentation from RGB images via geometry-discrimination collaborative learning*. The model combines stage-specific directional feature enhancement with geometry-discrimination collaborative learning. It uses MambaVision-B, adaptive directional fusion, PPM–FPN, and Gaussian clustering to predict individual leaf masks. The discriminative embedding head provides auxiliary supervision during the first training stage.

The repository contains source code and usage instructions. Prepare the datasets locally and train a checkpoint or supply a compatible Full checkpoint for evaluation.

## Installation

Use Python 3.10 on Linux with an NVIDIA GPU. The commands below target PyTorch 2.1.2 with CUDA 11.8. If the Mamba extension must be compiled locally, use a CUDA toolkit compatible with the installed PyTorch build.

```bash
git clone https://github.com/1476171404/leaf-segmentation-full.git
cd leaf-segmentation-full
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation mamba-ssm==2.2.4
python -m pip install mambavision==1.2.0
python train.py --help
```

## Data preparation

Use separate dataset directories for [CVPPP A1](https://doi.org/10.1016/j.patrec.2015.10.013) and [MSU-PID](https://doi.org/10.1007/s00138-015-0734-6). For each sample, use the same filename stem for the RGB image, foreground mask, and instance label image.

```text
data/cvppp/                     # or data/msu/
├── images/
│   ├── train/                 # <sample>_rgb.png and <sample>_fg.png
│   └── val/                   # <sample>_rgb.png and <sample>_fg.png
└── annos/
    ├── train/                 # <sample>_label.png
    └── val/                   # <sample>_label.png
```

- Store each instance label image as an integer PNG with `0` for background and a distinct positive ID for each visible leaf. Preserve the IDs when preparing or resizing labels.
- Store the foreground as a binary PNG with values `0` and `255`. To match the archived experiments, use the union of the annotated leaf instances as the foreground mask. **The loader uses this mask to black out the background before feeding the RGB image to the network**, including during validation.
- The loader resizes CVPPP A1 inputs to **512 × 512** and MSU-PID inputs to **224 × 224**. Evaluation with `--eval-only` requires only the `val` directories.

| Dataset | Training inputs after augmentation | Local validation split |
| --- | ---: | --- |
| CVPPP A1 | 696 | 12 images, IDs `113`, `114`, `115`, `116`, `118`, `119`, `120`, `121`, `123`, `124`, `126`, `127` |
| MSU-PID | 540 from 15 plants | 25 frames from held-out plant 2 |

## Training

Stage 1 trains the encoder and the geometry and embedding decoder with the seed decoder frozen. Stage 2 starts from the Stage 1 best-IoU checkpoint and trains only the seed decoder. Use a separate output directory for each run.

```bash
# CVPPP A1, selected run for the reported SBD and counting result
python train.py --dataset cvppp --data data/cvppp --phase 1 \
  --seed 3601 --epochs 512 --output runs/cvppp/phase1
python train.py --dataset cvppp --data data/cvppp --phase 2 \
  --seed 3408 --epochs 90 --output runs/cvppp/phase2 \
  --checkpoint runs/cvppp/phase1/best_iou_model.pth
```

For MSU-PID, use `--dataset msu`, point `--data` to `data/msu`, and use Stage 1 seed `3512` for 512 epochs and Stage 2 seed `3411` for 50 epochs. The default batch size is `8` and the default worker count is `4`. Use `--batch-size` or `--workers` to override them.

## Evaluation

```bash
python train.py --dataset cvppp --data data/cvppp --phase 2 --eval-only \
  --checkpoint runs/cvppp/phase2/best_sbd_model.pth --output runs/cvppp/eval
```

The evaluation command writes COCO metrics to `table1_coco_parts.json` and per-image phenotyping metrics and their summaries to `table2_phenotyping.csv` under `runs/cvppp/eval/logs/reports/val/`.

## Results reported in the manuscript

All rows used 512 Stage 1 epochs. Each Stage 2 run was evaluated at its highest-SBD checkpoint. SBD is Symmetric Best Dice, and aDiC is the mean absolute leaf count error.

| Dataset and result | Stage 1 seed | Stage 2 seed(s) | Stage 2 epochs | Reported metrics |
| --- | ---: | --- | ---: | --- |
| CVPPP A1, selected run | 3601 | 3408 | 90 | 94.32% SBD, 0.33 aDiC |
| CVPPP A1, component-ablation mean | 3407 | 3407–3411 | 50 | 86.03% mean AP |
| MSU-PID, selected run | 3512 | 3411 | 50 | 97.90% SBD, 0.04 aDiC, 94.64% AP |

To compute the CVPPP A1 ablation mean, train Stage 1 with seed `3407`. Reuse that checkpoint for five independent Stage 2 runs, one per seed from `3407` to `3411`, with `--epochs 50`. Average the five segmentation AP values. The CVPPP A1 SBD and aDiC in the first row come from the selected run identified in that row.

## Source layout

| Path | Contents |
| --- | --- |
| `models/` | Full network and decoder blocks |
| `criterions/` | Spatial embedding and discriminative losses |
| `datasets/` | Dataset loaders and preprocessing |
| `utils/` | Instance clustering and evaluation |
| `train.py` | Two-stage training and evaluation |

## Code availability and third-party licenses

The paper's source release is available under the [`v1.0.0` tag](https://github.com/1476171404/leaf-segmentation-full/tree/v1.0.0). The examples above use the same training and evaluation entry point.

- [MambaVision](https://github.com/NVlabs/MambaVision) is installed as a dependency under its [upstream license](https://github.com/NVlabs/MambaVision/blob/main/LICENSE).
- The ERFNet blocks build on [Eduardo Romera's ERFNet implementation](https://github.com/Eromera/erfnet_pytorch). The spatial embedding training and transforms build on [SpatialEmbeddings](https://github.com/davyneven/SpatialEmbeddings) by Davy Neven and colleagues. Both upstream projects use [CC BY-NC 4.0](licenses/CC-BY-NC-4.0.txt). The local adaptations implement the single-plant pipeline, MambaVision-based encoder, and two-stage training.
- The [Lovász-Softmax loss](https://github.com/bermanmaxim/LovaszSoftmax) uses the [MIT license](licenses/LovaszSoftmax-MIT.txt).
- The adapted [Torchvision detection utilities](https://github.com/pytorch/vision/tree/main/references/detection) use the [BSD 3-Clause license](licenses/Torchvision-BSD-3-Clause.txt).
