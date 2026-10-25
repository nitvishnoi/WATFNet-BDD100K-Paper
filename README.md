# WATF-Net: weather-aware multi-task driving perception on BDD100K

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-blue.svg)](paper/watfnet_bdd100k.pdf)
[![Notebook](https://img.shields.io/badge/Notebook-Jupyter-orange.svg)](notebooks/WATF-Net_reproduce.ipynb)
[![BDD100K](https://img.shields.io/badge/Dataset-BDD100K-red.svg)](https://bdd-data.berkeley.edu)

A weather-aware multi-task driving perception model for vehicle detection, drivable-area segmentation, and lane-line understanding from a single camera frame.

One network, one camera frame: **vehicle detection, drivable-area segmentation and lane-line segmentation**, with a DINOv2 backbone modulated by the model's own weather and time-of-day estimate.

<p align="center"><img src="assets/demo.gif" width="860" alt="WATF-Net predictions on driving video: drivable area in green and blue, lane lines in yellow, vehicle boxes, and the predicted weather and time of day"></p>

Paper: [`paper/watfnet_bdd100k.pdf`](paper/watfnet_bdd100k.pdf) · Notebook: [`notebooks/WATF-Net_reproduce.ipynb`](notebooks/WATF-Net_reproduce.ipynb) · Full demo video: [`assets/demo.mp4`](assets/demo.mp4)

## Why this model matters

WATF-Net is important because it tackles three core perception tasks from a single camera frame: detecting nearby vehicles, estimating the drivable road surface, and identifying lane markings. This is the information a driving system needs in real time to understand the scene and make safe decisions.

The model is also explicitly weather-aware: it predicts weather and time-of-day conditions and uses that conditioning to improve robustness in challenging driving conditions. By combining a strong DINOv2 backbone with a multi-task architecture, it captures both global scene context and dense per-pixel structure, which is especially valuable for segmentation-heavy tasks like lane detection.

Finally, it is designed to be practical and reproducible: the code, checkpoint, evaluation outputs, and notebook are released together, making it a useful benchmark and starting point for future work on multi-task driving perception.

## Results

Full BDD100K validation set (10,000 images), YOLOP-family protocol. Values are reported only when the original paper provides them; otherwise the table shows N/A.

| Method | Vehicle mAP@0.5 | Recall | Drivable mIoU | Lane accuracy | Lane IoU |
|---|---:|---:|---:|---:|---:|
| YOLOP (Aug 2021) | 76.5 | 89.2 | 91.5 | 70.5 | 26.2 |
| HybridNets (Mar 2022) | 77.3 | **92.8** | 90.5 | 85.4 | 31.6 |
| YOLOPv2 (Aug 2022) | 83.4 | 91.1 | 93.2 | 87.3 | 27.2 |
| TwinLiteNet (Jul 2023) | N/A | N/A | 91.3 | N/A | 31.1 |
| A-YOLOM (n) (Oct 2023) | 78.0 | N/A | 90.5 | N/A | 28.2 |
| UMT-Net (Dec 2024) | 79.6 | N/A | **94.1** | N/A | N/A |
| TwinLiteNet+ (Mar 2024) | N/A | N/A | 92.9 | N/A | 34.2 |
| RMT-PPAD (Aug 2025) | **84.9** | **95.4** | 92.6 | 84.7 | 56.8 |
| **WATF-Net**, lane threshold 0.5 | 84.2 | 92.3 | 93.1 | 61.8 | **39.1** |
| **WATF-Net**, lane threshold 0.3 + 2 px | 84.2 | 92.3 | 93.1 | **87.6** | 27.0 |

- **RMT-PPAD reports higher lane IoU (56.8) and lane accuracy (84.7)** under the same YOLOP-family protocol, while WATF-Net is strongest at the YOLOPv2-style accuracy operating point with 87.6 accuracy.
- **Detection** beats YOLOPv2 and all earlier models, but trails RMT-PPAD by 0.7.
- **Drivable area** is level with YOLOPv2 (−0.1) and 1.0 below UMT-Net.
- **Lane accuracy and IoU trade off** through the binarization threshold. At YOLOPv2's operating point we report 87.6 accuracy (vs 87.3) at 27.0 IoU (vs 27.2).
- **BDD100K's own 3-class drivable IoU:** 79.2, against the dataset paper's 72.2.

Results per weather and time of day, inference speed, and the full list of what did *not* work are in the paper and the notebook.

### Honest limitations

- **Validation-set selection.** BDD100K has no public test labels for these tasks. Checkpoints and the NMS threshold were selected on the first 2,000 validation images.
- **Cross-dataset transfer.** Zero-shot on official CULane the model scores 14.2 F1, and on TuSimple 1.1% accuracy. BDD100K annotates both edges of every marking (plus crosswalks and curbs), so the model predicts ~11 "lanes" per image where CULane and TuSimple expect 3 to 5.
- **Speed.** The network runs at 13.9 FPS (fp16, 1120 px) on an RTX 4090 Laptop GPU. Lane-instance clustering on the CPU caps end-to-end speed at about 3 to 5 FPS. The binary lane mask used in the demo needs no clustering.

## Quick start

```bash
git clone https://github.com/<GITHUB_USER>/WATF-Net && cd WATF-Net
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # PyTorch with CUDA: install the wheel for your CUDA first
bash scripts/download_checkpoint.sh        # 379 MB, from the GitHub release
```

Run the model on one image:

```python
import cv2
from analysis.visualize import load_model, predict, draw
model, cfg = load_model("checkpoints/watfnet_trial82.pth")
rgb = cv2.cvtColor(cv2.imread("frame.jpg"), cv2.COLOR_BGR2RGB)
pred = predict(model, rgb)           # boxes, labels, scores, lane mask, drivable map, weather, time of day
cv2.imwrite("out.jpg", cv2.cvtColor(draw(rgb, pred), cv2.COLOR_RGB2BGR))
```

## The demo video is real model output

There are no title cards and no synthetic frames in [`assets/demo.mp4`](assets/demo.mp4); every frame is built the same way:
- **Left:** a real dashcam frame, unmodified.
- **Right:** the released checkpoint's prediction on that exact frame, made when the video was rendered.
- **Footer:** the checkpoint's SHA-256, the source clip, the frame number and the measured network time.

Every frame's predictions are logged in [`assets/demo.provenance.json`](assets/demo.provenance.json). Anyone can check them against the checkpoint:

```bash
python scripts/verify_demo.py --provenance assets/demo.provenance.json --video_dir <folder with the clips> --n 25
# checkpoint sha256 84d56806f259a6e9...  -> MATCH
# VERIFIED: every sampled frame reproduces from the checkpoint
```

Released checkpoint SHA-256: `84d56806f259a6e95e9fe80fc9d59bbeff471e8d48a0438a5b60ffd5522ee03b`.

The clips are from the BDD-A driving-video release. They are used for this demo only and are not part of any reported metric, but they may share source footage with BDD100K training images. To see the model on footage it has certainly never seen, run it on your own:

```bash
python scripts/demo_video.py --videos my_dashcam.mp4 --out assets/my_demo.mp4
```

## Reproducing the paper

| What | Command | Time (RTX 4090 Laptop) |
|---|---|---|
| Data layout | `BDD100K_ZIP_DIR=~/Downloads bash scripts/setup_data.sh` | minutes |
| Every number, table and figure | `bash scripts/reproduce_eval.sh` | ~4.5 h |
| Everything, interactively, plus the demo video | `notebooks/WATF-Net_reproduce.ipynb` | ~20 min on a subset, ~4.5 h on full val |
| Train from scratch (13 stages) | `bash scripts/train_lineage.sh` | ~70 GPU-hours |

**Data.** You need the BDD100K 100k images, the per-image JSON labels and the official drivable maps, from [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu) (BDD100K license). Training also mixes in [DAWN](https://data.mendeley.com/datasets/766ygrbt8y/3) adverse-weather images.

**Training.** The released model is the end of a 13-stage lineage:
- 518 px: pretrained DINOv2-base, the lane instance-embedding branch, then detection-context conditioning.
- A resolution ladder from 672 to 1120 px.
- A switch to BDD100K's official drivable-area maps at 896 px.
- A drivable-head-only re-alignment after each resolution step.

`scripts/train_lineage.sh` holds every stage's exact arguments and resumes where it stopped. Bit-exact reproduction is not guaranteed (cuDNN non-determinism); expect results within run-to-run noise.

**Evaluation protocol** (`analysis/bdd_published_protocols.py`), reproducing YOLOP's evaluation code:
- **Detection:** car, bus, truck and train merged into "vehicle"; AP@0.5 (101-point) and recall at confidence 0.1, in 1280×720.
- **Drivable area:** direct and alternative merged; mIoU over {background, drivable} at 640×360.
- **Lanes:** ground-truth lines drawn 2 px wide at 1280×720, resized to 640×360. Accuracy = lane-pixel recall; IoU of the lane class.

## Repository layout

```
analysis/   evaluation (published protocols, CULane/TuSimple exporters), speed benchmark, visualization
configs.py  model configuration
datasets/   BDD100K, DAWN, CULane, TuSimple loaders
models/     WATF-Net: DINOv2 backbone + FiLM, simple feature pyramid, detection / lane / drivable heads
notebooks/  reproduction notebook (results, figures, per-condition analysis, demo video)
paper/      LaTeX source, figures, compiled PDF
results/    raw evaluation outputs (JSON) for the released checkpoint
scripts/    data setup, checkpoint download, evaluation, figure generation, full training lineage
train.py    training (all stages)
```

## Citation

```bibtex
@misc{vishnoi2026watfnet,
  title  = {WATF-Net: A Weather-Aware DINOv2 Multi-Task Network for Vehicle Detection,
            Drivable-Area and Lane Segmentation on BDD100K},
  author = {Vishnoi, Nitin},
  year   = {2026},
  howpublished = {\url{https://github.com/<GITHUB_USER>/WATF-Net}}
}
```

## License

The code is released under the MIT License (see `LICENSE`).
- **BDD100K** data and anything derived from it are subject to the BDD100K license.
- **DINOv2** weights are subject to their own license (Apache-2.0).
- **DAWN** is subject to its own terms.
