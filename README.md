# WATF-Net (Weather-And-Time-of-day FiLM Network): multi-task driving perception on BDD100K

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

## Headline result

BDD100K papers score lanes in two incompatible ways, so WATF-Net is ranked under each. **Both rankings are the same released checkpoint**; only the lane ground truth and the lane threshold differ.

| | (a) Wide test lanes | (b) 2 px test lanes |
|---|---|---|
| Checkpoint | [`watfnet_veh-1232.pth`](https://github.com/nitvishnoi/WATFNet-BDD100K-Paper/releases/download/v1.2/watfnet_veh-1232.pth) (release [v1.2](https://github.com/nitvishnoi/WATFNet-BDD100K-Paper/releases/tag/v1.2)) | same file |
| SHA-256 | `5988e7e80662bab2abb2cc766131a9a986be71a70775fffd975cd4cfb82f88a9` | same |
| Evaluation set | full BDD100K val, 10,000 images, 1232 px input | same |
| Test lane labels | 2 px lines dilated 7×7 to ~8 px (RMT-PPAD's protocol) | 2 px lines (YOLOP-family protocol) |
| WATF-Net lane threshold | 0.125, prediction dilated 1 px | 0.5 (default) |
| Other models' numbers | RMT-PPAD's re-evaluation of them (its Table III); YOLOPv2 and UMT-Net (†) were not re-evaluated, so only their own detection and drivable numbers are ranked | each paper's own published numbers |
| WATF-Net's ranks | **#1 recall, #1 lane accuracy (85.2), #1 lane IoU (57.7)**, #2 mAP@0.5, #3 drivable | **#1 recall, #1 lane IoU (38.0)**, #2 mAP@0.5, #3 drivable, #7 lane accuracy (76.7) |
| Released results | [`results/veh-1232/bdd100k_val_full_rmtppad_lane.json`](results/veh-1232/bdd100k_val_full_rmtppad_lane.json) | [`results/veh-1232/bdd100k_val_full.json`](results/veh-1232/bdd100k_val_full.json) |
| Reproduce (~70 min) | `PROTOCOLS=wide bash scripts/reproduce_ranking.sh` | `PROTOCOLS=thin bash scripts/reproduce_ranking.sh` |

Wider test lanes are easier to hit, so every model's lane numbers are higher in (a) than in (b): RMT-PPAD's re-evaluation lifts YOLOP from 70.5 / 26.2 to 79.8 / 44.0. Lane numbers from the two tables can't be compared with each other. Detection, recall and drivable area are scored identically in both.

<p align="center">
<img src="paper/figures/fig_ranking_wide.png" width="440" alt="Ranking under wide test lanes, RMT-PPAD's re-evaluation: WATF-Net veh-1232 at lane threshold 0.125 is first on recall, lane accuracy and lane IoU, second on vehicle mAP@0.5 and third on drivable mIoU">
<img src="paper/figures/fig_ranking_thin.png" width="440" alt="Ranking under 2 px test lanes, each paper's own numbers: WATF-Net veh-1232 at lane threshold 0.5 is first on recall and lane IoU, second on vehicle mAP@0.5, third on drivable mIoU and seventh on lane accuracy">
</p>

Reproduce both in one command. It downloads the checkpoint, verifies its SHA-256, evaluates once per protocol, checks every metric against the released results and redraws both charts:

```bash
bash scripts/reproduce_ranking.sh          # both protocols, ~2.3 h on an RTX 4090 Laptop GPU
# == (a) Wide test lanes (~8 px): RMT-PPAD's re-evaluation
# metric            reproduced  released  rank
# Vehicle mAP@0.5        84.80     84.80    #2
# Recall                 96.61     96.61    #1
# Drivable mIoU          93.10     93.10    #3
# Lane accuracy          85.20     85.20    #1
# Lane IoU               57.73     57.73    #1
# REPRODUCED: every metric matches the released results
# == (b) 2 px test lanes: each paper's own numbers
# metric            reproduced  released  rank
# Vehicle mAP@0.5        84.80     84.80    #2
# Recall                 96.61     96.61    #1
# Drivable mIoU          93.10     93.10    #3
# Lane accuracy          76.72     76.72    #7
# Lane IoU               37.99     37.99    #1
# REPRODUCED: every metric matches the released results
```

## Results

Full BDD100K validation set (10,000 images). Two lane protocols are in use in the literature, and their lane numbers can't be compared with each other, so each gets its own table.

**YOLOP-family protocol** (2 px test lanes). Values are reported only when the original paper provides them; otherwise the table shows N/A.

| Method | Vehicle mAP@0.5 | Recall | Drivable mIoU | Lane accuracy | Lane IoU |
|---|---:|---:|---:|---:|---:|
| YOLOP (Aug 2021) | 76.5 | 89.2 | 91.5 | 70.5 | 26.2 |
| HybridNets (Mar 2022) | 77.3 | 92.8 | 90.5 | 85.4 | 31.6 |
| YOLOPv2 (Aug 2022) | 83.4 | 91.1 | 93.2 | 87.3 | 27.2 |
| TwinLiteNet (Jul 2023) | N/A | N/A | 91.3 | 77.8 | 31.1 |
| A-YOLOM (n) (Oct 2023) | 78.0 | 85.3 | 90.5 | 81.3 | 28.2 |
| UMT-Net (Jan 2024) | 79.6 | 92.4 | **94.1** | 77.1 | 28.5 |
| TwinLiteNet+ (Mar 2024) | N/A | N/A | 92.9 | 81.9 | 34.2 |
| RMT-PPAD (Aug 2025) | **84.9** | 95.4 | 92.6 | see below | see below |
| **WATF-Net**, lane threshold 0.5 | 84.8 | **96.6** | 93.1 | 76.7 | **38.0** |
| **WATF-Net**, lane threshold 0.3 + 2 px | 84.8 | **96.6** | 93.1 | **90.7** | 24.2 |

Published rows are each paper's own numbers. UMT-Net's paper (IEEE T-IV, Jan 2024) is paywalled, so its row is from the survey [arXiv:2508.00917](https://arxiv.org/abs/2508.00917) (Table VII), whose YOLOP row matches YOLOP's own Table 3 (70.5 / 26.2).

**RMT-PPAD protocol** (test lanes dilated to the ~8 px training width). Every row except ours was re-run by the RMT-PPAD authors.

| Method | Vehicle mAP@0.5 | Recall | Drivable mIoU | Lane accuracy | Lane IoU |
|---|---:|---:|---:|---:|---:|
| YOLOP | 76.4 | 88.5 | 89.0 | 79.8 | 44.0 |
| HybridNets | 77.2 | 93.5 | 91.0 | 82.7 | 52.0 |
| YOLOPX | 83.3 | 93.7 | 90.9 | 79.1 | 52.1 |
| A-YOLOM (n) | 78.0 | 85.3 | 90.5 | 77.2 | 45.6 |
| A-YOLOM (s) | 81.1 | 86.9 | 91.0 | 80.7 | 49.7 |
| RMT-PPAD | **84.9** | 95.4 | 92.6 | 84.7 | 56.8 |
| **WATF-Net**, lane threshold 0.125 + 1 px | 84.8 | **96.6** | **93.1** | **85.2** | **57.7** |

- **Lane IoU is the best published under both protocols:** 38.0 vs 34.2 (TwinLiteNet+), and 57.7 vs 56.8 (RMT-PPAD).
- **Detection** beats YOLOPv2 and all earlier models, but trails RMT-PPAD by 0.1. **Recall** (96.6) is the highest reported.
- **Drivable area** is ahead of RMT-PPAD, level with YOLOPv2 (−0.1), and 1.0 below UMT-Net.
- **Lane accuracy and IoU trade off** through the binarization threshold. Under RMT-PPAD's protocol, thresholds 0.1 / 0.125 / 0.15 / 0.2 give 85.6/57.5, 85.2/57.7, 84.9/57.9 and 84.3/58.2 (accuracy/IoU); from 0.125 down both beat RMT-PPAD.
- **Recall** is the maximum along the precision-recall curve, which is what YOLOP's evaluation code actually returns (it defines a 0.1 confidence but doesn't use it). Read at confidence 0.1, ours is 91.7.
- **BDD100K's own 3-class drivable IoU:** 79.3, against the dataset paper's 72.2.

Results per weather and time of day, inference speed, and the full list of what did *not* work are in the paper and the notebook.

### Honest limitations

- **Validation-set selection.** BDD100K has no public test labels for these tasks. Checkpoints up to `driv-1120` were selected on the first 2,000 validation images; the `det-1232` and `veh-1232` epochs also on the first 2,000; the NMS threshold (0.45) and the wide-lane operating point on the first 500.
- **Rebuilt wide-lane labels.** RMT-PPAD distributes its dilated lane masks separately. We rebuild them from the BDD100K polylines with the 7×7 elliptical kernel its paper describes, so our wide-lane numbers may differ slightly from a run on its masks.
- **Cross-dataset transfer** (measured on `driv-1120`). Zero-shot on official CULane the model scores 14.2 F1, and on TuSimple 1.1% accuracy. BDD100K annotates both edges of every marking (plus crosswalks and curbs), so the model predicts ~11 "lanes" per image where CULane and TuSimple expect 3 to 5.
- **Speed.** The network runs at 10.9 FPS (fp16, 1232 px) and 39.8 FPS at 672 px on an RTX 4090 Laptop GPU. Lane-instance clustering on the CPU caps end-to-end speed at about 3 to 5 FPS. The binary lane mask used in the demo needs no clustering.

## Quick start

```bash
git clone https://github.com/nitvishnoi/WATFNet-BDD100K-Paper && cd WATFNet-BDD100K-Paper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # PyTorch with CUDA: install the wheel for your CUDA first
bash scripts/download_checkpoint.sh        # 379 MB, from the GitHub release
```

Run the model on one image:

```python
import cv2
from analysis.visualize import load_model, predict, draw
model, cfg = load_model("checkpoints/watfnet_veh-1232.pth")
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
# checkpoint sha256 5988e7e80662bab2...  -> MATCH
# VERIFIED: every sampled frame reproduces from the checkpoint
```

Released checkpoint (`veh-1232`, release v1.2) SHA-256: `5988e7e80662bab2abb2cc766131a9a986be71a70775fffd975cd4cfb82f88a9`. Earlier releases stay available: `det-1232` as v1.1 and `driv-1120` as v1.0.

The clips are from the BDD-A driving-video release. They are used for this demo only and are not part of any reported metric, but they may share source footage with BDD100K training images. To see the model on footage it has certainly never seen, run it on your own:

```bash
python scripts/demo_video.py --videos my_dashcam.mp4 --out assets/my_demo.mp4
```

## Reproducing the paper

| What | Command | Time (RTX 4090 Laptop) |
|---|---|---|
| Data layout | `BDD100K_ZIP_DIR=~/Downloads bash scripts/setup_data.sh` | minutes |
| Headline rankings (Fig. 2a and 2b), with a pass/fail check | `bash scripts/reproduce_ranking.sh` | ~2.3 h |
| Every number, table and figure | `bash scripts/reproduce_eval.sh` | ~5 h |
| Everything, interactively, plus the demo video | `notebooks/WATF-Net_reproduce.ipynb` | ~20 min on a subset, ~4.5 h on full val |
| Train from scratch (17 stages) | `bash scripts/train_lineage.sh` | ~83 GPU-hours |

**Data.** You need the BDD100K 100k images, the per-image JSON labels and the official drivable maps, from [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu) (BDD100K license). Training also mixes in [DAWN](https://data.mendeley.com/datasets/766ygrbt8y/3) adverse-weather images.

**Training.** The released model is the end of a 17-stage lineage:
- 518 px: pretrained DINOv2-base, the lane instance-embedding branch, then detection-context conditioning.
- A resolution ladder from 672 to 1120 px.
- A switch to BDD100K's official drivable-area maps at 896 px.
- A drivable-head-only re-alignment after each resolution step.
- Lane head only, on 7 px lanes (~8 px at 1280×720) with a focal-Tversky term (`lane-7px`).
- Detection head only, at 1232 px (`det-1232`).
- Detection head only, two more epochs with bus, truck and train relabelled as car, the single vehicle class the benchmark scores (`veh-1232-e1`, `veh-1232`).

`scripts/train_lineage.sh` holds every stage's exact arguments and resumes where it stopped. Bit-exact reproduction is not guaranteed (cuDNN non-determinism); expect results within run-to-run noise.

**Evaluation protocol** (`analysis/bdd_published_protocols.py`), reproducing YOLOP's evaluation code:
- **Detection:** car, bus, truck and train merged into "vehicle"; AP@0.5 (101-point) and recall (maximum along the PR curve, detections down to confidence 0.001), in 1280×720.
- **Drivable area:** direct and alternative merged; mIoU over {background, drivable} at 640×360.
- **Lanes:** ground-truth lines drawn 2 px wide at 1280×720, resized to 640×360. Accuracy = lane-pixel recall; IoU of the lane class.
- **RMT-PPAD lane protocol:** the same 2 px lanes dilated with a 7×7 ellipse (`--lane_gt_dilate 7`).

## Repository layout

```
analysis/   evaluation (published protocols, CULane/TuSimple exporters), speed benchmark, visualization
configs.py  model configuration
datasets/   BDD100K, DAWN, CULane, TuSimple loaders
models/     WATF-Net: DINOv2 backbone + FiLM, simple feature pyramid, detection / lane / drivable heads
notebooks/  reproduction notebook (results, figures, per-condition analysis, demo video)
paper/      LaTeX source, figures, compiled PDF
results/    raw evaluation outputs (JSON) for the released checkpoint
scripts/    data setup, checkpoint download, evaluation, headline reproduction check, figures, training lineage
train.py    training (all stages)
```

## Citation

```bibtex
@misc{vishnoi2026watfnet,
  title  = {WATF-Net: A Weather-and-Time-of-Day FiLM Network for Vehicle Detection,
            Drivable-Area and Lane Segmentation on BDD100K},
  author = {Vishnoi, Nitin},
  year   = {2026},
  howpublished = {\url{https://github.com/nitvishnoi/WATFNet-BDD100K-Paper}}
}
```

## License

The code is released under the MIT License (see `LICENSE`).
- **BDD100K** data and anything derived from it are subject to the BDD100K license.
- **DINOv2** weights are subject to their own license (Apache-2.0).
- **DAWN** is subject to its own terms.
