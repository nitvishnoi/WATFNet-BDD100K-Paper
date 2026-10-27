"""Generates notebooks/WATF-Net_reproduce.ipynb (kept as code so the notebook's structure is
reviewable in diffs). Run, then execute the notebook:

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/WATF-Net_reproduce.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# WATF-Net: reproducing the BDD100K results

This notebook reproduces the paper's results from the released checkpoint (det-1232), and ends with an annotated driving video.

1. **Setup.** Environment, checkpoint and data checks.
2. **The model.** Architecture summary and parameter count.
3. **Evaluation.** The published-protocol evaluation, re-run on a validation subset by default or the full 10,000 images with `FULL_EVAL = True`, plus the released full-validation results.
4. **Comparison with published BDD100K multi-task models.**
5. **Development path.** How resolution and label fixes moved the metrics.
6. **Weather and time of day.**
7. **Inference speed.**
8. **Qualitative results** in six conditions.
9. **Limitations:** cross-dataset transfer.
10. **Demo video.**

Run time on an RTX 4090 Laptop GPU is about 20 minutes with the defaults, or about 4.5 hours with `FULL_EVAL = True`.
""")

code(r"""
FULL_EVAL = False       # True: re-run the full 10,000-image evaluation (~2 h per pass) instead of a subset
SUBSET = 500            # validation images for the quick re-run when FULL_EVAL is False
CHECKPOINT = "checkpoints/watfnet_det-1232.pth"
DATA_ROOT = "data/bdd100k"
VIDEO_DIR = "data/bdda_videos/validation/camera_videos"   # any folder of driving .mp4 clips works
""")

md("## 1. Setup")
code(r"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import HTML, Image, Video, display

print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if not Path(CHECKPOINT).exists():
    subprocess.run(["bash", "scripts/download_checkpoint.sh"], check=True)
print("checkpoint:", CHECKPOINT, f"({Path(CHECKPOINT).resolve().stat().st_size / 2**20:.0f} MB)")
for p in [f"{DATA_ROOT}/images_100k/100k/val", f"{DATA_ROOT}/labels/100k/val", f"{DATA_ROOT}/drivable_maps/labels/val"]:
    n = len(os.listdir(p)) if Path(p).exists() else 0
    print(f"{p:50s} {n:6d} files", "" if n else "  <-- missing: see scripts/setup_data.sh")
""")

md(r"""
## 2. The model

- **Backbone and conditioning.** A DINOv2-base vision transformer whose features, at four depths, are modulated (FiLM) by an embedding from a small condition encoder. That encoder also predicts BDD100K's weather and time-of-day labels.
- **Pyramid and heads.** A simple feature pyramid feeds three heads:
  - **RetinaNet detection** of 10 classes.
  - **Lanes:** a binary lane-line mask, an 8-dimensional instance embedding, and a *detection-context* input built from the model's own detections.
  - **Drivable area:** 3 classes (background, direct, alternative).
- **Input:** 1232×1232.
""")
code(r"""
from analysis.visualize import load_model, predict, draw, legend_bar, render_video, iter_video

model, cfg = load_model(CHECKPOINT)
n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"input {cfg.img_h}x{cfg.img_w} | backbone {cfg.backbone.name} | total {n(model):.1f}M parameters")
for name in ["condition_encoder", "backbone", "pyramid", "detection_head", "lane_head", "drivable_head", "detection_context_encoder"]:
    if hasattr(model, name):
        print(f"  {name:26s} {n(getattr(model, name)):6.2f}M")
""")

md(r"""
## 3. Evaluation (YOLOP-family protocol)

The protocol reproduces YOLOP's evaluation code, which later multi-task papers also use:

- **Detection.** Car, bus, truck and train are merged into one "vehicle" class. We report AP@0.5 (101-point) and recall, in 1280×720 coordinates. Recall is the maximum along the precision-recall curve, which is what YOLOP's code returns.
- **Drivable area.** Direct and alternative are merged; mIoU over {background, drivable} at 640×360, against BDD100K's official drivable maps.
- **Lanes.** Ground-truth lines are drawn 2 px wide and resized to 640×360. Lane accuracy is lane-pixel recall, and IoU is that of the lane class.

Running the evaluation here re-measures it. The released full-validation outputs (`results/det-1232/*.json`) are what the paper's tables are built from.
""")
code(r"""
args = ["--checkpoint", CHECKPOINT, "--driv_rule", "binary", "--drivable_gt", "official", "--nms", "0.45",
        "--pre_nms_topk", "5000", "--det_mode", "vehicle", "--drivable_map_root", f"{DATA_ROOT}/drivable_maps/labels/val",
        "--group_by", "weather", "timeofday"]
out_json = "results/det-1232/bdd100k_val_full.json" if FULL_EVAL else f"results/det-1232/bdd100k_val_first{SUBSET}.json"
if FULL_EVAL or not Path(out_json).exists():
    extra = [] if FULL_EVAL else ["--max_val_samples", str(SUBSET)]
    t0 = time.time()
    r = subprocess.run([sys.executable, "analysis/bdd_published_protocols.py", *args, *extra, "--json_out", out_json],
                       capture_output=True, text=True)
    print(r.stdout[r.stdout.find("=="):] if "==" in r.stdout else r.stderr[-3000:])
    print(f"({(time.time() - t0) / 60:.1f} min)")
rerun = json.load(open(out_json))["results"]["ALL"]
full = json.load(open("results/det-1232/bdd100k_val_full.json"))["results"]
lane_op = json.load(open("results/det-1232/bdd100k_val_full_lane_t03_d2.json"))["results"]["ALL"]

cols = {"vehicle_map50": "mAP@0.5", "vehicle_recall_max": "recall", "drivable_miou": "drivable mIoU",
        "lane_accuracy": "lane acc.", "lane_iou": "lane IoU", "drivable_3class_mean": "drivable 3-class"}
tab = pd.DataFrame([{**{v: rerun[k] for k, v in cols.items()}, "images": rerun["n_images"]},
                    {**{v: full["ALL"][k] for k, v in cols.items()}, "images": full["ALL"]["n_images"]}],
                   index=[f"re-run here ({'full' if FULL_EVAL else f'first {SUBSET}'})", "released (full validation)"])
tab.round(1)
""")

md("## 4. Comparison with published BDD100K multi-task models")
code(r"""
from scripts.make_figures import PUBLISHED, RMTPPAD_PROTOCOL, fig_comparison, fig_resolution, fig_conditions, DEV_PATH

a = full["ALL"]
rows = {k: {m: x for m, x in v.items() if m != "pub"} for k, v in PUBLISHED.items()}
rows["WATF-Net, lane thr 0.5"] = {"map50": a["vehicle_map50"], "recall": a["vehicle_recall_max"], "drivable": a["drivable_miou"],
                                  "lane_acc": a["lane_accuracy"], "lane_iou": a["lane_iou"]}
rows["WATF-Net, lane thr 0.3 +2px"] = {"map50": a["vehicle_map50"], "recall": a["vehicle_recall_max"], "drivable": a["drivable_miou"],
                                       "lane_acc": lane_op["lane_accuracy"], "lane_iou": lane_op["lane_iou"]}
cmp = pd.DataFrame(rows).T.rename(columns={"map50": "mAP@0.5", "recall": "recall", "drivable": "drivable mIoU",
                                           "lane_acc": "lane acc.", "lane_iou": "lane IoU"}).astype(float)
display(cmp.style.format("{:.1f}", na_rep="–").highlight_max(axis=0, props="font-weight:bold"))

Path("paper/figures").mkdir(parents=True, exist_ok=True)
fig_comparison({"map50": a["vehicle_map50"], "drivable": a["drivable_miou"], "lane_iou": a["lane_iou"]},
               Path("paper/figures/fig_comparison.png"))
display(Image("paper/figures/fig_comparison.png"))
""")
md(r"""
Published numbers are self-reported. Lane accuracy and IoU trade off through the binarization threshold, so WATF-Net is listed at two operating points. Threshold 0.3 with 2-pixel dilation is the point that matches YOLOPv2's reported accuracy.

RMT-PPAD scores lanes differently: it dilates the 2 px test lanes to the ~8 px training width and re-runs the other models under those labels. Its lane numbers are therefore in a separate table.
""")
code(r"""
rmt = json.load(open("results/det-1232/bdd100k_val_full_rmtppad_lane.json"))["results"]["ALL"]
rows = dict(RMTPPAD_PROTOCOL)
rows["WATF-Net (thr 0.125, +1px)"] = {"map50": rmt["vehicle_map50"], "recall": rmt["vehicle_recall_max"],
                                    "drivable": rmt["drivable_miou"], "lane_acc": rmt["lane_accuracy"], "lane_iou": rmt["lane_iou"]}
wide = pd.DataFrame(rows).T.rename(columns={"map50": "mAP@0.5", "drivable": "drivable mIoU",
                                            "lane_acc": "lane acc.", "lane_iou": "lane IoU"}).astype(float)
display(wide.style.format("{:.1f}").highlight_max(axis=0, props="font-weight:bold"))
""")

md(r"""
## 5. Development path

Each stage of the lineage resumed from the previous one at a larger input. Detection rose at every step, with diminishing returns past 1008 px. Two protocol changes along the way are disclosed in the paper:
- NMS changed from 0.6 to 0.5 from 896 px on, and to 0.45 for the final 1232 px detection head.
- Drivable-area labels switched from polygon rasterizations to BDD100K's official maps at 896 px.
""")
code(r"""
display(pd.DataFrame(DEV_PATH, columns=["input px", "stage", "mAP@0.5", "drivable mIoU", "lane IoU"]).set_index("stage"))
fig_resolution(Path("paper/figures/fig_resolution.png"))
display(Image("paper/figures/fig_resolution.png"))
""")

md("## 6. Weather and time of day (full validation set)")
code(r"""
recs = []
for k, v in full.items():
    if ":" in k and not k.endswith("undefined"):
        g, c = k.split(":", 1)
        recs.append({"group": g, "condition": c, "images": v["n_images"], "mAP@0.5": v["vehicle_map50"],
                     "recall": v["vehicle_recall_max"], "drivable mIoU": v["drivable_miou"], "lane IoU": v["lane_iou"]})
cond = pd.DataFrame(recs).sort_values(["group", "images"], ascending=[False, False]).set_index(["group", "condition"])
display(cond.round(1))
fig_conditions(full, Path("paper/figures/fig_conditions.png"))
display(Image("paper/figures/fig_conditions.png"))
""")

md(r"""
## 7. Inference speed

Batch size 1, measured with CUDA synchronization:
- **Network** in fp16 autocast.
- **Detection decode + NMS** on the GPU.
- **Lane-instance clustering** (embedding mean-shift) on the CPU.

The demo video below uses the binary lane mask, which needs no clustering.
""")
code(r"""
r = subprocess.run([sys.executable, "analysis/benchmark_fps.py", "--checkpoint", CHECKPOINT, "--sizes", "1232", "672",
                    "--iters", "50", "--cpu_iters", "10"], capture_output=True, text=True)
print(r.stdout if r.returncode == 0 else r.stderr[-3000:])
""")

md("## 8. Qualitative results in six conditions")
code(r"""
from scripts.make_figures import fig_qualitative
fig_qualitative(CHECKPOINT, Path(DATA_ROOT), Path("paper/figures/fig_qualitative.jpg"))
display(Image("paper/figures/fig_qualitative.jpg", width=1000))
""")

md(r"""
**What to look for:**
- **Drivable area.** Green is the ego lane (direct) and blue the adjacent drivable lanes (alternative).
- **Lane markings** are in yellow.
- **Boxes** are coloured by class. Small distant objects are drawn without labels to keep the image readable.
- **Top left** is the model's own weather and time-of-day estimate.

The fog example is a failure: the condition encoder reads it as clear weather at night. Fog is rare in BDD100K.
""")

md(r"""
## 9. Limitations: cross-dataset transfer

The driv-1120 checkpoint, evaluated zero-shot with the official CULane and TuSimple evaluators (`analysis/export_culane_predictions.py`, `analysis/eval_tusimple_official.py`):

| Benchmark | Metric | WATF-Net (BDD100K-only) | Specialised SOTA |
|---|---|---|---|
| CULane test (34,680 images) | F1 | 14.2 (P 9.6 / R 27.7) | ~80 |
| TuSimple test (2,782 images) | Accuracy | 1.1 (82.8 keeping the 5 longest lanes) | ~96.8 |

**Why it fails:**
- **Two lines per marking.** BDD100K labels both edges of every painted marking, and its lane classes include crosswalks and curbs. The model therefore predicts ~11 lines per image, where CULane and TuSimple annotate 3–5 lane centre-lines.
- **TuSimple's evaluator** scores zero for any image with more than two extra lanes.

A single model across benchmarks needs a lane output that follows each dataset's convention. That is the next step of this project.
""")

md(r"""
## 10. Demo video

The model picks the clips itself. It scores one frame of every clip in `VIDEO_DIR`, then takes the most confident clear-day, rainy, snowy and night clips.

Every frame of the video is a real decoded dashcam frame, with no title cards or synthetic frames:
- **Left:** the input frame, unmodified.
- **Right:** the released checkpoint's prediction on that same frame, made at render time.
- **Footer:** the checkpoint's SHA-256, the source clip and frame index, and the measured network latency.

`assets/demo.provenance.json` logs every frame's predictions. The last cell re-runs the checkpoint on a random sample of those frames and checks that it reproduces them.

The clips come from the BDD-A driving-video release. They are not part of any metric in this notebook, and they may share source footage with BDD100K training images, so the video is a qualitative demonstration, not an evaluation. Run `scripts/demo_video.py` on your own footage to see the model on video it has certainly never seen.
""")
code(r"""
from datasets.base import WEATHER_CLASSES, TIMEOFDAY_CLASSES
clips = sorted(Path(VIDEO_DIR).glob("*.mp4"))
scores = []
for p in clips:
    frame = next(iter_video(p, start_seconds=5.0, max_seconds=0.05))[0]
    pr = predict(model, frame)
    scores.append((p, pr["weather"], pr["timeofday"]))
print(f"scored {len(scores)} clips")

def best(cond):
    cands = [(s[1][1] * s[2][1], s[0]) for s in scores if cond(s)]
    return max(cands)[1] if cands else None

picks = [("Clear day", best(lambda s: s[1][0] == "clear" and s[2][0] == "daytime")),
         ("Rain", best(lambda s: s[1][0] == "rainy")),
         ("Snow", best(lambda s: s[1][0] == "snowy")),
         ("Night", best(lambda s: s[2][0] == "night"))]
picks = [(name, p) for name, p in picks if p is not None]
for name, p in picks:
    print(f"{name:10s} {p.name}")
""")
code(r"""
Path("assets").mkdir(exist_ok=True)
t0 = time.time()
stats = render_video([(str(p), name, 1.0) for name, p in picks], "assets/demo.mp4", model, CHECKPOINT, max_seconds=8.0)
print(f"{stats['frames']} frames, mean network latency {stats['mean_network_ms']:.1f} ms "
      f"({1000 / stats['mean_network_ms']:.1f} FPS), rendered in {time.time() - t0:.0f} s")
print("checkpoint sha256:", stats["sha256"])
print(f"assets/demo.mp4: {Path('assets/demo.mp4').stat().st_size / 2**20:.1f} MB")
""")
code(r"""
# a short, small GIF for the README (GitHub renders GIFs inline but not MP4s in a README)
import imageio.v2 as iio
reader = iio.get_reader("assets/demo.mp4")
frames = [cv2.resize(f, (720, int(f.shape[0] * 720 / f.shape[1])), interpolation=cv2.INTER_AREA)
          for i, f in enumerate(reader) if i % 8 == 0]   # ~4 fps, every frame is a real model output
iio.mimsave("assets/demo.gif", frames, duration=1000 / 4, loop=0)
print(f"assets/demo.gif: {len(frames)} frames, {Path('assets/demo.gif').stat().st_size / 2**20:.1f} MB")
# an even smaller preview embedded in this notebook, so the notebook itself stays small enough for GitHub to render
small = [cv2.resize(f, (480, int(f.shape[0] * 480 / f.shape[1])), interpolation=cv2.INTER_AREA) for f in frames[::2]]
iio.mimsave("assets/demo_preview.gif", small, duration=1000 / 2, loop=0)
print(f"assets/demo_preview.gif: {Path('assets/demo_preview.gif').stat().st_size / 2**20:.1f} MB")
""")
code(r"""
# plays inside Jupyter (the path is relative to this notebook's folder); on GitHub open assets/demo.mp4
HTML('<video src="../assets/demo.mp4" width="960" controls loop muted autoplay></video>')
""")
code(r"""
display(Image("assets/demo_preview.gif"))
""")
md(r"""
### Verifying the video

Re-decode 25 random frames that appear in the video from the original clips, re-run the checkpoint on them, and compare with what the video logged.
""")
code(r"""
r = subprocess.run([sys.executable, "scripts/verify_demo.py", "--provenance", "assets/demo.provenance.json",
                    "--video_dir", VIDEO_DIR, "--checkpoint", CHECKPOINT, "--n", "25"], capture_output=True, text=True)
print(r.stdout if r.stdout else r.stderr[-3000:])
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parent / "WATF-Net_reproduce.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
