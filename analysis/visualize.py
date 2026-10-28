"""
Inference + drawing helpers for WATF-Net qualitative results and demo videos.

    model, cfg = load_model("checkpoints/watfnet_veh-1232.pth")
    pred = predict(model, rgb)              # rgb: HxWx3 uint8, any resolution
    vis = draw(rgb, pred)                   # HxWx3 uint8 overlay
    render_video("clip.mp4", "out.mp4", model, max_seconds=10)

Overlay legend: drivable area -- direct (green) / alternative (blue); lane markings (yellow,
binary lane mask, no instance clustering so it runs at network speed); detections (box colour per
class, label + score); HUD -- the model's own weather / time-of-day prediction and per-frame
network latency.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.base import WEATHER_CLASSES, TIMEOFDAY_CLASSES

DET_CLASSES = ["bike", "bus", "car", "motor", "person", "rider", "traffic light", "traffic sign", "train", "truck"]
DET_COLORS = {  # RGB
    "car": (255, 140, 0), "bus": (255, 60, 60), "truck": (220, 40, 160), "train": (150, 60, 255),
    "person": (0, 220, 255), "rider": (0, 160, 255), "bike": (120, 255, 120), "motor": (60, 200, 60),
    "traffic light": (255, 255, 255), "traffic sign": (200, 200, 200),
}
DRIVABLE_COLORS = {1: (0, 200, 90), 2: (40, 120, 255)}  # direct, alternative (RGB)
LANE_COLOR = (255, 230, 0)


def load_model(checkpoint: str, img_size: int = None, device: str = "cuda"):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ck["config"])
    if img_size:
        cfg.img_h = cfg.img_w = img_size
    model = WATFNet(cfg).to(device).eval()
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    assert not unexpected, unexpected
    return model, cfg


@torch.no_grad()
def predict(model, rgb: np.ndarray, score_thresh: float = 0.4, nms_thresh: float = 0.5,
            lane_thresh: float = 0.5, amp: bool = True) -> dict:
    """Runs the network on one RGB frame at its configured square input and maps every output
    back to the frame's own resolution."""
    H0, W0 = rgb.shape[:2]
    S = model.config.img_h
    dev = next(model.parameters()).device
    x = torch.from_numpy(cv2.resize(rgb, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0)
    x = x.permute(2, 0, 1)[None].contiguous().to(dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = model(x)
        dets = model.detection_head.decode(out.detection_head_outputs, out.detection_anchors,
                                           score_thresh=score_thresh, nms_thresh=nms_thresh)[0]
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    lane = F.interpolate(out.lane_logits.float().sigmoid(), size=(H0, W0), mode="bilinear", align_corners=False)
    driv = F.interpolate(out.drivable_logits.float(), size=(H0, W0), mode="bilinear", align_corners=False)
    scale = torch.tensor([W0 / S, H0 / S, W0 / S, H0 / S], device=dets["boxes"].device)
    w = out.condition.weather_logits.float().softmax(-1)[0]
    t = out.condition.timeofday_logits.float().softmax(-1)[0]
    return {
        "boxes": (dets["boxes"].float() * scale).cpu().numpy(),
        "labels": dets["labels"].cpu().numpy(),
        "scores": dets["scores"].float().cpu().numpy(),
        "lane_mask": (lane[0, 0] > lane_thresh).cpu().numpy(),
        "drivable": driv[0].argmax(0).cpu().numpy().astype(np.uint8),
        "weather": (WEATHER_CLASSES[int(w.argmax())], float(w.max())),
        "timeofday": (TIMEOFDAY_CLASSES[int(t.argmax())], float(t.max())),
        "latency_ms": latency_ms,
    }


def draw(rgb: np.ndarray, pred: dict, hud: bool = True, title: str = None, show_latency: bool = True) -> np.ndarray:
    vis = rgb.astype(np.float32)
    for cls, col in DRIVABLE_COLORS.items():
        m = pred["drivable"] == cls
        vis[m] = 0.55 * vis[m] + 0.45 * np.array(col, np.float32)
    vis = vis.astype(np.uint8)
    lane = pred["lane_mask"].astype(np.uint8)
    lane = cv2.dilate(lane, np.ones((3, 3), np.uint8)) > 0
    vis[lane] = LANE_COLOR

    H, W = vis.shape[:2]
    th = max(1, round(W / 640))
    fs = 0.45 * W / 1280 + 0.15
    for (x1, y1, x2, y2), l, s in zip(pred["boxes"].astype(int), pred["labels"], pred["scores"]):
        name = DET_CLASSES[int(l)]
        col = DET_COLORS[name]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, th + 1)
        if x2 - x1 < 0.045 * W:  # small/distant object: box only, a label would cover its neighbours
            continue
        txt = f"{name} {s:.2f}"
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - tht - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(vis, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)

    if hud:
        lines = [f"weather: {pred['weather'][0]} ({pred['weather'][1]:.0%})",
                 f"time: {pred['timeofday'][0]} ({pred['timeofday'][1]:.0%})"]
        if show_latency:
            lines.append(f"network: {pred['latency_ms']:.0f} ms ({1000 / pred['latency_ms']:.0f} FPS)")
        if title:
            lines.insert(0, title)
        fs2 = 0.6 * W / 1280 + 0.2
        lh = int(30 * fs2 / 0.8)
        box_h = lh * len(lines) + 12
        overlay = vis.copy()
        cv2.rectangle(overlay, (8, 8), (int(430 * fs2 / 0.8), 8 + box_h), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.55, vis, 0.45, 0)
        for i, ln in enumerate(lines):
            cv2.putText(vis, ln, (16, 8 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs2, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def legend_bar(width: int) -> np.ndarray:
    """A strip explaining the overlay colours, appended under video frames and figures."""
    h = 34
    bar = np.full((h, width, 3), 24, np.uint8)
    items = [("drivable (direct)", DRIVABLE_COLORS[1]), ("drivable (alternative)", DRIVABLE_COLORS[2]),
             ("lane markings", LANE_COLOR), ("car", DET_COLORS["car"]), ("truck", DET_COLORS["truck"]),
             ("bus", DET_COLORS["bus"]), ("person", DET_COLORS["person"])]
    x = 10
    for name, col in items:
        cv2.rectangle(bar, (x, 10), (x + 16, 24), col, -1)
        cv2.putText(bar, name, (x + 22, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        x += 32 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    return bar


def iter_video(path: str, max_seconds: float = None, start_seconds: float = 0.0, stride: int = 1):
    """Yields (rgb, frame_index, fps) for real frames decoded from the file."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(start_seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    n = 0
    limit = int(max_seconds * fps) if max_seconds else None
    while True:
        ok, bgr = cap.read()
        if not ok or (limit is not None and n >= limit):
            break
        if n % stride == 0:
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), first + n, fps
        n += 1
    cap.release()


def checkpoint_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _footer(width: int, text: str) -> np.ndarray:
    bar = np.full((26, width, 3), 12, np.uint8)
    cv2.putText(bar, text, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return bar


def _header(width: int, titles) -> np.ndarray:
    bar = np.full((30, width, 3), 12, np.uint8)
    w = width // len(titles)
    for i, t in enumerate(titles):
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(bar, t, (i * w + (w - tw) // 2, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return bar


def render_video(clips, out_path: str, model, checkpoint: str, out_width: int = 1920, max_seconds: float = 10.0,
                 score_thresh: float = 0.4, side_by_side: bool = True):
    """clips: list of (video_path, caption, start_seconds). Writes one H.264 MP4 in which every
    frame is a real decoded video frame (left, untouched) next to the released model's prediction
    on that same frame (right), with a footer naming the checkpoint (SHA-256), clip and frame
    index -- no title cards or synthetic frames. Also writes <out>.provenance.json with one
    record per output frame, so the video can be checked by re-running the checkpoint."""
    import imageio.v2 as iio
    sha = checkpoint_sha256(checkpoint)
    writer, records = None, []
    for path, caption, start in clips:
        for rgb, idx, fps in iter_video(path, max_seconds=max_seconds, start_seconds=start):
            pred = predict(model, rgb, score_thresh=score_thresh)
            right = draw(rgb, pred, title=caption)
            frame = np.hstack([rgb, right]) if side_by_side else right
            h = int(frame.shape[0] * out_width / frame.shape[1]) // 2 * 2
            frame = cv2.resize(frame, (out_width, h), interpolation=cv2.INTER_AREA)
            if side_by_side:  # labels go in a strip above, so the input half stays untouched
                frame = np.vstack([_header(out_width, ["INPUT FRAME (unmodified)", "WATF-Net PREDICTION (same frame)"]), frame])
            foot = (f"model: {Path(checkpoint).name}  sha256 {sha[:16]}  |  source: {Path(path).name}  "
                    f"frame {idx}  t={idx / fps:5.2f}s  |  network {pred['latency_ms']:.0f} ms")
            frame = np.vstack([frame, legend_bar(out_width), _footer(out_width, foot)])
            if frame.shape[0] % 2:
                frame = frame[:-1]
            if writer is None:
                writer = iio.get_writer(out_path, fps=round(fps), codec="libx264", quality=7,
                                        pixelformat="yuv420p", macro_block_size=2)
            writer.append_data(frame)
            records.append({"source": Path(path).name, "frame": idx, "caption": caption,
                            "network_ms": round(pred["latency_ms"], 2),
                            "weather": pred["weather"][0], "timeofday": pred["timeofday"][0],
                            "detections": [{"class": DET_CLASSES[int(l)], "score": round(float(sc), 4),
                                            "box": [round(float(v), 1) for v in b]}
                                           for b, l, sc in zip(pred["boxes"], pred["labels"], pred["scores"])],
                            "lane_pixels": int(pred["lane_mask"].sum()),
                            "drivable_pixels": {"direct": int((pred["drivable"] == 1).sum()),
                                                "alternative": int((pred["drivable"] == 2).sum())}})
    if writer is not None:
        writer.close()
    import json
    Path(out_path).with_suffix(".provenance.json").write_text(json.dumps(
        {"checkpoint": Path(checkpoint).name, "checkpoint_sha256": sha, "score_thresh": score_thresh,
         "input_size": model.config.img_h, "frames": records}, indent=1))
    lat = [r["network_ms"] for r in records]
    return {"frames": len(records), "mean_network_ms": float(np.mean(lat)) if lat else None, "sha256": sha}
