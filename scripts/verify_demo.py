"""
Checks that a demo video's annotations really come from the released checkpoint. Re-decodes
frames listed in <video>.provenance.json from the original clips, re-runs the checkpoint (whose
SHA-256 must match the log), and compares what it predicts now with what the video recorded:
detections matched one-to-one by class at IoU >= 0.9, lane and drivable pixel counts within 2%.
fp16 GPU inference is not bit-exact, hence tolerances rather than equality.

    python scripts/verify_demo.py --provenance assets/demo.provenance.json --video_dir <clip folder> --n 25
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.visualize import load_model, predict, checkpoint_sha256, DET_CLASSES


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provenance", default="assets/demo.provenance.json")
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--checkpoint", default="checkpoints/watfnet_veh-1232.pth")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    log = json.loads(Path(args.provenance).read_text())
    sha = checkpoint_sha256(args.checkpoint)
    print(f"checkpoint sha256 {sha}\n  video logged {log['checkpoint_sha256']}  ->",
          "MATCH" if sha == log["checkpoint_sha256"] else "MISMATCH")
    model, _ = load_model(args.checkpoint)
    frames = random.Random(args.seed).sample(log["frames"], min(args.n, len(log["frames"])))
    ok_all = sha == log["checkpoint_sha256"]
    for rec in frames:
        cap = cv2.VideoCapture(str(Path(args.video_dir) / rec["source"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, rec["frame"])
        good, bgr = cap.read()
        cap.release()
        assert good, f"cannot decode {rec['source']} frame {rec['frame']}"
        p = predict(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), score_thresh=log["score_thresh"])
        now = [(DET_CLASSES[int(l)], b) for b, l in zip(p["boxes"], p["labels"])]
        unmatched, used = 0, set()
        for d in rec["detections"]:
            cands = [i for i, (c, b) in enumerate(now) if c == d["class"] and i not in used and iou(b, d["box"]) >= 0.9]
            if cands:
                used.add(cands[0])
            else:
                unmatched += 1
        extra = len(now) - len(used)
        rel = lambda a, b: abs(a - b) / max(b, 1)
        lane_d = rel(int(p["lane_mask"].sum()), rec["lane_pixels"])
        driv_d = rel(int((p["drivable"] > 0).sum()), sum(rec["drivable_pixels"].values()))
        # borderline detections (score near the threshold) may flip in fp16; allow one
        ok = unmatched + extra <= 1 and lane_d <= 0.02 and driv_d <= 0.02
        ok_all &= ok
        print(f"  {rec['source']:>10s} frame {rec['frame']:4d}: {len(rec['detections']):2d} logged / {len(now):2d} now, "
              f"unmatched {unmatched}, extra {extra}, lane px diff {100 * lane_d:.2f}%, drivable px diff {100 * driv_d:.2f}%"
              f"  {'OK' if ok else 'DIFF'}")
    print("VERIFIED: every sampled frame reproduces from the checkpoint" if ok_all else "NOT VERIFIED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
