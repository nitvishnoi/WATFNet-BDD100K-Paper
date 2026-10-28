"""
Runs the released WATF-Net checkpoint on real driving video and writes an annotated MP4: the
unmodified input frame on the left, the model's prediction on the same frame on the right, and a
footer with the checkpoint's SHA-256, the source file and frame index. A per-frame provenance log
(<out>.provenance.json) is written next to it; scripts/verify_demo.py re-checks it.

    python scripts/demo_video.py --videos my_dashcam.mp4 --out assets/my_demo.mp4
    python scripts/demo_video.py --videos a.mp4 b.mp4 --captions "Highway" "City" --seconds 8
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.visualize import load_model, render_video

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="checkpoints/watfnet_veh-1232.pth")
ap.add_argument("--videos", nargs="+", required=True)
ap.add_argument("--captions", nargs="*", default=None)
ap.add_argument("--start", type=float, default=0.0, help="seconds into each clip")
ap.add_argument("--seconds", type=float, default=10.0, help="seconds per clip")
ap.add_argument("--out", default="assets/demo_custom.mp4")
ap.add_argument("--score_thresh", type=float, default=0.4)
ap.add_argument("--prediction_only", action="store_true", help="omit the side-by-side input frame")
args = ap.parse_args()

captions = args.captions or [Path(v).stem for v in args.videos]
model, _ = load_model(args.checkpoint)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
stats = render_video([(v, c, args.start) for v, c in zip(args.videos, captions)], args.out, model, args.checkpoint,
                     max_seconds=args.seconds, score_thresh=args.score_thresh, side_by_side=not args.prediction_only)
print(f"{args.out}: {stats['frames']} frames, network {stats['mean_network_ms']:.1f} ms/frame, "
      f"checkpoint sha256 {stats['sha256']}")
