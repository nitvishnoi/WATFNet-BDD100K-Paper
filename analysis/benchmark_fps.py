"""
Inference-speed benchmark for a WATF-Net checkpoint (for the vehicle-deployment question).

Times, at batch 1 on the current GPU, with CUDA synchronisation around every timed region:
  1. network forward pass alone (fp32 and autocast fp16 / bf16),
  2. + detection decode (score threshold + NMS on the GPU),
  3. lane instance extraction on the CPU (embedding mean-shift + centerline trace, the same code
     as the official CULane/TuSimple exporters) on real model outputs,
at one or more input resolutions. Reports mean / p50 / p95 latency and FPS. Run on an otherwise
idle GPU -- a concurrent training job makes every number meaningless.

Usage:
    python analysis/benchmark_fps.py --checkpoint checkpoints/trial82_drivhead_on81/epoch1.pth \\
        --sizes 1120 896 672 518
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import WATFNetConfig
from models.watfnet import WATFNet
from analysis.export_culane_predictions import _instances_to_lanes


def _stats(ms: list) -> str:
    a = np.array(ms)
    return (f"mean {a.mean():7.1f} ms  p50 {np.percentile(a, 50):7.1f}  p95 {np.percentile(a, 95):7.1f}  "
            f"-> {1000.0 / a.mean():6.1f} FPS")


def time_cuda(fn, warmup: int, iters: int) -> list:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="Square input sizes (multiples of the patch size).")
    ap.add_argument("--image", default="data/bdd100k/images_100k/100k/val/b1c66a42-6f7d68ca.jpg",
                    help="Real frame for the CPU post-processing timing.")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--cpu_iters", type=int, default=20)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU benchmark"

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ckpt["config"])
    sizes = args.sizes or [cfg.img_h]
    print(f"{args.checkpoint}  backbone={cfg.backbone.name}  GPU={torch.cuda.get_device_name(0)}")

    img_bgr = cv2.imread(args.image)
    assert img_bgr is not None, f"cannot read {args.image}"
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    for size in sizes:
        cfg.img_h = cfg.img_w = size
        model = WATFNet(cfg).cuda().eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        x = torch.from_numpy(cv2.resize(img, (size, size)).astype(np.float32) / 255.0) \
            .permute(2, 0, 1)[None].contiguous().cuda()
        print(f"\n== {size}x{size}  ({n_params:.1f}M params)")

        with torch.no_grad():
            print(f"  forward fp32           {_stats(time_cuda(lambda: model(x), args.warmup, args.iters))}")
            for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                def fwd(dt=dt):
                    with torch.autocast("cuda", dtype=dt):
                        return model(x)
                print(f"  forward {name}           {_stats(time_cuda(fwd, args.warmup, args.iters))}")

            def fwd_decode():
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x)
                return model.detection_head.decode(out.detection_head_outputs, out.detection_anchors,
                                                   score_thresh=0.35, nms_thresh=0.5)
            print(f"  fp16 + det decode/NMS  {_stats(time_cuda(fwd_decode, args.warmup, args.iters))}")
            peak = torch.cuda.max_memory_allocated() / 2**20

            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            lane = (out.lane_logits.float().sigmoid() > 0.5).squeeze(1)[0].cpu().numpy().astype(np.uint8)
            emb = out.lane_embeddings[0].float().cpu().numpy() if out.lane_embeddings is not None else None
        use_emb = emb is not None
        bw = 1.5 * cfg.lane.embed_delta_v
        cpu_ms = []
        for i in range(args.cpu_iters):
            t0 = time.perf_counter()
            lanes = _instances_to_lanes(lane, emb, use_emb, bw, i, 0, 0, 0.0, 1.0, 1.0)
            cpu_ms.append((time.perf_counter() - t0) * 1000.0)
        print(f"  lane clustering (CPU)  {_stats(cpu_ms)}  [{len(lanes)} lanes, {int(lane.sum())} lane px]")
        print(f"  peak GPU memory        {peak:.0f} MiB")
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
