"""Score a WATF-Net checkpoint under the protocols BDD100K results are
PUBLISHED with, so our numbers sit in the same tables as prior work:

  YOLOP-family protocol (YOLOP, HybridNets, YOLOPv2, TwinLiteNet+, A-YOLOM,
  RMT-PPAD; verified against hustvl/YOLOP's paper + lib/core/function.py):
    - detection: single class "vehicle" (car, bus, truck, train merged),
      AP@IoU0.5 with 101-point interpolation and recall at conf 0.1, in
      native 1280x720 coordinates
    - drivable area: direct + alternative merged; mIoU over {background,
      drivable} at the network's letterboxed resolution 640x360 (padding cropped)
    - lane lines: test lanes drawn 2px wide at 1280x720, resized to 640x360
      (linear + threshold, as their loader does); "accuracy" = lane-pixel recall
      (lineAccuracy), IoU of the lane class
  RMT-PPAD lane protocol (Wang et al. 2025): the same 2px test lanes dilated
    with a 7x7 elliptical kernel to the ~8px training width (--lane_gt_dilate 7);
    RMT-PPAD reports its lane numbers at threshold 0.9 and re-scores YOLOP,
    HybridNets, YOLOPX and A-YOLOM under these labels
  BDD100K paper protocol (Yu et al. CVPR 2020, Table 5):
    - drivable area: per-class IoU for direct and alternative, and their mean

Our model runs at its own square input; predictions are resized to the
protocol's resolution. Lane pixels = our lane probability > 0.5 (optionally
multi-scale averaged, as in the lane-multiscale recipe).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.bdd100k import BDD100KDataset
from datasets.base import build_dataloader

NATIVE_W, NATIVE_H = 1280, 720
SEG_W, SEG_H = 640, 360
VEHICLE_IDS = (1, 2, 8, 9)  # bus, car, train, truck in WATF-Net's BDD100K class list


def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def ap50_and_recall(records, n_gt, recall_conf=0.1):
    """records: list of (score, is_tp). YOLOv5-style: 101-point interpolated AP,
    recall read off the PR curve at confidence recall_conf, and the maximum recall
    over the curve -- what YOLOP's evaluate.py actually returns (r[:, r.mean(0).argmax()];
    its pr_score = 0.1 is defined but unused) and what RMT-PPAD reports."""
    if not records or n_gt == 0:
        return 0.0, 0.0, 0.0
    rec = np.array(sorted(records, key=lambda r: -r[0]))
    conf, tp = rec[:, 0], rec[:, 1]
    tpc = np.cumsum(tp)
    recall = tpc / n_gt
    precision = tpc / np.arange(1, len(tp) + 1)
    r_at = float(np.interp(-recall_conf, -conf, recall))
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    ap = float(np.trapezoid(np.interp(x, mrec, mpre), x))
    return ap, r_at, float(recall[-1])


def soft_nms(boxes, scores, sigma, max_det=300, min_score=0.001):
    """Gaussian Soft-NMS (Bodla et al. 2017): overlapping boxes have their score decayed by
    exp(-IoU^2 / sigma) instead of being removed, so adjacent objects (parked cars) survive."""
    from torchvision.ops import box_iou as _box_iou
    sc = scores.clone()
    keep, new_sc = [], []
    for _ in range(min(max_det, sc.numel())):
        i = int(sc.argmax())
        if sc[i] < min_score:
            break
        keep.append(i); new_sc.append(sc[i].clone())
        sc *= torch.exp(-_box_iou(boxes[i:i + 1], boxes)[0] ** 2 / sigma)
        sc[i] = -1
    keep = torch.tensor(keep, dtype=torch.long, device=boxes.device)
    return keep, (torch.stack(new_sc) if new_sc else scores[:0])


def nms_vote(boxes, scores, thresh, max_det=300, vote=False, soft=0.0):
    """NMS; with vote=True each kept box becomes the IoU*score-weighted mean of every
    candidate overlapping it above thresh (YOLOv5 merge-NMS), which pools the
    localization of boxes from several TTA passes instead of discarding them.
    soft > 0 switches to Gaussian Soft-NMS with that sigma (thresh then only sets the vote radius)."""
    from torchvision.ops import nms, box_iou as _box_iou
    if soft:
        keep, kept_sc = soft_nms(boxes, scores, soft, max_det)
        if not vote or not keep.numel():
            return boxes[keep], kept_sc
        w = _box_iou(boxes[keep], boxes)
        w = (w > thresh) * w * scores[None]
        return (w @ boxes) / w.sum(1, keepdim=True), kept_sc
    keep = nms(boxes, scores, thresh)[:max_det]
    if not vote or not keep.numel():
        return boxes[keep], scores[keep]
    w = _box_iou(boxes[keep], boxes)
    w = (w > thresh) * w * scores[None]
    return (w @ boxes) / w.sum(1, keepdim=True), scores[keep]


def vehicle_decode(head, head_outputs, anchors, score_thresh=0.001, nms_thresh=0.6, max_det=300,
                   pre_nms_topk=0, vote=False, soft=0.0):
    """vehicle-decode: decoding for SINGLE-CLASS vehicle evaluation. head.decode() keeps
    a box only if its overall top class is a vehicle and runs NMS per class, so a
    car box whose 'person' score is marginally higher is lost and car/truck
    duplicates on one object both survive. Here each box is scored by its best
    VEHICLE class and NMS runs across vehicle classes jointly."""
    from torchvision.models.detection._utils import BoxCoder
    coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
    scores_all = head_outputs["cls_logits"].sigmoid()[..., list(VEHICLE_IDS)]
    res = []
    for b in range(scores_all.shape[0]):
        boxes = coder.decode_single(head_outputs["bbox_regression"][b], anchors[b])
        sc = scores_all[b].max(dim=-1).values
        k = sc > score_thresh
        boxes, sc = boxes[k], sc[k]
        if pre_nms_topk and sc.numel() > pre_nms_topk:
            # NMS cost grows with the square of the candidate count; at score_thresh 0.001
            # it dominated evaluation time (~0.3 s/image)
            top = sc.topk(pre_nms_topk).indices
            boxes, sc = boxes[top], sc[top]
        if sc.numel():
            boxes, sc = nms_vote(boxes, sc, nms_thresh, max_det, vote, soft)
        res.append((boxes, sc))
    return res


def confusion(gt, pred, n):
    """n x n confusion counts [gt, pred]; np.bincount is ~50x faster than np.add.at on full masks."""
    return np.bincount(gt.ravel().astype(np.int64) * n + pred.ravel(), minlength=n * n).reshape(n, n)


def fourier_lowpass(prob, cutoff):
    """prob: (B, H, W). Keep the low spatial frequencies of each map, H(f) = exp(-f^2 / 2 cutoff^2)
    with f in cycles/pixel, which removes jagged edges and speckle while keeping the smooth lane
    curves. A Gaussian rather than a hard cutoff avoids ringing around the thin lane lines."""
    H, W = prob.shape[-2:]
    fy = torch.fft.fftfreq(H, device=prob.device)[:, None]
    fx = torch.fft.rfftfreq(W, device=prob.device)[None, :]
    gain = torch.exp(-(fx ** 2 + fy ** 2) / (2 * cutoff ** 2))
    return torch.fft.irfft2(torch.fft.rfft2(prob.float()) * gain, s=(H, W)).clamp(0, 1)


def lane_gt_640(polylines, W0, H0, dilate=0):
    m = np.zeros((NATIVE_H, NATIVE_W), np.uint8)
    sx, sy = NATIVE_W / W0, NATIVE_H / H0
    for p in polylines:
        if len(p) < 2:
            continue
        q = np.column_stack([np.asarray(p)[:, 0] * sx, np.asarray(p)[:, 1] * sy]).round().astype(np.int32)
        cv2.polylines(m, [q.reshape(-1, 1, 2)], False, 255, 2)
    if dilate:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    m = cv2.resize(m, (SEG_W, SEG_H), interpolation=cv2.INTER_LINEAR)
    return (m > 1).astype(np.uint8)


def drivable_gt_640(polys, W0, H0):
    m = np.zeros((SEG_H, SEG_W), np.uint8)
    sx, sy = SEG_W / W0, SEG_H / H0
    for cls, val in (("alternative", 2), ("drivable", 1)):
        for c, pts in polys:
            if c == cls and len(pts) >= 3:
                q = np.column_stack([pts[:, 0] * sx, pts[:, 1] * sy]).round().astype(np.int32)
                cv2.fillPoly(m, [q], val)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default="data/bdd100k")
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--ms_sizes", type=int, nargs="*", default=[])
    ap.add_argument("--max_val_samples", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--det_mode", default="top_class", choices=["top_class", "vehicle"],
                    help="top_class = head.decode (original); vehicle = vehicle-aware decoding (vehicle-decode)")
    ap.add_argument("--det_tta", type=int, nargs="*", default=[],
                    help="extra input sizes for detection TTA (boxes pooled, then NMS)")
    ap.add_argument("--nms", type=float, default=0.6, help="detection NMS IoU threshold")
    ap.add_argument("--det_vote", action="store_true",
                    help="box voting (merge-NMS): kept boxes average the overlapping candidates' coordinates")
    ap.add_argument("--soft_nms", type=float, default=0.0,
                    help="Gaussian Soft-NMS sigma for vehicle detection (0 = hard NMS)")
    ap.add_argument("--det_flip", action="store_true", help="detection TTA: add the horizontally flipped image")
    ap.add_argument("--pre_nms_topk", type=int, default=0,
                    help="keep only the k highest-scoring candidates per image before NMS (0 = all)")
    ap.add_argument("--driv_rule", default="argmax", choices=["argmax", "binary"],
                    help="binary = drivable iff p(direct)+p(alt) > p(bg) for the binary metric")
    ap.add_argument("--driv_ms", type=int, nargs="*", default=[], help="extra sizes for drivable prob averaging")
    ap.add_argument("--lane_thresh", type=float, default=0.5)
    ap.add_argument("--lane_dilate", type=int, default=0, help="dilate the predicted lane mask by k px (640x360)")
    ap.add_argument("--lane_gt_dilate", type=int, default=0,
                    help="dilate the 2px GT lanes at 1280x720 with a k x k ellipse (RMT-PPAD protocol: 7)")
    ap.add_argument("--lane_fft_cutoff", type=float, default=0.0,
                    help="smooth the lane probability map with a Gaussian low-pass in the 2D Fourier domain "
                         "before thresholding; cutoff in cycles/pixel at 640x360 (0 = off, Nyquist = 0.5)")
    ap.add_argument("--lane_sweep", type=float, nargs="*", default=[],
                    help="also report overall lane accuracy / IoU at each of these thresholds")
    ap.add_argument("--drivable_gt", default="polygons", choices=["polygons", "official"],
                    help="official = BDD100K's released drivable maps (labels/<split>/<name>_drivable_id.png, "
                         "0 bg / 1 direct / 2 alternative), which published work evaluates against. "
                         "polygons = our own rasterization of the JSON poly2d (Bezier 'C' points drawn as corners).")
    ap.add_argument("--drivable_map_root", default="data/bdd100k/drivable_maps/labels/val")
    ap.add_argument("--group_by", nargs="*", default=[], choices=["weather", "timeofday"],
                    help="Also report every metric per BDD100K weather / time-of-day bucket.")
    ap.add_argument("--json_out", default=None, help="Write all metrics (overall + buckets) as JSON.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ck["config"])
    if args.img_size:
        cfg.img_h = cfg.img_w = args.img_size
    model = WATFNet(cfg).to(args.device).eval()
    model.load_state_dict(ck["model_state_dict"], strict=False)
    S = cfg.img_h

    ds = BDD100KDataset(root=args.data_root, split="val", img_h=S, img_w=S, augment=False,
                        max_samples=args.max_val_samples)
    loader = build_dataloader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # per bucket ("ALL" plus, with --group_by, one per weather / time-of-day value)
    acc = {}

    def bucket(name):
        if name not in acc:
            acc[name] = {"det": [], "n_gt": 0, "n_img": 0,
                         "lane": np.zeros((2, 2), np.int64),    # [gt, pred]
                         "d2": np.zeros((2, 2), np.int64), "d3": np.zeros((3, 3), np.int64)}
        return acc[name]
    sweep_cm = [np.zeros((2, 2), np.int64) for _ in args.lane_sweep]
    gidx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="published-protocol eval"):
            img = batch["image"].to(args.device)
            out = model(img)
            prob = out.lane_logits.sigmoid()
            for sz in args.ms_sizes:
                o = model(F.interpolate(img, size=(sz, sz), mode="bilinear", align_corners=False))
                prob = prob + F.interpolate(o.lane_logits.sigmoid(), size=prob.shape[-2:], mode="bilinear",
                                            align_corners=False)
            prob = prob / (1 + len(args.ms_sizes))
            lane_prob = F.interpolate(prob, size=(SEG_H, SEG_W), mode="bilinear", align_corners=False)[:, 0]
            if args.lane_fft_cutoff:
                lane_prob = fourier_lowpass(lane_prob, args.lane_fft_cutoff)
            lane_p = (lane_prob > args.lane_thresh).cpu().numpy().astype(np.uint8)
            lane_sw = [(lane_prob > t).cpu().numpy().astype(np.uint8) for t in args.lane_sweep]
            if args.lane_dilate:
                kk = np.ones((2 * args.lane_dilate + 1,) * 2, np.uint8)
                lane_p = np.stack([cv2.dilate(m, kk) for m in lane_p])
                lane_sw = [np.stack([cv2.dilate(m, kk) for m in lp]) for lp in lane_sw]
            dprob = F.softmax(out.drivable_logits, 1)
            for sz in args.driv_ms:
                o = model(F.interpolate(img, size=(sz, sz), mode="bilinear", align_corners=False))
                dprob = dprob + F.interpolate(F.softmax(o.drivable_logits, 1), size=dprob.shape[-2:],
                                              mode="bilinear", align_corners=False)
            dprob = F.interpolate(dprob / (1 + len(args.driv_ms)), size=(SEG_H, SEG_W), mode="bilinear",
                                  align_corners=False)
            driv_p = dprob.argmax(1).cpu().numpy()
            driv_bin = ((dprob[:, 1] + dprob[:, 2]) > dprob[:, 0]).cpu().numpy() if args.driv_rule == "binary" \
                else (driv_p > 0)
            if args.det_mode == "vehicle" or args.det_tta or args.det_flip:
                dec = dict(nms_thresh=args.nms, pre_nms_topk=args.pre_nms_topk, vote=args.det_vote,
                           soft=args.soft_nms)
                per = [[(bx * torch.tensor([NATIVE_W / S, NATIVE_H / S] * 2, device=bx.device), sc)]
                       for bx, sc in vehicle_decode(model.detection_head, out.detection_head_outputs,
                                                    out.detection_anchors, **dec)]
                for sz in args.det_tta:
                    o = model(F.interpolate(img, size=(sz, sz), mode="bilinear", align_corners=False))
                    for b, (bx, sc) in enumerate(vehicle_decode(model.detection_head, o.detection_head_outputs,
                                                                o.detection_anchors, **dec)):
                        per[b].append((bx * torch.tensor([NATIVE_W / sz, NATIVE_H / sz] * 2, device=bx.device), sc))
                if args.det_flip:
                    o = model(img.flip(-1))
                    for b, (bx, sc) in enumerate(vehicle_decode(model.detection_head, o.detection_head_outputs,
                                                                o.detection_anchors, **dec)):
                        bx = torch.stack([S - bx[:, 2], bx[:, 1], S - bx[:, 0], bx[:, 3]], 1)
                        per[b].append((bx * torch.tensor([NATIVE_W / S, NATIVE_H / S] * 2, device=bx.device), sc))
                veh = []
                for parts in per:
                    bx = torch.cat([p[0] for p in parts]); sc = torch.cat([p[1] for p in parts])
                    # a second hard NMS over one pass is a no-op, but a second Soft-NMS would decay twice
                    if sc.numel() and (len(parts) > 1 or not args.soft_nms):
                        bx, sc = nms_vote(bx, sc, args.nms, 300, args.det_vote, args.soft_nms)
                    veh.append((bx.cpu().numpy(), sc.cpu().numpy()))
                dets = None
            else:
                dets = model.detection_head.decode(out.detection_head_outputs, out.detection_anchors,
                                                   score_thresh=0.001, nms_thresh=args.nms, max_detections=300)
            for b in range(img.shape[0]):
                s = ds.samples[gidx + b]
                bks = [bucket("ALL")] + [bucket(f"{g}:{s.get(g, 'undefined')}") for g in args.group_by]
                for bk in bks:
                    bk["n_img"] += 1
                with __import__("PIL").Image.open(s["img_path"]) as im:
                    W0, H0 = im.size
                # lanes
                g = lane_gt_640(s["lane_polylines"], W0, H0, args.lane_gt_dilate)
                for bk in bks:
                    bk["lane"] += confusion(g, lane_p[b], 2)
                for cm, lp in zip(sweep_cm, lane_sw):
                    cm += confusion(g, lp[b], 2)
                # drivable
                if args.drivable_gt == "official":
                    off = cv2.imread(str(Path(args.drivable_map_root) / f"{Path(s['img_path']).stem}_drivable_id.png"),
                                     cv2.IMREAD_GRAYSCALE)
                    gd = cv2.resize(off, (SEG_W, SEG_H), interpolation=cv2.INTER_NEAREST)
                else:
                    gd = drivable_gt_640(s["drivable_polygons"], W0, H0)
                for bk in bks:
                    bk["d3"] += confusion(gd, driv_p[b], 3)
                    bk["d2"] += confusion(gd > 0, driv_bin[b].astype(np.int64), 2)
                # detection (vehicle class only), native coords
                gtb = np.array([bx for bx, l in zip(s["boxes"], s["box_labels"]) if l in VEHICLE_IDS],
                               dtype=np.float64).reshape(-1, 4)
                gtb *= np.array([NATIVE_W / W0, NATIVE_H / H0] * 2)
                for bk in bks:
                    bk["n_gt"] += len(gtb)
                if dets is None:
                    pb, ps = veh[b]
                else:
                    d = dets[b]
                    keep = torch.isin(d["labels"], torch.tensor(VEHICLE_IDS, device=d["labels"].device))
                    pb = d["boxes"][keep].cpu().numpy() * np.array([NATIVE_W / S, NATIVE_H / S] * 2)
                    ps = d["scores"][keep].cpu().numpy()
                order = np.argsort(-ps)
                pb, ps = pb[order], ps[order]
                matched = np.zeros(len(gtb), bool)
                ious = box_iou(pb, gtb) if len(pb) and len(gtb) else np.zeros((len(pb), 0))
                for i in range(len(pb)):
                    j = int(np.argmax(ious[i])) if ious.shape[1] else -1
                    hit = j >= 0 and ious[i, j] >= 0.5 and not matched[j]
                    if hit:
                        matched[j] = True
                    for bk in bks:
                        bk["det"].append((float(ps[i]), 1.0 if hit else 0.0))
            gidx += img.shape[0]

    iou = lambda cm: np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm) + 1e-12)

    def metrics(bk):
        ap50, rec, rec_max = ap50_and_recall(bk["det"], bk["n_gt"])
        d2, d3 = iou(bk["d2"]), iou(bk["d3"])
        return {"n_images": bk["n_img"], "n_gt_vehicles": bk["n_gt"],
                "vehicle_map50": 100 * ap50, "vehicle_recall": 100 * rec,
                "vehicle_recall_max": 100 * rec_max,
                "drivable_miou": 100 * d2.mean(),
                "lane_accuracy": 100 * bk["lane"][1, 1] / max(bk["lane"][1].sum(), 1),
                "lane_iou": 100 * iou(bk["lane"])[1],
                "drivable_direct": 100 * d3[1], "drivable_alternative": 100 * d3[2],
                "drivable_3class_mean": 100 * (d3[1] + d3[2]) / 2}

    results = {k: metrics(v) for k, v in acc.items()}
    sweep = {f"{t:g}": {"lane_accuracy": 100 * cm[1, 1] / max(cm[1].sum(), 1), "lane_iou": 100 * iou(cm)[1]}
             for t, cm in zip(args.lane_sweep, sweep_cm)}
    m = results["ALL"]
    n_gt_veh = m["n_gt_vehicles"]
    ap50, rec = m["vehicle_map50"] / 100, m["vehicle_recall"] / 100
    lane_acc, lane_iou = m["lane_accuracy"] / 100, m["lane_iou"] / 100
    d2, d3 = iou(acc["ALL"]["d2"]), iou(acc["ALL"]["d3"])
    print(f"\n== {args.checkpoint} @ {S}" + (f" + ms {args.ms_sizes}" if args.ms_sizes else "") + f" ({gidx} val images)")
    print("YOLOP-family protocol:")
    print(f"  vehicle detection  mAP50={100 * ap50:.1f}  recall@0.1={100 * rec:.1f}  "
          f"recall(max, YOLOP/RMT-PPAD)={m['vehicle_recall_max']:.1f}  (n_gt={n_gt_veh})")
    print(f"  drivable (binary)  mIoU={100 * d2.mean():.1f}  (bg {100 * d2[0]:.1f}, drivable {100 * d2[1]:.1f})")
    print(f"  lane (2px GT{f', dilated {args.lane_gt_dilate}' if args.lane_gt_dilate else ''})  "
          f"accuracy={100 * lane_acc:.1f}  IoU={100 * lane_iou:.1f}")
    for t, r in sweep.items():
        print(f"    lane @ thr {t:<5} accuracy={r['lane_accuracy']:.1f}  IoU={r['lane_iou']:.1f}")
    print("BDD100K paper protocol:")
    print(f"  drivable 3-class   direct={100 * d3[1]:.1f}  alternative={100 * d3[2]:.1f}  mean={100 * (d3[1] + d3[2]) / 2:.1f}")
    for g in args.group_by:
        print(f"\nper {g}:  {'images':>13} {'mAP50':>6} {'recall':>6} {'driv':>6} {'laneAcc':>7} {'laneIoU':>7} {'3cls':>6}")
        rows = [(k.split(":", 1)[1], r) for k, r in results.items() if k.startswith(g + ":")]
        for k, r in sorted(rows, key=lambda kv: -kv[1]["n_images"]):
            print(f"  {k:<16} {r['n_images']:6d} {r['vehicle_map50']:6.1f} {r['vehicle_recall']:6.1f} "
                  f"{r['drivable_miou']:6.1f} {r['lane_accuracy']:7.1f} {r['lane_iou']:7.1f} {r['drivable_3class_mean']:6.1f}")
    if args.json_out:
        import json
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "img_size": S, "args": vars(args), "results": results,
                       **({"lane_sweep": sweep} if sweep else {})}, f, indent=2)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
