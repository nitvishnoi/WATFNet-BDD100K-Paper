"""
Compares a fresh RMT-PPAD-protocol evaluation with the released numbers, prints WATF-Net's rank on
every metric against the models RMT-PPAD re-ran (plus the self-reported YOLOPv2 and UMT-Net
on detection and drivable area), and redraws the ranking figure from the fresh run.
Exits non-zero if any metric differs from the reference by more than --tol.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.make_figures import RANK_COLS, fig_ranking, ranking_table

KEYS = {"map50": "vehicle_map50", "recall": "vehicle_recall_max", "drivable": "drivable_miou",
        "lane_acc": "lane_accuracy", "lane_iou": "lane_iou"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="JSON written by bdd_published_protocols.py")
    ap.add_argument("--reference", default="results/veh-1232/bdd100k_val_full_rmtppad_lane.json")
    ap.add_argument("--out", default="results/reproduced/fig_ranking.pdf")
    ap.add_argument("--tol", type=float, default=0.05, help="max allowed difference, in points")
    ap.add_argument("--no_check", action="store_true", help="skip the comparison (subset runs)")
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())["results"]
    ref = json.loads((ROOT / args.reference).read_text())["results"]["ALL"]
    ours = res["ALL"]

    names, _, ranks, _ = ranking_table(ours)
    ours_ranks = ranks[names.index("WATF-Net (ours)")]
    failed = False
    print(f"{'metric':<16}{'reproduced':>12}{'released':>10}{'rank':>6}")
    for j, (c, label) in enumerate(RANK_COLS):
        v = ours[KEYS[c]]
        rank = int(ours_ranks[j])
        ok = args.no_check or abs(v - ref[KEYS[c]]) <= args.tol
        failed |= not ok
        print(f"{label.replace(chr(10), ' '):<16}{v:>12.2f}{ref[KEYS[c]]:>10.2f}{'#' + str(rank):>6}"
              f"{'' if ok else '   MISMATCH'}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig_ranking(res, out)
    print(f"figure: {out} (+ .png)")
    if failed:
        sys.exit(f"metrics differ from {args.reference} by more than {args.tol}")
    if not args.no_check:
        print("REPRODUCED: every metric matches the released results")


if __name__ == "__main__":
    main()
