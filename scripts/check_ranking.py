"""
Compares a fresh evaluation with the released numbers for one lane protocol of Fig. 2, prints
WATF-Net's rank on every metric and redraws that panel from the fresh run:
  --protocol wide   RMT-PPAD's protocol (~8 px test lanes), against RMT-PPAD's re-evaluation (Fig. 2a)
  --protocol thin   YOLOP-family protocol (2 px test lanes), against each paper's own numbers (Fig. 2b)
Exits non-zero if any metric differs from the reference by more than --tol.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.make_figures import RANK_COLS, RANKING, fig_ranking, ranking_table

KEYS = {"map50": "vehicle_map50", "recall": "vehicle_recall_max", "drivable": "drivable_miou",
        "lane_acc": "lane_accuracy", "lane_iou": "lane_iou"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="JSON written by bdd_published_protocols.py")
    ap.add_argument("--protocol", default="thin", choices=list(RANKING))
    ap.add_argument("--reference", default=None, help="default: the released results for --protocol")
    ap.add_argument("--out", default=None, help="default: results/reproduced/fig_ranking_<protocol>.pdf")
    ap.add_argument("--tol", type=float, default=0.05, help="max allowed difference, in points")
    ap.add_argument("--no_check", action="store_true", help="skip the comparison (subset runs)")
    args = ap.parse_args()
    args.reference = args.reference or RANKING[args.protocol]["results"]
    args.out = args.out or f"results/reproduced/fig_ranking_{args.protocol}.pdf"
    res = json.loads(Path(args.results).read_text())["results"]
    ref = json.loads((ROOT / args.reference).read_text())["results"]["ALL"]
    ours = res["ALL"]

    names, _, ranks, _ = ranking_table(ours, args.protocol)
    ours_ranks = ranks[names.index(RANKING[args.protocol]["ours"])]
    print(f"== {RANKING[args.protocol]['title']}")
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
    fig_ranking(res, out, args.protocol)
    print(f"figure: {out} (+ .png)")
    if failed:
        sys.exit(f"metrics differ from {args.reference} by more than {args.tol}")
    if not args.no_check:
        print("REPRODUCED: every metric matches the released results")


if __name__ == "__main__":
    main()
