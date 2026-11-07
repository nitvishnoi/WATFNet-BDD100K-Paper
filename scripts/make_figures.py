"""
Builds every figure used by the paper and the notebook from the evaluation outputs, so the two
can never disagree:

  paper/figures/fig_comparison.pdf   WATF-Net vs published BDD100K multi-task models (3 metrics)
  paper/figures/fig_resolution.pdf   development path: metrics vs input resolution
  paper/figures/fig_conditions.pdf   per-weather and per-time-of-day results (needs the eval JSON)
  paper/figures/fig_qualitative.jpg  predictions on validation images from six conditions (needs GPU)
  paper/figures/fig_ranking_{wide,thin}.pdf  per-metric rank of every model, wide and 2 px test lanes (+ .png)

Usage:
    python scripts/make_figures.py --results results/veh-1232/bdd100k_val_full.json \\
        --checkpoint checkpoints/watfnet_veh-1232.pth
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType, not Type 3: PaperPlaza/IEEE PDF checks reject Type 3 fonts
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Colours: reference data-viz palette, light mode. One accent for WATF-Net, recessive neutral for
# everything else -- emphasis, not identity; every bar is also named on its axis.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e2dc"
ACCENT = "#2a78d6"
NEUTRAL = "#b9b6ad"

# Self-reported numbers from each paper (YOLOP-family protocol on BDD100K val); None = not reported
# under this protocol. Recall is YOLOP's definition, the maximum along the PR curve. RMT-PPAD's lane
# numbers are scored against test lanes dilated to the training width, so they sit in RMTPPAD_PROTOCOL.
# TwinLiteNet(+) have no detection head. TwinLiteNet's lane accuracy is from the TwinLiteNet+ paper
# (Table 3); A-YOLOM's lane accuracy is class-balanced accuracy. UMT-Net (IEEE T-IV, vol. 9 no. 1,
# Jan 2024) is paywalled: its row is from the arXiv:2508.00917 survey (Table VII), whose YOLOP row
# matches YOLOP's own Table 3 (70.50 / 26.20), and agrees with UF-Net's citation of it.
PUBLISHED = {
    "YOLOP":         {"pub": "Aug 2021", "map50": 76.5, "recall": 89.2, "drivable": 91.5, "lane_acc": 70.5, "lane_iou": 26.2},
    "HybridNets":    {"pub": "Mar 2022", "map50": 77.3, "recall": 92.8, "drivable": 90.5, "lane_acc": 85.4, "lane_iou": 31.6},
    "YOLOPv2":       {"pub": "Aug 2022", "map50": 83.4, "recall": 91.1, "drivable": 93.2, "lane_acc": 87.3, "lane_iou": 27.2},
    "TwinLiteNet":   {"pub": "Jul 2023", "map50": None, "recall": None, "drivable": 91.3, "lane_acc": 77.8, "lane_iou": 31.1},
    "A-YOLOM (n)":   {"pub": "Oct 2023", "map50": 78.0, "recall": 85.3, "drivable": 90.5, "lane_acc": 81.3, "lane_iou": 28.2},
    "UMT-Net":       {"pub": "Jan 2024", "map50": 79.6, "recall": 92.4, "drivable": 94.1, "lane_acc": 77.1, "lane_iou": 28.5},
    "TwinLiteNet+":  {"pub": "Mar 2024", "map50": None, "recall": None, "drivable": 92.9, "lane_acc": 81.9, "lane_iou": 34.2},
    "RMT-PPAD":      {"pub": "Aug 2025", "map50": 84.9, "recall": 95.4, "drivable": 92.6, "lane_acc": None, "lane_iou": None},
}

# RMT-PPAD's Table III: every model re-run by the RMT-PPAD authors with the 2 px test lanes dilated
# (7x7 ellipse) to the ~8 px training width.
RMTPPAD_PROTOCOL = {
    "YOLOP":       {"map50": 76.4, "recall": 88.5, "drivable": 89.0, "lane_acc": 79.8, "lane_iou": 44.0},
    "HybridNets":  {"map50": 77.2, "recall": 93.5, "drivable": 91.0, "lane_acc": 82.7, "lane_iou": 52.0},
    "YOLOPX":      {"map50": 83.3, "recall": 93.7, "drivable": 90.9, "lane_acc": 79.1, "lane_iou": 52.1},
    "A-YOLOM (n)": {"map50": 78.0, "recall": 85.3, "drivable": 90.5, "lane_acc": 77.2, "lane_iou": 45.6},
    "A-YOLOM (s)": {"map50": 81.1, "recall": 86.9, "drivable": 91.0, "lane_acc": 80.7, "lane_iou": 49.7},
    "RMT-PPAD":    {"map50": 84.9, "recall": 95.4, "drivable": 92.6, "lane_acc": 84.7, "lane_iou": 56.8},
}

# Development path of the released model (full 10k val, YOLOP-family protocol). Detection with
# NMS 0.6 before nms-tune and 0.5 after; drivable vs polygon-rasterised labels before drivmap-896 and
# the official maps after -- the paper's Table III states both changes.
DEV_PATH = [  # (input, label, map50, drivable, lane_iou)
    (672, "res-672", 78.9, 91.4, 38.1),
    (784, "res-784", 80.9, 91.7, 39.4),
    (896, "full-896", 83.3, 93.0, 39.6),
    (1008, "driv-1008", 83.9, 92.9, 39.2),
    (1120, "driv-1120", 84.2, 93.1, 39.1),
    (1232, "veh-1232", 84.8, 93.1, 38.0),
]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_comparison(ours: dict, out: Path):
    metrics = [("map50", "Vehicle mAP@0.5"), ("drivable", "Drivable-area mIoU"), ("lane_iou", "Lane-line IoU")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), facecolor=SURFACE)
    for ax, (k, title) in zip(axes, metrics):
        rows = [(n, v[k]) for n, v in PUBLISHED.items() if v[k] is not None] + [("WATF-Net (ours)", ours[k])]
        rows.sort(key=lambda r: r[1])
        names, vals = zip(*rows)
        colors = [ACCENT if n.startswith("WATF") else NEUTRAL for n in names]
        y = np.arange(len(rows))
        lo = min(vals) - 3
        ax.set_xlim(lo, max(vals) + 2.2)
        # dot plot: values sit within a few points, so bars on a cut baseline would exaggerate gaps
        ax.hlines(y, lo, vals, color=GRID, linewidth=0.8)
        ax.scatter(vals, y, s=[64 if n.startswith("WATF") else 40 for n in names], c=colors,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_yticks(y, names, fontsize=7.5, color=INK)
        for yi, v, n in zip(y, vals, names):
            ax.text(v + 0.45, yi, f"{v:.1f}", va="center", fontsize=7,
                    color=INK if n.startswith("WATF") else INK_2,
                    fontweight="bold" if n.startswith("WATF") else "normal")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, facecolor=SURFACE, dpi=200)
    plt.close(fig)


def fig_resolution(out: Path):
    res = [r[0] for r in DEV_PATH]
    panels = [(2, "Vehicle mAP@0.5"), (3, "Drivable-area mIoU"), (4, "Lane-line IoU")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), facecolor=SURFACE)
    for ax, (i, title) in zip(axes, panels):
        vals = [r[i] for r in DEV_PATH]
        ax.plot(res, vals, color=ACCENT, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        for x, v, r in zip(res, vals, DEV_PATH):
            if r[1] in ("res-672", "veh-1232"):
                ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=7, color=INK)
        ax.set_xticks(res, [str(r) for r in res], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("input size (px)", fontsize=7.5, color=INK_2)
        pad = (max(vals) - min(vals)) * 0.35 + 0.3
        ax.set_ylim(min(vals) - pad, max(vals) + pad)
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, facecolor=SURFACE, dpi=200)
    plt.close(fig)


def fig_conditions(results: dict, out: Path):
    groups = [("weather", "Weather"), ("timeofday", "Time of day")]
    metrics = [("vehicle_map50", "mAP@0.5"), ("drivable_miou", "Drivable mIoU"), ("lane_iou", "Lane IoU")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [6, 3]})
    for gi, (g, gname) in enumerate(groups):
        rows = [(k.split(":", 1)[1], v) for k, v in results.items()
                if k.startswith(g + ":") and not k.endswith("undefined")]
        rows.sort(key=lambda kv: kv[1]["n_images"])
        labels = [f"{k}  (n={v['n_images']:,})" for k, v in rows]
        for mi, (m, mname) in enumerate(metrics):
            ax = axes[gi, mi]
            vals = [v[m] for _, v in rows]
            overall = results["ALL"][m]
            y = np.arange(len(rows))
            lo = min(vals + [overall]) - 4
            ax.set_xlim(lo, max(vals + [overall]) + 3)
            ax.axvline(overall, color=INK_2, linewidth=1, linestyle=(0, (3, 2)))
            ax.hlines(y, lo, vals, color=GRID, linewidth=0.8)
            ax.scatter(vals, y, s=46, c=ACCENT, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            ax.set_yticks(y, labels if mi == 0 else [""] * len(rows), fontsize=7.5, color=INK)
            for yi, v in zip(y, vals):
                ax.text(v + 0.5, yi, f"{v:.1f}", va="center", fontsize=7, color=INK_2)
            if gi == 0:
                ax.set_title(mname, fontsize=9, color=INK, loc="left")
            style(ax)
        axes[gi, 0].set_ylabel(gname, fontsize=8.5, color=INK)
    fig.text(0.99, 0.005, "dashed line = all 10,000 validation images", ha="right", fontsize=7, color=INK_2)
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor=SURFACE, dpi=200)
    plt.close(fig)


# blue ordinal ramp for ranks, #1 darkest; white text on the five darkest steps
RANK_RAMP = ["#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec",
             "#86b6ef", "#9ec5f4"]
RANK_COLS = [("map50", "Vehicle\nmAP@0.5"), ("recall", "Recall"), ("drivable", "Drivable\nmIoU"),
             ("lane_acc", "Lane\naccuracy"), ("lane_iou", "Lane\nIoU")]


# The two ranking figures (Fig. 2): "wide" = RMT-PPAD's protocol (test lanes dilated to ~8 px; every
# row but WATF-Net is RMT-PPAD's re-evaluation, its Table III), "thin" = YOLOP-family protocol (2 px
# test lanes; every row but WATF-Net is that paper's own number, Table II). Same released checkpoint
# in both; only the lane ground truth and WATF-Net's lane threshold differ.
RANKING = {
    "wide": {"title": "(a) Wide test lanes (~8 px): RMT-PPAD's re-evaluation",
             "ours": "WATF-Net (ours)\nveh-1232, lane thr 0.125",
             "results": "results/veh-1232/bdd100k_val_full_rmtppad_lane.json"},
    "thin": {"title": "(b) 2 px test lanes: each paper's own numbers",
             "ours": "WATF-Net (ours)\nveh-1232, lane thr 0.5",
             "results": "results/veh-1232/bdd100k_val_full.json"},
}
# Models RMT-PPAD did not re-evaluate, added to the wide figure on detection and drivable area only
# (their own numbers share that protocol; their 2 px lane numbers do not, so those cells stay empty).
RANK_SELF_REPORTED = ("YOLOPv2", "UMT-Net")
RANK_SHARED_COLS = ("map50", "recall", "drivable")


def ranking_table(r: dict, protocol: str):
    """(names, values, ranks, n_main) for one panel of Fig. 2. Values are rounded to the reported one
    decimal and ties share a rank; a metric not reported (or not comparable) is NaN with rank 0. The
    first n_main rows are the protocol's own table plus WATF-Net; in "wide" the self-reported models
    follow, marked with a dagger."""
    src = RMTPPAD_PROTOCOL if protocol == "wide" else PUBLISHED
    table = {n: {c: v[c] for c, _ in RANK_COLS} for n, v in src.items()} | {RANKING[protocol]["ours"]: {
        "map50": r["vehicle_map50"], "recall": r["vehicle_recall_max"], "drivable": r["drivable_miou"],
        "lane_acc": r["lane_accuracy"], "lane_iou": r["lane_iou"]}}
    n_main = len(table)
    if protocol == "wide":
        for n in RANK_SELF_REPORTED:
            table[f"{n}\u2020"] = {c: PUBLISHED[n][c] if c in RANK_SHARED_COLS else None for c, _ in RANK_COLS}
    names = list(table)
    vals = np.array([[np.nan if table[n][c] is None else round(table[n][c], 1) for c, _ in RANK_COLS]
                     for n in names])
    ranks = np.where(np.isnan(vals), 0, 1 + (vals[None, :, :] > vals[:, None, :]).sum(1))
    return names, vals, ranks, n_main


def fig_ranking(res: dict, out: Path, protocol: str):
    """One panel of Fig. 2: rank of every model on every metric under one lane protocol. Rows are in
    the source table's order with WATF-Net last (an average rank would favour papers that report
    fewer metrics); in "wide" the self-reported models follow below a gap."""
    names, vals, ranks, n_main = ranking_table(res["ALL"], protocol)
    ys = [i + (0.4 if i >= n_main else 0) for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(3.5, 0.33 * (ys[-1] + 1) + 0.75), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for y, k in zip(ys, range(len(names))):
        ours = names[k].startswith("WATF")
        for j in range(len(RANK_COLS)):
            rk = int(ranks[k, j])
            ax.add_patch(plt.Rectangle((j + 0.04, y + 0.04), 0.92, 0.92,
                                       facecolor=RANK_RAMP[rk - 1] if rk else GRID,
                                       edgecolor=SURFACE, linewidth=1.5))
            ax.text(j + 0.5, y + 0.5, f"#{rk}\n{vals[k, j]:.1f}" if rk else "\u2013", ha="center",
                    va="center", fontsize=6.5, color="#ffffff" if 0 < rk <= 5 else INK_2 if not rk else INK,
                    fontweight="bold" if ours else "normal", linespacing=1.1)
    ax.set_xlim(0, len(RANK_COLS))
    ax.set_ylim(ys[-1] + 1, 0)
    ax.set_xticks(np.arange(len(RANK_COLS)) + 0.5, [l for _, l in RANK_COLS], fontsize=6.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(np.array(ys) + 0.5, names, fontsize=7)
    for t in ax.get_yticklabels():
        ours = t.get_text().startswith("WATF")
        t.set_color(INK if ours else INK_2)
        t.set_fontweight("bold" if ours else "normal")
        if ours:
            t.set_fontsize(6.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.22 / fig.get_figheight()))
    fig.text(0.01, 1 - 0.04 / fig.get_figheight(), RANKING[protocol]["title"], ha="left", va="top",
             fontsize=7.5, color=INK)
    fig.savefig(out, facecolor=SURFACE, dpi=200)
    fig.savefig(out.with_suffix(".png"), facecolor=SURFACE, dpi=200)
    plt.close(fig)


def pick_condition_images(data_root: Path, n_scan: int = 4000):
    """First validation image (sorted by name) for each showcase condition."""
    want = [("clear", "daytime", "Clear day"), ("rainy", None, "Rain"), ("snowy", None, "Snow"),
            ("foggy", None, "Fog"), (None, "night", "Night"), (None, "dawn/dusk", "Dawn / dusk")]
    labels = sorted((data_root / "labels" / "100k" / "val").glob("*.json"))[:n_scan]
    picks = {}
    for lf in labels:
        a = json.loads(lf.read_text()).get("attributes", {})
        for w, t, name in want:
            if name in picks:
                continue
            if (w is None or a.get("weather") == w) and (t is None or a.get("timeofday") == t):
                picks[name] = data_root / "images_100k" / "100k" / "val" / f"{lf.stem}.jpg"
    return [(name, picks[name]) for _, _, name in want if name in picks]


def fig_qualitative(checkpoint: str, data_root: Path, out: Path):
    import cv2
    from analysis.visualize import load_model, predict, draw, legend_bar
    model, _ = load_model(checkpoint)
    tiles = []
    for name, path in pick_condition_images(data_root):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        tiles.append(cv2.resize(draw(rgb, predict(model, rgb), title=name, show_latency=False), (960, 540), interpolation=cv2.INTER_AREA))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    grid = np.vstack(rows + [legend_bar(rows[0].shape[1])])
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _fmt(v, best=False):
    if v is None:
        return "--"
    return f"\\textbf{{{v:.1f}}}" if best else f"{v:.1f}"


def write_tables(res: dict, lane_op: dict, rmt: dict, out: Path):
    """tab_main.tex (published comparison), tab_rmtppad.tex (RMT-PPAD's wide-lane protocol) and
    tab_conditions.tex (per weather / time of day)."""
    a = res["ALL"]
    # lane accuracy/IoU trade off through the binarization threshold, so each operating point is its
    # own row rather than mixing the two in one
    ours_rows = [
        ("WATF-Net, thr 0.5", {"map50": a["vehicle_map50"], "recall": a["vehicle_recall_max"],
                               "drivable": a["drivable_miou"], "lane_acc": a["lane_accuracy"], "lane_iou": a["lane_iou"]}),
        ("WATF-Net, thr 0.3 +2\\,px", {"map50": a["vehicle_map50"], "recall": a["vehicle_recall_max"],
                                      "drivable": a["drivable_miou"], "lane_acc": lane_op["lane_accuracy"],
                                      "lane_iou": lane_op["lane_iou"]}),
    ]
    cols = ["map50", "recall", "drivable", "lane_acc", "lane_iou"]
    best = {c: max([v[c] for v in PUBLISHED.values() if v[c] is not None]
                   + [r[c] for _, r in ours_rows if r[c] is not None]) for c in cols}
    lines = []
    for name, v in PUBLISHED.items():
        label = f"{name} ({v['pub']})"
        lines.append(f"{label} & " + " & ".join(_fmt(v[c], v[c] == best[c]) for c in cols) + r" \\")
    lines.append(r"\midrule")
    for name, r in ours_rows:
        lines.append(f"{name} & " + " & ".join(_fmt(r[c], r[c] is not None and r[c] == best[c]) for c in cols) + r" \\")
    (out / "tab_main.tex").write_text("\n".join(lines) + "\n")

    r = rmt["ALL"]
    ours = {"map50": r["vehicle_map50"], "recall": r["vehicle_recall_max"], "drivable": r["drivable_miou"],
            "lane_acc": r["lane_accuracy"], "lane_iou": r["lane_iou"]}
    best = {c: max([v[c] for v in RMTPPAD_PROTOCOL.values()] + [ours[c]]) for c in cols}
    lines = [f"{name} & " + " & ".join(_fmt(v[c], v[c] == best[c]) for c in cols) + r" \\"
             for name, v in RMTPPAD_PROTOCOL.items()]
    lines.append(r"\midrule")
    lines.append("WATF-Net & " + " & ".join(_fmt(ours[c], ours[c] == best[c]) for c in cols) + r" \\")
    (out / "tab_rmtppad.tex").write_text("\n".join(lines) + "\n")

    rows = []
    for g, gname in (("weather", "Weather"), ("timeofday", "Time of day")):
        items = sorted([(k.split(":", 1)[1], v) for k, v in res.items()
                        if k.startswith(g + ":") and not k.endswith("undefined")], key=lambda kv: -kv[1]["n_images"])
        rows.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{gname}}}}} \\")
        for k, v in items:
            rows.append(f"\\quad {k} & {v['n_images']:,} & {v['vehicle_map50']:.1f} & {v['vehicle_recall_max']:.1f} & "
                        f"{v['drivable_miou']:.1f} & {v['lane_iou']:.1f} & {v['drivable_3class_mean']:.1f} \\\\")
    rows.append(r"\midrule")
    rows.append(f"All & {a['n_images']:,} & {a['vehicle_map50']:.1f} & {a['vehicle_recall_max']:.1f} & "
                f"{a['drivable_miou']:.1f} & {a['lane_iou']:.1f} & {a['drivable_3class_mean']:.1f} \\\\")
    (out / "tab_conditions.tex").write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/veh-1232/bdd100k_val_full.json")
    ap.add_argument("--results_lane_op", default="results/veh-1232/bdd100k_val_full_lane_t03_d2.json",
                    help="Same eval with --lane_thresh 0.3 --lane_dilate 2 (YOLOPv2's accuracy operating point).")
    ap.add_argument("--results_rmtppad", default="results/veh-1232/bdd100k_val_full_rmtppad_lane.json",
                    help="Same eval with --lane_gt_dilate 7 --lane_dilate 1 --lane_thresh 0.125 (RMT-PPAD's protocol).")
    ap.add_argument("--checkpoint", default="checkpoints/watfnet_veh-1232.pth")
    ap.add_argument("--data_root", default="data/bdd100k")
    ap.add_argument("--out_dir", default="paper/figures")
    ap.add_argument("--skip_qualitative", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    res = json.loads((ROOT / args.results).read_text())["results"]
    a = res["ALL"]
    ours = {"map50": a["vehicle_map50"], "drivable": a["drivable_miou"], "lane_iou": a["lane_iou"]}
    fig_comparison(ours, out / "fig_comparison.pdf")
    fig_resolution(out / "fig_resolution.pdf")
    fig_conditions(res, out / "fig_conditions.pdf")
    lane_op = json.loads((ROOT / args.results_lane_op).read_text())["results"]["ALL"]
    rmt = json.loads((ROOT / args.results_rmtppad).read_text())["results"]
    write_tables(res, lane_op, rmt, out)
    fig_ranking(rmt, out / "fig_ranking_wide.pdf", "wide")
    fig_ranking(res, out / "fig_ranking_thin.pdf", "thin")
    if not args.skip_qualitative:
        fig_qualitative(str(ROOT / args.checkpoint), ROOT / args.data_root, out / "fig_qualitative.jpg")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
