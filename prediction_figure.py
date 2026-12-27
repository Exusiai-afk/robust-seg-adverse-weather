"""Fig. 4 of the report: the panels that show_predictions.py wrote, one row per condition.

    python prediction_figure.py --dir results/prediction_examples --out results/prediction_examples/report_figure.png

Nothing is chosen here. show_predictions.py picked the image of each condition by its median gain,
and scores.json holds the per-image mIoU printed on the two prediction columns. The legend lists every
class that covers at least 0.5% of one panel, plus traffic signs, in train id order.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from labels import CLASSES, NUM_CLASSES

# Same colours as show_predictions.PALETTE (repeated so that this script needs no torch).
COLOURS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
]
CONDITIONS = ["fog", "night", "rain", "snow"]
SHOWN = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic sign", "vegetation", "terrain",
         "sky", "person", "car", "truck"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("results/prediction_examples"))
    ap.add_argument("--out", type=Path, default=Path("results/prediction_examples/report_figure.png"))
    ap.add_argument("--runs", nargs=2, default=["plain_s0", "st_unseen_s0"])
    ap.add_argument("--width", type=float, default=504.0, help="figure width in points (both report columns)")
    args = ap.parse_args()
    chosen = json.loads((args.dir / "scores.json").read_text(encoding="utf-8"))["chosen"]
    files = ["input.jpg", "gt.png"] + [f"{r}.png" for r in args.runs]
    titles = ["Input", "Ground truth", "Plain fine-tuning", "Self-training"]

    # Every class that covers 0.5% of a panel must be in the legend.
    missing = set()
    for cond in CONDITIONS:
        for f in files[1:]:
            a = np.asarray(Image.open(args.dir / f"{cond}_{f}").convert("RGB")).astype(int)
            for c in range(NUM_CLASSES):
                if (a == COLOURS[c]).all(-1).mean() >= 0.005 and CLASSES[c] not in SHOWN:
                    missing.add(CLASSES[c])
    assert not missing, missing

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "font.size": 8})
    left, gap, head, legend = 13.0, 3.0, 13.0, 23.0  # points
    w = (args.width - left - 3 * gap) / 4
    h = w * 9 / 16
    height = head + 4 * h + 3 * gap + legend
    fig = plt.figure(figsize=(args.width / 72, height / 72))
    for r, cond in enumerate(CONDITIONS):
        y = height - head - (r + 1) * h - r * gap
        fig.text(left * 0.42 / args.width, (y + h / 2) / height, cond.capitalize(), rotation=90, ha="center",
                 va="center", fontsize=9)
        for c, f in enumerate(files):
            x = left + c * (w + gap)
            ax = fig.add_axes([x / args.width, y / height, w / args.width, h / height])
            ax.imshow(Image.open(args.dir / f"{cond}_{f}"), interpolation="antialiased", aspect="auto")
            ax.axis("off")
            if r == 0:
                fig.text((x + w / 2) / args.width, (height - head + 2.5) / height, titles[c], ha="center",
                         va="bottom", fontsize=9)
            if c >= 2:
                ax.text(0.985, 0.03, f"{100 * chosen[cond][args.runs[c - 2]]:.1f}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=9, color="black",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    handles = [Patch(facecolor=np.array(COLOURS[CLASSES.index(n)]) / 255, label=n) for n in SHOWN]
    handles.append(Patch(facecolor="black", label="ignored (label only)"))
    order = [i + 7 * j for i in range(7) for j in range(2)]  # legend fills column by column
    fig.legend(handles=[handles[i] for i in order], loc="lower center", ncol=7, frameon=False, fontsize=8,
               handlelength=1.4, handleheight=0.9, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.0,
               labelspacing=0.35, bbox_to_anchor=(0.5 + left / 2 / args.width, 0.0))
    fig.savefig(args.out, dpi=300)
    print(args.out, Image.open(args.out).size, f"{args.width:.0f} x {height:.1f} pt")


if __name__ == "__main__":
    main()
