"""Render FDA on real Cityscapes crops, with real ACDC train images as targets.

    python show_fda.py --data ~/datasets/prepared --out results/fda_examples.jpg

Each row: a Cityscapes crop, then for each ACDC condition a target crop and the result. The
betas are the ends of the training range, so the rows show the mildest and strongest effect.
Fixed seeds, so the figure is reproducible.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from data import load_index, read_rgb
from prepare_data import CONDITIONS
from weather import fda, random_crop

CROP = 512
TILE = 256
HEADER = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/fda_examples.jpg"))
    ap.add_argument("--images", type=int, nargs="+", default=[0, 0, 1200, 2400],
                    help="indices into the Cityscapes train split, one per row")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.005, 0.02, 0.02, 0.02], help="one per row")
    args = ap.parse_args()

    root = args.data.expanduser()
    items = load_index(root)["items"]
    source = [e for e in items if e["dataset"] == "cityscapes" and e["split"] == "train"]
    rows = []
    for k, (idx, beta) in enumerate(zip(args.images, args.betas)):
        rng = np.random.default_rng(idx)  # the same crop and targets for rows of one image
        img = random_crop(read_rgb(root / source[idx]["image"]), CROP, CROP, rng)
        cells = [("Cityscapes crop", img)]
        for cond in CONDITIONS:
            pool = [e for e in items if e["dataset"] == "acdc" and e["split"] == "train" and e["condition"] == cond]
            target = random_crop(read_rgb(root / pool[rng.integers(len(pool))]["image"]), CROP, CROP, rng)
            cells += [(f"ACDC {cond}", target), (f"FDA, beta {beta}", fda(img, target, beta))]
        tiles = []
        for title, tile in cells:
            head = np.full((HEADER, TILE, 3), 255, np.uint8)
            cv2.putText(head, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
            tiles.append(np.vstack([head, cv2.resize(tile, (TILE, TILE), interpolation=cv2.INTER_AREA)]))
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.out} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
