"""Render a grid of the weather effects on real Cityscapes training images.

    python show_weather.py --data ~/datasets/prepared --out results/weather_examples.jpg

Columns: clear, depth, light fog, dense fog, night (simple), night (improved), rain, snow
(fixed strengths and seeds, so the figure is reproducible). FDA has its own figure:
show_fda.py.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from data import load_index, read_rgb
from weather import MAX_DEPTH, fog, night, night_simple, rain, snow

TILE = (512, 256)  # width, height of one cell
HEADER = 30


def depth_colour(depth):
    x = np.log(np.clip(depth, 1, MAX_DEPTH)) / np.log(MAX_DEPTH)  # 1 m -> 0, 1000 m -> 1
    bgr = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def effects(img, depth, label, seed):
    rng = lambda: np.random.default_rng(seed)
    return [
        ("clear", img),
        ("depth (log, 1-1000 m)", depth_colour(depth)),
        ("fog, visibility ~400 m", fog(img, depth, beta=0.0075, airlight=0.82)),
        ("fog, visibility ~100 m", fog(img, depth, beta=0.03, airlight=0.82)),
        ("night (simple)", night_simple(img, brightness=0.12, tint=(1.25, 1.0, 0.85), shot=0.03,
                                        read=0.008, blur=0.5, rng=rng())),
        ("night (improved)", night(img, rng=rng(), depth=depth, label=label, brightness=0.06,
                                   tint=(1.25, 1.0, 0.85), headlight=1.2, head_d0=12.0,
                                   sky_glow=0.03, lamps=3, bloom=0.25, shot=0.03, read=0.008,
                                   blur=0.5)),
        ("rain", rain(img, density=0.005, length=28, angle=12, strength=0.55, haze=0.15,
                      darken=0.8, rng=rng())),
        ("snow", snow(img, density=0.005, flake=1.2, haze=0.15, brighten=1.12, saturation=0.65,
                      rng=rng())),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/weather_examples.jpg"))
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1200, 2400],
                    help="indices into the Cityscapes train split")
    args = ap.parse_args()

    root = args.data.expanduser()
    items = [e for e in load_index(root)["items"] if e["dataset"] == "cityscapes" and e["split"] == "train"]
    rows = []
    for k, idx in enumerate(args.images):
        e = items[idx]
        img = read_rgb(root / e["image"])
        depth = cv2.imread(str(root / e["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 10
        label = cv2.imread(str(root / e["label"]), cv2.IMREAD_UNCHANGED)
        cells = []
        for title, tile in effects(img, depth, label, seed=k):
            tile = cv2.resize(tile, TILE, interpolation=cv2.INTER_AREA)
            if k == 0:  # column titles on the first row
                head = np.full((HEADER, TILE[0], 3), 255, np.uint8)
                cv2.putText(head, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
                tile = np.vstack([head, tile])
            cells.append(tile)
        rows.append(np.hstack(cells))
        print(f"row {k}: {e['name']}")
    grid = np.vstack(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.out} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
