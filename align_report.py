"""First check for the reference-guided labels: how many ACDC pairs can be aligned at all?

    python align_report.py --out results/ref_alignment.json --figure results/ref_alignment.jpg
    python align_report.py --limit 20            # a quick look: 20 pairs per condition

Needs only the prepared ACDC train images and their clear-weather references: no teacher, no GPU,
no label. It answers the three open points of REF_GUIDED_PLAN.md before any pseudo-label is filled:

1. Do image and reference have the same size?            (column "same size")
2. Is the bottom mask the right height for the bonnet?   (the yellow line in the figure)
3. How many pairs reach --min-inliers, per condition?    (column "aligned")

The alignment is the one ref_guided.py uses (same function, same defaults), so "aligned" here is
the number of images whose pseudo-labels can change. "unseen" counts only the recordings absent
from ACDC val, the images an st_ref_unseen student trains on.

Per condition it also reports the inlier count and the spread: the share of the frame inside the
convex hull of the inliers. Both are descriptive; neither is a threshold.

The figure shows, for a few evenly spaced pairs per condition: the adverse image with the mask
line, the reference warped into its frame, and a checkerboard of the two. Where the alignment is
good, lines continue across the squares. Pairs that could not be aligned show the raw reference.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from data import load_index, read_rgb, recording
from ref_guided import estimate_homography

TILE_W, HEADER = 384, 26


def quantiles(values):
    """[min, 25%, median, 75%, max], or None for an empty list."""
    return [float(v) for v in np.quantile(values, [0, 0.25, 0.5, 0.75, 1])] if len(values) else None


def summarise(records):
    aligned = [r for r in records if r["aligned"]]
    return {"images": len(records),
            "with_ref": sum(r["has_ref"] for r in records),
            "same_size": sum(r["same_size"] for r in records),
            "aligned": len(aligned),
            "aligned_share": len(aligned) / max(len(records), 1),
            "inliers_all_pairs": quantiles([r["inliers"] for r in records if r["same_size"]]),
            "inliers_aligned": quantiles([r["inliers"] for r in aligned]),
            "spread_aligned": quantiles([r["spread"] for r in aligned])}


def checkerboard(a, b, squares=8):
    """a and b in alternating squares; `squares` across the width."""
    h, w = a.shape[:2]
    side = max(w // squares, 1)
    y, x = np.mgrid[0:h, 0:w]
    return np.where((((y // side) + (x // side)) % 2 == 0)[..., None], a, b)


def tile(rgb, text=None):
    h, w = rgb.shape[:2]
    out = cv2.resize(rgb, (TILE_W, round(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        out = np.ascontiguousarray(out)
        out[:th + 12, :tw + 12] //= 4  # a dark box under the text: readable on any image
        cv2.putText(out, text, (6, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def figure_row(image, ref, H, info, name, mask_bottom):
    h, w = image.shape[:2]
    marked = image.copy()
    y = int(round(h * (1 - mask_bottom)))
    cv2.line(marked, (0, y), (w, y), (255, 220, 0), 3)
    if H is None:
        warped, note = ref, f"not aligned ({info['inliers']} inliers): raw reference"
    else:
        warped, note = cv2.warpPerspective(ref, H, (w, h)), f"{info['inliers']} inliers, spread {info['spread']:.2f}"
    return np.hstack([tile(marked, name), tile(warped, note), tile(checkerboard(image, warped))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--out", type=Path, help="JSON with the per-condition summary and every pair")
    ap.add_argument("--figure", type=Path, help="JPEG with example pairs")
    ap.add_argument("--rows", type=int, default=4, help="example pairs per condition in the figure")
    ap.add_argument("--limit", type=int, help="only this many evenly spaced pairs per condition")
    ap.add_argument("--min-inliers", type=int, default=20, help="as in ref_guided.py")
    ap.add_argument("--mask-bottom", type=float, default=0.15, help="as in ref_guided.py")
    args = ap.parse_args(argv)
    root = args.data.expanduser()

    index = load_index(root)["items"]
    val_recordings = {recording(e["name"]) for e in index if e["dataset"] == "acdc" and e["split"] == "val"}
    by_condition = {}
    for e in index:
        if e["dataset"] == "acdc" and e["split"] == "train":
            by_condition.setdefault(e["condition"], []).append(e)
    if not by_condition:
        raise SystemExit(f"no ACDC train images in {root}")

    t0 = time.time()
    records, rows = [], []
    for condition in sorted(by_condition):
        items = sorted(by_condition[condition], key=lambda e: e["name"])
        if args.limit and args.limit < len(items):
            items = [items[i] for i in np.linspace(0, len(items) - 1, args.limit).round().astype(int)]
        shown = set(np.linspace(0, len(items) - 1, min(args.rows, len(items))).round().astype(int)) if args.figure else ()
        for i, e in enumerate(items):
            r = {"name": e["name"], "condition": condition, "unseen": recording(e["name"]) not in val_recordings,
                 "has_ref": bool(e.get("ref")), "same_size": False, "aligned": False,
                 "matches": 0, "inliers": 0, "spread": 0.0}
            if r["has_ref"]:
                image, ref = read_rgb(root / e["image"]), read_rgb(root / e["ref"])
                r["size"], r["ref_size"] = list(image.shape[:2]), list(ref.shape[:2])
                r["same_size"] = image.shape == ref.shape
                if r["same_size"]:  # ref_guided.py asserts it, so a difference must be fixed in prepare_data.py
                    H, info = estimate_homography(ref, image, args.min_inliers, mask_bottom=args.mask_bottom)
                    r.update(info, aligned=H is not None)
                    if i in shown:
                        rows.append((condition, figure_row(image, ref, H, info, e["name"], args.mask_bottom)))
            records.append(r)
        done = [r for r in records if r["condition"] == condition]
        print(f"{condition}: {sum(r['aligned'] for r in done)}/{len(done)} aligned  ({time.time() - t0:.0f} s)", flush=True)

    result = {"min_inliers": args.min_inliers, "mask_bottom": args.mask_bottom, "limit": args.limit,
              "by_condition": {}, "pairs": records}
    for key in [*sorted(by_condition), "all"]:
        part = [r for r in records if key == "all" or r["condition"] == key]
        result["by_condition"][key] = {"train": summarise(part), "unseen": summarise([r for r in part if r["unseen"]])}

    def q(x, fmt):
        return "—" if x is None else f"{x[2]:{fmt}} ({x[1]:{fmt}}–{x[3]:{fmt}})"

    print("\n| Condition | Images | Same size | Aligned | Aligned, unseen drives | Inliers, all pairs: median (quartiles) "
          "| Inliers, aligned pairs | Spread, aligned pairs |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, m in result["by_condition"].items():
        t, u = m["train"], m["unseen"]
        print(f"| {key} | {t['images']} | {t['same_size']} | {t['aligned']} ({100 * t['aligned_share']:.0f}%) "
              f"| {u['aligned']}/{u['images']} ({100 * u['aligned_share']:.0f}%) | {q(t['inliers_all_pairs'], '.0f')} "
              f"| {q(t['inliers_aligned'], '.0f')} | {q(t['spread_aligned'], '.2f')} |")
    different = [r["name"] for r in records if r["has_ref"] and not r["same_size"]]
    if different:
        print(f"\n{len(different)} pairs differ in size, e.g. {different[0]}: ref_guided.py will stop on them.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        print(f"wrote {args.out}")
    if args.figure and rows:
        width = rows[0][1].shape[1]
        parts = []
        for condition in sorted(by_condition):
            band = np.full((HEADER, width, 3), 255, np.uint8)
            cv2.putText(band, f"{condition}: adverse image (line = keypoint mask) | reference, warped | checkerboard",
                        (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            parts += [band] + [row for c, row in rows if c == condition]
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.figure), cv2.cvtColor(np.vstack(parts), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"wrote {args.figure}")
    return result


if __name__ == "__main__":
    main()
