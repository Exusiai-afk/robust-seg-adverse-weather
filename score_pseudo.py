"""How good are the pseudo-labels? A diagnostic, and the only script that opens ACDC train labels.

    python score_pseudo.py ~/datasets/pseudo/weather_fda_s* --out results/pseudo_quality.json

Coverage: share of the pixels with a real label that also have a pseudo-label.
Accuracy: share of those whose pseudo-label is right. IoU is computed on those pixels only.
Nothing here feeds back into pseudo_labels.py or training.
"""
import argparse
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

from data import load_index
from labels import CLASSES, IGNORE, NUM_CLASSES


def confusion(gt, pred):
    """NUM_CLASSES x NUM_CLASSES counts (row: real label) over pixels that have both labels."""
    both = (gt != IGNORE) & (pred != IGNORE)
    return np.bincount(NUM_CLASSES * gt[both].astype(np.int64) + pred[both],
                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def score(folder, root):
    """Coverage, accuracy and per-class IoU of one folder of pseudo-labels, per condition and overall."""
    conf, labelled = {}, {}
    for e in load_index(root)["items"]:
        if e["dataset"] != "acdc" or e["split"] != "train":
            continue
        gt = cv2.imread(str(root / e["label"]), cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(str(folder / f"{e['name']}.png"), cv2.IMREAD_UNCHANGED)
        assert gt.shape == pred.shape, f"{e['name']}: {gt.shape} against {pred.shape}"
        for key in (e["condition"], "all"):
            conf[key] = conf.get(key, 0) + confusion(gt, pred)
            labelled[key] = labelled.get(key, 0) + int((gt != IGNORE).sum())

    out = {}
    for key, c in conf.items():
        tp, union = np.diag(c), c.sum(0) + c.sum(1) - np.diag(c)
        out[key] = {"coverage": c.sum() / labelled[key], "accuracy": tp.sum() / c.sum(),
                    "mIoU": float(np.mean(tp[union > 0] / union[union > 0])),
                    "per_class": {n: float(t / u) if u else None for n, t, u in zip(CLASSES, tp, union)}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    root = args.data.expanduser()

    results = {f.expanduser().name: score(f.expanduser(), root) for f in args.folders}
    first = next(iter(results.values()))
    print("condition  coverage  accuracy  mIoU on kept pixels (mean over folders)")
    for key in first:
        m = {f: statistics.mean(r[key][f] for r in results.values()) for f in ("coverage", "accuracy", "mIoU")}
        print(f"{key:8s}   {100 * m['coverage']:5.1f}    {100 * m['accuracy']:5.1f}    {100 * m['mIoU']:5.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
