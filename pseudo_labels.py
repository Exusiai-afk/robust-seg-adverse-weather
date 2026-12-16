"""Pseudo-labels for the ACDC train images, from a finished run.

    python pseudo_labels.py --run runs/weather_fda_s0 --out ~/datasets/pseudo/weather_fda_s0

The rule is the one in the official FDA code (Yang & Soatto 2020, getSudoLabel_multi.py). Each
pixel takes the model's most likely class. For each class, the threshold is the 66th percentile
of the confidence (max softmax) of all pixels given that class, over all images, capped at 0.9.
Pixels under the threshold of their class become 255 and are ignored in training. The FDA code
averages three models; here each run makes its own labels, so that seeds stay independent.

Only images are read, never labels. Writes <out>/<name>.png (train ids), then <out>/meta.json
with the thresholds and how many pixels each class and condition kept.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import SegDataset
from labels import CLASSES, IGNORE, NUM_CLASSES
from models import MODELS, build_model, logits


@torch.no_grad()
def predict(model, loader, device):
    """names, conditions, classes (N x H x W uint8) and confidences (N x H x W float32)."""
    model.eval()
    names, conditions, classes, confidences = [], [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        out = F.interpolate(logits(model, image).float(), size=image.shape[-2:], mode="bilinear", align_corners=False)
        conf, pred = out.softmax(1).max(1)
        names += batch["name"]
        conditions += batch["condition"]
        classes.append(pred.cpu().numpy().astype(np.uint8))
        confidences.append(conf.cpu().numpy().astype(np.float32))
    return names, conditions, np.concatenate(classes), np.concatenate(confidences)


def class_thresholds(pred, conf, portion=0.66, cap=0.9):
    """One threshold per class; 0 for a class that was never predicted."""
    thresholds = np.zeros(NUM_CLASSES, np.float32)
    for c in range(NUM_CLASSES):
        x = conf[pred == c]
        if x.size:
            thresholds[c] = min(cap, np.quantile(x, portion))
    return thresholds


def apply_thresholds(pred, conf, thresholds):
    """Predicted classes with every pixel under its class's threshold set to IGNORE."""
    return np.where(conf < thresholds[pred], IGNORE, pred).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder; its last.pth is the teacher")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--model", choices=list(MODELS), default=None,
                    help="default: the model of the run (its args.json)")
    ap.add_argument("--portion", type=float, default=0.66, help="quantile of each class's confidences")
    ap.add_argument("--cap", type=float, default=0.9, help="upper limit of a threshold")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    out_dir = args.out.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.model is None:
        args.model = json.loads((args.run / "args.json").read_text()).get("model", "vainf_deeplabv3plus_mbv2")
    model = build_model(args.model, args.run / "last.pth").to(device)
    loader = DataLoader(SegDataset(args.data, "acdc", "train", labels=False), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    names, conditions, pred, conf = predict(model, loader, device)
    thresholds = class_thresholds(pred, conf, args.portion, args.cap)

    kept_class, total_class = np.zeros(NUM_CLASSES), np.zeros(NUM_CLASSES)
    kept_condition, total_condition = {}, {}
    for i, (name, condition) in enumerate(zip(names, conditions)):
        label = apply_thresholds(pred[i], conf[i], thresholds)
        cv2.imwrite(str(out_dir / f"{name}.png"), label)
        kept = label != IGNORE
        kept_class += np.bincount(label[kept], minlength=NUM_CLASSES)
        total_class += np.bincount(pred[i].ravel(), minlength=NUM_CLASSES)
        kept_condition[condition] = kept_condition.get(condition, 0) + int(kept.sum())
        total_condition[condition] = total_condition.get(condition, 0) + kept.size

    meta = {"run": str(args.run), "portion": args.portion, "cap": args.cap, "images": len(names),
            "thresholds": {c: float(t) for c, t in zip(CLASSES, thresholds)},
            "predicted_share": {c: float(n) for c, n in zip(CLASSES, total_class / total_class.sum())},
            "kept_by_class": {c: float(k / max(n, 1)) for c, k, n in zip(CLASSES, kept_class, total_class)},
            "kept_by_condition": {c: kept_condition[c] / total_condition[c] for c in sorted(total_condition)},
            "kept": kept_class.sum() / total_class.sum()}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{args.run.name}: {len(names)} images, kept {100 * meta['kept']:.1f}% of pixels, "
          + "  ".join(f"{c} {100 * v:.1f}" for c, v in meta["kept_by_condition"].items())
          + f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
