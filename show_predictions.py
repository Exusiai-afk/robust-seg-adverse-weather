"""Predictions of two runs on ACDC val, next to the image and its ground truth (poster figure).

    python show_predictions.py --runs runs/plain_s0 runs/st_unseen_s0 \
        --data ~/datasets/prepared_acdc_full --out results/prediction_examples

The images are not picked by eye. Both runs (last.pth) predict every ACDC val image at the
scale of --data (full size above, the poster's headline input), scored as in evaluate.py:
logits upsampled to the label size, then argmax. Per image and run, mIoU is the mean IoU over
the classes with a non-empty union in that image. For each condition the image shown is the
one with the median gain (second run minus first), the lower middle one when the count is even.
scores.json lists every image's scores and the choice, so it can be checked.

Writes, per condition: <cond>_input.jpg, <cond>_gt.png and <cond>_<run>.png at --width, and
overview.jpg with every panel, for checking. Ignored ground-truth pixels are black. The pooled
mIoU of each run is printed and must equal acdc/val/all@full (or acdc/val/all at half size)
in its log.jsonl.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import SegDataset, read_rgb
from labels import CLASSES, IGNORE, NUM_CLASSES
from metrics import ConfusionMatrix
from models import MODELS, build_model, logits

# Cityscapes colours, in train id order (cityscapesScripts helpers/labels.py).
PALETTE = np.zeros((256, 3), np.uint8)  # IGNORE and anything else: black
PALETTE[:NUM_CLASSES] = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
]


def per_image_miou(pred, label):
    """Mean IoU over the classes with a non-empty union in one image (numpy arrays)."""
    keep = label != IGNORE
    t, p = label[keep].astype(np.int64), pred[keep].astype(np.int64)
    mat = np.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(mat)
    union = mat.sum(0) + mat.sum(1) - tp
    present = union > 0
    return float((tp[present] / union[present]).mean())


@torch.no_grad()
def predict(model, image, size, device):
    out = logits(model, image.unsqueeze(0).to(device)).float()
    return F.interpolate(out, size=size, mode="bilinear", align_corners=False).argmax(1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs=2, required=True, help="baseline run, then the improved run")
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared_acdc_full"))
    ap.add_argument("--model", choices=list(MODELS), default="vainf_deeplabv3plus_mbv2")
    ap.add_argument("--out", type=Path, default=Path("results/prediction_examples"))
    ap.add_argument("--width", type=int, default=960, help="width of the written panels")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    names = [r.name for r in args.runs]
    models = [build_model(args.model, r / "last.pth").to(device).eval() for r in args.runs]
    ds = SegDataset(args.data, "acdc", "val")

    pooled = [ConfusionMatrix(device=device) for _ in models]
    scores = []
    for i in range(len(ds)):
        item = ds[i]
        label = item["label"].to(device)
        row = {"name": item["name"], "condition": item["condition"]}
        for name, model, mat in zip(names, models, pooled):
            pred = predict(model, item["image"], label.shape, device)
            mat.update(pred, label)
            row[name] = per_image_miou(pred.cpu().numpy(), item["label"].numpy())
        row["gain"] = row[names[1]] - row[names[0]]
        scores.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ds)} images")
    for name, mat in zip(names, pooled):
        print(f"{name}: pooled ACDC val mIoU {100 * mat.summary()['mIoU']:.2f}")

    chosen = {}
    for cond in sorted({s["condition"] for s in scores}):
        rows = sorted((s for s in scores if s["condition"] == cond), key=lambda s: s["gain"])
        pick = rows[(len(rows) - 1) // 2]
        chosen[cond] = pick
        print(f"{cond}: {len(rows)} images, median gain {100 * pick['gain']:+.1f} points "
              f"({pick['name']}: {100 * pick[names[0]]:.1f} -> {100 * pick[names[1]]:.1f})")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = {e["name"]: k for k, e in enumerate(ds.items)}
    panels = []
    for cond, pick in chosen.items():
        e = ds.items[index[pick["name"]]]
        item = ds[index[pick["name"]]]
        h, w = item["label"].shape
        size = (args.width, round(args.width * h / w))
        rgb = cv2.resize(read_rgb(ds.root / e["image"]), size, interpolation=cv2.INTER_AREA)
        maps = [item["label"].numpy()]
        maps += [predict(m, item["image"], (h, w), device).cpu().numpy() for m in models]
        maps = [cv2.resize(PALETTE[m.astype(np.uint8)], size, interpolation=cv2.INTER_NEAREST) for m in maps]
        cv2.imwrite(str(out / f"{cond}_input.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        for tag, img in zip(["gt"] + names, maps):
            cv2.imwrite(str(out / f"{cond}_{tag}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        gt = item["label"].numpy()
        pick["classes_in_gt"] = [CLASSES[c] for c in range(NUM_CLASSES) if (gt == c).mean() > 0.002]
        panels.append(np.hstack([rgb] + maps))
    overview = cv2.resize(np.vstack(panels), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "overview.jpg"), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    meta = {"runs": [str(r) for r in args.runs], "data": str(args.data),
            "rule": "per condition, the image with the median per-image mIoU gain (lower middle if even)",
            "pooled_mIoU": {n: m.summary()["mIoU"] for n, m in zip(names, pooled)}}
    (out / "scores.json").write_text(json.dumps({"meta": meta, "chosen": chosen, "images": scores}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
