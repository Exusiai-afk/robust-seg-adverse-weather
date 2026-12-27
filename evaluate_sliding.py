"""Cityscapes val with SegFormer's own test setting: 1024x1024 windows, stride 768, full-size images.

    python evaluate_sliding.py --data ~/datasets/prepared_fullres \
        --checkpoint ~/checkpoints/segformer_b0_cityscapes_1024_state.pth \
        --out results/segformer_b0_source_cityscapes_val_sliding.json

Only a check of the converted weights: SegFormer (NeurIPS 2021) reports 76.2 mIoU for B0 in this
setting. The logits of overlapping windows are averaged before argmax. Every other number of the
project uses whole images (evaluate.py).
"""
import argparse
import json
import time
from pathlib import Path

import torch

from evaluate import make_loader
from metrics import ConfusionMatrix
from models import MODELS, build_model, logits


def starts(length, window, stride):
    """Window offsets that cover [0, length), the last one moved back to end at length."""
    out = list(range(0, max(length - window, 0) + 1, stride))
    if out[-1] + window < length:
        out.append(length - window)
    return out


@torch.no_grad()
def sliding_logits(model, image, window, stride):
    h, w = image.shape[-2:]
    total = count = None
    for y in starts(h, window, stride):
        for x in starts(w, window, stride):
            part = logits(model, image[..., y:y + window, x:x + window]).float()
            if total is None:
                total = part.new_zeros(image.shape[0], part.shape[1], h, w)
                count = part.new_zeros(1, 1, h, w)
            total[..., y:y + window, x:x + window] += part
            count[..., y:y + window, x:x + window] += 1
    return total / count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", choices=list(MODELS), default="segformer_b0")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=768)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    model = build_model(args.model, args.checkpoint).to(device).eval()
    _, _, loader = make_loader(args.data, "cityscapes:val", batch=1, workers=args.workers)
    mat = ConfusionMatrix(device=device)
    images = 0
    for batch in loader:
        label = batch["label"].to(device)
        out = sliding_logits(model, batch["image"].to(device), args.window, args.stride)
        assert out.shape[-2:] == label.shape[-2:], (out.shape, label.shape)
        mat.update(out.argmax(1), label)
        images += len(label)
    summary = mat.summary()
    meta = dict(model=args.model, checkpoint=args.checkpoint.name, sets=["cityscapes:val"], images=images,
                window=args.window, stride=args.stride, precision="fp32", date=time.strftime("%Y-%m-%d %H:%M"))
    args.out.write_text(json.dumps(dict(meta=meta, results={"cityscapes/val": summary}), indent=1))
    print(f"{images} images, mIoU {100 * summary['mIoU']:.4f}, wrote {args.out}")


if __name__ == "__main__":
    main()
