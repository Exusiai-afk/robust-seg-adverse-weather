"""Evaluate a segmentation model: per-class IoU and mIoU per set and per condition.

    python evaluate.py --data ~/datasets/prepared --model tv_deeplabv3_mbv3 \
        --checkpoint ckpt.pth --sets cityscapes:val acdc:val --out results/baseline.json
    python evaluate.py ... --sets foggy_driving:test   # fine (33), coarse (68) and all (101)

Predictions are upsampled (bilinear on logits) to the label resolution before argmax,
so val sets are scored against full-resolution labels.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import SegDataset
from metrics import ConfusionMatrix, format_table
from models import MODELS, build_model, logits


PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
VARIABLE_SIZE = ("foggy_driving",)  # image sizes differ: evaluated one image at a time


def make_loader(root, spec, batch=4, workers=4, pin_memory=False, augment=None):
    """(dataset, split, DataLoader) for a set given as dataset:split[:condition]."""
    dataset, split, *cond = spec.split(":")
    ds = SegDataset(root, dataset, split, conditions=cond or None, augment=augment)
    loader = DataLoader(ds, batch_size=1 if dataset in VARIABLE_SIZE else batch,
                        num_workers=workers, pin_memory=pin_memory)
    return dataset, split, loader


def result_key(dataset, split, condition):
    return f"{dataset}/{split}" if dataset == "cityscapes" else f"{dataset}/{split}/{condition}"


@torch.no_grad()
def evaluate(model, loader, device, precision="fp32"):
    """Return {condition: ConfusionMatrix} for one loader, plus "all" when it holds several."""
    model.eval()
    mats = {}
    dtype = PRECISIONS[precision]
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            out = logits(model, image)
        out = F.interpolate(out.float(), size=label.shape[-2:], mode="bilinear", align_corners=False)
        pred = out.argmax(1)
        conds = batch["condition"]
        for cond in sorted(set(conds)):
            sel = torch.tensor([c == cond for c in conds], device=device)
            mats.setdefault(cond, ConfusionMatrix(device=device)).update(pred[sel], label[sel])
    if len(mats) > 1:
        total = ConfusionMatrix(device=device)
        for m in mats.values():
            total += m
        mats["all"] = total
    return mats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="output root of prepare_data.py")
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--sets", nargs="+", default=["cityscapes:val", "acdc:val"],
                    help="dataset:split, optionally :condition, e.g. acdc:val:night")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", choices=list(PRECISIONS), default="fp32",
                    help="autocast dtype; fp16 gives NaN in one depthwise conv on the RX 9070 (EXPERIMENT_LOG.md)")
    ap.add_argument("--out", type=Path, help="write results as JSON")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    model = build_model(args.model, args.checkpoint).to(device)
    results = {}
    t0 = time.time()
    for spec in args.sets:
        dataset, split, loader = make_loader(args.data, spec, args.batch, args.workers,
                                             pin_memory=device.type == "cuda")
        for cond_name, mat in evaluate(model, loader, device, precision=args.precision).items():
            results[result_key(dataset, split, cond_name)] = mat.summary()
    print(format_table(results))
    print(f"\n{time.time() - t0:.1f} s")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(model=args.model, checkpoint=str(args.checkpoint), sets=args.sets, precision=args.precision,
                    date=time.strftime("%Y-%m-%d %H:%M"))
        args.out.write_text(json.dumps(dict(meta=meta, results=results), indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
