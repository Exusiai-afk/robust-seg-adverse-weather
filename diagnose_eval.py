"""Find which part of the evaluation chain breaks: run the same images under each setting.

    python diagnose_eval.py --data ~/datasets/prepared --n 20
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data import SegDataset
from metrics import ConfusionMatrix
from models import VAINF_CHECKPOINT, build_model, logits


@torch.no_grad()
def miou(model, loader, device, amp):
    model.eval()
    cm = ConfusionMatrix()
    preds = []
    for batch in loader:
        x = batch["image"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = logits(model, x)
        out = F.interpolate(out.float(), size=batch["label"].shape[-2:], mode="bilinear", align_corners=False)
        pred = out.argmax(1).cpu()
        cm.update(pred, batch["label"])
        preds.append(pred)
    return cm.summary()["mIoU"], torch.cat(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    ds = Subset(SegDataset(args.data, "cityscapes", "val"), range(args.n))
    loader = DataLoader(ds, batch_size=2)
    x = next(iter(loader))["image"]
    print(f"input: shape {tuple(x.shape)}, mean {x.mean():.3f}, std {x.std():.3f} (ImageNet-normalised ~0 / ~1)")

    settings = [  # name, device, patch, amp
        ("cpu  fp32 native", "cpu", False, False),
        ("gpu  fp32 native", "cuda", False, False),
        ("gpu  fp32 patched", "cuda", True, False),
        ("gpu  fp16 native", "cuda", False, True),
        ("gpu  fp16 patched", "cuda", True, True),
    ]
    ref = None
    for name, device, patch, amp in settings:
        model = build_model("vainf_deeplabv3plus_mbv2", VAINF_CHECKPOINT, patch=patch).to(device)
        m, pred = miou(model, loader, torch.device(device), amp)
        agree = "" if ref is None else f", pixels agreeing with cpu fp32: {100 * (pred == ref).float().mean():.2f}%"
        print(f"{name}: mIoU {100 * m:.1f}{agree}", flush=True)
        if ref is None:
            ref = pred


if __name__ == "__main__":
    main()
