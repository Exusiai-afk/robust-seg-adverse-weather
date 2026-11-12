"""Confusion-matrix metrics for semantic segmentation: per-class IoU and mIoU.

IoU_c = TP / (TP + FP + FN), summed over all pixels of a dataset (not averaged per
image), as in the official Cityscapes evaluation. Ignored pixels are skipped. A class
with no ground truth and no predictions has IoU NaN and is left out of the mean.
"""
import math

import torch

from labels import CLASSES, IGNORE, NUM_CLASSES, SAFETY_CLASSES


class ConfusionMatrix:
    """Rows are ground-truth classes, columns are predicted classes."""

    def __init__(self, num_classes=NUM_CLASSES, ignore_index=IGNORE, device="cpu"):
        self.n = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred, target):
        """Add a batch. `pred` and `target` are integer tensors of the same shape."""
        assert pred.shape == target.shape, (pred.shape, target.shape)
        keep = target != self.ignore_index
        t = target[keep].to(torch.int64)
        p = pred[keep].to(torch.int64)
        if t.numel() and int(t.max()) >= self.n:
            raise ValueError(f"label value {int(t.max())} is neither a class nor {self.ignore_index}")
        counts = torch.bincount(t * self.n + p, minlength=self.n * self.n)
        self.mat += counts.reshape(self.n, self.n).to(self.mat.device)

    def __iadd__(self, other):
        self.mat += other.mat.to(self.mat.device)
        return self

    def iou(self):
        m = self.mat.double().cpu()
        tp = m.diag()
        union = m.sum(0) + m.sum(1) - tp  # TP + FP + FN
        return torch.where(union > 0, tp / union.clamp(min=1), torch.tensor(math.nan, dtype=m.dtype))

    def summary(self, class_names=CLASSES):
        """mIoU, mIoU over safety-critical classes, pixel accuracy and per-class IoU (fractions)."""
        iou = self.iou()
        m = self.mat.double().cpu()
        safety = [class_names.index(c) for c in SAFETY_CLASSES if c in class_names]
        return {
            "mIoU": float(iou.nanmean()),
            "safety_mIoU": float(iou[safety].nanmean()),
            "pixel_acc": float(m.diag().sum() / m.sum().clamp(min=1)),
            "pixels": int(m.sum()),
            "per_class": {c: float(v) for c, v in zip(class_names, iou)},
        }


def format_table(results):
    """Print-ready table: one column per evaluated set, IoU in percent."""
    names = list(results)
    width = max(10, *(len(n) for n in names)) + 2
    rows = [f"{'':16s}" + "".join(f"{n:>{width}s}" for n in names)]

    def row(label, values):
        cells = "".join(f"{'—' if math.isnan(v) else f'{100 * v:.1f}':>{width}s}" for v in values)
        return f"{label:16s}" + cells

    for c in CLASSES:
        rows.append(row(c, [results[n]["per_class"][c] for n in names]))
    rows.append("-" * len(rows[0]))
    rows.append(row("mIoU", [results[n]["mIoU"] for n in names]))
    rows.append(row("safety mIoU", [results[n]["safety_mIoU"] for n in names]))
    rows.append(row("pixel acc", [results[n]["pixel_acc"] for n in names]))
    return "\n".join(rows)
