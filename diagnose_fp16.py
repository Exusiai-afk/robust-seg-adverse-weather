"""Why do fp16 (AMP) predictions break on the RX 9070? Compare every layer with fp32.

    python diagnose_fp16.py --data ~/datasets/prepared

1. Runs one real image through VainF in fp32 and under fp16/bf16 autocast, and lists
   the first layers whose output deviates (relative error) or holds inf/NaN.
2. Checks single layer types in fp16 against fp32 on random input.
"""
import argparse

import torch
import torch.nn as nn

from data import SegDataset
from models import VAINF_CHECKPOINT, build_model


def layer_outputs(model, x, dtype):
    outs, hooks = {}, []
    for name, m in model.named_modules():
        if len(list(m.children())) == 0:  # leaf layers only
            # clone(): an in-place ReLU after this layer would otherwise overwrite the
            # fp32 output (where .float() returns the same tensor), but not the fp16 one.
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out, name=name: outs.__setitem__(name, out.detach().float().clone())))
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        model(x)
    for h in hooks:
        h.remove()
    return outs


def compare_model(data, dtype, label):
    model = build_model("vainf_deeplabv3plus_mbv2", VAINF_CHECKPOINT, patch=False).cuda().eval()
    x = SegDataset(data, "cityscapes", "val")[0]["image"][None].cuda()
    ref = layer_outputs(model, x, None)
    low = layer_outputs(model, x, dtype)
    modules = dict(model.named_modules())
    print(f"\n{label}: first layers with relative error > 5% or inf/NaN")
    shown = 0
    final = ((low[list(low)[-1]] - ref[list(ref)[-1]]).norm() / ref[list(ref)[-1]].norm()).item()
    print(f"  (last layer: relative error {final:.3f})")
    for name, r in ref.items():
        o = low[name]
        bad = (~torch.isfinite(o)).sum().item()
        rel = ((o - r).norm() / r.norm().clamp(min=1e-12)).item()
        if rel > 0.05 or bad:
            m = modules[name]
            desc = (f"Conv2d {m.in_channels}->{m.out_channels} k{m.kernel_size[0]} s{m.stride[0]} "
                    f"p{m.padding[0]} d{m.dilation[0]} g{m.groups}" if isinstance(m, nn.Conv2d) else type(m).__name__)
            print(f"  {name:45s} {desc:40s} rel err {rel:8.3f}  inf/NaN {bad}")
            shown += 1
            if shown == 8:
                break
    if not shown:
        print("  none: all layers within 5%")


def compare_layers():
    """Single layers, fp16 weights and input vs the same in fp32."""
    print("\nsingle layers, fp16 vs fp32 (relative error):")
    cases = {
        "conv3x3 s1 p1": nn.Conv2d(64, 64, 3, padding=1),
        "conv3x3 s2 p0 (first layer style)": nn.Conv2d(3, 32, 3, stride=2),
        "conv1x1": nn.Conv2d(64, 64, 1),
        "depthwise 3x3 s1 p0": nn.Conv2d(64, 64, 3, groups=64),
        "depthwise 3x3 s2 p0": nn.Conv2d(64, 64, 3, stride=2, groups=64),
        "depthwise 3x3 s1 p1": nn.Conv2d(64, 64, 3, padding=1, groups=64),
        "batchnorm (eval)": nn.BatchNorm2d(64).eval(),
    }
    for name, m in cases.items():
        m = m.cuda()
        cin = m.in_channels if isinstance(m, nn.Conv2d) else 64
        x = torch.randn(2, cin, 64, 64, device="cuda")
        with torch.no_grad():
            r = m(x)
            o = m.half()(x.half()).float()
        rel = ((o - r).norm() / r.norm()).item()
        print(f"  {name:36s} {rel:.2e}{'   <-- wrong' if rel > 1e-2 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    compare_model(args.data, torch.float16, "fp16 autocast")
    compare_model(args.data, torch.bfloat16, "bf16 autocast")
    compare_layers()


if __name__ == "__main__":
    main()
