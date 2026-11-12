"""Check that patch_dilated_convs is exact, and measure how much faster it is.

    python check_dilated_patch.py                      # correctness, CPU float64
    python check_dilated_patch.py --speed mbv3 r50     # + GPU output check and speed
    python check_dilated_patch.py --speed mbv3 --native   # also time the unpatched model

Models: mbv3 / r50 = torchvision DeepLabV3, random init; vainf = VainF DeepLabV3+
MobileNetV2 with its Cityscapes weights (models.VAINF_CHECKPOINT).

On WSL with an AMD GPU, export HSA_ENABLE_DXG_DETECTION=1 first.
"""
import argparse
import copy
import time

import torch
import torch.nn as nn
from torchvision.models.segmentation import (deeplabv3_mobilenet_v3_large,
                                             deeplabv3_resnet50)

from dilated_patch import SpaceToBatchConv2d, patch_dilated_convs
from models import VAINF_CHECKPOINT, build_model, logits

ARCHS = {"mbv3": deeplabv3_mobilenet_v3_large, "r50": deeplabv3_resnet50, "vainf": None}


def build(arch):
    """Unpatched model. vainf = VainF DeepLabV3+ MobileNetV2 with its Cityscapes weights."""
    if arch == "vainf":
        ckpt = VAINF_CHECKPOINT if VAINF_CHECKPOINT.exists() else None
        return build_model("vainf_deeplabv3plus_mbv2", ckpt, patch=False)
    return ARCHS[arch](weights=None, weights_backbone=None, num_classes=19, aux_loss=False)


def check_layers():
    """Single layers in float64: outputs and all gradients must agree."""
    cases = [  # in, out, kernel, dilation, padding, groups, H, W
        (8, 16, 3, 2, 2, 1, 33, 65),     # sizes not divisible by the dilation
        (8, 16, 3, 12, 12, 1, 32, 64),   # ASPP rates
        (8, 16, 3, 24, 24, 1, 32, 64),
        (8, 16, 3, 36, 36, 1, 32, 64),   # dilation larger than the map
        (16, 16, 5, 2, 4, 16, 31, 30),   # depthwise 5x5, as in MobileNetV3
        (8, 8, 3, 2, 0, 8, 20, 21),      # padding 0 (explicit-padding style)
    ]
    worst = 0.0
    for cin, cout, k, d, p, g, H, W in cases:
        ref = nn.Conv2d(cin, cout, k, padding=p, dilation=d, groups=g).double()
        new = copy.deepcopy(ref)
        assert patch_dilated_convs(new) == 1 and isinstance(new, SpaceToBatchConv2d)

        x1 = torch.randn(2, cin, H, W, dtype=torch.float64, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1, y2 = ref(x1), new(x2)
        assert y1.shape == y2.shape, (y1.shape, y2.shape)
        grad = torch.randn_like(y1)
        y1.backward(grad)
        y2.backward(grad)

        err = max(float((a - b).detach().abs().max()) for a, b in [
            (y1, y2), (x1.grad, x2.grad),
            (ref.weight.grad, new.weight.grad), (ref.bias.grad, new.bias.grad)])
        worst = max(worst, err)
        print(f"  k={k} d={d:2d} pad={p:2d} groups={g:2d} {H}x{W}: max abs diff {err:.1e}")

    # Layers the rewrite does not cover must be left alone.
    skipped = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1),
                            nn.Conv2d(4, 4, 3, stride=2, padding=2, dilation=2))
    assert patch_dilated_convs(skipped) == 0
    assert worst < 1e-10, worst
    print(f"layers OK (float64, worst {worst:.1e})")


def check_model(arch, device, dtype, size):
    """Whole network, eval mode: patched and original outputs must agree."""
    torch.manual_seed(0)
    ref = build(arch).to(device, dtype).eval()
    new = copy.deepcopy(ref)
    n = patch_dilated_convs(new)
    assert ref.state_dict().keys() == new.state_dict().keys()
    x = torch.randn(1, 3, *size, device=device, dtype=dtype)
    with torch.no_grad():
        a, b = logits(ref, x), logits(new, x)
    rel = float((a - b).abs().max() / a.abs().max())
    print(f"{arch} on {device} ({dtype}): {n} dilated convs patched, "
          f"max diff {rel:.1e} relative to max output")
    return rel


def timed(fn, warmup, n):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def speed(arch, patched, precision="fp16"):
    """Same setup as the earlier test: batch 8 at 512x512, autocast in `precision`."""
    dev = "cuda"
    model = build(arch).to(dev)
    if patched:
        patch_dilated_convs(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    scaler = torch.amp.GradScaler(dev, enabled=dtype == torch.float16)
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)
    x = torch.randn(8, 3, 512, 512, device=dev)
    y = torch.randint(0, 19, (8, 512, 512), device=dev)

    def train_step():
        with torch.autocast(dev, dtype=dtype or torch.float32, enabled=dtype is not None):
            loss = loss_fn(logits(model, x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    t0 = time.time()
    train_step()
    torch.cuda.synchronize()
    first = time.time() - t0
    step = timed(train_step, 5, 15)

    model.eval()
    xe = torch.randn(4, 3, 512, 1024, device=dev)

    @torch.no_grad()
    def infer():
        with torch.autocast(dev, dtype=dtype or torch.float32, enabled=dtype is not None):
            model(xe)

    per_img = timed(infer, 3, 10) / 4
    tag = ("patched" if patched else "native ") + f" {precision}"
    print(f"{arch} {tag}: first step {first:6.1f} s | train {step:6.3f} s/iter "
          f"| inference {per_img * 1000:7.1f} ms/image (1024x512)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", nargs="*", choices=list(ARCHS), default=None,
                    help="also check outputs on the GPU and time these models")
    ap.add_argument("--native", action="store_true", help="also time the unpatched models")
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16",
                    help="autocast dtype for the speed test (fp16 matches the logged numbers)")
    args = ap.parse_args()

    torch.manual_seed(0)
    check_layers()
    for arch in ARCHS:
        assert check_model(arch, "cpu", torch.float64, (256, 512)) < 1e-10

    if args.speed is not None:
        print(torch.cuda.get_device_name(0))
        for arch in args.speed:
            # float32 on the GPU: only rounding differences are expected.
            assert check_model(arch, "cuda", torch.float32, (512, 1024)) < 1e-3
            speed(arch, patched=True, precision=args.precision)
            if args.native:
                speed(arch, patched=False, precision=args.precision)


if __name__ == "__main__":
    main()
