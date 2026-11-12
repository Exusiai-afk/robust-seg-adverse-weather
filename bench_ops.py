"""Raw GPU throughput and per-layer timings: which layer type is slow?

    python bench_ops.py

Prints fp16 matmul and 3x3 conv throughput, then forward + backward time for
each layer type on an 8x256x64x64 fp16 input. On WSL with an AMD GPU, export
HSA_ENABLE_DXG_DETECTION=1 first. Results are in EXPERIMENT_LOG.md.
"""
import time

import torch
import torch.nn as nn

dev = "cuda"
torch.backends.cudnn.benchmark = False


def tflops(fn, flop, n=20):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return flop * n / (time.time() - t) / 1e12


def ms(mod, x, n=10):
    mod = mod.to(dev).half()
    x = x.requires_grad_(True)
    for _ in range(2):
        mod(x).float().mean().backward()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        mod(x).float().mean().backward()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def throughput():
    a = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
    print(f"matmul fp16 8192^3:       {tflops(lambda: a @ a, 2 * 8192**3):6.1f} TFLOPS")

    conv = nn.Conv2d(256, 256, 3, padding=1).to(dev).half()
    x = torch.randn(8, 256, 128, 128, device=dev, dtype=torch.float16)
    flop = 2 * 8 * 256 * 256 * 9 * 128 * 128
    with torch.no_grad():
        print(f"conv3x3 fp16 forward:     {tflops(lambda: conv(x), flop):6.1f} TFLOPS")


def layers():
    x = torch.randn(8, 256, 64, 64, device=dev, dtype=torch.float16)
    tests = {
        "conv3x3": nn.Conv2d(256, 256, 3, padding=1),
        "conv3x3 dilation 2": nn.Conv2d(256, 256, 3, padding=2, dilation=2),
        "conv3x3 dilation 12": nn.Conv2d(256, 256, 3, padding=12, dilation=12),
        "conv1x1": nn.Conv2d(256, 256, 1),
        "depthwise 3x3": nn.Conv2d(256, 256, 3, padding=1, groups=256),
        "batchnorm": nn.BatchNorm2d(256),
        "conv3x3 stride 2": nn.Conv2d(256, 256, 3, stride=2, padding=1),
    }
    print("forward + backward, fp16, input 8x256x64x64:")
    for name, mod in tests.items():
        t0 = time.time()
        try:
            print(f"  {name:22s} {ms(mod, x.clone()):8.1f} ms  "
                  f"(incl. first call {time.time() - t0:.0f} s total)", flush=True)
        except Exception as e:
            print(f"  {name:22s} failed: {e}", flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    throughput()
    layers()
