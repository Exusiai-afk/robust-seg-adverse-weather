"""One-off: turn VainF's legacy checkpoint into a tensor-only state dict.

    python convert_vainf_checkpoint.py

VainF's best_deeplabv3plus_mobilenet_cityscapes_os16.pth is an old-format pickle that
also stores its best validation score as a NumPy scalar. torch.load(weights_only=True)
refuses that scalar, so we allow exactly the NumPy names it needs for this single
load: numpy.core.multiarray.scalar, numpy.dtype and, under NumPy 2, the class that
numpy.dtype("f8") returns, numpy.dtypes.Float64DType. Everything else in the file is
still checked. A static scan of the file (pickletools) found only these
globals: torch._utils._rebuild_tensor_v2, torch.FloatStorage, torch.LongStorage,
collections.OrderedDict, _codecs.encode, numpy.core.multiarray.scalar, numpy.dtype.

The output holds only {"model_state": tensors}, so later loads need no exceptions.
"""
import numpy as np
import torch

from models import VAINF_CHECKPOINT, VAINF_RAW_CHECKPOINT

OUT = VAINF_CHECKPOINT

# NumPy 2 moved numpy.core to numpy._core; the pickle names the old path.
np_scalar = (getattr(np, "_core", None) or np.core).multiarray.scalar
ALLOWED = [(np_scalar, "numpy.core.multiarray.scalar"), np.dtype]
if hasattr(np, "dtypes"):  # NumPy >= 1.25: numpy.dtype("f8") is a Float64DType instance
    ALLOWED.append(np.dtypes.Float64DType)


def main():
    with torch.serialization.safe_globals(ALLOWED):
        ck = torch.load(VAINF_RAW_CHECKPOINT, map_location="cpu", weights_only=True)

    print("keys:", list(ck))
    for k, v in ck.items():
        if k == "model_state":
            print(f"  model_state: {len(v)} tensors")
        elif isinstance(v, dict):
            print(f"  {k}: dict with {len(v)} entries")
        else:
            print(f"  {k}: {v!r}")

    state = {k.removeprefix("module."): v for k, v in ck["model_state"].items()}
    assert all(isinstance(v, torch.Tensor) for v in state.values())
    torch.save({"model_state": state}, OUT)

    # The copy must load with the default safe loader and match exactly.
    again = torch.load(OUT, map_location="cpu", weights_only=True)["model_state"]
    assert again.keys() == state.keys()
    assert all(torch.equal(again[k], state[k]) for k in state)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes), reload with weights_only=True OK")


if __name__ == "__main__":
    main()
