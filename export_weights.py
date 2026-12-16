"""Save the model weights of a run's last.pth alone, without the optimizer state: the model file that
the ACDC submission form asks for.

    python export_weights.py --run runs/segb0_st_all_s0 \
        --out ~/datasets/submission/segb0_st_all_s0_last_weights.pth

The file is a plain state dict, as st_all_s0_last_weights.pth (11-19). It is read back and compared
with last.pth tensor by tensor, then loaded strictly into the run's model (named in its args.json).
"""
import argparse
import json
from pathlib import Path

import torch

from models import build_model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder; its last.pth is used")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    state = torch.load(args.run / "last.pth", map_location="cpu", weights_only=True)["model_state"]
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out)

    back = torch.load(out, map_location="cpu", weights_only=True)
    assert list(back) == list(state), "the saved file has other tensors than last.pth"
    assert all(torch.equal(back[k], state[k]) for k in state), "a saved tensor differs from last.pth"
    model = json.loads((args.run / "args.json").read_text()).get("model", "vainf_deeplabv3plus_mbv2")
    build_model(model, out, patch=False)  # strict load
    n = sum(v.numel() for v in state.values() if v.is_floating_point())
    print(f"{args.run.name}: {len(state)} tensors ({n:,} weights) -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB), equal to last.pth, loads into {model}")


if __name__ == "__main__":
    main()
