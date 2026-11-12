"""Evaluate finished runs with every test image shifted to the mean colour of Cityscapes train.

    python evaluate_matched.py --pattern 'plain_s*' --out results/matched_mean.json

This is the test-time counterpart of FDA with beta 0, which shifts training crops towards ACDC.
Each test image moves by one constant per channel, computed from that image alone, so this
needs no labels, no target data and no training. Each run's last.pth is used. Results go to
--out and not to the run logs, so the tables of summarize_runs.py stay as they are.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_index, read_rgb
from evaluate import evaluate, make_loader, result_key
from models import build_model
from weather import MatchMean

# (prepared root, set, suffix of the result keys), as in the training logs
SETS = [
    ("~/datasets/prepared", "cityscapes:val", ""),
    ("~/datasets/prepared", "acdc:val", ""),
    ("~/datasets/prepared_acdc_full", "acdc:val", "@full"),
    ("~/datasets/prepared", "foggy_driving:test", ""),
    ("~/datasets/prepared_fd_half", "foggy_driving:test", "@half"),
    ("~/datasets/prepared", "bdd100k:weather", ""),
]


def mean_colour(root, dataset="cityscapes", split="train"):
    """Mean R, G, B of a set in sRGB 0-255, every image counting the same."""
    root = Path(root).expanduser()
    paths = [root / e["image"] for e in load_index(root)["items"] if e["dataset"] == dataset and e["split"] == split]
    return np.mean([read_rgb(p).reshape(-1, 3).mean(0) for p in paths], axis=0).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="plain_s*", help="run folders to evaluate, as a glob")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--model", default="vainf_deeplabv3plus_mbv2")
    ap.add_argument("--no-match", action="store_true", help="plain evaluation, to check this script against the logs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)

    target = mean_colour("~/datasets/prepared")
    print("Cityscapes train mean colour", [round(c, 2) for c in target], flush=True)
    augment = None if args.no_match else MatchMean(target)

    runs = [d for d in sorted(args.runs.glob(args.pattern)) if (d / "done").exists()]
    results = {}
    for run in runs:
        model = build_model(args.model, run / "last.pth").to(device)
        results[run.name] = {}
        for root, spec, suffix in SETS:
            dataset, split, loader = make_loader(Path(root).expanduser(), spec, pin_memory=device.type == "cuda",
                                                 augment=augment)
            for cond, mat in evaluate(model, loader, device).items():
                results[run.name][result_key(dataset, split, cond) + suffix] = mat.summary()
        print(f"{run.name}: acdc/val/all {100 * results[run.name]['acdc/val/all']['mIoU']:.2f}", flush=True)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"target": target, "matched": not args.no_match, "runs": results}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
