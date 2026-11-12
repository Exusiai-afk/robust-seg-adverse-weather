"""Evaluate finished runs (and the source model) on more sets after training.

    python evaluate_runs.py --sets bdd100k:weather
    python evaluate_runs.py --sets foggy_driving:test --data ~/datasets/prepared_fd_half --suffix @half

Each run's last.pth is evaluated, and the results are appended to its log.jsonl as an
evaluation at the run's final step, so summarize_runs.py shows them next to the evaluations
from training. The source model (VainF's Cityscapes weights, no fine-tuning) is stored as
the pseudo-run runs/source. --suffix keeps results on a differently prepared copy apart
(e.g. "foggy_driving/test/all@half"). Runs that already have all requested keys are skipped.
"""
import argparse
import json
from pathlib import Path

import torch

from evaluate import evaluate, make_loader, result_key
from models import VAINF_CHECKPOINT, build_model


def final_keys(log):
    """Iteration of the last evaluation and the union of its result keys."""
    last_it, keys = None, set()
    for line in log.read_text().splitlines():
        rec = json.loads(line)
        if "eval" in rec:
            if rec["iter"] != last_it:
                last_it, keys = rec["iter"], set()
            keys |= set(rec["eval"])
    return last_it, keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--suffix", default="", help="appended to every result key")
    ap.add_argument("--model", default="vainf_deeplabv3plus_mbv2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    targets = [(d, d / "last.pth") for d in sorted(args.runs.iterdir()) if (d / "done").exists()]
    targets.insert(0, (args.runs / "source", VAINF_CHECKPOINT))
    for run_dir, ckpt in targets:
        run_dir.mkdir(parents=True, exist_ok=True)
        log = run_dir / "log.jsonl"
        log.touch()
        it, have = final_keys(log)
        if it is None:  # the source model: one evaluation at step 0
            it = 0
        model = None
        new = {}
        for spec in args.sets:
            dataset, split, loader = make_loader(args.data, spec, pin_memory=device.type == "cuda")
            if any(k.startswith(f"{dataset}/{split}") and k.endswith(args.suffix) for k in have):
                continue
            if model is None:
                model = build_model(args.model, ckpt).to(device)
            for cond, mat in evaluate(model, loader, device).items():
                new[result_key(dataset, split, cond) + args.suffix] = mat.summary()
        if not new:
            print(f"{run_dir.name}: already evaluated")
            continue
        with open(log, "a") as f:
            f.write(json.dumps({"iter": it, "eval": new, "added_by": "evaluate_runs"}) + "\n")
        print(f"{run_dir.name} (step {it}): " + "  ".join(f"{k} {100 * v['mIoU']:.1f}" for k, v in new.items()),
              flush=True)


if __name__ == "__main__":
    main()
