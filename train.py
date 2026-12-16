"""Fine-tune a segmentation model on Cityscapes, optionally with synthetic weather.

    python train.py --name weather_all --weather fog night rain snow
    python train.py --name baseline_ft --weather none --iters 2000
    python train.py --name st --pseudo ~/datasets/pseudo/weather_fda_s0  # half of each batch: ACDC
    python train.py --resume runs/weather_all/last.pth      # continue an interrupted run

Starts from the model's own Cityscapes weights by default (models.CITYSCAPES_WEIGHTS). Trains in fp32 (fp16 breaks VainF on
the RX 9070, see EXPERIMENT_LOG.md). Writes runs/<name>/: last.pth and best.pth
(checkpoints), log.jsonl (one JSON line per log step and evaluation) and args.json.
--time-limit stops cleanly and saves before a cluster job's wall time runs out.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data import SegDataset, load_index, recording
from evaluate import PRECISIONS, evaluate, make_loader, result_key
from labels import IGNORE
from models import CITYSCAPES_WEIGHTS, MODELS, build_model, load_checkpoint, logits
from weather import WeatherAugment


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="run name; output goes to runs/<name>")
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--model", choices=list(MODELS), default="vainf_deeplabv3plus_mbv2")
    ap.add_argument("--init", type=Path, default=None,
                    help="weights to start from (default: the model's Cityscapes weights; 'none' for the "
                         "model's own initialisation)")
    ap.add_argument("--resume", type=Path, help="continue from a last.pth of this script")
    ap.add_argument("--weather", nargs="+", default=["fog", "night", "rain", "snow"],
                    help="effects from weather.WeatherAugment.EFFECTS, or 'none'")
    ap.add_argument("--weather-p", type=float, default=0.5, help="probability of an effect per crop")
    ap.add_argument("--fog-beta", type=float, nargs=2, default=[0.005, 0.04], metavar=("MIN", "MAX"),
                    help="fog density range in 1/m (log-uniform)")
    ap.add_argument("--fda-targets", default="acdc:train",
                    help="dataset:split[:ref] whose images the fda effect copies its style from "
                         "(ref: the clear-weather references); only pixels are used, never labels")
    ap.add_argument("--fda-beta", type=float, nargs=2, default=[0.005, 0.02], metavar=("MIN", "MAX"),
                    help="FDA band as a fraction of the crop side (uniform)")
    ap.add_argument("--pseudo", type=Path,
                    help="folder from pseudo_labels.py: half of each batch becomes ACDC train crops with these labels")
    ap.add_argument("--pseudo-unseen", action="store_true",
                    help="with --pseudo: leave out every recording that also appears in ACDC val")
    ap.add_argument("--pseudo-weight", type=float, default=1.0,
                    help="with --pseudo: weight of the pseudo-label loss. 0 is the control: the ACDC crops still "
                         "pass through the network (BatchNorm sees them) but give no gradient")
    ap.add_argument("--night-weight-target", type=int, default=1,
                    help="with --pseudo: each ACDC night image appears this many times per pass over the "
                         "pseudo-labelled images (1: as often as the others)")
    ap.add_argument("--night-weight-source", type=float, default=1.0,
                    help="weight of the synthetic night effect among the --weather effects, and of ACDC night "
                         "images among the FDA targets (1: uniform, as before)")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--optim", choices=["sgd", "adamw"], default="sgd",
                    help="sgd (momentum) for the CNNs; adamw is SegFormer's own recipe")
    ap.add_argument("--lr", type=float, default=0.002, help="peak learning rate (poly decay)")
    ap.add_argument("--head-lr-mult", type=float, default=1.0,
                    help="learning-rate factor of the decoder (SegFormer's recipe: 10); needs a model "
                         "with head_parameters()")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--freeze-bn", action="store_true", help="keep BatchNorm statistics fixed")
    ap.add_argument("--precision", choices=list(PRECISIONS), default="fp32")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sets", nargs="+", default=None,
                    help="dataset:split[:condition]; default cityscapes:val plus acdc:val and "
                         "foggy_driving:test if prepared")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=None, help="minutes; save and stop before this")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)
    if not (args.name or args.resume):
        ap.error("give --name for a new run or --resume for an old one")
    return args


def default_eval_sets(root):
    """Cityscapes val, plus the adverse-weather sets that have been prepared."""
    have = {(e["dataset"], e["split"]) for e in load_index(root)["items"]}
    return ["cityscapes:val"] + [spec for spec, key in (("acdc:val", ("acdc", "val")),
                                                       ("foggy_driving:test", ("foggy_driving", "test")),
                                                       ("bdd100k:weather", ("bdd100k", "weather")))
                                 if key in have]


def image_paths(root, spec):
    """Image files of a dataset:split spec; dataset:split:ref gives the clear-weather references."""
    dataset, split, *ref = spec.split(":")
    key = ref[0] if ref else "image"
    root = Path(root).expanduser()
    return [root / e[key] for e in load_index(root)["items"]
            if e["dataset"] == dataset and e["split"] == split and e.get(key)]


def image_conditions(root, spec):
    """Condition of each image of image_paths(root, spec), in the same order."""
    dataset, split, *ref = spec.split(":")
    key = ref[0] if ref else "image"
    return [e.get("condition") for e in load_index(Path(root).expanduser())["items"]
            if e["dataset"] == dataset and e["split"] == split and e.get(key)]


def target_set(args):
    """Pseudo-labelled ACDC train crops. The dataset's own labels are never opened.

    --night-weight-target k > 1 lists every night image k times, so a shuffled pass draws night
    images k times as often as before; the others are still drawn once per pass."""
    skip = ()
    if getattr(args, "pseudo_unseen", False):
        skip = {recording(e["name"]) for e in load_index(args.data)["items"]
                if e["dataset"] == "acdc" and e["split"] == "val"}
    ds = SegDataset(args.data, "acdc", "train", labels=False, pseudo=args.pseudo, crop=args.crop, flip=True,
                    skip_recordings=skip)
    k = getattr(args, "night_weight_target", 1)
    if k == 1:
        return ds
    night = [i for i, e in enumerate(ds.items) if e["condition"] == "night"]
    return Subset(ds, list(range(len(ds))) + night * (k - 1))


def make_optimizer(model, args):
    """SGD with momentum (the CNN runs) or AdamW; the decoder may get a larger learning rate."""
    mult = getattr(args, "head_lr_mult", 1.0)
    if mult != 1.0:
        head = {id(p) for p in model.head_parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head], "lr_mult": 1.0},
                  {"params": [p for p in model.parameters() if id(p) in head], "lr_mult": mult}]
    else:
        groups = [{"params": list(model.parameters()), "lr_mult": 1.0}]
    if getattr(args, "optim", "sgd") == "adamw":
        return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    return torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)


def train_loader(dataset, batch, workers, device, seed):
    return DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=True, num_workers=workers,
                      pin_memory=device.type == "cuda", persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))


def forever(loader):
    while True:
        yield from loader


def cross_entropy(out, label):
    """Mean over labelled pixels; 0 if there are none, which can happen to pseudo-labelled crops."""
    total = F.cross_entropy(out, label, ignore_index=IGNORE, reduction="sum")
    return total / (label != IGNORE).sum().clamp(min=1)


def run_eval(model, root, sets, device, precision):
    """{key: summary} and the key used to pick best.pth: ACDC val (all conditions), else
    Foggy Driving (all 101 images), else the first ACDC result, else Cityscapes val."""
    results = {}
    for spec in sets:
        dataset, split, loader = make_loader(root, spec, pin_memory=device.type == "cuda")
        for cond_name, mat in evaluate(model, loader, device, precision).items():
            results[result_key(dataset, split, cond_name)] = mat.summary()
    preferred = ["acdc/val/all", "foggy_driving/test/all"] + [k for k in results if k.startswith("acdc/val/")]
    score_key = next((k for k in preferred if k in results), next(iter(results)))
    return results, score_key


def save(path, model, opt, it, args, best):
    tmp = path.with_suffix(".tmp")
    torch.save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                "iter": it, "best": best, "args": {k: str(v) if isinstance(v, Path) else v
                                                   for k, v in vars(args).items()}}, tmp)
    tmp.replace(path)


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


PATH_ARGS = ("data", "init", "runs", "resume", "pseudo")
LOCAL_ARGS = ("resume", "device", "workers", "time_limit")  # may differ per machine or job


def main(argv=None):
    cli = parse_args(argv)
    args, start_it, best, resume_state = cli, 0, None, None
    if cli.resume:
        # Restore the run's own settings; only machine-specific ones come from the command
        # line, plus --iters if given (to extend a finished run).
        resume_state = torch.load(cli.resume, map_location="cpu", weights_only=True)
        saved = {k: Path(v) if k in PATH_ARGS and v not in (None, "None") else v
                 for k, v in resume_state["args"].items()}
        args = argparse.Namespace(**{**saved, **{k: getattr(cli, k) for k in LOCAL_ARGS}})
        given = argv if argv is not None else sys.argv[1:]
        if any(a == "--iters" or a.startswith("--iters=") for a in given):
            args.iters = cli.iters
        start_it, best = resume_state["iter"], resume_state["best"]

    if args.init is None:
        args.init = CITYSCAPES_WEIGHTS.get(args.model)  # None: the model's own initialisation
    out = args.runs / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                               for k, v in vars(args).items()}, indent=1))
    random.seed(args.seed + start_it)
    np.random.seed(args.seed + start_it)
    torch.manual_seed(args.seed + start_it)
    device = torch.device(args.device)
    if args.precision == "fp16":
        print("warning: fp16 produces NaN in VainF's first depthwise conv on the RX 9070")

    # Model: our checkpoints and VainF's share the "model_state" layout.
    init = None if resume_state or str(args.init).lower() == "none" else args.init
    model = build_model(args.model, init).to(device)
    if resume_state:
        model.load_state_dict(load_checkpoint(args.resume))
    opt = make_optimizer(model, args)
    if resume_state:
        opt.load_state_dict(resume_state["optimizer_state"])

    # Data: random crops + flips of Cityscapes train, with synthetic weather.
    effects = [] if args.weather == ["none"] else args.weather
    # Runs saved before --fog-beta existed used the default range.
    fog_beta = getattr(args, "fog_beta", [0.005, 0.04])
    fda_targets = image_paths(args.data, args.fda_targets) if "fda" in effects else None
    night_w = getattr(args, "night_weight_source", 1.0)
    effect_weights = fda_weights = None
    if night_w != 1.0:
        effect_weights = [night_w if e == "night" else 1.0 for e in effects]
        if fda_targets:
            fda_weights = [night_w if c == "night" else 1.0 for c in image_conditions(args.data, args.fda_targets)]
    augment = WeatherAugment(effects=effects, p=args.weather_p, fda_targets=fda_targets, fog_beta=fog_beta,
                             fda_beta=getattr(args, "fda_beta", [0.005, 0.02]), effect_weights=effect_weights,
                             fda_weights=fda_weights) if effects else None
    train_set = SegDataset(args.data, "cityscapes", "train", crop=args.crop, flip=True, augment=augment)
    # With pseudo-labels, half of each batch is ACDC, so the batch keeps its shape for MIOpen.
    target, target_batch, target_workers, target_text = None, 0, 0, ""
    if getattr(args, "pseudo", None):
        target_data = target_set(args)
        target_batch, target_workers = args.batch // 2, args.workers // 3
        target = forever(train_loader(target_data, target_batch, target_workers, device, args.seed + start_it + 1))
        target_text = f", plus {len(target_data)} pseudo-labelled ACDC crops"
    batches = forever(train_loader(train_set, args.batch - target_batch, args.workers - target_workers, device,
                                   args.seed + start_it))
    eval_sets = args.eval_sets or default_eval_sets(args.data)
    dtype = PRECISIONS[args.precision]
    print(f"run {args.name}: {len(train_set)} train crops{target_text}, weather {effects or 'none'} "
          f"(p={args.weather_p}), {args.iters} iters, eval on {eval_sets}", flush=True)

    log = open(out / "log.jsonl", "a")
    t_start = t_last = time.time()
    it = start_it
    weather_seen, loss_sum, target_sum, loss_n = Counter(), 0.0, 0.0, 0
    stopped_early = False
    while it < args.iters:
        batch = next(batches)
        model.train()
        if args.freeze_bn:
            set_bn_eval(model)
        lr = args.lr * (1 - it / args.iters) ** 0.9
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        image, label = batch["image"], batch["label"]
        n_source = len(image)
        if target is not None:
            extra = next(target)
            image, label = torch.cat([image, extra["image"]]), torch.cat([label, extra["label"]])
        image = image.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            out_all = logits(model, image).float()
            loss = cross_entropy(out_all[:n_source], label[:n_source])
            if target is not None:
                target_loss = cross_entropy(out_all[n_source:], label[n_source:])
                loss = (loss + getattr(args, "pseudo_weight", 1.0) * target_loss) / 2
                target_sum += target_loss.item()
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss is {loss.item()} at iter {it}; stopping")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
        loss_sum, loss_n = loss_sum + loss.item(), loss_n + 1
        weather_seen.update(batch.get("weather", ["clear"] * n_source))

        if it % args.log_every == 0 or it == args.iters:
            now = time.time()
            rec = {"iter": it, "loss": loss_sum / loss_n, "lr": lr,
                   "s_per_iter": (now - t_last) / loss_n, "weather": dict(weather_seen)}
            if target is not None:
                rec["loss_target"] = target_sum / loss_n
            print(f"iter {it:6d}  loss {rec['loss']:.4f}  lr {lr:.2e}  {rec['s_per_iter']:.3f} s/it  "
                  f"weather {dict(weather_seen)}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_last, loss_sum, target_sum, loss_n, weather_seen = now, 0.0, 0.0, 0, Counter()

        if it % args.eval_every == 0 or it == args.iters:
            results, score_key = run_eval(model, args.data, eval_sets, device, "fp32")
            score = results[score_key]["mIoU"]
            print("  eval " + "  ".join(f"{k} {100 * v['mIoU']:.1f}" for k, v in results.items()), flush=True)
            log.write(json.dumps({"iter": it, "eval": results, "score_key": score_key}) + "\n")
            log.flush()
            if best is None or score > best["score"]:
                best = {"score": score, "key": score_key, "iter": it}
                save(out / "best.pth", model, opt, it, args, best)
            save(out / "last.pth", model, opt, it, args, best)

        if args.time_limit and (time.time() - t_start) / 60 > args.time_limit - 2 and it < args.iters:
            save(out / "last.pth", model, opt, it, args, best)
            print(f"time limit: saved at iter {it}; continue with --resume {out / 'last.pth'}", flush=True)
            stopped_early = True
            break

    log.close()
    if not stopped_early:
        print(f"done: best {best['key']} mIoU {100 * best['score']:.1f} at iter {best['iter']} -> {out}")
    return best


if __name__ == "__main__":
    main()
