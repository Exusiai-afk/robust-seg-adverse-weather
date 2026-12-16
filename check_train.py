"""Smoke test for train.py on the fake data of check_pipeline.py (CPU, a few iterations).

    python check_train.py

Checks that training runs with and without weather, writes checkpoints and a log,
evaluates, resumes from last.pth exactly where it stopped, and that a resumed run can be
extended with --iters. Also checks the pseudo-label rule, and that self-training reads
pseudo-labels instead of real ones, skips recordings, and that learning rate 0 moves only
BatchNorm statistics.
"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

import check_pipeline
import prepare_data
import pseudo_labels
import train
from data import SegDataset, load_index, recording
from labels import IGNORE


def check_thresholds():
    """The rule of the FDA code, on classes with known confidences."""
    pred = np.array([0] * 101 + [1] * 50 + [3] * 2, np.uint8)
    conf = np.array(list(np.linspace(0, 1, 101)) + [0.95] * 40 + [0.5] * 10 + [0.2, 0.4], np.float32)
    t = pseudo_labels.class_thresholds(pred, conf)
    assert abs(t[0] - 0.66) < 1e-6, "class 0: the 66th percentile, under the cap"
    assert abs(t[1] - 0.9) < 1e-6, "class 1: the percentile is 0.95, so the cap applies"
    assert t[2] == 0, "a class never predicted"
    assert abs(t[3] - 0.332) < 1e-6
    out = pseudo_labels.apply_thresholds(pred, conf, t)
    assert out.dtype == np.uint8 and (out[:66] == IGNORE).all() and (out[67:101] == 0).all()
    assert (out[101:141] == 1).all() and (out[141:151] == IGNORE).all()
    assert out[151] == IGNORE and out[152] == 3


def check_self_training(common, data, tmp, teacher):
    pseudo = tmp / "pseudo"
    pseudo_labels.main(["--run", str(teacher), "--out", str(pseudo), "--data", str(data),
                        "--model", "tv_deeplabv3_mbv3", "--device", "cpu", "--workers", "0"])
    items = [e for e in load_index(data)["items"] if e["dataset"] == "acdc" and e["split"] == "train"]
    # The fake data repeats names across conditions; real ACDC names are unique (checked in the log).
    assert {p.stem for p in pseudo.glob("*.png")} == {e["name"] for e in items}
    meta = json.loads((pseudo / "meta.json").read_text())
    assert meta["images"] == len(items) and 0 < meta["kept"] <= 1

    # The dataset returns pseudo-labels. With a real label file missing it still works, so it opens none.
    first = items[0]
    constant = np.full(cv2.imread(str(pseudo / f"{first['name']}.png"), cv2.IMREAD_UNCHANGED).shape, 7, np.uint8)
    backup = (pseudo / f"{first['name']}.png").read_bytes()
    cv2.imwrite(str(pseudo / f"{first['name']}.png"), constant)
    real = Path(data) / first["label"]
    hidden = real.with_suffix(".hidden")
    real.rename(hidden)
    ds = SegDataset(data, "acdc", "train", labels=False, pseudo=pseudo)
    item = ds[[e["name"] for e in ds.items].index(first["name"])]
    assert (item["label"] == 7).all()
    hidden.rename(real)
    (pseudo / f"{first['name']}.png").write_bytes(backup)

    # Skipping a recording removes its images. The fake data has one recording, so nothing is left.
    assert len(SegDataset(data, "acdc", "train", labels=False, pseudo=pseudo, skip_recordings={"other"})) == len(items)
    try:
        SegDataset(data, "acdc", "train", labels=False, pseudo=pseudo, skip_recordings={recording(first["name"])})
    except ValueError:
        pass
    else:
        raise AssertionError("the skipped recording is still there")

    # Half of each batch is ACDC, and the target loss is logged.
    best = train.main(common + ["--name", "st", "--iters", "2", "--eval-every", "2", "--weather", "none",
                                "--pseudo", str(pseudo)])
    run = tmp / "runs" / "st"
    lines = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    steps = [l for l in lines if "loss" in l]
    assert all(s["loss_target"] > 0 for s in steps) and sum(sum(s["weather"].values()) for s in steps) == 2
    ck = torch.load(run / "last.pth", weights_only=True)
    assert ck["args"]["pseudo"] == str(pseudo)

    # Resume keeps the pseudo-labels.
    train.main(["--resume", str(run / "last.pth"), "--iters", "3", "--device", "cpu", "--workers", "0"])
    steps = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert [s["iter"] for s in steps if "loss" in s] == [1, 2, 3] and "loss_target" in steps[-2]

    # The BatchNorm control: nothing but BatchNorm statistics may change.
    before = torch.load(teacher / "last.pth", weights_only=True)["model_state"]
    train.main(common + ["--name", "bn", "--iters", "2", "--eval-every", "2", "--weather", "none", "--lr", "0",
                         "--pseudo", str(pseudo), "--init", str(teacher / "last.pth")])
    after = torch.load(tmp / "runs" / "bn" / "last.pth", weights_only=True)["model_state"]
    assert before.keys() == after.keys()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.rsplit(".", 1)[1] in ("running_mean", "running_var", "num_batches_tracked")
                           for k in changed), changed


def check_night_and_segformer(common, data, tmp, labels):
    """Night weights draw night k times as often; SegFormer-B0 trains with AdamW and a 10x decoder."""
    import argparse
    from collections import Counter
    from weather import WeatherAugment
    # Target side: each night image is listed k times.
    args = argparse.Namespace(data=data, pseudo=labels, crop=256, pseudo_unseen=False, night_weight_target=3)
    ds = train.target_set(args)
    base = ds.dataset
    n_night = sum(e["condition"] == "night" for e in base.items)
    assert n_night > 0 and len(ds) == len(base) + 2 * n_night
    assert Counter(base.items[i]["condition"] for i in ds.indices)["night"] == 3 * n_night
    # Source side: the drawn effects follow the weights (night 2 of 5 here), FDA targets too.
    torch.manual_seed(0)
    aug = WeatherAugment(effects=("rain", "night", "snow", "jitter"), p=1.0, effect_weights=[1, 2, 1, 1])
    img = np.full((32, 32, 3), 128, np.uint8)
    drawn = Counter(aug(img)[1] for _ in range(2000))
    assert abs(drawn["night"] / 2000 - 0.4) < 0.04, drawn
    try:
        WeatherAugment(effects=("rain", "night"), effect_weights=[1])
        raise AssertionError("a wrong number of weights must fail")
    except ValueError:
        pass
    conds = train.image_conditions(data, "acdc:train")
    assert len(conds) == len(train.image_paths(data, "acdc:train")) and "night" in conds
    # A short SegFormer-B0 run from random weights, with the decoder at 10x the learning rate.
    run = tmp / "runs" / "seg"
    assert common[2:4] == ["--model", "tv_deeplabv3_mbv3"]
    train.main(common[:2] + ["--model", "segformer_b0"] + common[4:]
               + ["--name", "seg", "--iters", "2", "--eval-every", "2", "--weather", "fog", "night", "fda",
                  "--night-weight-source", "2", "--optim", "adamw", "--lr", "6e-5", "--weight-decay", "0.01",
                  "--head-lr-mult", "10", "--pseudo", str(labels), "--night-weight-target", "2"])
    ck = torch.load(run / "last.pth", weights_only=True)
    groups = ck["optimizer_state"]["param_groups"]
    assert [g["lr_mult"] for g in groups] == [1.0, 10.0] and ck["args"]["model"] == "segformer_b0"
    assert ck["args"]["optim"] == "adamw" and ck["args"]["night_weight_source"] == 2.0
    print("night weights and SegFormer OK")


def main():
    check_thresholds()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cs, acdc, fd, bdd = check_pipeline.make_fake_raw(tmp / "raw")
        data = tmp / "prepared"
        prepare_data.main(["--cityscapes", str(cs), "--acdc", str(acdc), "--foggy-driving", str(fd),
                           "--bdd100k", str(bdd), "--out", str(data), "--workers", "2", "--depth"])
        common = ["--data", str(data), "--model", "tv_deeplabv3_mbv3", "--init", "none",
                  "--device", "cpu", "--workers", "0", "--batch", "2", "--crop", "256",
                  "--runs", str(tmp / "runs"), "--log-every", "1"]

        # Weather run: 4 iterations, evaluation at 2 and 4, ACDC val evaluated too.
        best = train.main(common + ["--name", "w", "--iters", "4", "--eval-every", "2",
                                    "--weather", "fog", "night", "rain", "snow", "--weather-p", "1",
                                    "--fog-beta", "0.005", "0.02"])
        run = tmp / "runs" / "w"
        lines = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
        steps = [l for l in lines if "loss" in l]
        evals = [l for l in lines if "eval" in l]
        assert [s["iter"] for s in steps] == [1, 2, 3, 4] and [e["iter"] for e in evals] == [2, 4]
        assert sum(sum(s["weather"].values()) for s in steps) == 8 and "clear" not in steps[0]["weather"]
        assert evals[0]["score_key"] == "acdc/val/all" and "cityscapes/val" in evals[0]["eval"]
        assert "foggy_driving/test/all" in evals[0]["eval"] and "bdd100k/weather/night" in evals[0]["eval"]
        assert (run / "best.pth").exists() and (run / "last.pth").exists() and best["iter"] in (2, 4)
        ck = torch.load(run / "last.pth", weights_only=True)
        assert ck["iter"] == 4 and ck["args"]["weather"] == ["fog", "night", "rain", "snow"]
        assert ck["args"]["fog_beta"] == [0.005, 0.02]

        # Resume the finished run with more iterations: it continues at 5 with the same settings.
        train.main(["--resume", str(run / "last.pth"), "--iters", "6", "--device", "cpu", "--workers", "0"])
        lines = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
        assert [l["iter"] for l in lines if "loss" in l] == [1, 2, 3, 4, 5, 6]
        assert torch.load(run / "last.pth", weights_only=True)["iter"] == 6

        # No weather.
        train.main(common + ["--name", "plain", "--iters", "2", "--eval-every", "2", "--weather", "none"])
        lines = [json.loads(l) for l in (tmp / "runs" / "plain" / "log.jsonl").read_text().splitlines()]
        assert all(set(l["weather"]) == {"clear"} for l in lines if "loss" in l)

        # FDA: targets are the prepared ACDC train images, read from disk.
        targets = train.image_paths(data, "acdc:train")
        assert targets and all(p.exists() and p.parts[-5] == "acdc" and p.parts[-3] == "train" for p in targets)
        refs = train.image_paths(data, "acdc:train:ref")
        assert len(refs) == len(targets) - 1, "the fake data leaves one train item without a reference"
        assert set(refs).isdisjoint(targets) and all(p.exists() for p in refs)
        train.main(common + ["--name", "f", "--iters", "2", "--eval-every", "2", "--weather", "fda",
                             "--weather-p", "1"])
        lines = [json.loads(l) for l in (tmp / "runs" / "f" / "log.jsonl").read_text().splitlines()]
        assert all(set(l["weather"]) == {"fda"} for l in lines if "loss" in l)
        assert torch.load(tmp / "runs" / "f" / "last.pth", weights_only=True)["args"]["fda_targets"] == "acdc:train"

        check_self_training(common, data, tmp, tmp / "runs" / "f")
        check_night_and_segformer(common, data, tmp, tmp / "pseudo")
    print("\ntrain checks passed")


if __name__ == "__main__":
    main()
