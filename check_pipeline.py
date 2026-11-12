"""Test the metrics, preprocessing, datasets and evaluation on fake data.

    python check_pipeline.py

Builds small fake Cityscapes and ACDC trees with the real folder layout, file names
and image sizes, runs prepare_data.py on them and checks every step. Needs no
download and no GPU.
"""
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import evaluate
import prepare_data
from data import SegDataset, denormalize, read_rgb, to_tensor
from labels import CLASSES, ID_TO_TRAIN_ID, IGNORE, NUM_CLASSES
from metrics import ConfusionMatrix, format_table
from weather import WeatherAugment

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- metrics

def check_metrics():
    road, car = CLASSES.index("road"), CLASSES.index("car")
    # The worked example: 120 GT car pixels, 100 predicted, 80 overlap -> 80/140.
    target = torch.full((300,), road)
    target[:120] = car
    pred = torch.full((300,), road)
    pred[40:140] = car
    cm = ConfusionMatrix()
    cm.update(pred, target)
    iou = cm.iou()
    assert math.isclose(iou[car], 80 / 140) and math.isclose(iou[road], 160 / 220)
    assert torch.isnan(iou[[i for i in range(NUM_CLASSES) if i not in (road, car)]]).all()
    assert math.isclose(cm.summary()["mIoU"], (80 / 140 + 160 / 220) / 2)

    # Ignored pixels are not counted, whatever is predicted there.
    cm.update(torch.full((50,), car), torch.full((50,), IGNORE))
    assert math.isclose(cm.iou()[car], 80 / 140)

    # A class predicted but absent from the ground truth scores 0 and counts in the mean.
    cm.update(torch.tensor([5]), torch.tensor([road]))
    assert cm.iou()[5] == 0 and math.isclose(cm.summary()["mIoU"], (80 / 140 + 160 / 221 + 0) / 3)

    # Random data against a plain per-class loop.
    t = torch.from_numpy(rng.choice([*range(NUM_CLASSES), IGNORE], size=(4, 64, 64)))
    p = torch.from_numpy(rng.integers(0, NUM_CLASSES, size=(4, 64, 64)))
    cm = ConfusionMatrix()
    cm.update(p[:2], t[:2])
    cm.update(p[2:], t[2:])
    valid = t != IGNORE
    for c in range(NUM_CLASSES):
        tp = ((p == c) & (t == c) & valid).sum().item()
        union = (((p == c) | (t == c)) & valid).sum().item()
        assert math.isclose(cm.iou()[c].item(), tp / union)

    try:
        ConfusionMatrix().update(torch.tensor([0]), torch.tensor([30]))
        raise AssertionError("a label value of 30 should be rejected")
    except ValueError:
        pass
    print("metrics OK")


# ---------------------------------------------------------------- fake raw data

def blocks(h, w, block, values):
    """Label map made of square blocks with random values (survives 2x nearest resizing)."""
    grid = rng.choice(values, size=(h // block, w // block)).astype(np.uint8)
    return np.kron(grid, np.ones((block, block), dtype=np.uint8))


def smooth_image(h, w):
    y, x = np.mgrid[0:h, 0:w]
    base = rng.integers(0, 256, 3)
    img = np.stack([(x * 255 // w + base[0]) % 256, (y * 255 // h + base[1]) % 256,
                    ((x + y) * 255 // (h + w) + base[2]) % 256], axis=-1)
    return img.astype(np.uint8)


def write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)


def make_fake_raw(root):
    cs, acdc = root / "cityscapes", root / "acdc"
    for split, cities in (("train", ("aachen", "bochum")), ("val", ("frankfurt",))):
        for city in cities:
            for frame in (19, 20):
                name = f"{city}_000000_{frame:06d}"
                write(cs / "leftImg8bit" / split / city / f"{name}_leftImg8bit.png", smooth_image(1024, 2048))
                write(cs / "gtFine" / split / city / f"{name}_gtFine_labelIds.png",
                      blocks(1024, 2048, 64, list(range(34))))
                # Disparity 257 -> d = 1 px -> depth = baseline * fx = 0.2 * 2000 = 400 m,
                # with one missing block (0) to be filled in.
                disparity = np.full((1024, 2048), 257, np.uint16)
                disparity[256:320, 512:576] = 0
                write(cs / "disparity" / split / city / f"{name}_disparity.png", disparity)
                camera = cs / "camera" / split / city / f"{name}_camera.json"
                camera.parent.mkdir(parents=True, exist_ok=True)
                camera.write_text(json.dumps({"extrinsic": {"baseline": 0.2}, "intrinsic": {"fx": 2000.0}}))
    for cond in prepare_data.CONDITIONS:
        for split, frames in (("train", (1, 2)), ("val", (3, 4)), ("test", (5,))):
            rec = "GOPR0475"
            for frame in frames:
                name = f"{rec}_frame_{frame:06d}"
                write(acdc / "rgb_anon" / cond / split / rec / f"{name}_rgb_anon.png", smooth_image(1080, 1920))
                if not (cond == "snow" and split == "train" and frame == 2):  # one missing reference image
                    write(acdc / "rgb_anon" / cond / f"{split}_ref" / rec / f"{name}_rgb_ref_anon.png",
                          smooth_image(1080, 1920))
                if split != "test":
                    write(acdc / "gt" / cond / split / rec / f"{name}_gt_labelTrainIds.png",
                          blocks(1080, 1920, 60, [*range(NUM_CLASSES), IGNORE]))
    # Foggy Driving: images of different sizes, fine labels in test/, coarse in test_extra/.
    fd = root / "foggy_driving" / "Foggy_Driving"
    for folder, kind, source, name, (h, w) in (
            ("test", "gtFine", "pedestrian", "pedestrian_20161201_101324", (480, 640)),
            ("test", "gtFine", "public", "public_20161213_082127", (960, 1280)),
            ("test_extra", "gtCoarse", "web", "web_fog_tcr", (417, 625)),
            ("test_extra", "gtCoarse", "pedestrian", "pedestrian_20161201_101632", (612, 612))):
        write(fd / "leftImg8bit" / folder / source / f"{name}_leftImg8bit.png", smooth_image(h, w))
        write(fd / kind / folder / source / f"{name}_{kind}_labelTrainIds.png",
              blocks(h, w, 1, [*range(NUM_CLASSES), IGNORE]))
    # BDD100K: 10K images + trainId maps; weather tags only for some 10K train images.
    bdd = root / "bdd100k"
    for split, name, tag in (("train", "aaaa0001-night", {"weather": "clear", "timeofday": "night"}),
                             ("train", "aaaa0002-rain", {"weather": "rainy", "timeofday": "daytime"}),
                             ("train", "aaaa0003-clear", {"weather": "clear", "timeofday": "daytime"}),
                             ("train", "aaaa0004-overcast", {"weather": "overcast", "timeofday": "daytime"}),
                             ("train", "aaaa0005-untagged", None),
                             ("val", "bbbb0001-val", None)):
        write(bdd / "images" / "10k" / split / f"{name}.jpg", smooth_image(720, 1280))
        write(bdd / "seg_maps" / "labels" / split / f"{name}_train_id.png",
              blocks(720, 1280, 40, [*range(NUM_CLASSES), IGNORE]))
        if tag is not None:
            j = bdd / "labels_100k" / "100k" / "train" / f"{name}.json"
            j.parent.mkdir(parents=True, exist_ok=True)
            j.write_text(json.dumps({"name": name, "frames": [], "attributes": tag}))
    return cs, acdc, fd.parent, bdd


# ---------------------------------------------------------------- preprocessing

def check_prepare(raw, out):
    cs, acdc, fd, bdd = make_fake_raw(raw)
    prepare_data.main(["--cityscapes", str(cs), "--acdc", str(acdc), "--foggy-driving", str(fd),
                       "--bdd100k", str(bdd), "--out", str(out), "--workers", "4", "--depth"])
    index = json.loads((out / "index.json").read_text())
    items = index["items"]
    count = lambda **kw: sum(all(e[k] == v for k, v in kw.items()) for e in items)
    assert count(dataset="cityscapes", split="train") == 4 and count(dataset="cityscapes", split="val") == 2
    assert all(count(dataset="acdc", condition=c, split="val") == 2 for c in prepare_data.CONDITIONS)
    assert count(dataset="acdc", split="test") == 4 and all(
        e["label"] is None for e in items if e["dataset"] == "acdc" and e["split"] == "test")
    assert all(e["scale"] == 0.5 for e in items)
    # Foggy Driving: 2 fine + 2 coarse, images halved, labels kept at full size and unchanged.
    assert count(dataset="foggy_driving", condition="fine", split="test") == 2
    assert count(dataset="foggy_driving", condition="coarse", split="test") == 2
    e = next(e for e in items if e["name"] == "web_fog_tcr")
    assert cv2.imread(str(out / e["image"])).shape == (208, 312, 3)
    raw_label = cv2.imread(str(fd / "Foggy_Driving/gtCoarse/test_extra/web/web_fog_tcr_gtCoarse_labelTrainIds.png"),
                           cv2.IMREAD_UNCHANGED)
    assert np.array_equal(cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED), raw_label)
    assert sum(e["ref"] is None for e in items if e["dataset"] == "acdc") == 1
    # BDD100K: tagged train images -> split "weather" by condition; overcast and untagged dropped.
    bdd_items = {e["name"]: (e["split"], e["condition"]) for e in items if e["dataset"] == "bdd100k"}
    assert bdd_items == {"aaaa0001-night": ("weather", "night"), "aaaa0002-rain": ("weather", "rain"),
                         "aaaa0003-clear": ("weather", "clear"), "bbbb0001-val": ("val", "unknown")}
    e = next(e for e in items if e["name"] == "aaaa0002-rain")
    assert cv2.imread(str(out / e["image"])).shape == (360, 640, 3)
    assert cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED).shape == (720, 1280)

    by_name = {(e["dataset"], e["condition"], e["split"], e["name"]): e for e in items}
    # Cityscapes: images halved, labelIds -> trainIds; train labels halved, val labels full size.
    for split, size in (("train", (512, 1024)), ("val", (1024, 2048))):
        e = by_name[("cityscapes", "clear", split, f"{'aachen' if split == 'train' else 'frankfurt'}_000000_000019")]
        city = e["name"].split("_")[0]
        assert cv2.imread(str(out / e["image"])).shape == (512, 1024, 3)
        raw_label = cv2.imread(str(cs / "gtFine" / split / city / f"{e['name']}_gtFine_labelIds.png"),
                               cv2.IMREAD_UNCHANGED)
        label = cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED)
        assert label.shape == size
        expected = ID_TO_TRAIN_ID[raw_label]
        assert np.array_equal(label, expected if split == "val" else expected[::2, ::2])
    # Depth (Cityscapes only): 400 m everywhere (the hole filled too), 1000 m on sky,
    # 2 m on the ego vehicle (labelId 1, which becomes ignore = 255 among other ids).
    assert all(e["depth"] is None for e in items if e["dataset"] == "acdc")
    e = by_name[("cityscapes", "clear", "train", "aachen_000000_000019")]
    depth = cv2.imread(str(out / e["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 10
    ids = cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED)
    assert depth.shape == (512, 1024) and depth.dtype == np.float32
    assert np.all(depth[ids == 10] == 1000)
    assert np.all(depth[(ids != 10) & (ids != IGNORE)] == 400)
    assert set(np.unique(depth[ids == IGNORE]).tolist()) <= {2.0, 400.0}
    # ACDC: 1920x1080 -> 960x540; trainIds copied unchanged; references resized too.
    e = by_name[("acdc", "night", "val", "GOPR0475_frame_000003")]
    assert cv2.imread(str(out / e["image"])).shape == (540, 960, 3)
    assert cv2.imread(str(out / e["ref"])).shape == (540, 960, 3)
    raw_label = cv2.imread(str(acdc / "gt/night/val/GOPR0475/GOPR0475_frame_000003_gt_labelTrainIds.png"),
                           cv2.IMREAD_UNCHANGED)
    assert np.array_equal(cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED), raw_label)

    # A second run skips existing files and keeps the other dataset in the index.
    mtime = (out / e["image"]).stat().st_mtime
    prepare_data.main(["--acdc", str(acdc), "--out", str(out), "--workers", "2"])
    assert (out / e["image"]).stat().st_mtime == mtime
    assert json.loads((out / "index.json").read_text())["items"] == items
    print("prepare_data OK")


# ---------------------------------------------------------------- datasets

def check_datasets(out):
    train = SegDataset(out, "cityscapes", "train", crop=512, flip=True)
    x = train[0]
    assert x["image"].shape == (3, 512, 512) and x["label"].shape == (512, 512)
    assert x["label"].dtype == torch.int64 and set(x["label"].unique().tolist()) <= {*range(19), IGNORE}

    val = SegDataset(out, "cityscapes", "val")
    x = val[0]
    assert x["image"].shape == (3, 512, 1024) and x["label"].shape == (1024, 2048)

    fog = SegDataset(out, "acdc", "train", conditions=["fog"], labels=False, refs=True, crop=512, flip=True)
    x = fog[1]
    assert "label" not in x and x["ref"].shape == x["image"].shape == (3, 512, 512)
    assert x["condition"] == "fog"
    try:
        SegDataset(out, "acdc", "train", conditions=["snow"], refs=True)
        raise AssertionError("missing reference image should be reported")
    except ValueError:
        pass

    # Crop and flip move image and label together.
    ds = SegDataset(out, "acdc", "train", conditions=["rain"], crop=512, flip=True)
    full = SegDataset(out, "acdc", "train", conditions=["rain"])[0]
    for _ in range(5):
        x = ds[0]
        img = denormalize(x["image"])
        big = denormalize(full["image"])
        # Locate the crop in the full image, then its label must be the same window.
        lab, full_lab = x["label"].numpy(), full["label"].numpy()
        found = False
        for flipped in (False, True):
            src_img = np.ascontiguousarray(big[:, ::-1] if flipped else big)  # OpenCV needs contiguous
            src_lab = full_lab[:, ::-1] if flipped else full_lab
            # matchTemplate's score has float rounding error, so confirm the best match exactly.
            res = cv2.matchTemplate(src_img, img, cv2.TM_SQDIFF)
            y0, x0 = np.unravel_index(res.argmin(), res.shape)
            if np.array_equal(src_img[y0:y0 + 512, x0:x0 + 512], img):
                assert np.array_equal(src_lab[y0:y0 + 512, x0:x0 + 512], lab)
                found = True
                break
        assert found, "crop not found in the full image"

    # Weather augmentation changes the image only; crop, flip and label stay the same.
    aug = WeatherAugment(p=1.0)
    weathered = SegDataset(out, "cityscapes", "train", crop=512, flip=True, augment=aug)
    seen = set()
    for i in range(12):
        torch.manual_seed(i)
        a = weathered[i % len(weathered)]
        torch.manual_seed(i)
        b = train[i % len(train)]
        assert torch.equal(a["label"], b["label"]) and not torch.equal(a["image"], b["image"])
        assert a["depth"].shape == (512, 512) and a["weather"] in aug.effects
        seen.add(a["weather"])
    assert len(seen) >= 3, seen

    loader = DataLoader(train, batch_size=2, num_workers=2, shuffle=True)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 512, 512) and len(batch["condition"]) == 2

    rgb = read_rgb(out / train.items[0]["image"])
    assert np.abs(denormalize(to_tensor(rgb)).astype(int) - rgb).max() <= 1
    print("datasets OK")


# ---------------------------------------------------------------- evaluation

class ConstantRoad(nn.Module):
    """Predicts road everywhere, at 1/8 resolution, so evaluation must upsample."""

    def forward(self, x):
        out = torch.zeros(x.shape[0], NUM_CLASSES, x.shape[2] // 8, x.shape[3] // 8, device=x.device)
        out[:, CLASSES.index("road")] = 1
        return {"out": out}


def check_evaluate(out):
    device = torch.device("cpu")
    for dataset, split in (("cityscapes", "val"), ("acdc", "val"), ("foggy_driving", "test"),
                           ("bdd100k", "weather")):
        # Foggy Driving images differ in size, so make_loader evaluates them one by one.
        _, _, loader = evaluate.make_loader(out, f"{dataset}:{split}", batch=2, workers=0)
        assert loader.batch_size == (1 if dataset == "foggy_driving" else 2)
        mats = evaluate.evaluate(ConstantRoad(), loader, device)
        labels = {}
        for e in loader.dataset.items:
            labels.setdefault(e["condition"], []).append(
                cv2.imread(str(out / e["label"]), cv2.IMREAD_UNCHANGED))
        labels["all"] = [l for ls in labels.values() for l in ls]
        assert set(mats) == set(labels) - ({"all"} if len(labels) == 2 else set())
        for cond, mat in mats.items():
            gt = np.concatenate([l.ravel() for l in labels[cond]])
            valid = gt != IGNORE
            iou = mat.iou()
            # Road: TP = road pixels, FP = every other valid pixel, FN = 0.
            assert math.isclose(iou[0].item(), (gt == 0).sum() / valid.sum())
            for c in range(1, NUM_CLASSES):
                assert (iou[c] == 0) if (gt == c).any() else torch.isnan(iou[c])

    # The command-line path, with a real (random-init) network on CPU.
    json_out = out / "results.json"
    evaluate.main(["--data", str(out), "--model", "tv_deeplabv3_mbv3", "--device", "cpu",
                   "--sets", "cityscapes:val", "acdc:val", "acdc:val:night", "foggy_driving:test",
                   "--workers", "0", "--out", str(json_out)])
    res = json.loads(json_out.read_text())["results"]
    assert {"cityscapes/val", "acdc/val/all", "acdc/val/fog", "acdc/val/night",
            "foggy_driving/test/fine", "foggy_driving/test/coarse", "foggy_driving/test/all"} <= set(res)
    print("evaluate OK")


def main():
    torch.manual_seed(0)
    check_metrics()
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "prepared"
        check_prepare(raw, out)
        check_datasets(out)
        check_evaluate(out)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
