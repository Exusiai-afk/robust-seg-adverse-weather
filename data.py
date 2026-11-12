"""PyTorch datasets over the output of prepare_data.py (named data.py so it does
not shadow the Hugging Face `datasets` package).

    train = SegDataset(root, "cityscapes", "train", crop=512, flip=True)
    target = SegDataset(root, "acdc", "train", labels=False, refs=True, crop=512, flip=True)
    val = SegDataset(root, "acdc", "val", conditions=["night"])
    pseudo = SegDataset(root, "acdc", "train", labels=False, pseudo="labels/run0", crop=512, flip=True)

Each item is a dict: image (3xHxW float, ImageNet-normalised), label (HxW int64,
255 = ignore) unless labels=False, ref (clear-weather reference image) if refs=True,
plus name and condition strings.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# ImageNet statistics, as used by the pretrained backbones (torchvision, VainF).
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_index(root):
    return json.loads((Path(root).expanduser() / "index.json").read_text())


def recording(name):
    """Recording of an ACDC image: GOPR0475 for GOPR0475_frame_000041."""
    return name.split("_frame")[0]


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(rgb):
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def denormalize(x):
    """Inverse of to_tensor, for visualisation: 3xHxW tensor -> HxWx3 uint8 RGB."""
    rgb = x.permute(1, 2, 0).cpu().numpy() * STD + MEAN
    return (rgb.clip(0, 1) * 255).round().astype(np.uint8)


class SegDataset(Dataset):
    def __init__(self, root, dataset, split, conditions=None, labels=True, refs=False,
                 crop=None, flip=False, depth=False, augment=None, pseudo=None, skip_recordings=()):
        """
        root: output folder of prepare_data.py
        dataset: "cityscapes" or "acdc"; split: "train", "val" or "test"
        conditions: ACDC conditions to keep (default: all)
        labels / refs / depth: load labels / clear-weather reference images / depth maps
        crop: side of a random square crop (training); None keeps the whole image
        flip: random horizontal flip (training)
        augment: e.g. weather.WeatherAugment; applied to the image after crop and flip.
            Labels are never changed. Items then also carry "weather", the effect used.
        pseudo: folder from pseudo_labels.py; its <name>.png is returned as "label". With
            labels=False the dataset's own labels are never opened.
        skip_recordings: recording ids (see recording()) to leave out
        """
        self.root = Path(root).expanduser()
        self.labels, self.refs, self.crop, self.flip = labels, refs, crop, flip
        self.augment = augment
        self.pseudo = None if pseudo is None else Path(pseudo).expanduser()
        self.depth = depth or bool(augment is not None and augment.needs_depth)
        self.items = [e for e in load_index(self.root)["items"]
                      if e["dataset"] == dataset and e["split"] == split
                      and (conditions is None or e["condition"] in conditions)
                      and recording(e["name"]) not in skip_recordings]
        if not self.items:
            raise ValueError(f"no {dataset}/{split} items for conditions {conditions} in {self.root}")
        for flag, key in ((labels, "label"), (refs, "ref"), (self.depth, "depth")):
            missing = [e["name"] for e in self.items if flag and e.get(key) is None]
            if missing:
                raise ValueError(f"{len(missing)} {dataset}/{split} items have no {key}, e.g. {missing[0]}")
        if self.pseudo is not None:
            missing = [e["name"] for e in self.items if not (self.pseudo / f"{e['name']}.png").exists()]
            if missing:
                raise ValueError(f"{len(missing)} items have no pseudo-label in {self.pseudo}, e.g. {missing[0]}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        arrays = {"image": read_rgb(self.root / e["image"])}
        if self.pseudo is not None:
            arrays["label"] = cv2.imread(str(self.pseudo / f"{e['name']}.png"), cv2.IMREAD_UNCHANGED)
        elif self.labels:
            arrays["label"] = cv2.imread(str(self.root / e["label"]), cv2.IMREAD_UNCHANGED)
        if self.refs:
            arrays["ref"] = read_rgb(self.root / e["ref"])
        if self.depth:  # stored as metres x 10 in a uint16 PNG
            arrays["depth"] = cv2.imread(str(self.root / e["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 10

        if self.crop is not None:
            h, w = arrays["image"].shape[:2]
            for k, a in arrays.items():
                # Crops need pixel-aligned arrays: val labels stay full-resolution.
                assert a.shape[:2] == (h, w), f"{k} of {e['name']} is {a.shape[:2]}, image is {(h, w)}"
            c = self.crop
            y0 = int(torch.randint(0, h - c + 1, ()))
            x0 = int(torch.randint(0, w - c + 1, ()))
            arrays = {k: a[y0:y0 + c, x0:x0 + c] for k, a in arrays.items()}
        if self.flip and torch.rand(()) < 0.5:
            arrays = {k: a[:, ::-1] for k, a in arrays.items()}

        out = {"name": e["name"], "condition": e["condition"]}
        if self.augment is not None:
            arrays["image"], out["weather"] = self.augment(np.ascontiguousarray(arrays["image"]),
                                                          depth=arrays.get("depth"), label=arrays.get("label"))
        out["image"] = to_tensor(arrays["image"])
        if "label" in arrays:
            out["label"] = torch.from_numpy(arrays["label"].astype(np.int64))
        if self.refs:
            out["ref"] = to_tensor(arrays["ref"])
        if self.depth:
            out["depth"] = torch.from_numpy(np.ascontiguousarray(arrays["depth"]))
        return out
