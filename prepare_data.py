"""Resize Cityscapes and ACDC once, convert labels to trainIds and write an index.

    python prepare_data.py --cityscapes ~/datasets/cityscapes --acdc ~/datasets/acdc \
        --out ~/datasets/prepared
    python prepare_data.py --foggy-driving ~/datasets/foggy_driving --scale 1.0 \
        --out ~/datasets/prepared      # datasets can be added to the same index separately

Expected raw layouts (as downloaded and unzipped):
    cityscapes/leftImg8bit/{train,val}/<city>/<name>_leftImg8bit.png
    cityscapes/gtFine/{train,val}/<city>/<name>_gtFine_labelIds.png
    cityscapes/disparity/{train,val}/<city>/<name>_disparity.png    (only for --depth)
    cityscapes/camera/{train,val}/<city>/<name>_camera.json         (only for --depth)
    acdc/rgb_anon/<cond>/{train,val,test}/<rec>/<name>_rgb_anon.png
    acdc/rgb_anon/<cond>/{train,val,test}_ref/<rec>/<name>_rgb_ref_anon.png
    acdc/gt/<cond>/{train,val}/<rec>/<name>_gt_labelTrainIds.png
    foggy_driving/Foggy_Driving/leftImg8bit/{test,test_extra}/<source>/<name>_leftImg8bit.png
    foggy_driving/Foggy_Driving/{gtFine/test,gtCoarse/test_extra}/<source>/<name>_gt*_labelTrainIds.png
    bdd100k/images/10k/{train,val}/<name>.jpg                  (bdd100k_images_10k.zip)
    bdd100k/seg_maps/labels/{train,val}/<name>_train_id.png    (bdd100k_seg_maps.zip)
    bdd100k/labels_100k/100k/{train,val,test}/<name>.json      (bdd100k_labels.zip: weather tags)

Images are downscaled by --scale (0.5: Cityscapes 2048x1024 -> 1024x512, ACDC
1920x1080 -> 960x540); each index item records its scale. Training labels are
downscaled with nearest neighbour; val and test labels keep full resolution, so
evaluation compares upsampled predictions against the original labels. Existing
outputs are skipped, so an interrupted run can resume.

Foggy Driving (101 real foggy scenes, evaluation only) becomes split "test" with
condition "fine" (33 finely labelled images) or "coarse" (68 coarsely labelled).

--depth also writes Cityscapes depth maps (metres x 10, uint16 PNG) at the working
resolution, from the disparity maps and camera files; synthetic fog needs them.
"""
import argparse
import datetime
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from labels import to_train_ids
from weather import depth_from_disparity

CONDITIONS = ("fog", "night", "rain", "snow")
EXPECTED = {  # published split sizes, to catch incomplete downloads
    ("cityscapes", "clear", "train"): 2975, ("cityscapes", "clear", "val"): 500,
    **{("acdc", c, "train"): 400 for c in CONDITIONS},
    **{("acdc", c, "val"): 106 if c == "night" else 100 for c in CONDITIONS},
    **{("acdc", c, "test"): 500 for c in CONDITIONS},
    ("foggy_driving", "fine", "test"): 33, ("foggy_driving", "coarse", "test"): 68,
}
FULL_RES_LABEL_SPLITS = ("val", "test", "weather")


def find_cityscapes(root):
    root = Path(root)
    for split in ("train", "val"):
        for img in sorted((root / "leftImg8bit" / split).glob("*/*_leftImg8bit.png")):
            name = img.name[: -len("_leftImg8bit.png")]
            city = img.parent.name
            yield dict(dataset="cityscapes", condition="clear", split=split, name=name,
                       src_image=img, src_label=root / "gtFine" / split / city / f"{name}_gtFine_labelIds.png",
                       src_ref=None, label_ids=True,
                       src_disparity=root / "disparity" / split / city / f"{name}_disparity.png",
                       src_camera=root / "camera" / split / city / f"{name}_camera.json")


def find_acdc(root):
    root = Path(root)
    for cond in CONDITIONS:
        for split in ("train", "val", "test"):
            for img in sorted((root / "rgb_anon" / cond / split).glob("*/*_rgb_anon.png")):
                name = img.name[: -len("_rgb_anon.png")]
                rec = img.parent.name
                ref = root / "rgb_anon" / cond / f"{split}_ref" / rec / f"{name}_rgb_ref_anon.png"
                label = (root / "gt" / cond / split / rec / f"{name}_gt_labelTrainIds.png"
                         if split != "test" else None)
                yield dict(dataset="acdc", condition=cond, split=split, name=name,
                           src_image=img, src_label=label, src_ref=ref, label_ids=False,
                           src_disparity=None, src_camera=None)


def find_foggy_driving(root):
    root = Path(root)
    if (root / "Foggy_Driving").is_dir():
        root = root / "Foggy_Driving"
    for folder, kind, cond in (("test", "gtFine", "fine"), ("test_extra", "gtCoarse", "coarse")):
        for img in sorted((root / "leftImg8bit" / folder).glob("*/*_leftImg8bit.png")):
            name = img.name[: -len("_leftImg8bit.png")]
            label = root / kind / folder / img.parent.name / f"{name}_{kind}_labelTrainIds.png"
            yield dict(dataset="foggy_driving", condition=cond, split="test", name=name,
                       src_image=img, src_label=label, src_ref=None, label_ids=False,
                       src_disparity=None, src_camera=None)


def bdd_condition(attributes):
    """Mutually exclusive condition of a BDD100K image from its 100K attributes, or None."""
    weather, time = attributes.get("weather"), attributes.get("timeofday")
    if time == "night":
        return "night"
    if weather in ("rainy", "snowy", "foggy"):
        return {"rainy": "rain", "snowy": "snow", "foggy": "fog"}[weather]
    if weather == "clear" and time == "daytime":
        return "clear"
    return None


def find_bdd100k(root):
    """BDD100K 10K segmentation images. Weather tags exist only for 10K train images that are
    also in the 100K set (none of 10K val), so the tagged train images become an evaluation
    split "weather" (condition night/rain/snow/fog/clear); 10K val stays split "val" with
    condition "unknown". We never train on BDD100K."""
    root = Path(root)
    tags = {p.stem: p for p in (root / "labels_100k" / "100k").glob("*/*.json")}
    for split in ("train", "val"):
        for img in sorted((root / "images" / "10k" / split).glob("*.jpg")):
            name = img.stem
            if split == "val":
                cond, out_split = "unknown", "val"
            elif name in tags:
                cond = bdd_condition(json.loads(tags[name].read_text()).get("attributes", {}))
                if cond is None:
                    continue
                out_split = "weather"
            else:
                continue
            yield dict(dataset="bdd100k", condition=cond, split=out_split, name=name, src_image=img,
                       src_label=root / "seg_maps" / "labels" / split / f"{name}_train_id.png",
                       src_ref=None, label_ids=False, src_disparity=None, src_camera=None)


def _out_dir(item):
    if item["dataset"] == "cityscapes":
        return Path("cityscapes") / item["split"]
    return Path(item["dataset"]) / item["condition"] / item["split"]


def _resize(img, scale, interp):
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp)


def _write(path, array, params=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp{os.getpid()}{path.suffix}")
    if not cv2.imwrite(str(tmp), array, list(params)):
        raise IOError(f"could not write {path}")
    tmp.replace(path)  # atomic, so a killed run never leaves half-written files


def _read(path, flags):
    array = cv2.imread(str(path), flags)
    if array is None:
        raise IOError(f"could not read {path}")
    return array


def process(job):
    """Convert one image (+ label, reference image, depth). Runs in a worker process."""
    item, out, scale, ext, depth = job
    cv2.setNumThreads(1)
    rel = _out_dir(item)
    params = (cv2.IMWRITE_JPEG_QUALITY, 95) if ext == ".jpg" else ()
    entry = dict(dataset=item["dataset"], condition=item["condition"], split=item["split"],
                 name=item["name"], image=str(rel / "images" / f"{item['name']}{ext}"),
                 label=None, ref=None, depth=None, scale=scale)

    dst = out / entry["image"]
    if not dst.exists():
        _write(dst, _resize(_read(item["src_image"], cv2.IMREAD_COLOR), scale, cv2.INTER_AREA), params)

    if item["src_ref"] is not None and item["src_ref"].exists():
        entry["ref"] = str(rel / "refs" / f"{item['name']}{ext}")
        dst = out / entry["ref"]
        if not dst.exists():
            _write(dst, _resize(_read(item["src_ref"], cv2.IMREAD_COLOR), scale, cv2.INTER_AREA), params)

    if item["src_label"] is not None and item["src_label"].exists():
        entry["label"] = str(rel / "labels" / f"{item['name']}.png")
        dst = out / entry["label"]
        if not dst.exists():
            label = _read(item["src_label"], cv2.IMREAD_UNCHANGED)
            assert label.ndim == 2, f"{item['src_label']} is not a single-channel label map"
            if item["label_ids"]:
                label = to_train_ids(label)
            if item["split"] not in FULL_RES_LABEL_SPLITS:
                label = _resize(label, scale, cv2.INTER_NEAREST)
            _write(dst, label)

    if depth and item["src_disparity"] is not None and item["src_disparity"].exists():
        entry["depth"] = str(rel / "depth" / f"{item['name']}.png")
        dst = out / entry["depth"]
        if not dst.exists():
            cam = json.loads(item["src_camera"].read_text())
            # Nearest-neighbour downscaling keeps full-resolution disparity values, so
            # depth = baseline * fx / d uses the full-resolution fx.
            disp = _resize(_read(item["src_disparity"], cv2.IMREAD_UNCHANGED), scale, cv2.INTER_NEAREST)
            ids = _resize(_read(item["src_label"], cv2.IMREAD_UNCHANGED), scale, cv2.INTER_NEAREST)
            # Cityscapes labelIds: 23 = sky, 1 = ego vehicle. The left 128 full-resolution
            # columns have no reliable stereo match.
            metres = depth_from_disparity(disp, cam["extrinsic"]["baseline"], cam["intrinsic"]["fx"],
                                          sky=ids == 23, ego=ids == 1, left_band=round(128 * scale))
            _write(dst, np.round(metres * 10).astype(np.uint16))
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cityscapes", type=Path, help="raw Cityscapes root")
    ap.add_argument("--acdc", type=Path, help="raw ACDC root")
    ap.add_argument("--foggy-driving", type=Path, help="raw Foggy Driving root")
    ap.add_argument("--bdd100k", type=Path, help="raw BDD100K root (10K images, seg maps, 100K labels)")
    ap.add_argument("--out", type=Path, required=True, help="output root")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--format", choices=("jpg", "png"), default="jpg",
                    help="image format; JPEG (quality 95) decodes several times faster")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "weather"],
                    help="only these splits (ACDC test has no labels; 'weather' is BDD100K's tagged set)")
    ap.add_argument("--depth", action="store_true", help="also write Cityscapes depth maps (for fog)")
    args = ap.parse_args(argv)
    if not (args.cityscapes or args.acdc or args.foggy_driving or args.bdd100k):
        ap.error("give at least one of --cityscapes, --acdc, --foggy-driving, --bdd100k")

    items = []
    if args.cityscapes:
        items += list(find_cityscapes(args.cityscapes.expanduser()))
    if args.acdc:
        items += list(find_acdc(args.acdc.expanduser()))
    if args.foggy_driving:
        items += list(find_foggy_driving(args.foggy_driving.expanduser()))
    if args.bdd100k:
        items += list(find_bdd100k(args.bdd100k.expanduser()))
    items = [item for item in items if item["split"] in args.splits]
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(item, out, args.scale, f".{args.format}", args.depth) for item in items]
    entries = []
    with Pool(args.workers) as pool:
        for i, entry in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
            entries.append(entry)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} images", flush=True)
    # Merge with an existing index, so Cityscapes and ACDC can be prepared separately.
    index_path = out / "index.json"
    done = {(e["dataset"], e["condition"], e["split"]) for e in entries}
    if index_path.exists():
        old = json.loads(index_path.read_text())["items"]
        entries += [e for e in old if (e["dataset"], e["condition"], e["split"]) not in done]
    entries.sort(key=lambda e: (e["dataset"], e["condition"], e["split"], e["name"]))
    index = dict(created=datetime.date.today().isoformat(), scale=args.scale,
                 format=args.format, full_res_label_splits=list(FULL_RES_LABEL_SPLITS),
                 items=entries)
    index_path.write_text(json.dumps(index, indent=1))

    print(f"\n{'set':28s} {'images':>7s} {'expected':>9s} {'labels':>7s} {'refs':>5s} {'depth':>6s}")
    counts = Counter((e["dataset"], e["condition"], e["split"]) for e in entries)
    for key in sorted(counts):
        group = [e for e in entries if (e["dataset"], e["condition"], e["split"]) == key]
        n_label = sum(e["label"] is not None for e in group)
        n_ref = sum(e["ref"] is not None for e in group)
        n_depth = sum(e.get("depth") is not None for e in group)
        expected = EXPECTED.get(key)
        flag = "" if expected in (None, counts[key]) else "  <- incomplete download?"
        print(f"{'/'.join(key):28s} {counts[key]:7d} {expected or '':>9} {n_label:7d} {n_ref:5d} {n_depth:6d}{flag}")
    print(f"\nwrote {index_path}")


if __name__ == "__main__":
    main()
