"""Reference-guided pseudo-labels: fill ignored pixels from ACDC's clear-weather photo of the same place.

    python ref_guided.py --run runs/weather_fda_s0 --base ~/datasets/pseudo/weather_fda_s0 \
        --out ~/datasets/pseudo/weather_fda_s0_ref
    python score_pseudo.py ~/datasets/pseudo/weather_fda_s0 ~/datasets/pseudo/weather_fda_s0_ref
    python train.py --name st_ref_unseen_s0 --weather fog night rain snow fda \
        --pseudo ~/datasets/pseudo/weather_fda_s0_ref --pseudo-unseen --seed 0

Our own idea from the proposal, a light version of Refign (Bruggemann et al. 2023). Each ACDC
image comes with a clear-weather photo taken near the same place. The teacher is more accurate
on that photo, so where its pseudo-label for the adverse image was thrown away, we take the
label it gives the reference instead:

1. The reference is aligned to the adverse image with one homography: SIFT keypoints, ratio
   test, RANSAC. If too few matches agree, the image keeps its base pseudo-labels unchanged.
2. The teacher (the same checkpoint that made --base) labels the reference. Its classes are
   warped with nearest neighbour, its confidences bilinearly.
3. A pixel is filled only if all of these hold: its base pseudo-label is 255; the warped
   reference class is static (road, building, vegetation, sky: cars and people move between the
   two photos); the reference confidence passes the threshold of that class, read from the
   meta.json of --base, so no new threshold is tuned; and the --mode test below.

--mode decides what the teacher's own, low-confidence class for the adverse pixel may be:
    fill    anything (the rule as written in the proposal)
    guard   anything but a moving class (person, rider, vehicles), so that a dimly seen car is
            not painted over with the building behind it (default)
    agree   the same class as the reference (the reference only confirms)

Pixels that already have a base pseudo-label are never changed, so a student trained on --out
differs from st_unseen / st_all only in the filled pixels. Only images are read, never labels.
A homography is exact only for a flat scene or a camera that turns without moving, so the
alignment is approximate; score_pseudo.py measures what that costs before any training.

Writes <out>/<name>.png (train ids) and <out>/meta.json: how many images were aligned and how
many pixels were filled, per condition and class. --filled-out writes a second folder holding
only the filled pixels, so that score_pseudo.py reports their accuracy alone.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from labels import CLASSES, IGNORE, NUM_CLASSES

STATIC_CLASSES = ("road", "building", "vegetation", "sky")  # proposal, "Our own idea"
MOVING_CLASSES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
MODES = ("fill", "guard", "agree")


# ---------------------------------------------------------------- alignment

def _keypoints(rgb, sift, clahe, mask_bottom):
    gray = clahe.apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    mask = None
    if mask_bottom > 0:  # the car's own bonnet does not move with the scene
        mask = np.full(gray.shape, 255, np.uint8)
        mask[int(round(gray.shape[0] * (1 - mask_bottom))):] = 0
    return sift.detectAndCompute(gray, mask)


def _sane(H, h, w, max_scale=2.0):
    """A homography between two photos of one street keeps the frame convex and about its size."""
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not np.isfinite(warped).all() or not cv2.isContourConvex(warped.reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(warped.reshape(-1, 1, 2), oriented=True)  # > 0: not mirrored
    return 1 / max_scale ** 2 < area / (h * w) < max_scale ** 2


def estimate_homography(ref_rgb, image_rgb, min_inliers=20, ratio=0.75, reproj=3.0, mask_bottom=0.15,
                        features=4000):
    """(H, info): H maps reference pixels to image pixels, or None if the two cannot be aligned.

    info has the number of ratio-test matches and RANSAC inliers, for meta.json, and "spread": the
    share of the image inside the convex hull of the inliers. A homography fitted to one facade
    says little about the rest of the frame; spread is reported by align_report.py, never thresholded.
    """
    sift = cv2.SIFT_create(nfeatures=features)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # local contrast, for night images
    kp_r, des_r = _keypoints(ref_rgb, sift, clahe, mask_bottom)
    kp_i, des_i = _keypoints(image_rgb, sift, clahe, mask_bottom)
    info = {"matches": 0, "inliers": 0, "spread": 0.0}
    if des_r is None or des_i is None or len(kp_r) < 2 or len(kp_i) < 2:
        return None, info
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_r, des_i, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    info["matches"] = len(good)
    if len(good) < max(4, min_inliers):
        return None, info
    src = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_i[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, reproj)
    if H is None:
        return None, info
    info["inliers"] = int(inliers.sum())
    if info["inliers"] >= 3:
        hull = cv2.convexHull(dst[inliers.ravel() == 1])
        info["spread"] = float(cv2.contourArea(hull) / (image_rgb.shape[0] * image_rgb.shape[1]))
    if info["inliers"] < min_inliers or not _sane(H, *image_rgb.shape[:2]):
        return None, info
    return H, info


def warp_reference(pred, conf, H, shape):
    """Reference classes and confidences in the adverse image's frame.

    Classes use nearest neighbour (averaging two class ids gives a third class); pixels the
    reference does not cover become IGNORE with confidence 0.
    """
    h, w = shape
    pred_w = cv2.warpPerspective(pred, H, (w, h), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    conf_w = cv2.warpPerspective(conf, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return pred_w, conf_w


# ---------------------------------------------------------------- fusion

def class_mask(names):
    """Boolean lookup over 256 ids: True for the named classes."""
    unknown = set(names) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown classes: {sorted(unknown)}")
    mask = np.zeros(256, bool)
    mask[[CLASSES.index(n) for n in names]] = True
    return mask


def fuse(base, image_pred, ref_pred, ref_conf, thresholds, static=STATIC_CLASSES, mode="guard"):
    """(label, filled): base with ignored pixels filled from the warped reference prediction.

    base: pseudo-labels of the adverse image (IGNORE where the teacher was unsure)
    image_pred: the teacher's most likely class for the adverse image, at every pixel
    ref_pred, ref_conf: output of warp_reference
    thresholds: one confidence threshold per class, as in the meta.json of pseudo_labels.py
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    thresholds = np.append(np.asarray(thresholds, np.float32), np.inf)  # index 19 serves IGNORE
    ref_class = np.where(ref_pred == IGNORE, NUM_CLASSES, ref_pred)
    filled = (base == IGNORE) & class_mask(static)[ref_pred] & (ref_conf >= thresholds[ref_class])
    if mode == "guard":
        filled &= ~class_mask(MOVING_CLASSES)[image_pred]
    elif mode == "agree":
        filled &= image_pred == ref_pred
    return np.where(filled, ref_pred, base).astype(np.uint8), filled


# ---------------------------------------------------------------- main

def main(argv=None):
    import torch
    import torch.nn.functional as F

    from data import denormalize, load_index, read_rgb, to_tensor
    from models import MODELS, build_model, logits

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder; its last.pth is the teacher")
    ap.add_argument("--base", type=Path, required=True, help="folder from pseudo_labels.py for the same run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--filled-out", type=Path, help="also write labels holding only the filled pixels")
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--model", choices=list(MODELS), default="vainf_deeplabv3plus_mbv2")
    ap.add_argument("--mode", choices=MODES, default="guard")
    ap.add_argument("--static", nargs="+", default=list(STATIC_CLASSES), help="classes the reference may fill")
    ap.add_argument("--min-inliers", type=int, default=20, help="fewer RANSAC inliers: image left unchanged")
    ap.add_argument("--mask-bottom", type=float, default=0.15,
                    help="share of the image height, from the bottom, without keypoints (the car's bonnet)")
    ap.add_argument("--batch", type=int, default=2,
                    help="images per step; each step runs the images and their references together, "
                         "so 2 gives the batch of 4 that pseudo_labels.py already tuned MIOpen for")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    root, base_dir, out_dir = args.data.expanduser(), args.base.expanduser(), args.out.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    filled_dir = args.filled_out.expanduser() if args.filled_out else None
    if filled_dir:
        filled_dir.mkdir(parents=True, exist_ok=True)

    base_meta = json.loads((base_dir / "meta.json").read_text())
    if Path(base_meta["run"]).name != args.run.name:
        raise ValueError(f"--base was made by {base_meta['run']}, not by {args.run}")
    thresholds = np.array([base_meta["thresholds"][c] for c in CLASSES], np.float32)
    class_mask(args.static)  # fail on a misspelt class before the model loads

    t0 = time.time()
    model = build_model(args.model, args.run / "last.pth").to(device).eval()
    items = [e for e in load_index(root)["items"] if e["dataset"] == "acdc" and e["split"] == "train"]

    @torch.no_grad()
    def predict(rgbs):
        x = torch.stack([to_tensor(a) for a in rgbs]).to(device)
        out = F.interpolate(logits(model, x).float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        conf, pred = out.softmax(1).max(1)
        return pred.cpu().numpy().astype(np.uint8), conf.cpu().numpy().astype(np.float32)

    stats = {}  # condition -> counters
    filled_class = np.zeros(NUM_CLASSES)
    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        images = [read_rgb(root / e["image"]) for e in chunk]
        refs = [read_rgb(root / e["ref"]) if e.get("ref") else None for e in chunk]
        have = [i for i, r in enumerate(refs) if r is not None]
        pred, conf = predict(images + [refs[i] for i in have])
        for i, e in enumerate(chunk):
            base = cv2.imread(str(base_dir / f"{e['name']}.png"), cv2.IMREAD_UNCHANGED)
            if base is None or base.shape != images[i].shape[:2]:
                raise IOError(f"{e['name']}: no base pseudo-label of the image's size in {base_dir}")
            s = stats.setdefault(e["condition"], {"images": 0, "aligned": 0, "inliers": [], "pixels": 0,
                                                  "kept_base": 0, "filled": 0})
            label, filled = base, np.zeros(base.shape, bool)
            if refs[i] is not None:
                assert refs[i].shape == images[i].shape, f"{e['name']}: reference of another size"
                H, info = estimate_homography(refs[i], images[i], args.min_inliers,
                                              mask_bottom=args.mask_bottom)
                if H is not None:
                    j = len(chunk) + have.index(i)
                    ref_pred, ref_conf = warp_reference(pred[j], conf[j], H, base.shape)
                    label, filled = fuse(base, pred[i], ref_pred, ref_conf, thresholds, args.static, args.mode)
                    s["aligned"] += 1
                    s["inliers"].append(info["inliers"])
            cv2.imwrite(str(out_dir / f"{e['name']}.png"), label)
            if filled_dir:
                cv2.imwrite(str(filled_dir / f"{e['name']}.png"), np.where(filled, label, IGNORE).astype(np.uint8))
            s["images"] += 1
            s["pixels"] += base.size
            s["kept_base"] += int((base != IGNORE).sum())
            s["filled"] += int(filled.sum())
            filled_class += np.bincount(label[filled], minlength=NUM_CLASSES)

    def summary(parts):
        n = {k: sum(p[k] for p in parts) for k in ("images", "aligned", "pixels", "kept_base", "filled")}
        inliers = [x for p in parts for x in p["inliers"]]
        return {"images": n["images"], "aligned": n["aligned"],
                "median_inliers": float(np.median(inliers)) if inliers else None,
                "kept_base": n["kept_base"] / n["pixels"], "filled": n["filled"] / n["pixels"],
                "kept": (n["kept_base"] + n["filled"]) / n["pixels"]}

    meta = {"run": str(args.run), "base": str(args.base), "mode": args.mode, "static": list(args.static),
            "min_inliers": args.min_inliers, "mask_bottom": args.mask_bottom,
            "thresholds": base_meta["thresholds"],
            "by_condition": {c: summary([stats[c]]) for c in sorted(stats)},
            "all": summary(list(stats.values())),
            "filled_by_class": {c: float(n / max(filled_class.sum(), 1)) for c, n in zip(CLASSES, filled_class)}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{args.run.name} ({args.mode}): " + "  ".join(
        f"{c} aligned {m['aligned']}/{m['images']}, kept {100 * m['kept_base']:.1f} -> {100 * m['kept']:.1f}%"
        for c, m in {**meta["by_condition"], "all": meta["all"]}.items()) + f"  ({time.time() - t0:.0f} s)",
        flush=True)
    return meta


if __name__ == "__main__":
    main()
