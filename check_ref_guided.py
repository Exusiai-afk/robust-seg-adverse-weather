"""Tests for ref_guided.py on generated images and on the fake data of check_pipeline.py (CPU).

    python check_ref_guided.py

Checks that a known homography is recovered, that unrelated or flat images are refused, that
warped class maps contain no invented classes, each rule of the fusion, and the whole script:
base pseudo-labels are never changed, only static classes are filled, images without a usable
reference are copied unchanged, and train.py accepts the output.
"""
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

import ref_guided
from labels import CLASSES, IGNORE, NUM_CLASSES

# prepare_data.py forks workers that resize images. OpenCV's thread pool, once started by the
# alignment checks, does not survive a fork and the workers would hang, so keep OpenCV serial here.
cv2.setNumThreads(0)
rng = np.random.default_rng(0)
ID = {c: i for i, c in enumerate(CLASSES)}


def textured(h, w):
    """An image with corners to match: random rectangles on noise, slightly blurred."""
    img = rng.integers(0, 256, (h, w, 3)).astype(np.uint8)
    for _ in range(150):
        x, y = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 80))),
                      [int(v) for v in rng.integers(0, 256, 3)], -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def corner_error(H, H_true, h, w):
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return np.abs(cv2.perspectiveTransform(corners, H) - cv2.perspectiveTransform(corners, H_true)).max()


def check_homography():
    h, w = 540, 960
    ref = textured(h, w)
    H_true = np.array([[1.03, 0.02, 14.0], [-0.015, 0.98, -9.0], [2e-5, -1e-5, 1.0]])
    image = cv2.warpPerspective(ref, H_true, (w, h))
    H, info = ref_guided.estimate_homography(ref, image)
    assert H is not None and info["inliers"] >= 20, info
    assert corner_error(H, H_true, h, w) < 2, "the known homography, to within 2 px at the corners"

    # A dark, noisy copy (a crude night image) is still aligned, thanks to the local contrast step.
    night = (image.astype(np.float32) * 0.12 + rng.normal(0, 2, image.shape)).clip(0, 255).astype(np.uint8)
    H, info = ref_guided.estimate_homography(ref, night)
    assert H is not None and corner_error(H, H_true, h, w) < 4, info

    # Unrelated images, and images with nothing to match, are refused rather than guessed.
    assert ref_guided.estimate_homography(ref, textured(h, w))[0] is None
    assert ref_guided.estimate_homography(np.full((h, w, 3), 90, np.uint8), image)[0] is None

    # Keypoints in the masked bottom strip are not used: a strip that stays put while the scene
    # above it shifts (the bonnet) must not pull the estimate to the identity.
    shift = np.array([[1, 0, 25.0], [0, 1, 0], [0, 0, 1]])
    moved = cv2.warpPerspective(ref, shift, (w, h))
    moved[-80:] = ref[-80:]
    H, _ = ref_guided.estimate_homography(ref, moved, mask_bottom=0.15)
    assert H is not None and corner_error(H, shift, h, w) < 2

    # A mirrored or wildly scaled mapping is not a plausible pair of street photos.
    assert not ref_guided._sane(np.diag([-1.0, 1.0, 1.0]), h, w)
    assert not ref_guided._sane(np.diag([5.0, 5.0, 1.0]), h, w)
    assert ref_guided._sane(H_true, h, w)


def check_warp():
    h, w = 60, 80
    pred = np.kron(rng.choice([0, 2, 8, 10], size=(6, 8)).astype(np.uint8), np.ones((10, 10), np.uint8))
    conf = rng.random((h, w)).astype(np.float32)
    H = np.array([[1.0, 0, 20.5], [0, 1.0, 10.5], [0, 0, 1]])
    pred_w, conf_w = ref_guided.warp_reference(pred, conf, H, (h, w))
    assert pred_w.dtype == np.uint8 and set(np.unique(pred_w)) <= {0, 2, 8, 10, IGNORE}, "no invented classes"
    assert (pred_w[:10] == IGNORE).all() and (pred_w[:, :20] == IGNORE).all(), "uncovered pixels are ignored"
    assert (conf_w[:10] == 0).all() and conf_w.max() <= 1
    identity_pred, identity_conf = ref_guided.warp_reference(pred, conf, np.eye(3), (h, w))
    assert (identity_pred == pred).all() and np.allclose(identity_conf, conf, atol=1e-5)


def check_fuse():
    t = np.full(NUM_CLASSES, 0.5, np.float32)
    t[ID["sky"]] = 0.9
    road, building, sky, car, person, pole = (ID[c] for c in ("road", "building", "sky", "car", "person", "pole"))
    #                 base     image_pred  ref_pred  ref_conf   fill   guard  agree
    cases = [(road,    road,       building, 0.99,      road,     road,     road),      # base is never changed
             (IGNORE,  road,       building, 0.99,      building, building, IGNORE),    # static, confident
             (IGNORE,  building,   building, 0.99,      building, building, building),  # ... and confirmed
             (IGNORE,  car,        building, 0.99,      building, IGNORE,   IGNORE),    # a car may be in front
             (IGNORE,  person,     road,     0.99,      road,     IGNORE,   IGNORE),
             (IGNORE,  road,       building, 0.49,      IGNORE,   IGNORE,   IGNORE),    # under the class threshold
             (IGNORE,  sky,        sky,      0.80,      IGNORE,   IGNORE,   IGNORE),    # sky's own threshold
             (IGNORE,  sky,        sky,      0.90,      sky,      sky,      sky),       # at the threshold counts
             (IGNORE,  road,       car,      0.99,      IGNORE,   IGNORE,   IGNORE),    # moving class in the reference
             (IGNORE,  pole,       pole,     0.99,      IGNORE,   IGNORE,   IGNORE),    # not in the static list
             (IGNORE,  road,       IGNORE,   0.0,       IGNORE,   IGNORE,   IGNORE)]    # outside the reference
    base, image_pred, ref_pred = (np.array([c[i] for c in cases], np.uint8)[None] for i in range(3))
    ref_conf = np.array([c[3] for c in cases], np.float32)[None]
    for k, mode in enumerate(ref_guided.MODES):
        label, filled = ref_guided.fuse(base, image_pred, ref_pred, ref_conf, t, mode=mode)
        want = np.array([c[4 + k] for c in cases], np.uint8)[None]
        assert label.dtype == np.uint8 and (label == want).all(), (mode, label, want)
        assert (filled == ((base == IGNORE) & (want != IGNORE))).all(), mode
    # A wider static list changes the pole case only.
    label, _ = ref_guided.fuse(base, image_pred, ref_pred, ref_conf, t, static=("road", "pole"), mode="fill")
    assert label[0, 9] == pole and label[0, 1] == IGNORE
    for bad in (dict(mode="other"), dict(static=("roads",))):
        try:
            ref_guided.fuse(base, image_pred, ref_pred, ref_conf, t, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


def check_script():
    """The whole script on fake data, with a random network as teacher."""
    import torch

    import check_pipeline
    import prepare_data
    import pseudo_labels
    import train
    from data import SegDataset, load_index

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cs, acdc, fd, bdd = check_pipeline.make_fake_raw(tmp / "raw")
        data = tmp / "prepared"
        prepare_data.main(["--cityscapes", str(cs), "--acdc", str(acdc), "--out", str(data), "--workers", "2"])
        items = [e for e in load_index(data)["items"] if e["dataset"] == "acdc" and e["split"] == "train"]
        with_ref = [e for e in items if e.get("ref")]
        assert 0 < len(with_ref) < len(items), "the fake data has one image without a reference"

        # Fake images are smooth gradients with nothing to match. Give fog a textured scene whose
        # reference is the same scene shifted, and leave the other conditions unmatched.
        shift = np.array([[1, 0, 12.0], [0, 1, 6.0], [0, 0, 1]])
        for e in with_ref:
            if e["condition"] == "fog":
                h, w = cv2.imread(str(data / e["image"])).shape[:2]
                scene = textured(h, w)
                cv2.imwrite(str(data / e["ref"]), scene)
                cv2.imwrite(str(data / e["image"]), cv2.warpPerspective(scene, shift, (w, h)))

        common = ["--data", str(data), "--model", "tv_deeplabv3_mbv3", "--device", "cpu"]
        train.main(common + ["--name", "teacher", "--init", "none", "--workers", "0", "--batch", "2", "--crop", "256",
                             "--runs", str(tmp / "runs"), "--iters", "1", "--eval-every", "1", "--weather", "none",
                             "--eval-sets", "cityscapes:val"])
        teacher = tmp / "runs" / "teacher"
        base = tmp / "pseudo" / "teacher"
        pseudo_labels.main(common + ["--run", str(teacher), "--out", str(base), "--workers", "0"])

        # A random network is unsure everywhere and predicts few classes. Lower the thresholds in a
        # copy of the base labels, and call every class static, so that the filling has work to do.
        meta = json.loads((base / "meta.json").read_text())
        meta["thresholds"] = {c: 0.0 for c in CLASSES}
        (base / "meta.json").write_text(json.dumps(meta))

        out, only = tmp / "pseudo" / "teacher_ref", tmp / "pseudo" / "teacher_ref_filled"
        result = ref_guided.main(common + ["--run", str(teacher), "--base", str(base), "--out", str(out),
                                           "--filled-out", str(only), "--mode", "fill", "--static", *CLASSES])
        assert json.loads((out / "meta.json").read_text()) == json.loads(json.dumps(result))
        fog = result["by_condition"]["fog"]
        assert fog["aligned"] == fog["images"] == 2 and fog["filled"] > 0.2, fog
        assert all(m["aligned"] == 0 and m["filled"] == 0 for c, m in result["by_condition"].items() if c != "fog")
        assert result["all"]["images"] == len(items)
        assert abs(result["all"]["kept"] - result["all"]["kept_base"] - result["all"]["filled"]) < 1e-9
        assert abs(sum(result["filled_by_class"].values()) - 1) < 1e-6

        assert {p.stem for p in out.glob("*.png")} == {e["name"] for e in items}
        # The fake data repeats names across conditions (real ACDC names are unique), so files are
        # checked by rule rather than by condition.
        for p in sorted(base.glob("*.png")):
            b = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            o = cv2.imread(str(out / p.name), cv2.IMREAD_UNCHANGED)
            f = cv2.imread(str(only / p.name), cv2.IMREAD_UNCHANGED)
            assert o.shape == b.shape and o.dtype == np.uint8
            assert (o[b != IGNORE] == b[b != IGNORE]).all(), "a base pseudo-label was changed"
            assert ((f != IGNORE) == ((b == IGNORE) & (o != IGNORE))).all() and (f[f != IGNORE] == o[f != IGNORE]).all()

        # Only the listed static classes are filled, and the moving-class guard fills no more than fill.
        guarded = ref_guided.main(common + ["--run", str(teacher), "--base", str(base), "--out", str(tmp / "g"),
                                            "--filled-out", str(tmp / "g_filled"), "--mode", "guard"])
        assert guarded["all"]["filled"] <= result["all"]["filled"]
        static = [ID[c] for c in ref_guided.STATIC_CLASSES]
        for p in (tmp / "g_filled").glob("*.png"):
            f = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            assert np.isin(f[f != IGNORE], static).all()

        # The wrong teacher for these base labels is refused.
        shutil.copytree(teacher, tmp / "runs" / "other")
        try:
            ref_guided.main(common + ["--run", str(tmp / "runs" / "other"), "--base", str(base), "--out", str(tmp / "x")])
        except ValueError:
            pass
        else:
            raise AssertionError("base labels of another run were accepted")

        # train.py takes the folder like any other pseudo-labels.
        assert len(SegDataset(data, "acdc", "train", labels=False, pseudo=out)) == len(items)
        train.main(common + ["--name", "st_ref", "--init", "none", "--workers", "0", "--batch", "2", "--crop", "256",
                             "--runs", str(tmp / "runs"), "--iters", "1", "--eval-every", "1", "--weather", "none",
                             "--eval-sets", "cityscapes:val", "--pseudo", str(out), "--log-every", "1"])
        steps = [json.loads(l) for l in (tmp / "runs" / "st_ref" / "log.jsonl").read_text().splitlines()]
        assert any("loss_target" in s for s in steps)
        assert torch.load(tmp / "runs" / "st_ref" / "last.pth", weights_only=True)["args"]["pseudo"] == str(out)


def main():
    check_homography()
    check_warp()
    check_fuse()
    check_script()
    print("check_ref_guided: all checks passed")


if __name__ == "__main__":
    main()
