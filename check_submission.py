"""Check an ACDC test-server zip before uploading it (the checks of 11-19, as a script).

    python check_submission.py ~/datasets/submission/segb0_st_all_s0_full.zip --acdc ~/datasets/acdc

The zip must hold one PNG per raw test image, inside labelTrainIds/, named like the raw file
(<name>_rgb_anon.png), 1080x1920, 8-bit, classes 0-18, and be at most 200 MB (the submission page,
read 2026-11-17). --compare <other zip> also prints the share of pixels on which two submissions agree.
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np

from labels import CLASSES, NUM_CLASSES

FULL_SIZE = (1080, 1920)


def read_png(z, name):
    img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, f"{name} is not a readable image"
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--acdc", type=Path, default=Path("~/datasets/acdc"), help="raw ACDC root")
    ap.add_argument("--max-mb", type=float, default=200)
    ap.add_argument("--compare", type=Path, help="another submission zip: print the pixel agreement")
    args = ap.parse_args(argv)

    archive = args.zip.expanduser()
    raw = sorted(p.name for p in (args.acdc.expanduser() / "rgb_anon").glob("*/test/*/*_rgb_anon.png"))
    assert len(raw) == 2000, f"expected the 2000 ACDC test images, found {len(raw)}"
    size = archive.stat().st_size / 1e6
    assert size <= args.max_mb, f"{size:.1f} MB is over the {args.max_mb:.0f} MB limit"

    hist = np.zeros(NUM_CLASSES, np.int64)
    agree = total = 0
    other = zipfile.ZipFile(args.compare.expanduser()) if args.compare else None
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert all(n.startswith("labelTrainIds/") for n in names), "every file must be inside labelTrainIds/"
        assert sorted(n.removeprefix("labelTrainIds/") for n in names) == raw, "names differ from the test files"
        for n in names:
            img = read_png(z, n)
            assert img.dtype == np.uint8 and img.shape == FULL_SIZE, f"{n}: {img.dtype} {img.shape}"
            assert img.max() < NUM_CLASSES, f"{n}: class {img.max()}"
            hist += np.bincount(img.ravel(), minlength=NUM_CLASSES)
            if other is not None:
                agree += int((read_png(other, n) == img).sum())
                total += img.size
    print(f"{archive.name}: {len(names)} PNGs in labelTrainIds/, names as the raw test files, "
          f"{FULL_SIZE[0]}x{FULL_SIZE[1]} uint8, classes 0-{NUM_CLASSES - 1}, {size:.1f} MB")
    missing = [c for c, k in zip(CLASSES, hist) if k == 0]
    print("classes never predicted:", ", ".join(missing) if missing else "none")
    if other is not None:
        other.close()
        print(f"pixels equal to {args.compare.name}: {100 * agree / total:.1f}%")


if __name__ == "__main__":
    main()
