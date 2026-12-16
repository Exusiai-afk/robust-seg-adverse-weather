"""Write a model's predictions for an ACDC split as label images, for the ACDC test server.

    python predict_test.py --run runs/st_all_s0 --data ~/datasets/prepared_acdc_full \
        --out ~/datasets/submission/st_all_s0_full --zip
    python predict_test.py --run runs/st_all_s0 --data ~/datasets/prepared_acdc_full \
        --out /tmp/val_check --split val --score ~/datasets/acdc

The input is the image of --data at that copy's scale: ~/datasets/prepared is half size, as in
every "half size" number of the log; ~/datasets/prepared_acdc_full is full size, the headline
since 18/11. The logits are upsampled (bilinear) to 1920x1080 before argmax, which changes nothing
at full size. Each prediction is an 8-bit
PNG of train ids (0-18), named like the original image: <name>_rgb_anon.png. --zip packs them
as the submission page asks (read 2026-11-17): one zip, the files inside "labelTrainIds/", one
per test image, 1920x1080, at most 200 MB.
No label is read, unless --score is given.

--score <raw ACDC root> is a check for --split val: it scores the written PNGs against the raw
gt/<condition>/val/<sequence>/<name>_gt_labelTrainIds.png files, so the result must equal the
acdc/val scores that train.py logged for the same run. It reads the files back from disk, so it
also checks the names and the encoding.
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import SegDataset, load_index, recording
from labels import NUM_CLASSES
from metrics import ConfusionMatrix
from models import MODELS, build_model, logits

FULL_SIZE = (1080, 1920)  # ACDC images, height x width


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder; its last.pth is used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--data", type=Path, default=Path("~/datasets/prepared"))
    ap.add_argument("--model", choices=list(MODELS), default=None,
                    help="default: the model of the run (its args.json)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip with the PNGs inside labelTrainIds/")
    ap.add_argument("--score", type=Path, help="raw ACDC root: score the written PNGs (only with --split val)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.score and args.split != "val":
        ap.error("--score needs --split val: the test labels are not public")
    if args.model is None:
        args.model = json.loads((args.run / "args.json").read_text()).get("model", "vainf_deeplabv3plus_mbv2")
    device = torch.device(args.device)
    out_dir = args.out.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = build_model(args.model, args.run / "last.pth").to(device).eval()
    ds = SegDataset(args.data, "acdc", args.split, labels=False)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
    names = [e["name"] for e in ds.items]
    assert len(set(names)) == len(names), "two images share a name"
    done = 0
    with torch.no_grad():
        for batch in loader:
            out = logits(model, batch["image"].to(device)).float()
            pred = F.interpolate(out, size=FULL_SIZE, mode="bilinear", align_corners=False).argmax(1)
            for p in pred.cpu().numpy().astype(np.uint8):
                assert p.max() < NUM_CLASSES
                if not cv2.imwrite(str(out_dir / f"{names[done]}_rgb_anon.png"), p):
                    raise IOError(f"could not write the prediction of {names[done]}")
                done += 1
    assert done == len(names)
    counts = {}
    for e in ds.items:
        counts[e["condition"]] = counts.get(e["condition"], 0) + 1
    print(f"{args.run.name}: wrote {done} predictions to {out_dir}  {counts}  ({time.time() - t0:.0f} s)")

    if args.score:
        gt_root = args.score.expanduser() / "gt"
        mats = {}
        for e in ds.items:
            gt = cv2.imread(str(gt_root / e["condition"] / "val" / recording(e["name"]) /
                                f"{e['name']}_gt_labelTrainIds.png"), cv2.IMREAD_UNCHANGED)
            pred = cv2.imread(str(out_dir / f"{e['name']}_rgb_anon.png"), cv2.IMREAD_UNCHANGED)
            assert gt is not None and pred is not None and gt.shape == pred.shape == FULL_SIZE, e["name"]
            for key in (e["condition"], "all"):
                mats.setdefault(key, ConfusionMatrix()).update(torch.from_numpy(pred).long(),
                                                               torch.from_numpy(gt).long())
        print("  ".join(f"{k} {100 * m.summary()['mIoU']:.2f}" for k, m in sorted(mats.items())))

    if args.zip:
        # The submission page asks for one zip with the result files inside a folder "labelTrainIds/".
        archive = out_dir.parent / f"{out_dir.name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name in names:
                z.write(out_dir / f"{name}_rgb_anon.png", f"labelTrainIds/{name}_rgb_anon.png")
        print(f"wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    scales = {e["scale"] for e in ds.items}
    assert len(scales) == 1, f"{args.split} images of {args.data} have several scales: {scales}"
    scale = scales.pop()
    (out_dir.parent / f"{out_dir.name}.json").write_text(json.dumps(
        {"run": str(args.run), "model": args.model, "checkpoint": "last.pth", "split": args.split, "images": done,
         "by_condition": counts, "data": str(args.data), "input_scale": scale,
         "input": ("full size" if scale == 1.0 else f"scale {scale}") + ", predictions at 1920x1080",
         "index_created": load_index(args.data)["created"], "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1))


if __name__ == "__main__":
    main()
