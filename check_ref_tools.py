"""Tests for align_report.py, ref_report.py and compare_runs.py on generated data (CPU, seconds).

    python check_ref_tools.py

A fake prepared folder holds two conditions: "fog", whose references are the same textured scene
seen through a known homography, and "night", whose references are unrelated images. The checks:
the report aligns exactly the fog pairs and counts the unseen recordings; the step-1 table is built
from real score_pseudo.py output, including a condition where nothing was filled; and the paired
test reproduces a t-test worked out by hand.
"""
import json
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

import align_report
import compare_runs
import ref_guided
import ref_report
import score_pseudo
from check_ref_guided import textured
from labels import CLASSES, IGNORE, NUM_CLASSES

cv2.setNumThreads(0)
rng = np.random.default_rng(1)
H_TRUE = np.array([[1.02, 0.01, 10.0], [-0.01, 0.99, -6.0], [1e-5, 0.0, 1.0]])
SIZE = (270, 480)  # h, w


def make_prepared(root):
    """index.json plus images, references and labels: 3 fog and 3 night train images, 1 val image."""
    items = []
    h, w = SIZE
    for condition, recordings in (("fog", ("GOPR0001", "GOPR0001", "GOPR0002")), ("night", ("GOPR0003",) * 3)):
        for i, rec in enumerate(recordings):
            name = f"{rec}_frame_{condition}{i:04d}"
            ref = textured(h, w)
            image = cv2.warpPerspective(ref, H_TRUE, (w, h)) if condition == "fog" else textured(h, w)
            label = rng.integers(0, NUM_CLASSES, (h, w)).astype(np.uint8)
            label[rng.random((h, w)) < 0.1] = IGNORE
            entry = {"dataset": "acdc", "split": "train", "condition": condition, "name": name,
                     "image": f"acdc/{condition}/train/images/{name}.png", "ref": f"acdc/{condition}/train/refs/{name}.png",
                     "label": f"acdc/{condition}/train/labels/{name}.png", "depth": None}
            for key, array in (("image", image), ("ref", ref), ("label", label)):
                (root / entry[key]).parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(root / entry[key]), array)
            items.append(entry)
    items[-1]["ref"] = None  # one image without a reference, as in real ACDC bookkeeping errors
    items.append({"dataset": "acdc", "split": "val", "condition": "fog", "name": "GOPR0002_frame_val",
                  "image": "x.png", "ref": None, "label": None, "depth": None})
    (root / "index.json").write_text(json.dumps({"items": items}))
    return [e for e in items if e["split"] == "train"]


def check_align_report(tmp, root):
    out, fig = tmp / "align.json", tmp / "align.jpg"
    result = align_report.main(["--data", str(root), "--out", str(out), "--figure", str(fig), "--rows", "2"])
    saved = json.loads(out.read_text())
    assert saved["by_condition"] == json.loads(json.dumps(result["by_condition"]))
    fog, night, both = (result["by_condition"][c] for c in ("fog", "night", "all"))
    assert fog["train"]["aligned"] == fog["train"]["images"] == 3 and fog["train"]["aligned_share"] == 1
    assert fog["train"]["inliers_aligned"][0] >= 20 and 0.3 < fog["train"]["spread_aligned"][2] <= 1
    assert night["train"]["aligned"] == 0 and night["train"]["with_ref"] == 2 and night["train"]["inliers_aligned"] is None
    # GOPR0002 also appears in val, so one of the three fog images is not "unseen".
    assert fog["unseen"]["images"] == 2 and night["unseen"]["images"] == 3 and both["unseen"]["images"] == 5
    assert both["train"]["images"] == 6 and both["train"]["aligned"] == 3
    picture = cv2.imread(str(fig))
    assert picture is not None and picture.shape[1] == 3 * align_report.TILE_W

    # --limit keeps evenly spaced pairs; a reference of another size is reported, not aligned.
    limited = align_report.main(["--data", str(root), "--limit", "1"])
    assert limited["by_condition"]["all"]["train"]["images"] == 2
    index = json.loads((root / "index.json").read_text())
    path = root / index["items"][0]["ref"]
    cv2.imwrite(str(path), cv2.resize(cv2.imread(str(path)), (240, 135)))
    resized = align_report.main(["--data", str(root)])
    assert resized["by_condition"]["fog"]["train"]["same_size"] == 2 and resized["by_condition"]["fog"]["train"]["aligned"] == 2
    cv2.imwrite(str(path), cv2.resize(cv2.imread(str(path)), SIZE[::-1]))


def check_ref_report(tmp, root, items):
    """Base labels with holes, filled by ref_guided.fuse where the pair aligns; then the real scoring."""
    thresholds = {c: 0.5 for c in CLASSES}
    folders = {}
    for seed in (0, 1):
        base_dir, out_dir, only_dir = (tmp / "pseudo" / f"teacher_s{seed}{s}" for s in ("", "_ref", "_ref_filled"))
        for d in (base_dir, out_dir, only_dir):
            d.mkdir(parents=True)
        stats = {}
        filled_class = np.zeros(NUM_CLASSES)
        for e in items:
            gt = cv2.imread(str(root / e["label"]), cv2.IMREAD_UNCHANGED)
            base = np.where(rng.random(gt.shape) < 0.5, gt, IGNORE).astype(np.uint8)  # half kept, all correct
            s = stats.setdefault(e["condition"], {"images": 0, "aligned": 0, "pixels": 0, "kept_base": 0, "filled": 0})
            label, filled = base, np.zeros(base.shape, bool)
            if e["condition"] == "fog":  # the "reference" predicts road everywhere, confidently
                ref_pred = np.full(gt.shape, CLASSES.index("road"), np.uint8)
                label, filled = ref_guided.fuse(base, gt, ref_pred, np.ones(gt.shape, np.float32),
                                                [thresholds[c] for c in CLASSES], mode="fill")
                s["aligned"] += 1
            for d, a in ((base_dir, base), (out_dir, label), (only_dir, np.where(filled, label, IGNORE).astype(np.uint8))):
                cv2.imwrite(str(d / f"{e['name']}.png"), a)
            s["images"] += 1
            s["pixels"] += base.size
            s["kept_base"] += int((base != IGNORE).sum())
            s["filled"] += int(filled.sum())
            filled_class += np.bincount(label[filled], minlength=NUM_CLASSES)

        def summary(parts):  # the fields ref_guided.py writes
            n = {k: sum(p[k] for p in parts) for k in ("images", "aligned", "pixels", "kept_base", "filled")}
            return {"images": n["images"], "aligned": n["aligned"], "median_inliers": None,
                    "kept_base": n["kept_base"] / n["pixels"], "filled": n["filled"] / n["pixels"],
                    "kept": (n["kept_base"] + n["filled"]) / n["pixels"]}

        (out_dir / "meta.json").write_text(json.dumps({
            "run": f"runs/teacher_s{seed}", "mode": "fill", "static": ["road"], "min_inliers": 20, "mask_bottom": 0.15,
            "by_condition": {c: summary([stats[c]]) for c in sorted(stats)}, "all": summary(list(stats.values())),
            "filled_by_class": {c: float(n / max(filled_class.sum(), 1)) for c, n in zip(CLASSES, filled_class)}}))
        folders[seed] = (base_dir, out_dir, only_dir)

    paths = []
    for i, name in enumerate(("base", "ref", "filled")):
        with np.errstate(all="ignore"), warnings.catch_warnings():  # no filled pixel at night: 0 / 0 in score_pseudo.py
            warnings.simplefilter("ignore", RuntimeWarning)
            scores = {folders[s][i].name: score_pseudo.score(folders[s][i], root) for s in folders}
        paths.append(tmp / f"quality_{name}.json")
        paths[-1].write_text(json.dumps(scores))
    text = ref_report.main(["--pseudo", str(tmp / "pseudo"), "--teacher", "teacher", "--base-quality", str(paths[0]),
                            "--ref-quality", str(paths[1]), "--filled-quality", str(paths[2]), "--out", str(tmp / "step1.md")])
    assert (tmp / "step1.md").read_text() == text + "\n"
    rows = {l.split("|")[1].strip(): [c.strip() for c in l.split("|")[2:-1]] for l in text.splitlines() if l.startswith("| ")}
    assert rows["fog"][0] == "3/3 (100%)" and rows["night"][0] == "0/3 (0%)" and rows["all"][0] == "3/6 (50%)"
    assert rows["fog"][3] == "100.0" and rows["night"][3] == "100.0", "base labels were made correct"
    assert rows["night"][4] == "—", "nothing filled at night: no accuracy to report"
    # Filled fog pixels are all "road", right about 1 time in 19, so the filled labels are worse than the base.
    assert 0 < float(rows["fog"][4]) < 15 and float(rows["fog"][5]) < 70
    kept_before, kept_after = (float(x) for x in rows["fog"][1].split(" → "))
    assert 45 < kept_before < 55 and kept_after == 100.0
    assert rows["night"][1].split(" → ")[0] == rows["night"][1].split(" → ")[1]
    assert "Filled pixels by class: road 100.0." in text

    try:  # a seed without scores is refused, rather than averaged over fewer seeds
        ref_report.main(["--pseudo", str(tmp / "pseudo"), "--teacher", "teacher", "--base-quality", str(paths[0]),
                         "--ref-quality", str(paths[0]), "--filled-quality", str(paths[2])])
    except SystemExit:
        pass
    else:
        raise AssertionError("missing scores were accepted")


def check_compare_runs(tmp):
    """Differences 3.0, 2.1, 1.4, 1.9, 2.1 give t = 8.11 with 4 degrees of freedom: p = 0.0013."""
    runs = tmp / "runs"
    teacher = [40.0, 41.0, 42.0, 43.0, 44.0]
    gains = [3.0, 2.1, 1.4, 1.9, 2.1]
    for seed, (t, g) in enumerate(zip(teacher, gains)):
        for group, value in (("old", t), ("new", t + g)):
            d = runs / f"{group}_s{seed}"
            d.mkdir(parents=True)
            records = [{"iter": 100, "loss": 1.0},
                       {"iter": 500, "eval": {"acdc/val/night": {"mIoU": 0.0}}},  # an earlier step: ignored
                       {"iter": 2000, "eval": {"acdc/val/night": {"mIoU": value / 100}}}]
            (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    (runs / "new_s7").mkdir()  # a seed without a partner is left out and named
    (runs / "new_s7" / "log.jsonl").write_text(json.dumps({"iter": 2000, "eval": {"acdc/val/night": {"mIoU": 0.9}}}))
    rows = compare_runs.main(["new", "old", "--runs", str(runs), "--primary", "ACDC night", "--out", str(tmp / "cmp.md")])
    assert len(rows) == 1
    title, mean_new, _, mean_old, _, diff, p = rows[0]
    assert title == "ACDC night" and np.allclose(diff, gains) and abs(mean_new - mean_old - 2.1) < 1e-9
    assert abs(p - 0.00126) < 5e-5, p
    text = (tmp / "cmp.md").read_text()
    assert "left out: 7" in text and "gain with p < 0.05" in text
    assert "no measurable difference" in _capture(lambda: compare_runs.main(["new", "old", "--runs", str(runs),
                                                                              "--primary", "ACDC night", "--alpha", "0.001"]))
    for bad in (["new", "absent"], ["new", "old", "--primary", "ACDC fog"]):
        try:
            compare_runs.main(bad + ["--runs", str(runs)])
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{bad} was accepted")


def _capture(fn):
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        fn()
    return buffer.getvalue()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "prepared"
        items = make_prepared(root)
        check_align_report(tmp, root)
        check_ref_report(tmp, root, items)
        check_compare_runs(tmp)
    print("check_ref_tools: all checks passed")


if __name__ == "__main__":
    main()
