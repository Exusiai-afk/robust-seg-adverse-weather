"""Where our ACDC test score would rank on the public semantic-segmentation leaderboard.

    python leaderboard_rank.py --json results/acdc_leaderboard_semseg_2026-12-16.json \
        --score 40.17 --out results/acdc_leaderboard.md

The snapshot is the JSON the benchmark page itself loads (GET /api/submissions/semSeg on
acdc.vision.ee.ethz.ch; read 2026-12-16, newest entry 2026-11-24). It needs no login and lists
public submissions only, so our own submission (private) is not in it: the rank says where 40.17
would enter, counting the entries strictly above it.

Our submission was made under task "all adverse" with no training-data box ticked, which the
server stores as "unsupervised" (EXPERIMENT_LOG, 11-19). The fair group is what the page's own
"unsupervised" filter shows: entries whose training data is exactly ["unsupervised"] or left blank.
(Until 2026-12-27 this script left out the four blank ones, all above us: 56 of 68 instead of 60 of
72.) An entry that also ticked normal-condition images is "weakly-supervised" on the page and is not
in the group. Entries are submissions, not methods: some methods appear more than once.
"""
import argparse
import json
from pathlib import Path


# What the page's filter calls unsupervised ("none": training data left blank).
UNSUPERVISED = ("unsupervised", "none")
# The ACDC paper's 18 models without ACDC labels were uploaded by its authors on these days.
PAPER_DATES = ("2021-02-10", "2021-03-05", "2021-03-16")


def entries(path):
    subs = json.loads(Path(path).read_text(encoding="utf-8"))["submissions"]
    out = []
    for s in subs:
        iou = (s.get("results") or {}).get("IoU") or {}
        if s.get("task") == "all" and s.get("evaluated") and isinstance(iou.get("IoU"), (int, float)):
            out.append({"miou": iou["IoU"], "name": s["method_name"].strip(),
                        "data": "+".join(sorted(s.get("trainingData") or [])) or "none",
                        "date": s["created_at"][:10], "code": (s.get("code") or "").strip()})
    return sorted(out, key=lambda e: -e["miou"])


def rank_line(group, score, label):
    above = sum(e["miou"] > score for e in group)
    return (f"| {label} | {len(group)} | {above} | {len(group) - above} | "
            f"{above + 1} of {len(group) + 1} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--score", type=float, default=40.17)
    ap.add_argument("--out", type=Path, default=Path("results/acdc_leaderboard.md"))
    ap.add_argument("--label", default="DeepLabV3+ MobileNetV2, self-training", help="our entry's name in the table")
    ap.add_argument("--date", default="2026-11-19", help="our entry's upload date")
    ap.add_argument("--window", type=int, default=6, help="UDA entries shown above and below our score")
    args = ap.parse_args()

    all_ = entries(args.json)
    uda = [e for e in all_ if e["data"] in UNSUPERVISED]
    newest = max(e["date"] for e in all_)
    lines = [f"# ACDC test leaderboard: where {args.score:.2f} ranks", "",
             f"Public semantic-segmentation entries, task \"all adverse conditions\" (2000 test images), "
             f"from `{args.json.name}` (newest entry {newest}). Made by `leaderboard_rank.py`.", "",
             "| Group | Entries | Above | Below | Rank of our score |", "| --- | --- | --- | --- | --- |",
             rank_line(all_, args.score, "All entries"),
             rank_line(uda, args.score, "Unsupervised only (our category)"), ""]

    pos = sum(e["miou"] > args.score for e in uda)
    lines += [f"Unsupervised entries around our score (rank among {len(uda)} UDA entries):", "",
              "| Rank | mIoU | Method | Date |", "| --- | --- | --- | --- |"]
    lo, hi = max(0, pos - args.window), min(len(uda), pos + args.window)
    for i, e in enumerate(uda[lo:hi], start=lo + 1):
        if i == pos + 1:
            lines.append(f"| ({pos + 1}) | **{args.score:.2f}** | **ours: {args.label}** | {args.date} |")
        lines.append(f"| {i if i <= pos else i + 1} | {e['miou']:.2f} | {e['name']} | {e['date']} |")
    if pos >= hi:
        lines.append(f"| ({pos + 1}) | **{args.score:.2f}** | **ours: {args.label}** | {args.date} |")

    paper = [e for e in all_ if e["date"] in PAPER_DATES and e["data"] == "unsupervised"]
    assert len(paper) == 18, len(paper)
    above = sum(e["miou"] > args.score for e in paper)
    lines += ["", f"The ACDC paper's {len(paper)} models without ACDC labels (its Tables 2 and 4, uploaded February and "
              f"March 2021): {above} above our score, {len(paper) - above} below.", "",
              "| mIoU | Entry |", "| --- | --- |"]
    lines += [f"| {e['miou']:.2f} | {e['name']} |" for e in paper]
    lines += ["", "Strongest unsupervised entries:", "", "| mIoU | Method | Date |", "| --- | --- | --- |"]
    lines += [f"| {e['miou']:.2f} | {e['name']} | {e['date']} |" for e in uda[:5]]
    named = {"DAFormer", "HRDA", "SePiCo", "Rein", "VLTSeg", "CISS"}
    lines += ["", "Known published UDA methods in the list:", "", "| mIoU | Method | Date |", "| --- | --- | --- |"]
    lines += [f"| {e['miou']:.2f} | {e['name']} | {e['date']} |" for e in uda if e["name"] in named]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
