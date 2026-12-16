"""Summarize training runs: the final evaluation of each run, averaged over seeds.

    python summarize_runs.py                      # all runs in runs/
    python summarize_runs.py --out results/summary.md

Runs named <group>_s<seed> are grouped; the table shows mean ± std over seeds (and the
number of seeds). It uses each run's last evaluation, not its best one: best.pth is chosen
on an adverse-weather set, so its score would be optimistic for that same set.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

METRICS = [  # (column title, result key, summary field)
    ("Cityscapes val", "cityscapes/val", "mIoU"),
    ("Foggy Driving all", "foggy_driving/test/all", "mIoU"),
    ("FD fine", "foggy_driving/test/fine", "mIoU"),
    ("FD coarse", "foggy_driving/test/coarse", "mIoU"),
    ("FD safety", "foggy_driving/test/all", "safety_mIoU"),
    ("FD all, half size", "foggy_driving/test/all@half", "mIoU"),
    ("BDD night", "bdd100k/weather/night", "mIoU"),
    ("BDD rain", "bdd100k/weather/rain", "mIoU"),
    ("BDD snow", "bdd100k/weather/snow", "mIoU"),
    ("BDD clear", "bdd100k/weather/clear", "mIoU"),
    ("ACDC val all", "acdc/val/all", "mIoU"),
    ("ACDC fog", "acdc/val/fog", "mIoU"),
    ("ACDC night", "acdc/val/night", "mIoU"),
    ("ACDC rain", "acdc/val/rain", "mIoU"),
    ("ACDC snow", "acdc/val/snow", "mIoU"),
    ("ACDC safety", "acdc/val/all", "safety_mIoU"),
    ("ACDC all, full size", "acdc/val/all@full", "mIoU"),
    ("ACDC fog, full", "acdc/val/fog@full", "mIoU"),
    ("ACDC night, full", "acdc/val/night@full", "mIoU"),
    ("ACDC rain, full", "acdc/val/rain@full", "mIoU"),
    ("ACDC snow, full", "acdc/val/snow@full", "mIoU"),
]
ORDER = ["source", "plain", "weather", "weather_fixed", "fda", "weather_fda", "weather_mean", "fda_mean", "fda_ref",
         "jitter", "st_unseen", "st_all", "st_ref_unseen", "bn_mix", "st_night_tgt", "st_night_src",
         "segb0_source", "segb0_plain", "segb0_weather_fda", "segb0_st_unseen"]  # these groups first, then the rest alphabetically


def final_eval(log_path):
    """(iteration, results) at the last evaluated step of a log.jsonl, or None. Results of
    several records at that step (from training and from evaluate_runs.py) are merged."""
    by_iter = defaultdict(dict)
    for line in log_path.read_text().splitlines():
        rec = json.loads(line)
        if "eval" in rec:
            by_iter[rec["iter"]].update(rec["eval"])
    if not by_iter:
        return None
    it = max(by_iter)
    return it, by_iter[it]


def cell(values):
    if not values:
        return "—"
    m = 100 * statistics.mean(values)
    if len(values) == 1:
        return f"{m:.1f}"
    return f"{m:.1f} ± {100 * statistics.stdev(values):.1f} ({len(values)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--skip", nargs="*", default=["sanity_*"], help="run name patterns to leave out")
    args = ap.parse_args()

    groups = defaultdict(list)  # group -> [(run, iter, results)]
    for log in sorted(args.runs.glob("*/log.jsonl")):
        run = log.parent.name
        if any(fnmatch(run, p) for p in args.skip):
            continue
        ev = final_eval(log)
        if ev is None:
            continue
        group = re.sub(r"_s\d+$", "", run)
        groups[group].append((run, *ev))
    groups = dict(sorted(groups.items(), key=lambda g: (ORDER.index(g[0]) if g[0] in ORDER else len(ORDER), g[0])))

    cols = [m for m in METRICS if any(m[1] in r for g in groups.values() for _, _, r in g)]
    lines = ["| Run | Steps | " + " | ".join(c[0] for c in cols) + " |",
             "| --- | --- | " + " | ".join("---" for _ in cols) + " |"]
    for group, runs in groups.items():
        steps = sorted({it for _, it, _ in runs})
        vals = [cell([r[key][field] for _, _, r in runs if key in r]) for _, key, field in cols]
        lines.append(f"| {group} | {'/'.join(map(str, steps))} | " + " | ".join(vals) + " |")
    table = "\n".join(lines)
    print(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
