"""Paired comparison of two run groups, seed by seed: the test each log entry fixes in advance.

    python compare_runs.py st_unseen weather_fda                       # every test set
    python compare_runs.py st_ref_unseen st_unseen --primary "ACDC night"

Runs are paired by seed (<group>_s<seed>), because a student shares its seed with its teacher
and with the student it is compared to. Each row gives the mean ± std of both groups, the mean
of the per-seed differences (first − second) and the two-sided p of a paired t-test on them.
Like summarize_runs.py it reads the last evaluated step of each log.jsonl, never best.pth.

--primary names the one row whose p decides the reading; all other rows are descriptive.
"""
import argparse
import re
import statistics
from pathlib import Path

from scipy import stats

from summarize_runs import METRICS, final_eval


def load_group(runs, group):
    """{seed: (iteration, results)} for every runs/<group>_s<seed>/log.jsonl with an evaluation."""
    out = {}
    for log in sorted(runs.glob(f"{group}_s*/log.jsonl")):
        m = re.fullmatch(re.escape(group) + r"_s(\d+)", log.parent.name)
        ev = final_eval(log) if m else None
        if ev is not None:
            out[int(m.group(1))] = ev
    return out


def compare(a, b):
    """Rows (title, mean a, std a, mean b, std b, per-seed differences, p) in percent, over the shared seeds."""
    seeds = sorted(set(a) & set(b))
    rows = []
    for title, key, field in METRICS:
        if not all(key in g[s][1] for g in (a, b) for s in seeds):
            continue
        xa = [100 * a[s][1][key][field] for s in seeds]
        xb = [100 * b[s][1][key][field] for s in seeds]
        diff = [p - q for p, q in zip(xa, xb)]
        p = stats.ttest_rel(xa, xb).pvalue if len(seeds) > 1 and statistics.stdev(diff) > 0 else float("nan")
        rows.append((title, statistics.mean(xa), statistics.stdev(xa) if len(seeds) > 1 else 0.0,
                     statistics.mean(xb), statistics.stdev(xb) if len(seeds) > 1 else 0.0, diff, float(p)))
    return seeds, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", help="run group, e.g. st_ref_unseen")
    ap.add_argument("second", help="run group it is compared to, e.g. st_unseen")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--primary", help='column title of the pre-registered test, e.g. "ACDC night"')
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, help="also write the table to this markdown file")
    args = ap.parse_args(argv)

    a, b = load_group(args.runs, args.first), load_group(args.runs, args.second)
    for name, g in ((args.first, a), (args.second, b)):
        if not g:
            raise SystemExit(f"no evaluated runs named {name}_s<seed> in {args.runs}")
    seeds, rows = compare(a, b)
    if not seeds:
        raise SystemExit(f"{args.first} has seeds {sorted(a)}, {args.second} has {sorted(b)}: none shared")
    steps = {name: sorted({g[s][0] for s in seeds}) for name, g in ((args.first, a), (args.second, b))}
    titles = [r[0] for r in rows]
    if args.primary and args.primary not in titles:
        raise SystemExit(f"--primary must be one of: {', '.join(titles)}")

    lines = [f"`{args.first}` − `{args.second}`, seeds {', '.join(map(str, seeds))}, paired, two-sided t-test. "
             f"Final step: {'/'.join(map(str, steps[args.first]))} against {'/'.join(map(str, steps[args.second]))}.", ""]
    unpaired = sorted(set(a) ^ set(b))
    if unpaired:
        lines[0] += f" Seeds without a partner, left out: {', '.join(map(str, unpaired))}."
    lines += [f"| Test set | `{args.first}` | `{args.second}` | Change | Paired p | Per seed |",
              "| --- | --- | --- | --- | --- | --- |"]
    for title, ma, sa, mb, sb, diff, p in rows:
        mark = "**" if title == args.primary else ""
        lines.append(f"| {mark}{title}{mark} | {ma:.1f} ± {sa:.1f} | {mb:.1f} ± {sb:.1f} | {statistics.mean(diff):+.1f} "
                     f"| {p:.4f} | {', '.join(f'{d:+.1f}' for d in diff)} |")
    if args.primary:
        _, _, _, _, _, diff, p = rows[titles.index(args.primary)]
        change = statistics.mean(diff)
        if not p < args.alpha:
            verdict = f"p ≥ {args.alpha}: no measurable difference"
        else:
            verdict = f"{'gain' if change > 0 else 'loss'} with p < {args.alpha}"
        lines += ["", f"Primary test, {args.primary}: {change:+.2f}, p = {p:.4f}, n = {len(seeds)}. {verdict}."]
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return rows


if __name__ == "__main__":
    main()
