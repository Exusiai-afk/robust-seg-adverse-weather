"""Every planned ACDC comparison of the log, at half and at full size, from the existing run logs.

    python compare_sizes.py --out results/half_vs_full.md

The coach asked (18/11) for full-size ACDC as the headline number. The tests of the log were
fixed at half size; this repeats each of them, with the same test (Welch or paired by seed), on
the full-size evaluations that every run already has. No training, no new evaluation: it reads
the final evaluation of each runs/<group>_s<seed>/log.jsonl, as summarize_runs.py does.
The one test fixed at full size is `weather_mean` − `weather_fda` (11-22).

The reading tables of `jitter`, `fda_mean` and `fda_ref` are relative to the FDA gain over
`plain` (thresholds 2/3 and 1/3 of it); at full size the same rule uses the full-size FDA gain.
"""
import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

from scipy import stats

from summarize_runs import final_eval

SIZES = (("half", ""), ("full", "@full"))
CONDITIONS = ("all", "fog", "night", "rain", "snow")
MEANS = ["plain", "weather_fixed", "jitter", "fda", "fda_mean", "fda_ref", "weather_fda", "weather_mean",
         "bn_mix", "mix_nolabel", "st_unseen", "st_all", "st_ref_unseen", "st_night_tgt", "st_night_src",
         "segb0_plain", "segb0_weather_fda", "segb0_st_unseen"]
# (a, b, test, condition of the planned test, what it is). Difference is a − b.
COMPARISONS = [
    ("weather_fixed", "plain", "welch", "all", "Synthetic weather (primary, 11-05)"),
    ("fda", "plain", "welch", "all", "FDA alone (primary, α 0.025, 11-05)"),
    ("weather_fda", "weather_fixed", "welch", "all", "FDA on top of weather (primary, α 0.025, 11-05)"),
    ("jitter", "plain", "welch", "all", "Colour jitter (reading rule, 11-06)"),
    ("fda_mean", "plain", "welch", "all", "Mean colour only (reading rule, 11-06)"),
    ("fda_ref", "plain", "welch", "all", "Clear-weather references (reading rule, 11-06)"),
    ("jitter", "weather_fixed", "welch", "all", "Jitter against synthetic weather (descriptive)"),
    ("fda_mean", "fda", "welch", "all", "Mean colour against full FDA (descriptive)"),
    ("fda_mean", "jitter", "welch", "all", "Mean colour against jitter (descriptive)"),
    ("weather_fda", "fda", "welch", "all", "Weather on top of FDA (descriptive)"),
    ("weather_mean", "weather_fda", "paired", "all", "Mean colour with weather (primary at full size, 11-22)"),
    ("weather_mean", "fda_mean", "welch", "all", "Weather on top of the mean colour (descriptive)"),
    ("st_unseen", "weather_fda", "paired", "all", "Self-training (primary, 11-06)"),
    ("bn_mix", "weather_fda", "paired", "all", "BatchNorm only (control, 11-06)"),
    ("st_unseen", "mix_nolabel", "paired", "all", "Pseudo-label loss (primary, 11-16)"),
    ("st_all", "st_unseen", "paired", "all", "All 1600 images against unseen drives (descriptive)"),
    ("st_ref_unseen", "st_unseen", "paired", "night", "Reference guidance (primary, night, 11-16)"),
    ("st_night_tgt", "st_unseen", "paired", "night", "Night x2, target side (primary at full size, night, α 0.025, 12-16)"),
    ("st_night_src", "st_unseen", "paired", "night", "Night x2, source side (primary at full size, night, α 0.025, 12-16)"),
    ("st_night_tgt", "st_night_src", "paired", "night", "Night x2, target against source side (descriptive)"),
    ("segb0_st_unseen", "segb0_plain", "welch", "all", "SegFormer-B0, whole recipe (primary at full size, 12-16)"),
    ("segb0_weather_fda", "segb0_plain", "welch", "all", "SegFormer-B0, weather + FDA (descriptive)"),
    ("segb0_st_unseen", "segb0_weather_fda", "paired", "all", "SegFormer-B0, self-training (descriptive)"),
    ("segb0_plain", "plain", "welch", "all", "SegFormer-B0 against the CNN, plain (descriptive)"),
    ("segb0_weather_fda", "weather_fda", "welch", "all", "SegFormer-B0 against the CNN, weather + FDA (descriptive)"),
    ("segb0_st_unseen", "st_unseen", "welch", "all", "SegFormer-B0 against the CNN, self-training (descriptive)"),
]
RULE_RUNS = ("jitter", "fda_mean", "fda_ref")  # read against 2/3 and 1/3 of the fda − plain gain


def load(runs):
    """{group: {seed: {result key: mIoU in %}}} from the final evaluation of each run."""
    groups = defaultdict(dict)
    for log in sorted(Path(runs).glob("*/log.jsonl")):
        m = re.fullmatch(r"(.+)_s(\d+)", log.parent.name)
        ev = final_eval(log)
        if m and ev:
            groups[m[1]][int(m[2])] = {k: 100 * v["mIoU"] for k, v in ev[1].items()}
    return groups


def values(groups, group, key):
    return {s: r[key] for s, r in groups[group].items() if key in r}


def cell(vals):
    if not vals:
        return "—"
    v = list(vals.values())
    if len(v) == 1:
        return f"{v[0]:.1f}"
    return f"{statistics.mean(v):.1f} ± {statistics.stdev(v):.1f} ({len(v)})"


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.2g}"


def compare(groups, a, b, test, key):
    """(difference of means, p, 'k/n seeds' or '') for a − b on one result key."""
    va, vb = values(groups, a, key), values(groups, b, key)
    if len(va) < 2 or len(vb) < 2:
        return None
    if test == "paired":
        seeds = sorted(set(va) & set(vb))
        x, y = [va[s] for s in seeds], [vb[s] for s in seeds]
        diff = statistics.mean(x) - statistics.mean(y)
        wins = f"{sum(p > q for p, q in zip(x, y))}/{len(seeds)}"
        return diff, stats.ttest_rel(x, y).pvalue, wins
    x, y = list(va.values()), list(vb.values())
    return statistics.mean(x) - statistics.mean(y), stats.ttest_ind(x, y, equal_var=False).pvalue, ""


def diff_cell(r):
    if r is None:
        return "—"
    diff, p, wins = r
    return f"{diff:+.2f} (p {fmt_p(p)}{', ' + wins + ' seeds' if wins else ''})"


def rule_reading(gain, fda_gain):
    if gain >= 2 / 3 * fda_gain:
        return "top row: at least 2/3 of the FDA gain"
    if gain > 1 / 3 * fda_gain:
        return "middle row"
    return "bottom row: at most 1/3 of the FDA gain"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    groups = load(args.runs)
    out = []

    for size, suffix in SIZES:
        out += [f"## Means, ACDC val, {size} size", "",
                "| Run | " + " | ".join(CONDITIONS) + " |",
                "| --- | " + " | ".join("---" for _ in CONDITIONS) + " |"]
        for g in MEANS:
            out.append(f"| `{g}` | " + " | ".join(cell(values(groups, g, f"acdc/val/{c}{suffix}"))
                                                  for c in CONDITIONS) + " |")
        out.append("")

    out += ["## Planned comparisons, half against full size", "",
            "Difference of means a − b in mIoU points. Welch: unpaired, as in the log; paired: by seed.", "",
            "| a − b | Test | Condition | Half size | Full size |", "| --- | --- | --- | --- | --- |"]
    for a, b, test, cond, what in COMPARISONS:
        half, full = (compare(groups, a, b, test, f"acdc/val/{cond}{s}") for _, s in SIZES)
        out.append(f"| {what}: `{a}` − `{b}` | {test} | {cond} | {diff_cell(half)} | {diff_cell(full)} |")
    out.append("")

    out += ["## Reading rules relative to the FDA gain (11-06), at each size", "",
            "| Run | Size | Gain over `plain` | FDA gain | Row |", "| --- | --- | --- | --- | --- |"]
    for size, suffix in SIZES:
        fda_gain = compare(groups, "fda", "plain", "welch", f"acdc/val/all{suffix}")[0]
        for run in RULE_RUNS:
            gain = compare(groups, run, "plain", "welch", f"acdc/val/all{suffix}")[0]
            out.append(f"| `{run}` | {size} | {gain:+.2f} | {fda_gain:+.2f} | {rule_reading(gain, fda_gain)} |")
    out.append("")

    out += ["## Per condition, full size", "",
            "| a − b | Test | " + " | ".join(CONDITIONS) + " |",
            "| --- | --- | " + " | ".join("---" for _ in CONDITIONS) + " |"]
    for a, b, test, _, what in COMPARISONS:
        out.append(f"| `{a}` − `{b}` | {test} | "
                   + " | ".join(diff_cell(compare(groups, a, b, test, f"acdc/val/{c}@full")) for c in CONDITIONS)
                   + " |")
    out.append("")

    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
