"""Step 1 of REF_GUIDED_PLAN.md as one table: what did the reference fill, and how accurate is it?

    python ref_report.py --out results/ref_guided_step1.md

Reads, for every seed, the meta.json that ref_guided.py wrote, and the three files of score_pseudo.py:
the base labels (results/pseudo_quality.json), the filled labels (results/pseudo_quality_ref.json)
and the filled pixels alone (results/pseudo_quality_ref_filled.json). Values are means over seeds.

Coverage is the share of really labelled pixels that have a pseudo-label; accuracy is measured on
those pixels. Both come from ACDC train labels, so this table is a diagnostic: it must not be used
to choose --mode, --min-inliers or any other setting (see the plan).
"""
import argparse
import json
import statistics
from pathlib import Path

CLASS_COLUMNS = 6  # filled classes listed, largest first


def mean(values):
    values = [v for v in values if v is not None and v == v]  # v != v: NaN, a condition with no pixel to score
    return statistics.mean(values) if values else None


def pct(x, digits=1):
    return "—" if x is None else f"{100 * x:.{digits}f}"


def load_quality(path, suffix):
    """{seed folder without suffix: per-condition scores} from a score_pseudo.py file."""
    data = json.loads(Path(path).read_text())
    out = {k[:len(k) - len(suffix)] if suffix else k: v for k, v in data.items() if k.endswith(suffix)}
    if suffix == "":  # the base file must not pick up _ref folders scored into the same file
        out = {k: v for k, v in out.items() if not k.endswith(("_ref", "_ref_filled"))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pseudo", type=Path, default=Path("~/datasets/pseudo"), help="folder holding <teacher>_s<seed>_ref")
    ap.add_argument("--teacher", default="weather_fda")
    ap.add_argument("--base-quality", type=Path, default=Path("results/pseudo_quality.json"))
    ap.add_argument("--ref-quality", type=Path, default=Path("results/pseudo_quality_ref.json"))
    ap.add_argument("--filled-quality", type=Path, default=Path("results/pseudo_quality_ref_filled.json"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    metas = {p.parent.name[:-len("_ref")]: json.loads(p.read_text())
             for p in sorted(args.pseudo.expanduser().glob(f"{args.teacher}_s*_ref/meta.json"))}
    if not metas:
        raise SystemExit(f"no {args.teacher}_s*_ref/meta.json in {args.pseudo}: run ref_guided.py first")
    base, ref, filled = (load_quality(p, s) for p, s in ((args.base_quality, ""), (args.ref_quality, "_ref"),
                                                        (args.filled_quality, "_ref_filled")))
    seeds = sorted(metas)
    for name, q in (("base", base), ("filled labels", ref), ("filled pixels alone", filled)):
        missing = [s for s in seeds if s not in q]
        if missing:
            raise SystemExit(f"score_pseudo.py results for the {name} lack {', '.join(missing)}")
    settings = {(m["mode"], tuple(m["static"]), m["min_inliers"], m["mask_bottom"]) for m in metas.values()}
    if len(settings) > 1:
        raise SystemExit(f"the seeds were filled with different settings: {sorted(settings)}")
    mode, static, min_inliers, mask_bottom = next(iter(settings))

    conditions = [c for c in metas[seeds[0]]["by_condition"]] + ["all"]
    lines = [f"Teacher `{args.teacher}`, {len(seeds)} seeds, mode `{mode}`, classes {', '.join(static)}; "
             f"at least {min_inliers} inliers, no keypoints in the bottom {100 * mask_bottom:.0f}%. Means over seeds, in %.", "",
             "| Condition | Pairs aligned | Pixels with a label: base → filled | Coverage: base → filled "
             "| Accuracy: base | Accuracy: filled pixels alone | Accuracy: all together | mIoU on kept pixels: base → filled |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in conditions:
        m = [metas[s]["all" if c == "all" else "by_condition"] for s in seeds]
        m = [x if c == "all" else x[c] for x in m]
        aligned, images = mean([x["aligned"] for x in m]), m[0]["images"]
        # Nothing filled in a condition: score_pseudo.py has no entry for it in the filled-only file.
        f = [filled[s].get(c) for s in seeds]
        lines.append(
            f"| {c} | {aligned:.0f}/{images} ({100 * aligned / images:.0f}%) "
            f"| {pct(mean([x['kept_base'] for x in m]))} → {pct(mean([x['kept'] for x in m]))} "
            f"| {pct(mean([base[s][c]['coverage'] for s in seeds]))} → {pct(mean([ref[s][c]['coverage'] for s in seeds]))} "
            f"| {pct(mean([base[s][c]['accuracy'] for s in seeds]))} "
            f"| {pct(mean([x['accuracy'] if x else None for x in f]))} "
            f"| {pct(mean([ref[s][c]['accuracy'] for s in seeds]))} "
            f"| {pct(mean([base[s][c]['mIoU'] for s in seeds]))} → {pct(mean([ref[s][c]['mIoU'] for s in seeds]))} |")

    share = {k: mean([metas[s]["filled_by_class"][k] for s in seeds]) for k in metas[seeds[0]]["filled_by_class"]}
    top = sorted((k for k in share if share[k] > 0), key=share.get, reverse=True)[:CLASS_COLUMNS]
    lines += ["", "Filled pixels by class: " + (", ".join(f"{k} {pct(share[k])}" for k in top) or "none") + "."]
    per_class = []
    for k in top:
        acc = mean([(filled[s].get("all") or {}).get("per_class", {}).get(k) for s in seeds])
        per_class.append(f"{k} {pct(acc)}")
    if per_class:
        lines.append("IoU of the filled pixels alone, by class: " + ", ".join(per_class) + ".")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return text


if __name__ == "__main__":
    main()
