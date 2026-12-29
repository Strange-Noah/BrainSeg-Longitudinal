"""Two-stage model comparison on an ensemble_views / fusion_rules sweep (2026-12-03, user decision).

Stage 1 (choose the model): minimum lesion size is NOT used (min_mm3 = 0); only the low / high thresholds are tuned.
  Per source: plain 0.5, in-sample best (low, high), repeated 2-fold patient cross-tuning, and the paired difference
  to --base (same splits, same seed as tune_postprocess.cross_tune).
Stage 2 (finish the chosen model): the minimum-size filter is added afterwards. Nested in the same cross-tuning:
  on each tuning half, (low, high) is chosen at min 0 first, then min size is chosen for that (low, high); the test
  half is scored with both. Reported for every source so the base pipeline can be compared too.

    python stage_compare.py SWEEP_DIR --base v3 [--sources v3 v3+cor v3+cor_gm ...] [--json OUT]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def lexbest(idx, dice_pp, fp_pp, cols):
    d, f = dice_pp[np.ix_(idx, cols)].mean(axis=1), fp_pp[np.ix_(idx, cols)].mean(axis=1)
    return idx[np.lexsort((f, -d))[0]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", type=Path)
    p.add_argument("--base", default="v3")
    p.add_argument("--sources", nargs="*")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    m = np.load(args.sweep / "sweep_matrices.npz")
    configs = [str(c) for c in m["configs"]]
    parsed = [(c.rsplit(":", 3)[0], *map(float, c.rsplit(":", 3)[1:])) for c in configs]
    patients = [str(x) for x in m["patients"]]
    order = sorted(set(patients))
    vcols = [[i for i, q in enumerate(patients) if q == pid] for pid in order]
    dice_pp = np.stack([m["dice"][:, c].mean(axis=1) for c in vcols], axis=1)
    fp_pp = np.stack([m["fp"][:, c].mean(axis=1) for c in vcols], axis=1)
    matched, n_truth = m["matched"], m["n_truth"]
    sources = args.sources or sorted({s for s, *_ in parsed}, key=lambda t: (t.count("+"), t))
    n = len(order)
    allp = np.arange(n)

    def stats(i):
        pos = n_truth > 0
        return {"config": configs[i], "dice": round(float(dice_pp[i].mean()), 4),
                "fp_per_scan": round(float(fp_pp[i].mean()), 2),
                "lesions_found": int(matched[i, pos].sum()), "fp_total": int(m["fp"][i].sum())}

    stage1 = {s: np.array([i for i, c in enumerate(parsed) if c[0] == s and c[3] == 0]) for s in sources}
    full = {s: np.array([i for i, c in enumerate(parsed) if c[0] == s]) for s in sources}

    def stage2_pick(s, cols):
        lo_hi = lexbest(stage1[s], dice_pp, fp_pp, cols)
        _, lo, hi, _ = parsed[lo_hi]
        same = np.array([i for i in full[s] if parsed[i][1] == lo and parsed[i][2] == hi])
        return lexbest(same, dice_pp, fp_pp, cols)

    def cross(pick):  # per repeat: out-of-fold patient Dice / FP vectors
        rng = np.random.default_rng(2026)
        out_d, out_f = [], []
        for _ in range(args.repeats):
            perm = rng.permutation(n)
            folds = (perm[: n // 2], perm[n // 2:])
            d, f = np.empty(n), np.empty(n)
            for tune, test in (folds, folds[::-1]):
                i = pick(tune)
                d[test], f[test] = dice_pp[i, test], fp_pp[i, test]
            out_d.append(d)
            out_f.append(f)
        return np.array(out_d), np.array(out_f)

    report = {"sweep": str(args.sweep), "base": args.base, "patients": n, "stage1_min_mm3": 0, "sources": {}}
    oof = {}
    for s in sources:
        plain = next(i for i in stage1[s] if parsed[i][1] == parsed[i][2] == 0.5)
        d1, f1 = cross(lambda cols, s=s: lexbest(stage1[s], dice_pp, fp_pp, cols))
        d2, f2 = cross(lambda cols, s=s: stage2_pick(s, cols))
        oof[s] = (d1, d2)
        report["sources"][s] = {
            "plain_0.5": stats(plain),
            "stage1_in_sample_best": stats(lexbest(stage1[s], dice_pp, fp_pp, allp)),
            "stage1_cross_tuned": [round(float(v), 4) for v in (d1.mean(), *np.percentile(d1.mean(1), [5, 95]))],
            "stage1_cross_fp": round(float(f1.mean()), 2),
            "stage2_in_sample": stats(stage2_pick(s, allp)),
            "stage2_cross_tuned": [round(float(v), 4) for v in (d2.mean(), *np.percentile(d2.mean(1), [5, 95]))],
            "stage2_cross_fp": round(float(f2.mean()), 2)}
    for s in sources:
        for k, stage in ((0, "stage1"), (1, "stage2")):
            diff = oof[s][k].mean(1) - oof[args.base][k].mean(1)
            report["sources"][s][f"{stage}_vs_base"] = {
                "paired_delta_mean_p05_p95": [round(float(v), 4) for v in (diff.mean(), *np.percentile(diff, [5, 95]))],
                "repeats_better": int((diff > 0).sum())}
    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    hdr = f"{'source':16s} {'plain':>6s} {'FP':>5s} | {'S1 best (min 0)':24s} {'Dice':>6s} {'FP':>5s} {'found':>5s} | " \
          f"{'S1 cross':>8s} {'vs base':>16s} | {'S2 cfg':24s} {'S2 cross':>8s} {'FP':>5s} {'vs base':>16s}"
    print(hdr)
    for s, r in report["sources"].items():
        a, b, c = r["plain_0.5"], r["stage1_in_sample_best"], r["stage2_in_sample"]
        v1, v2 = r["stage1_vs_base"], r["stage2_vs_base"]
        print(f"{s:16s} {a['dice']:6.4f} {a['fp_per_scan']:5.2f} | {b['config']:24s} {b['dice']:6.4f} {b['fp_per_scan']:5.2f} "
              f"{b['lesions_found']:5d} | {r['stage1_cross_tuned'][0]:8.4f} {v1['paired_delta_mean_p05_p95'][0]:+.4f} "
              f"({v1['repeats_better']:2d}/50) | {c['config']:24s} {r['stage2_cross_tuned'][0]:8.4f} {r['stage2_cross_fp']:5.2f} "
              f"{v2['paired_delta_mean_p05_p95'][0]:+.4f} ({v2['repeats_better']:2d}/50)")


if __name__ == "__main__":
    main()
