"""Paired comparison of two sources inside one ensemble_views.py sweep (2026-12-02), e.g. V3 alone vs V3+coronal.

Both sources are scored on the same 159 validation visits with the same post-processing grid, so every comparison
here is paired by patient:
  * plain threshold 0.5 (no post-processing) -- the raw-output judgement;
  * the same fixed post-processing config for both (A's in-sample best, applied to B unchanged);
  * each source's own in-sample best (optimistic for both);
  * repeated 2-fold patient cross-tuning with the SAME splits for both sources (identical algorithm and seed to
    tune_postprocess.cross_tune as used by the sweep), giving a paired out-of-fold difference per repeat.
Patient-level 95 % bootstrap CIs (10 000 resamples) and Wilcoxon signed-rank p-values for the fixed-config deltas.

    python compare_sweep_sources.py SWEEP_DIR A B [--json OUT]
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def cross_tune(dice_pp, fp_pp, candidates, repeats, seed):  # same as tune_postprocess.cross_tune
    rng = np.random.default_rng(seed)
    n = dice_pp.shape[1]
    oof_dice, oof_fp, chosen = [], [], Counter()
    for _ in range(repeats):
        perm = rng.permutation(n)
        folds = (perm[: n // 2], perm[n // 2:])
        dice_out, fp_out = np.empty(n), np.empty(n)
        for tune, test in (folds, folds[::-1]):
            score = dice_pp[np.ix_(candidates, tune)].mean(axis=1)
            fps = fp_pp[np.ix_(candidates, tune)].mean(axis=1)
            best = candidates[np.lexsort((fps, -score))[0]]
            chosen[int(best)] += 1
            dice_out[test] = dice_pp[best, test]
            fp_out[test] = fp_pp[best, test]
        oof_dice.append(dice_out)
        oof_fp.append(fp_out)
    return np.array(oof_dice), np.array(oof_fp), chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", type=Path)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    m = np.load(args.sweep / "sweep_matrices.npz")
    configs = [str(c) for c in m["configs"]]
    patients = [str(x) for x in m["patients"]]
    order = sorted(set(patients))
    cols = [[i for i, q in enumerate(patients) if q == pid] for pid in order]

    def per_patient(values):
        return np.stack([values[:, c].mean(axis=1) for c in cols], axis=1)

    dice_pp, fp_pp = per_patient(m["dice"]), per_patient(m["fp"])
    matched, n_truth = m["matched"], m["n_truth"]
    index = {c: i for i, c in enumerate(configs)}
    cand = {s: np.array([i for i, c in enumerate(configs) if c.split(":")[0] == s]) for s in (args.a, args.b)}

    def best(s):
        c = cand[s]
        return int(c[np.lexsort((fp_pp[c].mean(axis=1), -dice_pp[c].mean(axis=1)))[0]])

    def stats(i):
        pos = n_truth > 0
        sens_pp = [np.mean([matched[i, j] / n_truth[j] for j in c if n_truth[j] > 0]) for c in cols
                   if any(n_truth[j] > 0 for j in c)]
        return {"config": configs[i], "dice": round(float(dice_pp[i].mean()), 4),
                "fp_per_scan": round(float(fp_pp[i].mean()), 2), "lesion_sensitivity": round(float(np.mean(sens_pp)), 4),
                "lesions_found": int(matched[i, pos].sum()), "lesions_total": int(n_truth[pos].sum()),
                "fp_total": int(m["fp"][i].sum())}

    rng = np.random.default_rng(2026)
    boot = rng.integers(0, len(order), size=(10000, len(order)))

    def paired(ia, ib, label):
        d = dice_pp[ib] - dice_pp[ia]
        means = d[boot].mean(axis=1)
        nz = d[np.abs(d) > 1e-12]
        return {"comparison": label, "a": stats(ia), "b": stats(ib), "delta_dice": round(float(d.mean()), 4),
                "ci95": [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])],
                "wilcoxon_p": round(float(wilcoxon(nz).pvalue), 4) if len(nz) >= 10 else None,
                "patients_better_worse_same": [int((d > 1e-6).sum()), int((d < -1e-6).sum()),
                                               int((np.abs(d) <= 1e-6).sum())],
                "delta_fp_per_scan": round(float(fp_pp[ib].mean() - fp_pp[ia].mean()), 2)}

    def same(cfg_a):
        return index[args.b + cfg_a[len(args.a):]]

    plain_a = index[f"{args.a}:0.5:0.5:0"]
    best_a, best_b = best(args.a), best(args.b)
    out = {"sweep": str(args.sweep), "a": args.a, "b": args.b, "patients": len(order), "visits": len(patients),
           "plain_0.5": paired(plain_a, same(configs[plain_a]), "plain threshold 0.5, no post-processing"),
           "fixed_config_a_best": paired(best_a, same(configs[best_a]), "A's in-sample best config for both"),
           "own_best": paired(best_a, best_b, "each source's own in-sample best (optimistic)")}
    oa, fa, ca = cross_tune(dice_pp, fp_pp, cand[args.a], args.repeats, 2026)
    ob, fb, cb = cross_tune(dice_pp, fp_pp, cand[args.b], args.repeats, 2026)
    diff = ob.mean(axis=1) - oa.mean(axis=1)
    out["cross_tuned"] = {
        "repeats": args.repeats,
        "a_dice_mean_p05_p95": [round(float(v), 4) for v in (oa.mean(1).mean(), *np.percentile(oa.mean(1), [5, 95]))],
        "b_dice_mean_p05_p95": [round(float(v), 4) for v in (ob.mean(1).mean(), *np.percentile(ob.mean(1), [5, 95]))],
        "a_fp": round(float(fa.mean()), 2), "b_fp": round(float(fb.mean()), 2),
        "paired_delta_mean_p05_p95": [round(float(v), 4) for v in (diff.mean(), *np.percentile(diff, [5, 95]))],
        "repeats_b_better": int((diff > 0).sum()),
        "a_most_chosen": [(configs[i], n) for i, n in ca.most_common(3)],
        "b_most_chosen": [(configs[i], n) for i, n in cb.most_common(3)]}
    text = json.dumps(out, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
