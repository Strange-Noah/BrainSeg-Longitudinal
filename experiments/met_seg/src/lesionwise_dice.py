"""Diameter-weighted lesion-wise Dice (DW-LDice), as fixed in reports/指标定义_直径加权病灶级Dice_2026-12-01.md.

Per truth lesion (26-connected, label 3, native grid): Dice with the union of all predicted components that touch it
(0 if missed). Per false-positive component (touches no truth lesion): Dice 0. Weight = equivalent-sphere diameter
d = (6V/pi)^(1/3) (sensitivity: weight 1, weight V). Per patient: weighted mean over all elements of all its scans;
overall: mean over patients; 95% CI by patient bootstrap (2000, seed 42). Working range: truth lesions >= 3 mm
(conservative: all FP components count; symmetric: FP components < 3 mm ignored).
Also: per-size-bin lesion Dice (all / detected) and per-patient lesion F1 (overlap-based).

Usage: python lesionwise_dice.py [--version NAME=RUN_SUBDIR ...] [--workers 10] [--limit N] [--output DIR]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(ROOT / ".deps"), str(PROJECT / "BrainTumour-CNNViT-Segmentation")]

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from research.evaluate import STRUCTURE  # noqa: E402
from reevaluate_saved_predictions import RUNS, crop_box  # noqa: E402

P = "v3_combined_070mm/postprocess_v1/"
DEFAULT_VERSIONS = {"V0": "t2_ablation_20261119T083230Z/with_t2/epoch_01",
                    "V2": P + "export_v2e6_frozen_t095",
                    "V3": P + "export_v3ens46_tuned_hyst"}
BINS = ((0, 3), (3, 5), (5, 10), (10, 20), (20, float("inf")))
WEIGHTS = {"diameter": lambda d, v: d, "equal": lambda d, v: np.ones_like(d), "volume": lambda d, v: v}
BOOTSTRAP, SEED = 2000, 42
VERSIONS = {}


def init_worker(versions):
    VERSIONS.update(versions)


def diameter(volume_mm3):
    return np.cbrt(6.0 * np.asarray(volume_mm3, dtype=float) / np.pi)


def score_visit(row):
    reference = nib.load(row["reference"])
    voxel = abs(float(np.linalg.det(reference.affine[:3, :3])))
    truth_full = np.asanyarray(nib.load(row["truth"]).dataobj) == 3
    t_full, n_t = ndimage.label(truth_full, structure=STRUCTURE)
    t_size = np.bincount(t_full.ravel(), minlength=n_t + 1)[1:]
    out = {"patient_id": row["patient_id"], "exam_id": row["exam_id"],
           "truth_mm3": (t_size * voxel).tolist(), "versions": {}}
    for name, folder in VERSIONS.items():
        pred_full = np.asanyarray(nib.load(RUNS / folder / "predictions" / row["exam_id"] / "seg.nii.gz").dataobj) > 0
        box = crop_box(truth_full, pred_full)
        if box is None:
            out["versions"][name] = {"dice": [], "fp_mm3": [], "n_pred": 0, "n_pred_hit": 0}
            continue
        t_lab, pred = t_full[box], pred_full[box]
        p_lab, n_p = ndimage.label(pred, structure=STRUCTURE)
        p_size = np.bincount(p_lab.ravel(), minlength=n_p + 1)[1:]
        inter = np.bincount(t_lab[pred].ravel(), minlength=n_t + 1)[1:]
        both = (t_lab > 0) & (p_lab > 0)
        pairs = np.unique(np.stack([t_lab[both], p_lab[both]]), axis=1) if both.any() else np.zeros((2, 0), int)
        union = np.zeros(n_t)
        np.add.at(union, pairs[0] - 1, p_size[pairs[1] - 1])
        dice = np.where(union > 0, 2.0 * inter / (t_size + union), 0.0)
        hit = np.zeros(n_p, bool)
        hit[pairs[1] - 1] = True
        out["versions"][name] = {"dice": dice.tolist(), "fp_mm3": (p_size[~hit] * voxel).tolist(),
                                 "n_pred": int(n_p), "n_pred_hit": int(hit.sum())}
    return out


def patient_scores(visits, name, weight, min_d=0.0, fp_min_d=0.0):
    """Weighted lesion-wise Dice per patient."""
    num, den = {}, {}
    for v in visits:
        p = v["patient_id"]
        td = diameter(v["truth_mm3"])
        tv = np.asarray(v["truth_mm3"], float)
        dice = np.asarray(v["versions"][name]["dice"], float)
        keep = td >= min_d
        fv = np.asarray(v["versions"][name]["fp_mm3"], float)
        fd = diameter(fv)
        fkeep = fd >= fp_min_d
        w_t = WEIGHTS[weight](td[keep], tv[keep])
        w_f = WEIGHTS[weight](fd[fkeep], fv[fkeep])
        num[p] = num.get(p, 0.0) + float((w_t * dice[keep]).sum())
        den[p] = den.get(p, 0.0) + float(w_t.sum() + w_f.sum())
    return {p: num[p] / den[p] for p in num if den[p] > 0}


def bootstrap(per_patient, names, rng):
    patients = sorted(set.intersection(*(set(per_patient[n]) for n in names)))
    table = {n: np.array([per_patient[n][p] for p in patients]) for n in names}
    draws = rng.integers(0, len(patients), (BOOTSTRAP, len(patients)))
    res = {}
    for n in names:
        res[n] = {"mean": float(table[n].mean()), "ci95": [float(x) for x in np.percentile(table[n][draws].mean(1), [2.5, 97.5])],
                  "median_patient": float(np.median(table[n])), "patients": len(patients)}
    for a, b in (("V3", "V2"), ("V3", "V0"), ("V2", "V0")):
        if a in table and b in table:
            diff = (table[a] - table[b])[draws].mean(1)
            res[f"{a}-{b}"] = {"difference": float(table[a].mean() - table[b].mean()),
                               "ci95": [float(x) for x in np.percentile(diff, [2.5, 97.5])]}
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="append", metavar="NAME=RUN_SUBDIR")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=RUNS / "lesionwise_dice_v1")
    args = parser.parse_args()
    versions = dict(v.split("=", 1) for v in args.version) if args.version else DEFAULT_VERSIONS
    names = list(versions)
    rows = []
    for part in sorted((RUNS / "v2_finetuned_070mm/epoch_06/evaluation_parts").glob("part_*.csv")):
        with part.open(encoding="utf-8", newline="") as s:
            rows.extend(csv.DictReader(s))
    rows = rows[:args.limit] if args.limit else rows
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(versions,)) as pool:
        visits = sorted(pool.map(score_visit, rows, chunksize=2), key=lambda v: v["exam_id"])

    rng = np.random.default_rng(SEED)
    results = {}
    for label, min_d, fp_min_d in (("all lesions", 0.0, 0.0), (">=3 mm conservative", 3.0, 0.0),
                                   (">=3 mm symmetric", 3.0, 3.0)):
        results[label] = {}
        for weight in WEIGHTS:
            pp = {n: patient_scores(visits, n, weight, min_d, fp_min_d) for n in names}
            results[label][weight] = bootstrap(pp, names, rng)

    # per-size-bin lesion Dice and per-patient F1
    bins = {}
    for n in names:
        bins[n] = []
        for lo, hi in BINS:
            rows_b = [(v["patient_id"], d) for v in visits
                      for t, d in zip(diameter(v["truth_mm3"]), v["versions"][n]["dice"]) if lo <= t < hi]
            dice = np.array([d for _, d in rows_b])
            by = {}
            for p, d in rows_b:
                by.setdefault(p, []).append(d)
            det = dice[dice > 0]
            bins[n].append({"diameter_mm": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}", "lesions": len(dice),
                            "patients": len(by), "lesion_dice_all": float(dice.mean()) if len(dice) else None,
                            "lesion_dice_all_patient_macro": float(np.mean([np.mean(x) for x in by.values()])) if by else None,
                            "detected": float((dice > 0).mean()) if len(dice) else None,
                            "lesion_dice_detected": float(det.mean()) if len(det) else None})
    f1 = {}
    for n in names:
        by = {}
        for v in visits:
            s = by.setdefault(v["patient_id"], [0, 0, 0, 0])
            dice = np.asarray(v["versions"][n]["dice"])
            s[0] += len(dice); s[1] += int((dice > 0).sum())
            s[2] += v["versions"][n]["n_pred"]; s[3] += v["versions"][n]["n_pred_hit"]
        vals = []
        for t, d, np_, h in by.values():
            rec = d / t if t else 0.0
            prec = h / np_ if np_ else 0.0
            vals.append((rec, prec, 2 * rec * prec / (rec + prec) if rec + prec else 0.0))
        vals = np.array(vals)
        f1[n] = {"recall": float(vals[:, 0].mean()), "precision": float(vals[:, 1].mean()), "f1": float(vals[:, 2].mean())}

    # validity check: unweighted pooled lesion Dice by the stratified_v1 volume bins must reproduce stratified_v1 (V2 final)
    check = {}
    strat = json.loads((RUNS / "stratified_v1" / "summary.json").read_text(encoding="utf-8"))
    if "V2" in names and not args.limit:
        ref = {r["truth_volume_mm3"]: r["lesion_dice_all"] for r in strat["results"]["v2_final_tta4_t095"]["lesion_bins"]}
        for lo, hi, key in ((0, 10, "0-10"), (10, 100, "10-100"), (100, 1000, "100-1000"), (1000, 10000, "1000-10000"),
                            (10000, float("inf"), ">=10000")):
            vals = [d for v in visits for t, d in zip(v["truth_mm3"], v["versions"]["V2"]["dice"]) if lo <= t < hi]
            check[key] = {"this": float(np.mean(vals)), "stratified_v1": ref[key],
                          "ok": bool(np.isclose(np.mean(vals), ref[key], atol=1e-9))}

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps({
        "definition": "reports/指标定义_直径加权病灶级Dice_2026-12-01.md", "versions": versions, "visits": len(visits),
        "validity_check_vs_stratified_v1_V2": check, "dw_ldice": results, "size_bins": bins, "patient_f1": f1},
        indent=2), encoding="utf-8")
    with (args.output / "lesions.csv").open("w", encoding="utf-8", newline="") as s:
        w = csv.writer(s)
        w.writerow(["patient_id", "exam_id", "lesion", "mm3", "diameter_mm", *[f"dice_{n}" for n in names]])
        for v in visits:
            for i, mm3 in enumerate(v["truth_mm3"]):
                w.writerow([v["patient_id"], v["exam_id"], i + 1, round(mm3, 2), round(float(diameter(mm3)), 2),
                            *[round(v["versions"][n]["dice"][i], 4) for n in names]])
    print("validity check:", json.dumps(check))
    for label, by_w in results.items():
        for weight, r in by_w.items():
            print(f"\n== {label} | weight {weight}")
            for k, x in r.items():
                if "-" in k:
                    print(f"   {k}: {x['difference']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]")
                else:
                    print(f"   {k}: {x['mean']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] patient median {x['median_patient']:.3f}")
    for n in names:
        print(f"\n{n} size bins:")
        for b in bins[n]:
            if not b["lesions"]:
                continue
            print(f"   {b['diameter_mm']:>6} mm n={b['lesions']:4d} pts={b['patients']:2d} dice_all {b['lesion_dice_all']:.3f} "
                  f"(patient-macro {b['lesion_dice_all_patient_macro']:.3f}) detected {b['detected']:.3f} "
                  f"dice_detected {b['lesion_dice_detected']:.3f}")
        print(f"   patient F1: {f1[n]}")


if __name__ == "__main__":
    main()
