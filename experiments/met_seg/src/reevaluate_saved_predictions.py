"""Re-score saved Met-Seg validation masks under the revised evaluation reporting.

No retraining or re-inference: reads the native-T1c `seg.nii.gz` exports already on disk.
The shared team evaluator (research.evaluate.evaluate) is called unchanged so its numbers
can be checked against each run's team_validation_metrics.json. On top of it this adds:

* HD95 with a fixed penalty (373.13 mm, the BraTS-METS convention) when exactly one mask is empty,
  instead of dropping that scan from the mean;
* separate ET-positive / ET-negative scan reporting;
* global (pooled) lesion recall and recall by truth-lesion volume;
* fully missed positive scans;
* patient-level bootstrap 95% confidence intervals.

Usage:
    python reevaluate_saved_predictions.py [--workers 8] [--output DIR]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
TEAM = PROJECT / "BrainTumour-CNNViT-Segmentation"
sys.path[:0] = [str(ROOT / ".deps"), str(TEAM)]

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from research.evaluate import STRUCTURE, evaluate

RUNS = PROJECT / "outputs" / "met_seg"
VERSIONS = {
    "exploratory_e1": "epoch1_20261119T053922Z",
    "t2abl_with_e1": "t2_ablation_20261119T083230Z/with_t2/epoch_01",
    "t2abl_with_e3": "t2_ablation_20261119T083230Z/with_t2/epoch_03",
    "t2abl_without_e1": "t2_ablation_20261119T083230Z/without_t2/epoch_01",
    "t2abl_without_e3": "t2_ablation_20261119T083230Z/without_t2/epoch_03",
    "balanced_e1": "balanced_dice_bce_v1/epoch_01",
    "balanced_e3": "balanced_dice_bce_v1/epoch_03",
    "v2_e2": "v2_finetuned_070mm/epoch_02",
    "v2_e4": "v2_finetuned_070mm/epoch_04",
    "v2_e6": "v2_finetuned_070mm/epoch_06",
    # Frozen final configuration (TTA4, threshold 0.95). Masks come from export_final_v2.py, which
    # checks them against the selection sweep; there is no team_validation_metrics.json for it.
    "v2_e6_tta4_t095": "v2_finetuned_070mm/epoch_06_tta4_t095",
}
HD95_PENALTY_MM = 373.13
VOLUME_BINS = ((0, 10), (10, 100), (100, 1000), (1000, float("inf")))  # mm³
BOOTSTRAP = 2000
SEED = 42


def bin_name(low, high):
    return f"{low:g}-{high:g}mm3" if np.isfinite(high) else f">={low:g}mm3"


def crop_box(*masks, margin=2):
    union = np.zeros(masks[0].shape, bool)
    for mask in masks:
        union |= mask
    if not union.any():
        return None
    coords = np.argwhere(union)
    lo = np.maximum(coords.min(0) - margin, 0)
    hi = np.minimum(coords.max(0) + margin + 1, union.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def lesion_matches(prediction, truth):
    """Same one-to-one maximum-cardinality rule as research.evaluate, with per-lesion flags."""
    p, n_pred = ndimage.label(prediction, structure=STRUCTURE)
    t, n_truth = ndimage.label(truth, structure=STRUCTURE)
    matched = np.zeros(n_truth, bool)
    if n_truth and n_pred:
        both = truth & prediction
        overlap = np.zeros((n_truth, n_pred), bool)
        overlap[t[both] - 1, p[both] - 1] = True
        rows, cols = linear_sum_assignment(-overlap.astype(int))
        keep = overlap[rows, cols]
        matched[rows[keep]] = True
    sizes = np.bincount(t.ravel(), minlength=n_truth + 1)[1:]
    return matched, sizes, n_pred


def score_visit(row):
    reference = nib.load(row["reference"])
    affine = reference.affine
    voxel_mm3 = abs(np.linalg.det(affine[:3, :3]))
    truth = np.asanyarray(nib.load(row["truth"]).dataobj) == 3
    results = {}
    for name, folder in VERSIONS.items():
        path = RUNS / folder / "predictions" / row["exam_id"] / "seg.nii.gz"
        image = nib.load(path)
        if image.shape != reference.shape or not np.allclose(image.affine, affine, atol=1e-4):
            raise ValueError(f"{name} {row['exam_id']}: prediction grid differs from T1c")
        prediction = np.asanyarray(image.dataobj) > 0
        box = crop_box(truth, prediction)
        if box is None:
            p_c = t_c = np.zeros((1, 1, 1), bool)
        else:
            p_c, t_c = prediction[box], truth[box]
        # Translation does not change any metric, so cropping keeps the official values.
        official = evaluate(p_c, t_c, affine)
        matched, sizes, n_pred = lesion_matches(p_c, t_c)
        if int(matched.sum()) != official["matched_lesions"] or n_pred - int(matched.sum()) != official["false_positives"]:
            raise AssertionError(f"{name} {row['exam_id']}: lesion matching differs from team evaluator")
        hd95 = official["hd95_mm"]
        results[name] = {
            **{k: official[k] for k in ("dice", "hd95_mm", "lesion_sensitivity", "false_positives",
                                        "truth_lesions", "matched_lesions", "absolute_volume_error_mm3")},
            "hd95_penalized_mm": HD95_PENALTY_MM if hd95 is None else hd95,
            "lesions": [(float(s * voxel_mm3), bool(m)) for s, m in zip(sizes, matched)],
        }
    return {"patient_id": row["patient_id"], "exam_id": row["exam_id"],
            "et_positive": bool(truth.any()), "versions": results}


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def aggregate(visits, name):
    """Patient-macro and pooled statistics for one version over a list of visit records."""
    by_patient = {}
    for visit in visits:
        by_patient.setdefault(visit["patient_id"], []).append(visit)
    patient = {"dice": [], "dice_pos": [], "hd95": [], "hd95_pen": [], "sens": [], "fp": [], "ave": []}
    for rows in by_patient.values():
        v = [r["versions"][name] for r in rows]
        pos = [x for r, x in zip(rows, v) if r["et_positive"]]
        patient["dice"].append(np.mean([x["dice"] for x in v]))
        patient["dice_pos"].append(mean_or_none([x["dice"] for x in pos]))
        patient["hd95"].append(mean_or_none([x["hd95_mm"] for x in v]))
        patient["hd95_pen"].append(np.mean([x["hd95_penalized_mm"] for x in v]))
        patient["sens"].append(mean_or_none([x["lesion_sensitivity"] for x in v]))
        patient["fp"].append(np.mean([x["false_positives"] for x in v]))
        patient["ave"].append(np.mean([x["absolute_volume_error_mm3"] for x in v]))
    all_v = [r["versions"][name] for r in visits]
    pos_v = [r["versions"][name] for r in visits if r["et_positive"]]
    neg_v = [r["versions"][name] for r in visits if not r["et_positive"]]
    lesions = [lesion for x in all_v for lesion in x["lesions"]]
    out = {
        "patient_macro_dice": mean_or_none(patient["dice"]),
        "patient_macro_dice_pos_scans": mean_or_none(patient["dice_pos"]),
        "scan_mean_dice_pos": mean_or_none([x["dice"] for x in pos_v]),
        "patient_macro_hd95_defined_only_mm": mean_or_none(patient["hd95"]),
        "patient_macro_hd95_penalized_mm": mean_or_none(patient["hd95_pen"]),
        "hd95_undefined_scans": sum(x["hd95_mm"] is None for x in all_v),
        "patient_macro_lesion_sensitivity": mean_or_none(patient["sens"]),
        "global_lesion_recall": (sum(m for _, m in lesions) / len(lesions)) if lesions else None,
        "truth_lesions": len(lesions),
        "matched_lesions": int(sum(m for _, m in lesions)),
        "missed_positive_scans": sum(x["matched_lesions"] == 0 for x in pos_v),
        "patient_macro_fp_per_scan": mean_or_none(patient["fp"]),
        "fp_per_pos_scan": mean_or_none([x["false_positives"] for x in pos_v]),
        "fp_per_neg_scan": mean_or_none([x["false_positives"] for x in neg_v]),
        "neg_scans_zero_fp_rate": mean_or_none([x["false_positives"] == 0 for x in neg_v]),
        "patient_macro_abs_volume_error_mm3": mean_or_none(patient["ave"]),
    }
    for low, high in VOLUME_BINS:
        hits = [m for vol, m in lesions if low <= vol < high]
        out[f"recall_{bin_name(low, high)}"] = (sum(hits) / len(hits)) if hits else None
        out[f"n_{bin_name(low, high)}"] = len(hits)
    return out


CI_METRICS = ("patient_macro_dice_pos_scans", "patient_macro_hd95_penalized_mm",
              "global_lesion_recall", "patient_macro_fp_per_scan")


def bootstrap(visits, name, rng):
    by_patient = {}
    for visit in visits:
        by_patient.setdefault(visit["patient_id"], []).append(visit)
    patients = sorted(by_patient)
    draws = {metric: [] for metric in CI_METRICS}
    for _ in range(BOOTSTRAP):
        sample = []
        for i, pid in enumerate(rng.choice(len(patients), len(patients), replace=True)):
            # Relabel so a patient drawn twice counts as two patients in the macro mean.
            sample.extend({**v, "patient_id": f"{patients[pid]}#{i}"} for v in by_patient[patients[pid]])
        stats = aggregate(sample, name)
        for metric in CI_METRICS:
            draws[metric].append(stats[metric])
    return {metric: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            for metric, values in draws.items()}


def check_against_team(visits):
    """Every visit's official metrics must equal the saved team_validation_metrics.json."""
    for name, folder in VERSIONS.items():
        team_file = RUNS / folder / "team_validation_metrics.json"
        if not team_file.is_file():
            check = json.loads((RUNS / folder / "export_check.json").read_text(encoding="utf-8"))
            if check["partial"] or check["metric_mismatches"] or check["visits"] != len(visits):
                raise AssertionError(f"{name}: export check against the selection sweep did not pass")
            continue
        saved = json.loads(team_file.read_text(encoding="utf-8"))
        saved = {v["exam_id"]: v for v in saved["visits"]}
        if set(saved) != {v["exam_id"] for v in visits}:
            raise AssertionError(f"{name}: visit coverage differs from the team report")
        for visit in visits:
            ours, theirs = visit["versions"][name], saved[visit["exam_id"]]
            for key in ("dice", "hd95_mm", "lesion_sensitivity", "false_positives", "absolute_volume_error_mm3"):
                a, b = ours[key], theirs[key]
                if (a is None) != (b is None) or (a is not None and not np.isclose(a, b, rtol=1e-6, atol=1e-6)):
                    raise AssertionError(f"{name} {visit['exam_id']} {key}: {a} != {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=RUNS / "reevaluation_v1")
    parser.add_argument("--limit", type=int, help="Score only the first N visits (smoke test)")
    args = parser.parse_args()

    table = RUNS / VERSIONS["v2_e6"] / "evaluation_parts"
    rows = []
    for part in sorted(table.glob("part_*.csv")):
        with part.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if len(rows) != 159 or len({r["exam_id"] for r in rows}) != 159:
        raise ValueError("Expected the 159 frozen validation visits")
    rows = rows[: args.limit] if args.limit else rows

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        visits = []
        for done, visit in enumerate(pool.map(score_visit, rows, chunksize=1), 1):
            visits.append(visit)
            if done % 20 == 0 or done == len(rows):
                print(f"scored {done}/{len(rows)} visits", flush=True)
    visits.sort(key=lambda v: v["exam_id"])
    if not args.limit:
        check_against_team(visits)
        print("official metrics reproduce team_validation_metrics.json for all versions", flush=True)

    rng = np.random.default_rng(SEED)
    summary = {}
    for name in VERSIONS:
        summary[name] = {**aggregate(visits, name), "ci95": bootstrap(visits, name, rng)}
        print(name, "done", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    meta = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "visits": len(visits), "patients": len({v["patient_id"] for v in visits}),
        "et_negative_scans": sum(not v["et_positive"] for v in visits),
        "threshold": 0.5, "tta": False, "hd95_penalty_mm": HD95_PENALTY_MM,
        "bootstrap": {"resamples": BOOTSTRAP, "unit": "patient", "seed": SEED},
        "versions": VERSIONS, "partial": bool(args.limit),
    }
    (args.output / "summary.json").write_text(json.dumps({"meta": meta, "results": summary}, indent=2), encoding="utf-8")
    fields = ["version", *[k for k in next(iter(summary.values())) if k != "ci95"],
              *[f"{m}_ci_low" for m in CI_METRICS], *[f"{m}_ci_high" for m in CI_METRICS]]
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, stats in summary.items():
            row = {"version": name, **{k: v for k, v in stats.items() if k != "ci95"}}
            for metric, (low, high) in stats["ci95"].items():
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = low, high
            writer.writerow(row)
    with (args.output / "lesions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["version", "patient_id", "exam_id", "lesion_index", "volume_mm3", "matched"])
        for visit in visits:
            for name, result in visit["versions"].items():
                for index, (volume, matched) in enumerate(result["lesions"], 1):
                    writer.writerow([name, visit["patient_id"], visit["exam_id"], index, round(volume, 3), int(matched)])
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
