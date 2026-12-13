"""Validation-only joint sweep of Swin probabilities and component volumes.

The full 13 x 8 grid uses fast component-overlap metrics first. HD95 is then
computed with the shared evaluator for the selected candidate configurations,
so the expensive surface-distance calculation is not repeated for every grid
point. No prediction masks are written and the test partition is never loaded.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from research.dataset import Dataset as BMETSDataset
from research.evaluate import STRUCTURE, components, evaluate, patient_aggregates


DEFAULT_THRESHOLDS = [round(float(x), 2) for x in np.arange(0.20, 0.801, 0.05)]
DEFAULT_SIZES_MM3 = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 27.0]
METRICS = [
    "dice",
    "hd95_mm",
    "lesion_sensitivity",
    "false_positives",
    "absolute_volume_error_mm3",
]


def parse_grid(value, name, start_at_zero=False):
    try:
        values = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated numbers") from exc
    if not values or any(not np.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError(f"{name} must contain finite values")
    if values != sorted(set(values)):
        raise argparse.ArgumentTypeError(f"{name} must be unique and ascending")
    if start_at_zero and values[0] != 0:
        raise argparse.ArgumentTypeError(f"{name} must start with 0")
    return values


def macro_metrics(rows):
    patients = patient_aggregates(rows)
    result = {}
    for name in METRICS:
        values = [patient[name] for patient in patients if patient[name] is not None]
        result[name] = float(np.mean(values)) if values else None
        result[name + "_defined_patients"] = len(values)
    return result


def fast_visit_metrics(probability, truth, truth_labels, truth_count, affine, threshold, minimum_mm3):
    """Compute Dice, lesion matching, FP count and volume error for one pair."""
    prediction = probability > threshold
    pred_labels, pred_count = ndimage.label(prediction, structure=STRUCTURE)
    voxel_mm3 = abs(float(np.linalg.det(affine[:3, :3])))

    pred_voxels = np.bincount(pred_labels.ravel(), minlength=pred_count + 1)[1:]
    truth_voxels = int(truth.sum())
    component_volumes = pred_voxels * voxel_mm3

    if pred_count and truth_count:
        intersecting = prediction & truth
        pred_ids = pred_labels[intersecting].astype(np.int64, copy=False)
        truth_ids = truth_labels[intersecting].astype(np.int64, copy=False)
        stride = pred_count + 1
        encoded = truth_ids * stride + pred_ids
        overlap_counts = np.bincount(
            encoded, minlength=(truth_count + 1) * stride
        ).reshape((truth_count + 1, stride))[1:, 1:]
    else:
        overlap_counts = np.zeros((truth_count, pred_count), dtype=np.int64)

    rows = []
    for minimum in minimum_mm3:
        keep = component_volumes >= minimum
        kept_count = int(keep.sum())
        predicted_voxels = int(pred_voxels[keep].sum())
        intersection_voxels = int(overlap_counts[:, keep].sum()) if kept_count else 0
        if kept_count and truth_count:
            overlap = overlap_counts[:, keep] > 0
            match_rows, match_cols = linear_sum_assignment(-overlap.astype(np.int8))
            matched = int(overlap[match_rows, match_cols].sum())
        else:
            matched = 0

        denominator = predicted_voxels + truth_voxels
        dice = (2.0 * intersection_voxels / denominator) if denominator else 1.0
        sensitivity = matched / truth_count if truth_count else None
        signed_volume_error = (predicted_voxels - truth_voxels) * voxel_mm3
        rows.append({
            "dice": float(dice),
            "hd95_mm": None,
            "hd95_defined": False,
            "hd95_computed": False,
            "lesion_sensitivity": sensitivity,
            "false_positives": int(kept_count - matched),
            "truth_lesions": int(truth_count),
            "matched_lesions": int(matched),
            "signed_volume_error_mm3": float(signed_volume_error),
            "absolute_volume_error_mm3": float(abs(signed_volume_error)),
        })
    return rows


def candidate_keys(results, sensitivity_floor, fp_limit):
    """Select a small set of operating points for full HD95 evaluation."""
    selected = {}

    def add(label, candidates, key, reverse=False):
        if candidates:
            best = sorted(candidates, key=key, reverse=reverse)[0]
            selected[(best["threshold"], best["minimum_component_volume_mm3"])] = label

    eligible_sensitivity = [
        row for row in results
        if row["patient_macro"]["lesion_sensitivity"] is not None
        and row["patient_macro"]["lesion_sensitivity"] >= sensitivity_floor
    ]
    add(
        "highest_dice_at_sensitivity_floor",
        eligible_sensitivity,
        lambda row: (row["patient_macro"]["dice"], row["patient_macro"]["lesion_sensitivity"], -row["patient_macro"]["false_positives"]),
        reverse=True,
    )
    add(
        "lowest_fp_at_sensitivity_floor",
        eligible_sensitivity,
        lambda row: (row["patient_macro"]["false_positives"], -row["patient_macro"]["dice"]),
    )

    eligible_fp = [
        row for row in results
        if row["patient_macro"]["false_positives"] is not None
        and row["patient_macro"]["false_positives"] <= fp_limit
    ]
    add(
        "highest_sensitivity_under_fp_limit",
        eligible_fp,
        lambda row: (row["patient_macro"]["lesion_sensitivity"] or 0.0, row["patient_macro"]["dice"] or 0.0),
        reverse=True,
    )

    zero_fp = [row for row in results if row["zero_fp_visit_count"] == row["visit_count"]]
    add(
        "highest_sensitivity_with_zero_fp_all_visits",
        zero_fp,
        lambda row: (row["patient_macro"]["lesion_sensitivity"] or 0.0, row["patient_macro"]["dice"] or 0.0),
        reverse=True,
    )
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--thresholds", type=lambda x: parse_grid(x, "thresholds"),
        default=DEFAULT_THRESHOLDS,
    )
    parser.add_argument(
        "--minimum-mm3", type=lambda x: parse_grid(x, "minimum-mm3", True),
        default=DEFAULT_SIZES_MM3,
    )
    parser.add_argument("--fp-limit", type=float, default=29.34)
    parser.add_argument("--sensitivity-floor", type=float, default=0.45)
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if not args.predictions.is_dir():
        parser.error(f"Prediction directory not found: {args.predictions}")
    if args.output.exists():
        parser.error(f"Output already exists; choose a new path: {args.output}")
    if not 0 <= args.fp_limit or not 0 <= args.sensitivity_floor <= 1:
        parser.error("FP limit must be nonnegative and sensitivity floor must be in [0, 1]")
    if any(not 0 <= value <= 1 for value in args.thresholds):
        parser.error("Probability thresholds must be in [0, 1]")

    split_path = Path("protocol/v1/patients.csv")
    dataset = BMETSDataset(args.manifest, split_path, args.cache / "raw", "validation")
    if not dataset.visits:
        raise RuntimeError("The validation partition contains no visits")

    rows_by_config = {
        (threshold, minimum): []
        for threshold in args.thresholds
        for minimum in args.minimum_mm3
    }

    for index, visit in enumerate(dataset.visits):
        sample = dataset.load(index, "enhancing")
        exam_id = visit["exam_id"]
        reference = sample["reference"]
        truth = np.asarray(sample["target"], dtype=bool)
        probability_path = args.predictions / "visits" / exam_id / "prob_enhancing.nii.gz"
        original_seg_path = args.predictions / "visits" / exam_id / "seg.nii.gz"
        if not probability_path.is_file() or not original_seg_path.is_file():
            raise FileNotFoundError(f"Missing saved prediction files for {exam_id}")

        probability_img = nib.load(str(probability_path))
        probability = np.asarray(probability_img.dataobj, dtype=np.float32)
        original_seg_img = nib.load(str(original_seg_path))
        original_seg = np.asarray(original_seg_img.dataobj) > 0.5
        if probability.shape != truth.shape or original_seg.shape != truth.shape:
            raise ValueError(f"Image shape mismatch for {exam_id}")
        if not np.allclose(probability_img.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Probability map is not in T1c geometry: {exam_id}")
        if not np.allclose(original_seg_img.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Prediction is not in T1c geometry: {exam_id}")
        if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
            raise ValueError(f"Invalid probability values for {exam_id}")
        if not np.array_equal(probability > 0.5, original_seg):
            raise ValueError(f"Saved seg does not match probability > 0.5 for {exam_id}")

        truth_labels, truth_count = ndimage.label(truth, structure=STRUCTURE)
        metrics_by_threshold = {}
        for threshold in args.thresholds:
            metrics_by_threshold[threshold] = fast_visit_metrics(
                probability, truth, truth_labels, truth_count, reference.affine,
                threshold, args.minimum_mm3,
            )
        for threshold in args.thresholds:
            for minimum, metrics in zip(args.minimum_mm3, metrics_by_threshold[threshold]):
                rows_by_config[(threshold, minimum)].append({
                    "patient_id": visit["patient_id"],
                    "exam_id": exam_id,
                    **metrics,
                })

        print(f"processed {index + 1}/{len(dataset.visits)} {exam_id}", flush=True)
        del sample, probability_img, probability, original_seg_img, original_seg, truth

    results = []
    for (threshold, minimum), visits in rows_by_config.items():
        patients = patient_aggregates(visits)
        macro = macro_metrics(visits)
        results.append({
            "threshold": threshold,
            "minimum_component_volume_mm3": minimum,
            "component_rule": "26-connected; components smaller than cutoff removed",
            "patient_macro": macro,
            "visit_count": len(visits),
            "zero_fp_visit_count": sum(row["false_positives"] == 0 for row in visits),
            "max_fp_components_in_one_visit": max(row["false_positives"] for row in visits),
            "patients": patients,
            "visits": visits,
        })

    selected = candidate_keys(results, args.sensitivity_floor, args.fp_limit)
    candidate_full = []
    for (threshold, minimum), label in selected.items():
        rows = rows_by_config[(threshold, minimum)]
        full_visits = []
        for index, visit in enumerate(dataset.visits):
            sample = dataset.load(index, "enhancing")
            exam_id = visit["exam_id"]
            reference = sample["reference"]
            probability_path = args.predictions / "visits" / exam_id / "prob_enhancing.nii.gz"
            probability = np.asarray(nib.load(str(probability_path)).dataobj, dtype=np.float32)
            prediction = probability > threshold
            labels, records = components(prediction, reference.affine)
            keep_ids = [record["candidate_id"] for record in records if record["volume_mm3"] >= minimum]
            filtered = np.isin(labels, keep_ids)
            full_visits.append({
                "patient_id": visit["patient_id"],
                "exam_id": exam_id,
                **evaluate(filtered, np.asarray(sample["target"], dtype=bool), reference.affine),
            })
            print(f"HD95 {threshold:.2f}/{minimum:g} mm3: {index + 1}/{len(dataset.visits)} {exam_id}", flush=True)
        candidate_full.append({
            "selection_reason": label,
            "threshold": threshold,
            "minimum_component_volume_mm3": minimum,
            "patient_macro": macro_metrics(full_visits),
            "zero_fp_visit_count": sum(row["false_positives"] == 0 for row in full_visits),
            "visits": full_visits,
        })

    report = {
        "partition": "validation",
        "visit_count": len(dataset.visits),
        "patient_count": len({visit["patient_id"] for visit in dataset.visits}),
        "thresholds": args.thresholds,
        "minimum_component_volumes_mm3": args.minimum_mm3,
        "probability_rule": "probability > threshold",
        "component_rule": "26-connected; components smaller than cutoff removed",
        "false_positive_limit_for_candidate_selection": args.fp_limit,
        "sensitivity_floor_for_candidate_selection": args.sensitivity_floor,
        "hd95_note": "HD95 is fully evaluated only for candidate configurations listed in hd95_candidate_results; it is not computed for other grid points.",
        "grid_results": results,
        "hd95_candidate_results": candidate_full,
        "candidate_selection": {
            "criteria": [
                "highest Dice among configurations at or above the sensitivity floor",
                "lowest false positives among configurations at or above the sensitivity floor",
                "highest sensitivity among configurations under the patient-macro FP limit",
                "highest sensitivity among configurations with zero false positives on every validation visit",
            ],
            "zero_fp_configuration_found": any(
                result["zero_fp_visit_count"] == result["visit_count"] for result in results
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "grid_points": len(results),
        "visits": len(dataset.visits),
        "hd95_candidates": len(candidate_full),
        "zero_fp_configuration_found": report["candidate_selection"]["zero_fp_configuration_found"],
    }, indent=2))


if __name__ == "__main__":
    main()
