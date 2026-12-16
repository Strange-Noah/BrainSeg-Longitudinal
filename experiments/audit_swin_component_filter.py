"""Audit lesions/components changed by a probability + minimum-volume filter."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment

from research.dataset import Dataset as BMETSDataset
from research.evaluate import components, evaluate, patient_aggregates


def match_components(prediction, truth, affine):
    pred_labels, pred_records = components(prediction, affine)
    truth_labels, truth_records = components(truth, affine)
    mapping = {}
    if not truth_records or not pred_records:
        return pred_labels, pred_records, truth_labels, truth_records, mapping

    overlap = np.zeros((len(truth_records), len(pred_records)), dtype=np.int64)
    mask = (truth_labels > 0) & (pred_labels > 0)
    if mask.any():
        pairs, counts = np.unique(
            np.stack((truth_labels[mask], pred_labels[mask]), axis=1),
            axis=0,
            return_counts=True,
        )
        for (truth_id, pred_id), count in zip(pairs, counts):
            overlap[int(truth_id) - 1, int(pred_id) - 1] = int(count)

    rows, cols = linear_sum_assignment(-(overlap > 0).astype(np.int8))
    for row, col in zip(rows, cols):
        if overlap[row, col] > 0:
            mapping[int(row + 1)] = int(col + 1)
    return pred_labels, pred_records, truth_labels, truth_records, mapping


def stats_by_component(labels, probability, records):
    flat_labels = labels.ravel()
    flat_prob = probability.ravel()
    count = len(records)
    counts = np.bincount(flat_labels, minlength=count + 1)
    sums = np.bincount(flat_labels, weights=flat_prob, minlength=count + 1)
    maxima = np.zeros(count + 1, dtype=np.float64)
    np.maximum.at(maxima, flat_labels, flat_prob)
    return {
        int(r["candidate_id"]): {
            "mean_probability": float(sums[int(r["candidate_id"])] / counts[int(r["candidate_id"])]),
            "max_probability": float(maxima[int(r["candidate_id"])]),
            "volume_mm3": float(r["volume_mm3"]),
            "centroid_world_mm": r["centroid_world_mm"],
        }
        for r in records
    }


def macro(rows):
    patients = patient_aggregates(rows)
    keys = ("dice", "hd95_mm", "lesion_sensitivity", "false_positives",
            "absolute_volume_error_mm3")
    out = {}
    for key in keys:
        values = [p[key] for p in patients if p[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return out


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Partition prediction directory containing visits/<exam_id>/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"),
                        default="validation",
                        help="Frozen partition to evaluate; use test only after model/threshold selection")
    parser.add_argument("--probability-threshold", type=float, default=0.5)
    parser.add_argument("--min-component-mm3", type=float, default=0.25)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output already exists; choose a new folder: {args.output}")
    if not args.manifest.is_file() or not args.predictions.is_dir():
        parser.error("Manifest or prediction directory does not exist")
    if not 0 <= args.probability_threshold <= 1 or args.min_component_mm3 < 0:
        parser.error("Threshold must be 0–1 and minimum volume must be nonnegative")

    dataset = BMETSDataset(
        args.manifest, Path("protocol/v1/patients.csv"),
        args.cache / "raw", args.partition,
    )
    if not dataset.visits:
        raise RuntimeError(f"No {args.partition} visits found")

    args.output.mkdir(parents=True)
    lesion_rows, component_rows = [], []
    raw_visit_rows, filtered_visit_rows = [], []
    total_truth = total_matched_raw = total_matched_filtered = 0
    total_components_raw = total_components_kept = 0
    lost_bins = {"<27": 0, "27-200": 0, ">=200": 0}

    for index, visit in enumerate(dataset.visits, 1):
        exam_id = visit["exam_id"]
        sample = dataset.load(index - 1, "enhancing")
        reference = sample["reference"]
        truth = np.asarray(sample["target"], dtype=bool)
        visit_dir = args.predictions / "visits" / exam_id
        probability_path = visit_dir / "prob_enhancing.nii.gz"
        segmentation_path = visit_dir / "seg.nii.gz"
        if not probability_path.is_file() or not segmentation_path.is_file():
            raise FileNotFoundError(f"Missing probability or segmentation for {exam_id}")

        probability_image = nib.load(str(probability_path))
        probability = np.asarray(probability_image.dataobj, dtype=np.float32)
        saved_image = nib.load(str(segmentation_path))
        saved_mask = np.asarray(saved_image.dataobj) > 0.5
        if probability.shape != truth.shape or saved_mask.shape != truth.shape:
            raise ValueError(f"Shape mismatch for {exam_id}")
        if not np.allclose(probability_image.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Probability geometry mismatch for {exam_id}")
        if not np.allclose(saved_image.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Prediction geometry mismatch for {exam_id}")

        raw_mask = probability > args.probability_threshold
        if not np.array_equal(raw_mask, saved_mask):
            raise ValueError(
                f"Saved seg does not equal probability > threshold for {exam_id}; "
                "check the source run before auditing."
            )

        raw_labels, raw_records, truth_labels, truth_records, raw_matches = (
            match_components(raw_mask, truth, reference.affine)
        )
        raw_stats = stats_by_component(raw_labels, probability, raw_records)
        keep_ids = [
            int(r["candidate_id"]) for r in raw_records
            if float(r["volume_mm3"]) >= args.min_component_mm3
        ]
        filtered_mask = np.isin(raw_labels, keep_ids)
        filtered_labels, filtered_records, _, _, filtered_matches = (
            match_components(filtered_mask, truth, reference.affine)
        )
        filtered_stats = stats_by_component(filtered_labels, probability, filtered_records)

        raw_metrics = evaluate(raw_mask, truth, reference.affine)
        filtered_metrics = evaluate(filtered_mask, truth, reference.affine)
        raw_visit_rows.append({"patient_id": visit["patient_id"], "exam_id": exam_id, **raw_metrics})
        filtered_visit_rows.append({"patient_id": visit["patient_id"], "exam_id": exam_id, **filtered_metrics})

        filtered_to_raw = {}
        for raw_id in keep_ids:
            mask_for_raw = raw_labels == raw_id
            ids, counts = np.unique(filtered_labels[mask_for_raw], return_counts=True)
            candidates = [(int(i), int(c)) for i, c in zip(ids, counts) if i > 0]
            if candidates:
                filtered_to_raw[max(candidates, key=lambda x: x[1])[0]] = raw_id
        raw_to_filtered = {raw_id: filt_id for filt_id, raw_id in filtered_to_raw.items()}
        raw_pred_to_truth = {pred_id: truth_id for truth_id, pred_id in raw_matches.items()}
        filtered_pred_to_truth = {pred_id: truth_id for truth_id, pred_id in filtered_matches.items()}

        total_truth += len(truth_records)
        total_matched_raw += len(raw_matches)
        total_matched_filtered += len(filtered_matches)
        total_components_raw += len(raw_records)
        total_components_kept += len(filtered_records)

        for record in truth_records:
            truth_id = int(record["candidate_id"])
            raw_pred_id = raw_matches.get(truth_id)
            filtered_pred_id = filtered_matches.get(truth_id)
            raw_pred = raw_stats.get(raw_pred_id) if raw_pred_id else None
            filtered_pred = filtered_stats.get(filtered_pred_id) if filtered_pred_id else None
            if raw_pred_id and not filtered_pred_id:
                vol = float(record["volume_mm3"])
                bin_name = "<27" if vol < 27 else ("27-200" if vol < 200 else ">=200")
                lost_bins[bin_name] += 1
                status = "matched_before_lost_after_filter"
            elif filtered_pred_id:
                status = "matched_after_filter"
            else:
                status = "unmatched_before_and_after"
            lesion_rows.append({
                "patient_id": visit["patient_id"], "exam_id": exam_id,
                "truth_lesion_id": truth_id, "truth_volume_mm3": record["volume_mm3"],
                "truth_centroid_world_mm": json.dumps(record["centroid_world_mm"]),
                "status": status,
                "raw_prediction_component_id": raw_pred_id or "",
                "raw_prediction_volume_mm3": raw_pred["volume_mm3"] if raw_pred else "",
                "raw_prediction_mean_probability": raw_pred["mean_probability"] if raw_pred else "",
                "raw_prediction_max_probability": raw_pred["max_probability"] if raw_pred else "",
                "filtered_prediction_component_id": filtered_pred_id or "",
                "filtered_prediction_volume_mm3": filtered_pred["volume_mm3"] if filtered_pred else "",
            })

        for raw_record in raw_records:
            raw_id = int(raw_record["candidate_id"])
            raw_stat = raw_stats[raw_id]
            filtered_id = raw_to_filtered.get(raw_id)
            truth_id_before = raw_pred_to_truth.get(raw_id)
            truth_id_after = filtered_pred_to_truth.get(filtered_id) if filtered_id else None
            component_rows.append({
                "patient_id": visit["patient_id"], "exam_id": exam_id,
                "raw_prediction_component_id": raw_id,
                "component_volume_mm3": raw_stat["volume_mm3"],
                "mean_probability": raw_stat["mean_probability"],
                "max_probability": raw_stat["max_probability"],
                "centroid_world_mm": json.dumps(raw_stat["centroid_world_mm"]),
                "action": "retained" if filtered_id else "removed_by_volume_cutoff",
                "matched_truth_lesion_before": truth_id_before or "",
                "matched_truth_lesion_after": truth_id_after or "",
                "unmatched_false_positive_before": not bool(truth_id_before),
                "unmatched_false_positive_after": bool(filtered_id and not truth_id_after),
            })

        print(f"audited {index}/{len(dataset.visits)} {exam_id}", flush=True)

    lesion_fields = [
        "patient_id", "exam_id", "truth_lesion_id", "truth_volume_mm3",
        "truth_centroid_world_mm", "status", "raw_prediction_component_id",
        "raw_prediction_volume_mm3", "raw_prediction_mean_probability",
        "raw_prediction_max_probability", "filtered_prediction_component_id",
        "filtered_prediction_volume_mm3",
    ]
    component_fields = [
        "patient_id", "exam_id", "raw_prediction_component_id", "component_volume_mm3",
        "mean_probability", "max_probability", "centroid_world_mm", "action",
        "matched_truth_lesion_before", "matched_truth_lesion_after",
        "unmatched_false_positive_before", "unmatched_false_positive_after",
    ]
    save_csv(args.output / "lesion_match_audit.csv", lesion_rows, lesion_fields)
    save_csv(args.output / "prediction_component_audit.csv", component_rows, component_fields)

    report = {
        "partition": args.partition,
        "visit_count": len(dataset.visits),
        "patient_count": len({v["patient_id"] for v in dataset.visits}),
        "probability_threshold": args.probability_threshold,
        "minimum_component_volume_mm3": args.min_component_mm3,
        "component_rule": "26-connected; same matching rule as shared evaluator",
        "raw_patient_macro": macro(raw_visit_rows),
        "filtered_patient_macro": macro(filtered_visit_rows),
        "truth_lesions": total_truth,
        "matched_truth_lesions_before": total_matched_raw,
        "matched_truth_lesions_after": total_matched_filtered,
        "lesions_matched_before_but_not_after_by_size": lost_bins,
        "predicted_components_before": total_components_raw,
        "predicted_components_retained": total_components_kept,
        "predicted_components_removed": total_components_raw - total_components_kept,
        "outputs": ["lesion_match_audit.csv", "prediction_component_audit.csv"],
    }
    (args.output / "audit_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
