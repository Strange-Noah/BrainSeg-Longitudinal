import argparse
import csv
from pathlib import Path

import numpy as np

from research.dataset import Dataset
from research.evaluate import components


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--component-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--min-mm3", type=float, default=0.5)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    with args.component_audit.open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        audit_rows = list(csv.DictReader(stream))

    # Components called unmatched after the 0.5 mm³ filter.
    unmatched_by_exam = {}
    matched_component_by_truth = {}

    for row in audit_rows:
        exam_id = row["exam_id"]
        component_id = int(row["raw_prediction_component_id"])

        if row["unmatched_false_positive_after"].lower() == "true":
            unmatched_by_exam.setdefault(exam_id, set()).add(component_id)

        truth_id = row["matched_truth_lesion_after"].strip()
        if truth_id:
            matched_component_by_truth[(exam_id, int(truth_id))] = component_id

    dataset = Dataset(
        args.manifest,
        Path("protocol/v1/patients.csv"),
        args.cache / "raw",
        "validation",
    )

    output_rows = []
    components_with_label3_overlap = set()
    components_overlapping_already_matched_lesion = set()

    for index, visit in enumerate(dataset.visits):
        exam_id = visit["exam_id"]
        candidate_ids = unmatched_by_exam.get(exam_id, set())
        if not candidate_ids:
            continue

        sample = dataset.load(index, "enhancing")
        truth = np.asarray(sample["target"], dtype=bool)
        reference = sample["reference"]

        visit_dir = args.predictions / "visits" / exam_id
        import nibabel as nib

        probability_image = nib.load(
            str(visit_dir / "prob_enhancing.nii.gz")
        )
        probability = np.asarray(
            probability_image.dataobj, dtype=np.float32
        )

        if probability.shape != truth.shape:
            raise ValueError(f"Shape mismatch for {exam_id}")
        if not np.allclose(
            probability_image.affine, reference.affine, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Geometry mismatch for {exam_id}")

        # These are the same 26-connected labels and IDs used by the evaluator.
        prediction_labels, prediction_records = components(
            probability > args.threshold, reference.affine
        )
        truth_labels, truth_records = components(truth, reference.affine)

        prediction_by_id = {
            int(record["candidate_id"]): record
            for record in prediction_records
        }
        truth_by_id = {
            int(record["candidate_id"]): record
            for record in truth_records
        }

        for prediction_id in sorted(candidate_ids):
            prediction_record = prediction_by_id.get(prediction_id)
            if prediction_record is None:
                continue
            if float(prediction_record["volume_mm3"]) < args.min_mm3:
                continue

            prediction_mask = prediction_labels == prediction_id
            prediction_voxels = int(prediction_mask.sum())

            # Count the voxels of each reference lesion inside this prediction.
            overlapping_ids, overlap_counts = np.unique(
                truth_labels[prediction_mask],
                return_counts=True,
            )

            for truth_id, overlap_voxels in zip(
                overlapping_ids, overlap_counts
            ):
                truth_id = int(truth_id)
                overlap_voxels = int(overlap_voxels)
                if truth_id == 0 or overlap_voxels == 0:
                    continue

                components_with_label3_overlap.add((exam_id, prediction_id))

                truth_record = truth_by_id[truth_id]
                truth_voxels = int(np.count_nonzero(truth_labels == truth_id))
                already_matched_prediction = matched_component_by_truth.get(
                    (exam_id, truth_id)
                )

                duplicate = (
                    already_matched_prediction is not None
                    and already_matched_prediction != prediction_id
                )
                if duplicate:
                    components_overlapping_already_matched_lesion.add(
                        (exam_id, prediction_id)
                    )

                pred_center = np.asarray(
                    prediction_record["centroid_world_mm"], dtype=float
                )
                truth_center = np.asarray(
                    truth_record["centroid_world_mm"], dtype=float
                )

                output_rows.append({
                    "patient_id": visit["patient_id"],
                    "exam_id": exam_id,
                    "prediction_component_id": prediction_id,
                    "prediction_volume_mm3": prediction_record["volume_mm3"],
                    "truth_lesion_id": truth_id,
                    "truth_volume_mm3": truth_record["volume_mm3"],
                    "overlap_voxels": overlap_voxels,
                    "prediction_overlap_percent":
                        100.0 * overlap_voxels / prediction_voxels,
                    "truth_overlap_percent":
                        100.0 * overlap_voxels / truth_voxels,
                    "matched_prediction_component_id":
                        already_matched_prediction or "",
                    "overlaps_lesion_matched_by_other_component": duplicate,
                    "centroid_distance_mm":
                        float(np.linalg.norm(pred_center - truth_center)),
                })

        print(f"Checked {exam_id}", flush=True)

    fields = [
        "patient_id", "exam_id", "prediction_component_id",
        "prediction_volume_mm3", "truth_lesion_id", "truth_volume_mm3",
        "overlap_voxels", "prediction_overlap_percent",
        "truth_overlap_percent", "matched_prediction_component_id",
        "overlaps_lesion_matched_by_other_component",
        "centroid_distance_mm",
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Unmatched components overlapping label 3: "
          f"{len(components_with_label3_overlap)}")
    print(f"Those overlapping a lesion matched by another component: "
          f"{len(components_overlapping_already_matched_lesion)}")
    print(f"Saved lesion-overlap pairs to: {args.output}")


if __name__ == "__main__":
    main()