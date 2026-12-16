import argparse
import csv
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from research.dataset import Dataset as BMETSDataset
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
        parser.error(f"Output already exists; choose a new path: {args.output}")

    with args.component_audit.open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        audit_rows = list(csv.DictReader(stream))

    # Only components that remain unmatched after the 0.5 mm³ filter
    unmatched_by_exam = {}
    for row in audit_rows:
        if row["unmatched_false_positive_after"].lower() == "true":
            unmatched_by_exam.setdefault(row["exam_id"], []).append(row)

    dataset = BMETSDataset(
        args.manifest,
        Path("protocol/v1/patients.csv"),
        args.cache / "raw",
        "validation",
    )

    fields = [
        "patient_id", "exam_id", "component_id", "component_volume_mm3",
        "mean_probability", "max_probability", "centroid_world_mm",
        "label0_voxels", "label1_voxels", "label2_voxels",
        "label3_voxels", "label4_voxels",
        "label0_percent", "label1_percent", "label2_percent",
        "label3_percent", "label4_percent", "category",
    ]

    output_rows = []
    for index, visit in enumerate(dataset.visits):
        exam_id = visit["exam_id"]
        candidates = unmatched_by_exam.get(exam_id, [])
        if not candidates:
            continue

        sample = dataset.load(index, "enhancing")
        reference = sample["reference"]
        raw_labels = np.asarray(sample["raw_labels"], dtype=np.uint8)

        visit_dir = args.predictions / "visits" / exam_id
        probability_path = visit_dir / "prob_enhancing.nii.gz"
        probability_image = nib.load(str(probability_path))
        probability = np.asarray(probability_image.dataobj, dtype=np.float32)

        if probability.shape != raw_labels.shape:
            raise ValueError(f"Shape mismatch for {exam_id}")
        if not np.allclose(
            probability_image.affine, reference.affine, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Geometry mismatch for {exam_id}")

        component_labels, records = components(
            probability > args.threshold, reference.affine
        )
        records_by_id = {int(r["candidate_id"]): r for r in records}

        for row in candidates:
            component_id = int(row["raw_prediction_component_id"])
            record = records_by_id.get(component_id)
            if record is None:
                raise ValueError(
                    f"Component {component_id} not found for {exam_id}"
                )
            if float(record["volume_mm3"]) < args.min_mm3:
                continue

            mask = component_labels == component_id
            counts = np.bincount(raw_labels[mask], minlength=5)[:5]
            total = int(counts.sum())
            percentages = [
                100.0 * int(count) / total if total else 0.0
                for count in counts
            ]

            if counts[3] > 0:
                category = "label3_overlap_but_unmatched_check_matching"
            elif counts[1] + counts[2] + counts[4] > 0:
                category = "overlaps_labels_1_2_4_review_as_hard_negative"
            else:
                category = "label0_only_unreviewed"

            output_rows.append({
                "patient_id": visit["patient_id"],
                "exam_id": exam_id,
                "component_id": component_id,
                "component_volume_mm3": record["volume_mm3"],
                "mean_probability": row["mean_probability"],
                "max_probability": row["max_probability"],
                "centroid_world_mm": row["centroid_world_mm"],
                **{f"label{i}_voxels": int(counts[i]) for i in range(5)},
                **{f"label{i}_percent": percentages[i] for i in range(5)},
                "category": category,
            })

    output_rows.sort(
        key=lambda row: float(row["component_volume_mm3"]), reverse=True
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved {len(output_rows)} remaining components to {args.output}")
    print("Categories:")
    for category, count in Counter(
        row["category"] for row in output_rows
    ).most_common():
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()