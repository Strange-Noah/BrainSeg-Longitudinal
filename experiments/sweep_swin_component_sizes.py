"""Validation sweep of minimum connected-component volumes for saved Swin predictions."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from research.dataset import Dataset as BMETSDataset
from research.evaluate import components, evaluate, patient_aggregates


def parse_sizes(value):
    try:
        sizes = [float(x.strip()) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Give comma-separated component sizes in mm3"
        ) from exc

    if not sizes or sizes[0] != 0 or any(x < 0 for x in sizes):
        raise argparse.ArgumentTypeError(
            "Start with 0 for the unfiltered control, followed by nonnegative sizes"
        )
    if sizes != sorted(set(sizes)):
        raise argparse.ArgumentTypeError("Sizes must be unique and ascending")
    return sizes


def macro_metrics(rows):
    patients = patient_aggregates(rows)
    names = [
        "dice",
        "hd95_mm",
        "lesion_sensitivity",
        "false_positives",
        "absolute_volume_error_mm3",
    ]
    result = {}
    for name in names:
        values = [p[name] for p in patients if p[name] is not None]
        result[name] = float(np.mean(values)) if values else None
        result[name + "_defined_patients"] = len(values)
    return result, patients


def folder_name(size):
    label = f"{size:g}".replace(".", "p")
    return f"min_{label}mm3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Existing validation output containing visits/<exam_id>/",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--minimum-mm3",
        type=parse_sizes,
        default=parse_sizes("0,0.25,0.5,1,2,5,10,27"),
        help="Minimum component volumes; 0 is the unfiltered control",
    )
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if not args.predictions.is_dir():
        parser.error(f"Prediction directory not found: {args.predictions}")
    if args.output.exists():
        parser.error(f"Output already exists; choose a new path: {args.output}")

    split_path = Path("protocol/v1/patients.csv")
    dataset = BMETSDataset(
        args.manifest, split_path, args.cache / "raw", "validation"
    )
    if not dataset.visits:
        raise RuntimeError("No validation visits were found")

    args.output.mkdir(parents=True)
    rows_by_size = {size: [] for size in args.minimum_mm3}

    for index, visit in enumerate(dataset.visits):
        sample = dataset.load(index, "enhancing")
        exam_id = visit["exam_id"]
        reference = sample["reference"]
        truth = np.asarray(sample["target"], dtype=np.uint8)

        visit_dir = args.predictions / "visits" / exam_id
        probability_path = visit_dir / "prob_enhancing.nii.gz"
        original_seg_path = visit_dir / "seg.nii.gz"

        if not probability_path.is_file() or not original_seg_path.is_file():
            raise FileNotFoundError(
                f"Expected both seg.nii.gz and prob_enhancing.nii.gz under {visit_dir}"
            )

        probability_img = nib.load(str(probability_path))
        probability = np.asarray(probability_img.dataobj, dtype=np.float32)
        original_seg_img = nib.load(str(original_seg_path))
        original_seg = np.asarray(original_seg_img.dataobj) > 0.5

        if probability.shape != truth.shape or original_seg.shape != truth.shape:
            raise ValueError(f"Image shape mismatch for {exam_id}")
        if not np.allclose(
            probability_img.affine, reference.affine, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Probability map is not in T1c geometry: {exam_id}")
        if not np.allclose(
            original_seg_img.affine, reference.affine, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Prediction is not in T1c geometry: {exam_id}")
        if not np.isfinite(probability).all():
            raise ValueError(f"Probability map contains invalid values: {exam_id}")

        # The project’s original binary rule is enhancing probability > 0.5.
        baseline_prediction = probability > 0.5
        if not np.array_equal(baseline_prediction, original_seg):
            raise ValueError(
                f"Saved seg does not match probability > 0.5 for {exam_id}; "
                "stop and check the prediction files before filtering."
            )

        # Uses the same 26-connected definition as the shared evaluator.
        labels, records = components(baseline_prediction, reference.affine)

        for minimum_mm3 in args.minimum_mm3:
            keep_ids = [
                record["candidate_id"]
                for record in records
                if record["volume_mm3"] >= minimum_mm3
            ]
            filtered = np.isin(labels, keep_ids).astype(np.uint8)
            metrics = evaluate(filtered, truth, reference.affine)

            rows_by_size[minimum_mm3].append({
                "patient_id": visit["patient_id"],
                "exam_id": exam_id,
                **metrics,
            })

            variant_dir = args.output / folder_name(minimum_mm3)
            case_output = variant_dir / "visits" / exam_id
            case_output.mkdir(parents=True, exist_ok=True)

            header = reference.header.copy()
            header.set_data_dtype(np.uint8)
            nib.save(
                nib.Nifti1Image(filtered, reference.affine, header),
                case_output / "seg.nii.gz",
            )

        print(
            f"processed {index + 1}/{len(dataset.visits)} {exam_id}",
            flush=True,
        )

    variants = []
    for minimum_mm3, rows in rows_by_size.items():
        macro, patients = macro_metrics(rows)
        name = folder_name(minimum_mm3)
        report = {
            "partition": "validation",
            "minimum_component_volume_mm3": minimum_mm3,
            "component_rule": "26-connected; components smaller than cutoff removed",
            "visit_count": len(rows),
            "patient_count": len(patients),
            "patient_macro": macro,
            "patients": patients,
            "visits": rows,
        }
        variant_dir = args.output / name
        (variant_dir / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        variants.append({
            "minimum_component_volume_mm3": minimum_mm3,
            "folder": name,
            "patient_macro": macro,
        })

    summary = {
        "partition": "validation",
        "probability_threshold": 0.5,
        "component_rule": "26-connected",
        "variants": variants,
    }
    (args.output / "component_size_sweep.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()