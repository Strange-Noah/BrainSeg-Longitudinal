"""Evaluate saved enhancing probabilities over a validation threshold grid."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from research.dataset import Dataset as BMETSDataset
from research.evaluate import evaluate, patient_aggregates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fp-limit",
        type=float,
        default=47.0,
        help="Maximum patient-macro false-positive components per visit",
    )
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if not args.predictions.is_dir():
        parser.error(f"Prediction directory not found: {args.predictions}")
    if args.fp_limit < 0:
        parser.error("--fp-limit must be nonnegative")

    split_path = Path("protocol/v1/patients.csv")
    dataset = BMETSDataset(
        args.manifest, split_path, args.cache / "raw", "validation"
    )
    if not dataset.visits:
        raise RuntimeError("The validation partition contains no visits")

    thresholds = [round(float(value), 2) for value in np.arange(0.20, 0.801, 0.05)]
    rows_by_threshold = {threshold: [] for threshold in thresholds}

    for index, visit in enumerate(dataset.visits):
        sample = dataset.load(index, "enhancing")
        exam_id = visit["exam_id"]
        probability_path = (
            args.predictions
            / "visits"
            / exam_id
            / "prob_enhancing.nii.gz"
        )
        if not probability_path.is_file():
            raise FileNotFoundError(f"Missing probability map: {probability_path}")

        probability_image = nib.load(str(probability_path))
        probability = np.asarray(probability_image.dataobj, dtype=np.float32)
        reference = sample["reference"]
        truth = np.asarray(sample["target"], dtype=np.uint8)

        if probability.shape != truth.shape:
            raise ValueError(f"Shape mismatch for {exam_id}")
        if not np.allclose(probability_image.affine, reference.affine, atol=1e-5):
            raise ValueError(f"Affine mismatch for {exam_id}")
        if (
            not np.isfinite(probability).all()
            or probability.min() < 0.0
            or probability.max() > 1.0
        ):
            raise ValueError(f"Invalid probability values for {exam_id}")

        for threshold in thresholds:
            prediction = probability > threshold
            metrics = evaluate(prediction, truth, reference.affine)
            rows_by_threshold[threshold].append({
                "patient_id": visit["patient_id"],
                "exam_id": exam_id,
                **metrics,
            })

        print(
            f"loaded {index + 1}/{len(dataset.visits)} {exam_id}", flush=True
        )
        del sample, probability_image, probability, truth

    metric_names = [
        "dice",
        "hd95_mm",
        "lesion_sensitivity",
        "false_positives",
        "absolute_volume_error_mm3",
    ]
    results = []
    for threshold in thresholds:
        patients = patient_aggregates(rows_by_threshold[threshold])
        macro = {}
        for name in metric_names:
            values = [
                patient[name]
                for patient in patients
                if patient[name] is not None
            ]
            macro[name] = float(np.mean(values)) if values else None
            macro[name + "_defined_patients"] = len(values)
        results.append({
            "threshold": threshold,
            "patient_macro": macro,
            "patients": patients,
            "visits": rows_by_threshold[threshold],
        })

    eligible = [
        result
        for result in results
        if result["patient_macro"]["false_positives"] is not None
        and result["patient_macro"]["false_positives"] <= args.fp_limit
    ]
    recommendation = None
    if eligible:
        best = max(
            eligible,
            key=lambda result: (
                result["patient_macro"]["lesion_sensitivity"] or 0.0,
                result["patient_macro"]["dice"] or 0.0,
            ),
        )
        recommendation = best["threshold"]

    report = {
        "partition": "validation",
        "visit_count": len(dataset.visits),
        "false_positive_limit": args.fp_limit,
        "recommended_threshold_under_limit": recommendation,
        "selection_rule": (
            "Among thresholds at or below the false-positive limit, maximize "
            "patient-macro lesion sensitivity; break ties using patient-macro Dice."
        ),
        "thresholds": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "false_positive_limit": args.fp_limit,
        "recommended_threshold_under_limit": recommendation,
    }, indent=2))


if __name__ == "__main__":
    main()
