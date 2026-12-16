import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from research.dataset import Dataset
from research.evaluate import components


# Four representative cases from the component audit
SELECTED = [
    ("BMETS0238_01", 3),   # large component overlapping label 2
    ("BMETS0112_04", 7),   # large label-0-only component
    ("BMETS0112_01", 8),   # label-3 overlap but marked unmatched
    ("BMETS0243_01", 33),  # tiny component from a lost match
]

PROJECT = Path.cwd()
MANIFEST = PROJECT / "local_cache" / "visits.jsonl"
CACHE = PROJECT / "local_cache"
PREDICTIONS = (
    PROJECT / "outputs" / "swin_unetr_bmets"
    / "lesion_uniform_hardneg_label124_v1"
    / "validation_threshold020"
)
OUTPUT = (
    PROJECT / "outputs" / "swin_unetr_bmets"
    / "lesion_uniform_hardneg_label124_v1"
    / "validation_analysis_v1" / "audit_t020_c05"
    / "slicer_review_cases"
)
THRESHOLD = 0.20

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename or remove that review folder first."
    )

dataset = Dataset(
    MANIFEST,
    PROJECT / "protocol" / "v1" / "patients.csv",
    CACHE / "raw",
    "validation",
)
index_by_exam = {
    visit["exam_id"]: index
    for index, visit in enumerate(dataset.visits)
}

OUTPUT.mkdir(parents=True)

for exam_id, component_id in SELECTED:
    if exam_id not in index_by_exam:
        raise ValueError(f"{exam_id} is not in the validation partition")

    sample = dataset.load(index_by_exam[exam_id], "enhancing")
    t1c_image = sample["reference"]
    raw_labels = np.asarray(sample["raw_labels"], dtype=np.uint8)

    source_visit = PREDICTIONS / "visits" / exam_id
    probability_path = source_visit / "prob_enhancing.nii.gz"
    probability_image = nib.load(str(probability_path))
    probability = np.asarray(probability_image.dataobj, dtype=np.float32)

    if probability.shape != raw_labels.shape:
        raise ValueError(f"Shape mismatch in {exam_id}")
    if not np.allclose(probability_image.affine, t1c_image.affine, atol=1e-5):
        raise ValueError(f"Geometry mismatch in {exam_id}")

    # Use the same component-labeling function as the project evaluator.
    component_labels, records = components(
        probability > THRESHOLD, t1c_image.affine
    )
    record = next(
        (r for r in records if int(r["candidate_id"]) == component_id),
        None,
    )
    if record is None:
        raise ValueError(
            f"Component {component_id} not found in {exam_id} "
            f"at threshold {THRESHOLD}"
        )

    case_dir = OUTPUT / exam_id
    case_dir.mkdir()

    nib.save(t1c_image, str(case_dir / "t1c.nii.gz"))
    shutil.copy2(
        probability_path,
        case_dir / "prob_enhancing.nii.gz",
    )

    # Save each original label separately so Slicer can color them clearly.
    header = t1c_image.header.copy()
    header.set_data_dtype(np.uint8)

    for label_value in (1, 2, 3, 4):
        label_mask = (raw_labels == label_value).astype(np.uint8)
        label_image = nib.Nifti1Image(
            label_mask, t1c_image.affine, header.copy()
        )
        nib.save(
            label_image,
            str(case_dir / f"reference_label{label_value}.nii.gz"),
        )

    # Save the chosen predicted component as its own binary mask.
    component_mask = (component_labels == component_id).astype(np.uint8)
    component_image = nib.Nifti1Image(
        component_mask, t1c_image.affine, header.copy()
    )
    nib.save(component_image, str(case_dir / "selected_component.nii.gz"))

    metadata = {
        "exam_id": exam_id,
        "component_id": component_id,
        "threshold": THRESHOLD,
        "component_volume_mm3": float(record["volume_mm3"]),
        "centroid_world_mm": record["centroid_world_mm"],
        "mean_probability": float(probability[component_mask > 0].mean()),
        "max_probability": float(probability[component_mask > 0].max()),
    }
    (case_dir / "component_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Exported {exam_id}, component {component_id}")

print(f"Review files saved to: {OUTPUT}")