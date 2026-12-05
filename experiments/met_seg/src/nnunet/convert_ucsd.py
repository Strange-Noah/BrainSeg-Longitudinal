"""nnU-Net v2 baseline data for UCSD-BMETS Protocol v1, enhancing-lesion task (2026-12-04).

Same cohort, split and target as Met-Seg, so the comparison is like for like:
  imagesTr / labelsTr   the 746 training visits (210 patients)
  imagesTs              the 159 validation visits (45 patients), predicted after training; scored with the team
                        evaluator on the raw masks (no labels are written for them here)
  label                 raw label 3 (enhancing) -> 1, everything else 0  (research.evaluate.TASKS["enhancing"])
  channels              0 T1, 1 T1c, 2 T2, 3 FLAIR (all on the T1c grid: checked for all 905 visits, 2026-12-04)
Images are hard links to the SHA-256-verified raw files (nnU-Net only reads raw data); labels are new files with the
raw header. The test partition is never touched.

  splits   after nnUNetv2_plan_and_preprocess: write splits_final.json = 5 folds grouped by PATIENT (longitudinal
           visits of one patient never straddle train/val; nnU-Net's default splits by case).

    python convert_ucsd.py convert
    python convert_ucsd.py splits
Environment: D:\\conda_envs\\nnunet312 for nnU-Net itself; this script runs in gpu312 (uses the project loaders).
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ucsd_bmets_metseg as u  # noqa: E402  (first: puts the project's .deps on sys.path)
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

NN = u.PROJECT / "outputs" / "nnunet"
NAME = "Dataset501_UCSDBMETS_ET"
RAW = NN / "nnUNet_raw" / NAME
PRE = NN / "nnUNet_preprocessed" / NAME
CHANNELS = ("T1", "T1c", "T2", "FLAIR")
ENHANCING = 3


def link(src, dst):
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        raise FileExistsError(dst)
    os.link(src, dst)


def convert(_args):
    train, validation = u.protocol_cases()
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    stats = {"train_visits": 0, "validation_visits": 0, "train_positive_visits": 0, "train_enhancing_voxels": 0}
    for split, cases, folder in (("train", train, "imagesTr"), ("validation", validation, "imagesTs")):
        for n, case in enumerate(cases, 1):
            for i, ch in enumerate(CHANNELS):
                link(case.verified_path(ch), RAW / folder / f"{case.exam_id}_{i:04d}.nii.gz")
            if split == "train":
                seg = nib.load(case.verified_path("seg"))
                raw = np.asarray(seg.dataobj)
                if not np.isin(raw, [0, 1, 2, 3, 4]).all():
                    raise ValueError(f"{case.exam_id}: unexpected label values")
                label = (raw == ENHANCING).astype(np.uint8)
                header = seg.header.copy()
                header.set_data_dtype(np.uint8)
                out = RAW / "labelsTr" / f"{case.exam_id}.nii.gz"
                if not out.exists():
                    nib.save(nib.Nifti1Image(label, seg.affine, header), out)
                stats["train_positive_visits"] += int(label.any())
                stats["train_enhancing_voxels"] += int(label.sum())
            stats[f"{split}_visits"] += 1
            if n % 50 == 0 or n == len(cases):
                print(f"{split}: {n}/{len(cases)}", flush=True)
    dataset = {
        "channel_names": {str(i): ch for i, ch in enumerate(CHANNELS)},
        "labels": {"background": 0, "enhancing": 1},
        "numTraining": len(train),
        "file_ending": ".nii.gz",
        "name": NAME,
        "description": "UCSD-BMETS-Longitudinal Protocol v1, enhancing lesion (raw label 3); imagesTs = validation",
    }
    (RAW / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    patients = {c.exam_id: c.patient_id for c in train + validation}
    (RAW / "case_patients.json").write_text(json.dumps(patients, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def splits(_args):
    train, _ = u.protocol_cases()
    pts = sorted({c.patient_id for c in train})
    rng = np.random.default_rng(2026)
    folds = np.array_split(rng.permutation(pts), 5)
    out = []
    for k in range(5):
        val = set(folds[k])
        out.append({"train": sorted(c.exam_id for c in train if c.patient_id not in val),
                    "val": sorted(c.exam_id for c in train if c.patient_id in val)})
    assert sorted(sum((f["val"] for f in out), [])) == sorted(c.exam_id for c in train)
    PRE.mkdir(parents=True, exist_ok=True)
    (PRE / "splits_final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print([len(f["val"]) for f in out], "validation visits per fold (patient-grouped)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("convert", "splits"))
    a = p.parse_args()
    {"convert": convert, "splits": splits}[a.command](a)
