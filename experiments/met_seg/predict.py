"""Kaile entry point for Met-Seg HRNet-W32 2.5D tri-view (enhancing tissue), for research.run_visit.

    python -m research.run_visit ... --predictor experiments.met_seg.predict:predict --model-version metseg-v3tri-20261205

Needs a workspace built by experiments/met_seg/src/kit/setup_workspace.py (code, upstream Met-Seg, weights):
  METSEG_WORKSPACE      that workspace (required)
  METSEG_PREVIOUS_ROOT  optional: folder with the raw release (<root>/BMETSxxxx_yy/...-t1c.nii.gz). The model uses the
                        T1c of the patient's preceding visit as an input; run_visit passes only the current visit, so
                        without this the previous-visit channel is zero, as it is for first visits. The reported results
                        used the previous visit. Only the previous T1c image is read, never labels. research.dataset
                        caches files under hashed names, so point this at a copy of the release tree; a warning is
                        printed for every visit predicted without it.
  METSEG_DEVICE         auto (default: CUDA GPU with bfloat16, else CPU) or cpu
  METSEG_GPU_INDEX      CUDA device index (default 0)

Pipeline (same as the reported fixed configuration): three members, each 4-way flip TTA (axial V3 = mean logit of
epochs 4 and 6, coronal epoch 8, sagittal epoch 6) mapped to the native T1c grid; member probabilities densified
(p < floor -> floor/2; floors 0.2 / 0.01 / 0.01), averaged; fused p < 0.2 -> 0.1; connected components of p >= 0.3
kept when their peak >= 0.85; no minimum size. Returns a uint8 mask on the T1c reference grid.
Each member runs in its own process (kit/member_worker.py) because the members use different working grids.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

FLOORS = {"v3": 0.2, "cor": 0.01, "sag": 0.01}
FUSED_FLOOR, LOW, HIGH = 0.2, 0.3, 0.85


def _warn(message):
    print(f"WARNING met_seg.predict: {message}", file=sys.stderr, flush=True)


def _previous_t1c(visit):
    root = os.environ.get("METSEG_PREVIOUS_ROOT")
    patient, exam = visit["patient_id"], visit["exam_id"]
    if not root:
        _warn(f"{exam}: METSEG_PREVIOUS_ROOT is not set, so the previous-visit T1c channel is zero; for a follow-up "
              "visit the prediction will differ from the reported pipeline")
        return None, None
    if not Path(root).is_dir():
        raise FileNotFoundError(f"METSEG_PREVIOUS_ROOT is not a folder: {root}")
    if not any(Path(root).glob(f"{patient}_*")):
        _warn(f"{exam}: no folders for {patient} under METSEG_PREVIOUS_ROOT ({root}); previous-visit channel is zero")
        return None, None
    earlier = sorted(p.name for p in Path(root).glob(f"{patient}_*") if p.is_dir() and p.name < exam)
    if not earlier:
        return None, None  # first visit: zero, as in training
    prev = earlier[-1]
    path = Path(root) / prev / f"{prev}-t1c.nii.gz"
    if not path.is_file():
        raise FileNotFoundError(f"previous-visit T1c not found: {path}")
    return path, prev


def predict(sample):
    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    ws = os.environ.get("METSEG_WORKSPACE")
    if not ws:
        raise RuntimeError("set METSEG_WORKSPACE to a workspace built by kit/setup_workspace.py")
    tools = Path(ws) / "tools" / "met_seg"
    reference, visit = sample["reference"], sample["visit"]
    images = np.asarray(sample["images"], dtype=np.float32)
    if images.shape != (4, *reference.shape):
        raise ValueError(f"expected images (4, {reference.shape}) in team order T1, T1c, T2, FLAIR")
    previous, previous_exam = _previous_t1c(visit)
    with TemporaryDirectory() as name:
        tmp = Path(name)
        paths = {}
        for i, key in enumerate(("T1", "T1c", "T2", "FLAIR")):  # float32, no scaling: the loader reads these values
            img = nib.Nifti1Image(images[i], reference.affine)
            img.header.set_xyzt_units(*reference.header.get_xyzt_units())
            paths[key] = str(tmp / f"{key}.nii.gz")
            nib.save(img, paths[key])
        job = {"patient_id": visit["patient_id"], "exam_id": visit["exam_id"], "paths": paths,
               "previous_t1c": str(previous) if previous else None, "previous_exam_id": previous_exam,
               "runs": str(Path(ws) / "outputs" / "met_seg")}
        (tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
        probs = []
        for member, floor in FLOORS.items():
            out = tmp / f"{member}.npz"
            subprocess.run([sys.executable, "-B", str(tools / "kit" / "member_worker.py"), str(tmp / "job.json"),
                            member, str(out)], check=True, cwd=tools)
            with np.load(out) as d:
                shape = tuple(int(v) for v in d["shape"])
                if shape != reference.shape:
                    raise ValueError(f"{member}: native grid {shape} != reference {reference.shape}")
                p = np.full(int(np.prod(shape)), floor / 2, dtype=np.float32)
                p[d["pos"]] = 1.0 / (1.0 + np.exp(-d["logit"].astype(np.float64)))
            p[p < floor] = floor / 2
            probs.append(p.reshape(shape))
    fused = np.mean(probs, axis=0, dtype=np.float64).astype(np.float32)
    fused[fused < FUSED_FLOOR] = FUSED_FLOOR / 2
    structure = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity, as research.evaluate
    labels, n = ndimage.label(fused >= LOW, structure=structure)
    keep = np.zeros(n + 1, dtype=bool)
    if n:
        keep[1:] = np.asarray(ndimage.maximum(fused, labels, np.arange(1, n + 1))) >= HIGH
    return keep[labels].astype(np.uint8)
