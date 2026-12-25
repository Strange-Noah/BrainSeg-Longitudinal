"""Stage-2 refiner: shared data code (2026-12-04, design docs/stage2_refiner_design.md).

Stage 1 = the V3 tri-view fusion (mean probability of V3 axial ens46 + coronal e8 + sagittal e6, 4-way TTA), the
validation source sweep_v3_cor_sag_rules "v3+cor+sag". For training visits the same members were inferred with
ensemble_views.py infer --split train (members v3tr / cortr / sagtr) and are fused here exactly as the sweep fused the
validation members (combine_visit): each member dense with p < floor -> floor/2 (V3 floor 0.2, views 0.01), mean,
then the fusion's own floor 0.2 (below -> 0.1).

Candidates = 26-connected components of fused >= LOW (0.3) on the native T1c grid (as diag_candidates_v3tri.py).
Patches = 64^3 at 0.75 mm isotropic around a candidate (or a truth lesion), sampled from the native grid by trilinear
interpolation (axis-aligned voxel axes, no reorientation; flips / axis permutations are training augmentations).
Channels: 0 T1, 1 T1c, 2 T2, 3 FLAIR (z-score over the brain = T1c > 0), 4 fused probability, 5 this candidate's
mask, 6 distance to the brain surface (mm / 20, clipped to [0, 3]). Seg target: all truth inside the patch.
Candidates larger than the field of view are tiled (TILE_STEP_MM), every tile is one sample of the same candidate.
"""
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import tune_postprocess as tp  # noqa: E402  (first: sets up .deps / team paths)
import nibabel as nib  # noqa: E402

RUNS = tp.RUNS
ENS = RUNS / "ensemble_v1"
SWEEP = ENS / "sweep_v3_cor_sag_rules"
OUT = RUNS / "stage2"
SOURCE = "v3+cor+sag"
LOW = 0.3
FUSED_FLOOR = 0.2
PATCH = 64
SPACING = 0.75
FOV_MM = PATCH * SPACING          # 48 mm
TILE_LIMIT_MM = 40.0              # candidate bbox larger than this in any axis -> tiles
TILE_STEP_MM = 32.0
DILATE_MM = 2.0                   # refined voxels allowed only within this distance of a kept candidate
CHANNELS = ("T1", "T1c", "T2", "FLAIR", "prob", "cand", "dist")
IMAGES = ("T1", "T1c", "T2", "FLAIR")
TRAIN_MEMBERS = {"v3": (ENS / "v3tr" / "visits", "v3trens_tta4", 0.2),
                 "cor": (ENS / "cortr" / "visits", "cortre8_tta4", 0.01),
                 "sag": (ENS / "sagtr" / "visits", "sagtre6_tta4", 0.01)}
VALIDATION_MEMBERS = {"v3": (tp.V3_DIR / "postprocess_v1" / "visits", "v3ens46_tta4", 0.2),
                      "cor": (ENS / "cor" / "visits", "core8_tta4", 0.01),
                      "sag": (ENS / "sag" / "visits", "sage6_tta4", 0.01)}


def cases(split):
    train, validation = tp.protocol_cases()
    return train if split == "train" else validation


def dense_member(path, key, floor, shape=None):
    with np.load(path) as d:
        s = tuple(int(v) for v in d["shape"])
        if shape is not None and s != shape:
            raise ValueError(f"{path.name}: grid {s}, expected {shape}")
        p = np.full(int(np.prod(s)), floor / 2, dtype=np.float32)
        p[d[f"{key}__pos"]] = 1.0 / (1.0 + np.exp(-d[f"{key}__val"].astype(np.float64)))
    p[p < floor] = floor / 2  # stored floors may be lower than the floor the fusion used (v3tr was stored at 0.01)
    return p.reshape(s)


def fuse(exam, members):
    probs = [dense_member(folder / f"{exam}.npz", key, floor) for folder, key, floor in members.values()]
    if len({p.shape for p in probs}) != 1:
        raise ValueError(f"{exam}: member grids differ")
    mean = np.mean(probs, axis=0, dtype=np.float64).astype(np.float32)
    mean[mean < FUSED_FLOOR] = FUSED_FLOOR / 2
    return mean


def fused_probability(case, split, from_members=False):
    """Stage-1 fused probability on the native grid. Validation reads the sweep's stored source (the numbers behind
    every reported result); from_members=True recomputes it from the members (self-test of the training path)."""
    if split == "train":
        return fuse(case.exam_id, TRAIN_MEMBERS)
    if from_members:
        return fuse(case.exam_id, VALIDATION_MEMBERS)
    with np.load(SWEEP / "visits" / f"{case.exam_id}.npz") as d:
        shape = tuple(int(v) for v in d["shape"])
        p = np.full(int(np.prod(shape)), FUSED_FLOOR / 2, dtype=np.float32)
        p[d[f"{SOURCE}__pos"]] = 1.0 / (1.0 + np.exp(-d[f"{SOURCE}__val"].astype(np.float64)))
    return p.reshape(shape)


def load_visit(case, split):
    ref = nib.load(str(case.verified_path("T1c")))
    spacing = np.array(ref.header.get_zooms()[:3], dtype=np.float64)
    truth = tp.target(np.asanyarray(nib.load(str(case.verified_path("seg"))).dataobj), "enhancing").astype(bool)
    t1c = np.asanyarray(ref.dataobj).astype(np.float32)
    brain = t1c > 0
    imgs = []
    for name in IMAGES:
        x = t1c if name == "T1c" else np.asanyarray(nib.load(str(case.verified_path(name))).dataobj).astype(np.float32)
        if x.shape != truth.shape:
            raise ValueError(f"{case.exam_id} {name}: grid {x.shape} != {truth.shape}")
        v = x[brain]
        sd = float(v.std()) if v.size else 0.0
        imgs.append(((x - float(v.mean())) / sd).astype(np.float32) if sd > 0 else np.zeros_like(x))
    dist = ndimage.distance_transform_edt(brain, sampling=spacing).astype(np.float32)
    dist = np.clip(dist / 20.0, 0.0, 3.0)
    fused = fused_probability(case, split)
    if fused.shape != truth.shape:
        raise ValueError(f"{case.exam_id}: fused grid {fused.shape} != {truth.shape}")
    return {"spacing": spacing, "truth": truth, "imgs": imgs, "dist": dist, "fused": fused,
            "voxel_mm3": float(np.prod(spacing))}


def candidates(fused):
    labels, n = ndimage.label(fused >= LOW, structure=tp.STRUCTURE)
    return labels, n


def patch_grid(center_vox, spacing):
    """Native voxel coordinates (3, P, P, P) of a PATCH^3 grid at SPACING mm centred on center_vox."""
    off = (np.arange(PATCH, dtype=np.float64) - (PATCH - 1) / 2.0) * SPACING
    axes = [center_vox[i] + off / spacing[i] for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"))


def sample(volume, coords, order):
    # "nearest": outside the scan continues the edge (background), not 0 (= the brain mean after z-scoring)
    return ndimage.map_coordinates(volume, coords, order=order, mode="nearest", prefilter=False)


def patch_box(center_vox, spacing, shape):
    half = FOV_MM / 2.0 / spacing + 2
    lo = np.clip(np.floor(center_vox - half).astype(int), 0, np.array(shape) - 1)
    hi = np.clip(np.ceil(center_vox + half).astype(int) + 1, lo + 1, np.array(shape))
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo


def tile_centers(lo_vox, hi_vox, spacing):
    """Centres covering the bbox [lo, hi) (voxel indices): one centre if it fits TILE_LIMIT_MM, else a grid."""
    centers = []
    for i in range(3):
        a, b = lo_vox[i] * spacing[i], (hi_vox[i] - 1) * spacing[i]
        if b - a <= TILE_LIMIT_MM:
            centers.append([(a + b) / 2])
        else:
            k = int(np.ceil((b - a - TILE_LIMIT_MM) / TILE_STEP_MM)) + 1
            centers.append(list(np.linspace(a + TILE_LIMIT_MM / 2, b - TILE_LIMIT_MM / 2, k)))
    return [np.array([x / spacing[0], y / spacing[1], z / spacing[2]])
            for x in centers[0] for y in centers[1] for z in centers[2]]


def make_patch(v, center_vox, labels, ks):
    """7 x P^3 float16 input and P^3 uint8 target. Channel 5 = voxels whose candidate label is in ks (may be empty)."""
    box, lo = patch_box(center_vox, v["spacing"], v["truth"].shape)
    coords = patch_grid(center_vox, v["spacing"]) - lo[:, None, None, None]
    x = np.empty((len(CHANNELS), PATCH, PATCH, PATCH), dtype=np.float32)
    for i, img in enumerate(v["imgs"]):
        x[i] = sample(img[box], coords, 1)
    x[4] = sample(v["fused"][box], coords, 1)
    x[5] = 0.0
    if len(ks):
        sub = np.isin(labels[box], list(ks))
        x[5] = sample(sub.astype(np.float32), coords, 1) >= 0.5
        # plus every native candidate voxel rasterised to its nearest patch voxel: candidates smaller than a patch
        # voxel (0.42 mm^3) would otherwise vanish from the channel
        pc = np.rint((np.argwhere(sub) + lo - center_vox) * v["spacing"] / SPACING + (PATCH - 1) / 2.0).astype(int)
        pc = pc[np.all((pc >= 0) & (pc < PATCH), axis=1)]
        x[5][pc[:, 0], pc[:, 1], pc[:, 2]] = 1.0
    x[6] = sample(v["dist"][box], coords, 1)
    y = sample(v["truth"][box].astype(np.float32), coords, 1) >= 0.5
    return x.astype(np.float16), y.astype(np.uint8)


def candidate_samples(v, labels, n):
    """[(candidate index k, centre, mask, stats)] for every candidate and tile."""
    out = []
    fused, truth = v["fused"], v["truth"]
    touch = np.bincount(labels[truth], minlength=n + 1)[1:] > 0 if n else np.zeros(0, bool)
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        comp = labels[sl] == k
        f = fused[sl][comp]
        stats = {"cand": k, "peak": float(f.max()), "vol_mm3": float(comp.sum() * v["voxel_mm3"]),
                 "touch": bool(touch[k - 1])}
        lo = np.array([s.start for s in sl])
        hi = np.array([s.stop for s in sl])
        for c in tile_centers(lo, hi, v["spacing"]):
            out.append((k, c, stats))
    return out
