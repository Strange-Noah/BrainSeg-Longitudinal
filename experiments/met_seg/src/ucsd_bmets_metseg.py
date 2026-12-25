"""Local, affine-aware Met-Seg input adaptation for frozen UCSD-BMETS Protocol v1."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
TEAM = PROJECT / "BrainTumour-CNNViT-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / ".deps"), str(TEAM)]

import nibabel as nib
from nibabel.orientations import axcodes2ornt, inv_ornt_aff, ornt_transform
from nibabel.spaces import vox2out_vox
import numpy as np
from scipy.ndimage import affine_transform
import torch

from cloud.manifest import build
from research.geometry import mask_geometry, require_mm, same_grid
from train_t2_smoke import SIZE as CROP, crop_xy
from verify_hrnet_w32 import sha256

DATA = PROJECT / "data" / "UCSD-BMETS-Longitudinal" / "full_download"
RAW = DATA / "UCSD-BMETS-Longitudinal"
BASELINE = DATA / "sha256_audit" / "sha256_manifest.tsv"
SPLIT = PROJECT / "data" / "team_protocol" / "protocol_v1_patients.csv"
SPLIT_HASH = "57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0"
MANIFEST_HASH = "040ec6c523d5beae43a30b64fede2bee226e1a08e8c14b2cca8043b01b9c39f4"
TEAM_ORDER = ("T1", "T1c", "T2", "FLAIR")
MODALITY_KEYS = dict(zip(TEAM_ORDER, ("t1n", "t1c", "t2", "t2f")))
MODEL_ORDER = ("T2", "T1c", "T1", "FLAIR")
SPACING = (0.9375, 0.9375, 1.0)
RADIUS = 2
SLICES = 2 * RADIUS + 1
RAS_TO_LPS = ornt_transform(axcodes2ornt(("R", "A", "S")), axcodes2ornt(("L", "P", "S")))


@dataclass
class Case:
    patient_id: str
    exam_id: str
    partition: str
    paths: dict[str, Path]
    sha256_by_input: dict[str, str]

    def verified_path(self, name):
        path = self.paths[name]
        if sha256(path) != self.sha256_by_input[name]:
            raise ValueError(f"{self.exam_id} {name} differs from the local baseline SHA-256")
        return path


@dataclass
class Volume:
    case: Case
    reference: nib.Nifti1Image
    working_affine: np.ndarray
    images: np.ndarray  # model modality, axial slice, x, y
    target: np.ndarray | None
    native_label3_voxels: int | None
    warnings: list[str]


def protocol_cases():
    if sha256(SPLIT) != SPLIT_HASH:
        raise ValueError("The split does not match frozen Protocol v1 bytes")
    with SPLIT.open(encoding="utf-8", newline="") as stream:
        partitions = {row["patient_id"]: row["partition"] for row in csv.DictReader(stream)}

    prefix = DATA / "metadata"
    manifest = build(
        prefix / "UCSD-BMETS-Longitudinal_TCIA_MRImetadata.tsv",
        prefix / "UCSD-BMETS-Longitudinal_TCIA_Clinical_Data.tsv",
        "Study ID", "Case ID", None, [], "cp1252",
    )
    manifest_bytes = "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest).encode()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_HASH:
        raise ValueError("The reconstructed local manifest differs from team Protocol v1")
    if {row["patient_id"] for row in manifest} != set(partitions):
        raise ValueError("The manifest and frozen split have different patients")

    with BASELINE.open(encoding="utf-8-sig", newline="") as stream:
        baseline = {row["relative_path"]: row["sha256"] for row in csv.DictReader(stream, delimiter="\t")}

    cases = {"train": [], "validation": []}
    for visit in manifest:
        partition = partitions[visit["patient_id"]]
        if partition not in cases:
            continue
        paths = {
            name: RAW / visit["modalities"][MODALITY_KEYS[name]]
            for name in TEAM_ORDER
        }
        paths["seg"] = RAW / visit["segmentation"]
        digests = {}
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            digests[name] = baseline[path.relative_to(DATA).as_posix()]
        cases[partition].append(Case(visit["patient_id"], visit["exam_id"], partition, paths, digests))

    for partition, (n_patients, n_visits) in {"train": (210, 746), "validation": (45, 159)}.items():
        rows = cases[partition]
        if len(rows) != n_visits or len({c.patient_id for c in rows}) != n_patients:
            raise ValueError(f"Unexpected {partition} cohort size")
    return cases["train"], cases["validation"]


def resample_xyz(values, source_affine, shape, affine, order):
    """Resample in physical space, keeping the smallest input stride on the inner loop."""
    target_to_source = np.linalg.inv(source_affine).dot(affine)
    matrix, offset = target_to_source[:3, :3], target_to_source[:3, 3]
    if values.flags.f_contiguous and np.array_equal(matrix, np.diag(np.diag(matrix))):
        # The permutation changes iteration order only; each output samples the same location.
        return affine_transform(
            values.T, matrix[::-1, ::-1], offset[::-1], shape[::-1], order=order,
        ).T
    return affine_transform(values, matrix, offset, shape, order=order)


def normalize_nonzero(values, context):
    if not np.isfinite(values).all():
        raise ValueError(f"{context}: non-finite MRI intensities")
    support = values != 0
    foreground = values[support]
    if foreground.size < 2:
        raise ValueError(f"{context}: empty MRI")
    std = foreground.std(dtype=np.float64)
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"{context}: invalid MRI standard deviation")
    foreground -= float(foreground.mean(dtype=np.float64))
    foreground /= float(std)
    values[support] = foreground
    return values


def load_volume(case):
    reference = nib.load(case.verified_path("T1c"))
    require_mm(reference, f"{case.exam_id} T1c")
    if len(reference.shape) != 3:
        raise ValueError(f"{case.exam_id}: expected a 3D T1c reference")
    shape, ras_affine = vox2out_vox((reference.shape, reference.affine), SPACING)
    affine = ras_affine @ inv_ornt_aff(RAS_TO_LPS, shape)

    images = np.empty((len(TEAM_ORDER), shape[2], shape[0], shape[1]), dtype=np.float32)
    # Read the shared order and place each sequence in its checkpoint slot.
    for name in TEAM_ORDER:
        index = MODEL_ORDER.index(name)
        image = reference if name == "T1c" else nib.load(case.verified_path(name))
        require_mm(image, f"{case.exam_id} {name}")
        if not same_grid(image, reference):
            raise ValueError(f"{case.exam_id} {name}: source grid differs from the audited T1c")
        values = image.get_fdata(dtype=np.float32, caching="unchanged")
        aligned = resample_xyz(values, image.affine, shape, affine, order=1)
        images[index] = np.moveaxis(normalize_nonzero(aligned, f"{case.exam_id} {name}"), -1, 0)
        del values, aligned

    target = None
    count = None
    warnings = []
    if case.partition == "train":
        label = nib.load(case.verified_path("seg"))
        warnings = mask_geometry(label, reference, case.exam_id)
        raw = label.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isin(raw, [0, 1, 2, 3, 4]).all():
            raise ValueError(f"{case.exam_id}: unexpected source label values")
        binary = (raw == 3).astype(np.uint8)
        count = int(binary.sum())
        working = resample_xyz(binary, reference.affine, shape, affine, order=0)
        target = np.ascontiguousarray(np.moveaxis(working > 0, -1, 0))
    return Volume(case, reference, affine, images, target, count, warnings)


def select_slices(volume, count, rng):
    target = volume.target
    positive_z = np.flatnonzero(target.any(axis=(1, 2)))
    t1c = volume.images[MODEL_ORDER.index("T1c")]
    signal_counts = np.count_nonzero(t1c, axis=(1, 2))
    appreciable = signal_counts >= max(1, int(signal_counts.max() / 4))
    negative_z = np.flatnonzero(appreciable & ~target.any(axis=(1, 2)))
    if not negative_z.size:
        negative_z = np.flatnonzero((signal_counts > 0) & ~target.any(axis=(1, 2)))
    if not (positive_z.size or negative_z.size):
        raise ValueError(f"{volume.case.exam_id}: no labelled or signal-containing training slices")

    positive_count = count // 2 if positive_z.size and negative_z.size else count if positive_z.size else 0
    selections = []
    for candidates, n in ((positive_z, positive_count), (negative_z, count - positive_count)):
        if n:
            # Use distinct slices where possible, with replacement for thin lesions.
            selections.extend(rng.choice(candidates, n, replace=len(candidates) < n).tolist())
    rng.shuffle(selections)
    return selections


def sample_training_patches(volume, count, rng):
    """Choose training-only axial crops, with small translations around the sampled point."""
    images, target = volume.images, volume.target
    zs = select_slices(volume, count, rng)
    x = np.empty((count, len(MODEL_ORDER) * SLICES, CROP, CROP), dtype=np.float32)
    y = np.empty((count, 1, CROP, CROP), dtype=np.float32)
    for index, z in enumerate(zs):
        if target[z].any():
            coords = np.argwhere(target[z])
            cx, cy = coords[rng.integers(len(coords))]
        else:
            xs, ys = np.nonzero(images[MODEL_ORDER.index("T1c"), z])
            cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        cx = int(np.clip(cx + rng.integers(-20, 21), 0, target.shape[1] - 1))
        cy = int(np.clip(cy + rng.integers(-20, 21), 0, target.shape[2] - 1))
        start, stop = z - RADIUS, z + RADIUS + 1
        depth = target.shape[0]
        slab = crop_xy(images[:, max(0, start):min(stop, depth)], cx, cy)
        if start < 0 or stop > depth:
            slab = np.pad(slab, ((0, 0), (max(0, -start), max(0, stop - depth)), (0, 0), (0, 0)))
        x[index] = slab.reshape(-1, CROP, CROP)
        y[index, 0] = crop_xy(target[z], cx, cy)
    return x, y


@torch.inference_mode()
def predict_original(volume, model, device, autocast_dtype, threshold):
    """Cover every working axial slice and its full FOV, then restore the binary mask."""
    images = torch.from_numpy(volume.images).to(device)
    depth, width, height = images.shape[1:]
    # Pad the right/bottom edges for HRNet's fusion scales and pad axial context by two.
    inputs = torch.nn.functional.pad(images, (0, -height % 16, 0, -width % 16, RADIUS, RADIUS))
    windows = inputs.unfold(1, SLICES, 1).permute(1, 0, 4, 2, 3)
    w, h = inputs.shape[-2:]
    batch_size = min(16, max(1, (12 * CROP * CROP) // (w * h)))
    result = torch.empty((depth, width, height), dtype=torch.bool, device=device)
    logit_cutoff = float(np.log(threshold / (1 - threshold)))
    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        x = windows[start:end].reshape(end - start, -1, w, h).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=autocast_dtype):
            logits = model(x)
        if logits.shape != (end - start, 1, w, h) or not torch.isfinite(logits).all().item():
            raise ValueError(f"{volume.case.exam_id}: invalid logits on slices {start}:{end}")
        result[start:end] = logits[:, 0, :width, :height] >= logit_cutoff

    interim = np.moveaxis(result.cpu().numpy().astype(np.uint8), 0, -1)
    return resample_xyz(interim, volume.working_affine, volume.reference.shape,
                        volume.reference.affine, order=0), depth
