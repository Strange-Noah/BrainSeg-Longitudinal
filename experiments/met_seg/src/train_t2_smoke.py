import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".deps")]

import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from nibabel.processing import resample_from_to, resample_to_output
import numpy as np
import torch

from verify_hrnet_w32 import (
    CHECKPOINT,
    build_hrnet_w32,
    sha256,
    verified_checkpoint_sha256,
    verified_source_commit,
)

DATA = PROJECT / "data" / "UCSD-BMETS-Longitudinal" / "full_download"
COHORT = DATA / "analysis_cohort" / "included_exams.csv"
SPLIT = PROJECT / "data" / "team_protocol" / "protocol_v1_patients.csv"
SPLIT_HASH = "57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0"
EXAMS = {"<train-exam-3>": 4907, "<train-exam-5>": 1105, "<train-exam-6>": 0}
TEAM_ORDER = ("T1", "T1c", "T2", "FLAIR")
MODEL_ORDER = ("T2", "T1c", "T1", "FLAIR")
SPACING = (0.9375, 0.9375, 1.0)
SIZE = 176
RADIUS = 2
SLICE_COUNT = 2 * RADIUS + 1
STEPS = 24
LR = 2e-4
SEED = 42


@dataclass
class Visit:
    exam_id: str
    images: np.ndarray
    target: np.ndarray
    positive_voxels: np.ndarray
    negative_slices: np.ndarray


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_visit(row):
    exam_id = row["exam_id"]
    paths = {name: row[f"{name}_path"] for name in (*TEAM_ORDER, "seg")}
    digests = {}
    images = {}
    for name, relative in paths.items():
        path = (DATA / relative).resolve()
        if not path.is_relative_to(DATA.resolve()):
            raise ValueError(f"{exam_id}: {name} path is outside the local dataset")
        digest = sha256(path)
        if digest != row[f"{name}_sha256_at_baseline"]:
            raise ValueError(f"{exam_id}: {name} SHA-256 differs from the local manifest")
        digests[name] = digest
        images[name] = nib.load(path)

    reference = images["T1c"]
    for name, image in images.items():
        if (len(image.shape) != 3 or image.shape != reference.shape
                or image.header.get_xyzt_units()[0] != "mm"
                or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4)):
            raise ValueError(f"{exam_id}: {name} does not match the mm T1c reference grid")

    raw_target = images["seg"].get_fdata(dtype=np.float32, caching="unchanged") == 3
    native_positive = int(raw_target.sum())
    if native_positive != EXAMS[exam_id]:
        raise ValueError(f"{exam_id}: label-3 count differs from the prior audit")

    # Use one physical grid for all modalities and the binary label.
    t1c = nib.Nifti1Image(
        reference.get_fdata(dtype=np.float32, caching="unchanged"), reference.affine,
    )
    working = resample_to_output(t1c, voxel_sizes=SPACING, order=1)
    grid = (working.shape, working.affine)
    orientation = ornt_transform(
        io_orientation(working.affine), axcodes2ornt(("L", "P", "S")),
    )
    mask = nib.Nifti1Image(raw_target.astype(np.uint8), reference.affine)
    aligned_mask = resample_from_to(mask, grid, order=0).as_reoriented(orientation)
    target = np.ascontiguousarray(np.moveaxis(np.asarray(aligned_mask.dataobj) > 0, -1, 0))
    positive_voxels = np.argwhere(target)
    if bool(len(positive_voxels)) != bool(native_positive):
        raise ValueError(f"{exam_id}: target presence changed when resampling")

    # Store each modality as [slice, x, y] in the checkpoint's group order.
    volumes = np.empty((len(MODEL_ORDER), *target.shape), dtype=np.float32)
    for index, name in enumerate(MODEL_ORDER):
        if name == "T1c":
            aligned = working
        else:
            image = images[name]
            floating = nib.Nifti1Image(
                image.get_fdata(dtype=np.float32, caching="unchanged"), image.affine,
            )
            aligned = resample_from_to(floating, grid, order=1)
        values = aligned.as_reoriented(orientation).get_fdata(dtype=np.float32)
        volume = volumes[index]
        volume[...] = np.moveaxis(values, -1, 0)
        if not np.isfinite(volume).all():
            raise ValueError(f"{exam_id}: {name} contains non-finite intensities")
        nonzero = volume != 0
        foreground = volume[nonzero]
        if foreground.size < 2:
            raise ValueError(f"{exam_id}: {name} is empty or constant")
        std = foreground.std(dtype=np.float64)
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"{exam_id}: {name} has invalid intensity variance")
        volume[nonzero] = (foreground - foreground.mean(dtype=np.float64)) / std

    t1c_counts = np.count_nonzero(volumes[MODEL_ORDER.index("T1c")], axis=(1, 2))
    enough_signal = t1c_counts >= max(1, int(t1c_counts.max() / 4))
    negative_slices = np.flatnonzero(enough_signal & ~target.any(axis=(1, 2)))
    if not negative_slices.size:
        raise ValueError(f"{exam_id}: no signal-containing negative slices")

    visit = Visit(exam_id, volumes, target, positive_voxels, negative_slices)
    record = {
        "exam_id": exam_id,
        "patient_id": row["patient_id"],
        "partition": "train",
        "files": {
            name: {"relative_path": paths[name], "sha256": digests[name]}
            for name in paths
        },
        "native_shape_xyz": list(reference.shape),
        "native_t1c_affine_mm": reference.affine.tolist(),
        "working_shape_xyz": list(aligned_mask.shape),
        "working_lps_affine_mm": aligned_mask.affine.tolist(),
        "native_label3_voxels": native_positive,
        "resampled_label3_voxels": len(positive_voxels),
        "eligible_negative_slices": len(negative_slices),
    }
    print(f"{exam_id}: label 3 voxels {native_positive} -> {len(positive_voxels)}", flush=True)
    return visit, record


def crop_xy(array, x, y):
    left, top = x - SIZE // 2, y - SIZE // 2
    right, bottom = left + SIZE, top + SIZE
    width, height = array.shape[-2:]
    cropped = array[..., max(0, left):min(right, width), max(0, top):min(bottom, height)]
    padding = [(0, 0)] * (array.ndim - 2)
    padding.extend(((max(0, -left), max(0, right - width)),
                    (max(0, -top), max(0, bottom - height))))
    return np.pad(cropped, padding, mode="constant")


def sample(visit, positive, rng):
    if positive:
        z, x, y = map(int, visit.positive_voxels[rng.integers(len(visit.positive_voxels))])
    else:
        z = int(rng.choice(visit.negative_slices))
        xs, ys = np.nonzero(visit.images[MODEL_ORDER.index("T1c"), z])
        x = int((xs.min() + xs.max()) // 2)
        y = int((ys.min() + ys.max()) // 2)
    start, stop = z - RADIUS, z + RADIUS + 1
    depth = visit.target.shape[0]
    slab = crop_xy(visit.images[:, max(0, start):min(stop, depth)], x, y)
    slab = np.pad(slab, ((0, 0), (max(0, -start), max(0, stop - depth)), (0, 0), (0, 0)))
    channels = slab.reshape(len(MODEL_ORDER) * SLICE_COUNT, SIZE, SIZE)
    target = crop_xy(visit.target[z], x, y)[None].astype(np.float32)
    count = int(target.sum())
    if bool(count) != positive or not np.any(channels[:SLICE_COUNT]):
        raise ValueError(f"{visit.exam_id}: invalid binary target or empty T2 patch")
    return channels, target, {"exam_id": visit.exam_id, "zxy": [z, x, y], "target_voxels": count}


def make_batch(positive, negative, rng, device):
    images, targets, patches = zip(sample(positive, True, rng), sample(negative, False, rng))
    return (
        torch.from_numpy(np.stack(images)).to(device),
        torch.from_numpy(np.stack(targets)).to(device),
        patches,
    )


def main():
    start_utc = datetime.now(timezone.utc)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    gpu_index = next(
        (index for index in range(torch.cuda.device_count())
         if "RTX 4090" in torch.cuda.get_device_name(index)),
        None,
    )
    if gpu_index is None:
        raise RuntimeError("PyTorch cannot access the local RTX 4090")
    device = torch.device("cuda", gpu_index)

    if sha256(SPLIT) != SPLIT_HASH:
        raise ValueError("The patient split does not match the frozen SHA-256")
    partitions = {row["patient_id"]: row["partition"] for row in read_csv(SPLIT)}
    exams = {row["exam_id"]: row for row in read_csv(COHORT) if row["exam_id"] in EXAMS}
    patient_ids = {exams[exam_id]["patient_id"] for exam_id in EXAMS}
    if len(patient_ids) != len(EXAMS) or any(partitions.get(p) != "train" for p in patient_ids):
        raise ValueError("The smoke cohort must contain distinct patients from the frozen train split")

    source_commit = verified_source_commit()
    source_hash = verified_checkpoint_sha256()
    original_state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    model = build_hrnet_w32(attention_ratio=None)
    model.load_state_dict(original_state, strict=True)
    print(f"Strict load passed: ratio=None, {len(original_state)} tensors, {torch.cuda.get_device_name(device)}",
          flush=True)
    from m_seg.models.losses import FocalTverskyLoss, WeightedBCEWithLogitsLoss

    loaded = [load_visit(exams[exam_id]) for exam_id in EXAMS]
    visits, records = zip(*loaded)
    positive_visits = [visit for visit in visits if len(visit.positive_voxels)]
    negative_only = next(visit for visit in visits if not len(visit.positive_voxels))

    model.requires_grad_(False).to(device).eval()
    model.deep_supervision = False
    model.aux_head.requires_grad_(True)
    stem = model.stem[0].weight.requires_grad_(True)
    with torch.no_grad():
        stem[:, :SLICE_COUNT].zero_()
    initial_t2 = stem[:, :SLICE_COUNT].detach().clone()
    head_parameters = list(model.aux_head.parameters())
    optimizer = torch.optim.AdamW([stem, *head_parameters], lr=LR, weight_decay=0)
    focal = FocalTverskyLoss(
        alpha=0.7, beta=0.3, gamma=4 / 3, smooth=1e-5, one_hot_encode=False, batch=True,
    )
    bce = WeightedBCEWithLogitsLoss(weight=10.0)

    probe_x, probe_y, probe_patches = make_batch(
        positive_visits[0], negative_only, np.random.default_rng(SEED + 1), device,
    )
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.inference_mode():
        before = model(probe_x)
        probe_before = (focal(before, probe_y) + bce(before, probe_y)).item()
    if not np.isfinite(probe_before):
        raise RuntimeError("Initial fixed-batch loss is non-finite")
    print(f"Prepared actual input {tuple(probe_x.shape)}, fixed-batch starting loss {probe_before:.6f}",
          flush=True)

    history = []
    for step in range(STEPS):
        x, y, patches = make_batch(
            positive_visits[step % len(positive_visits)], visits[step % len(visits)], rng, device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if logits.shape != y.shape:
            raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)}")
        focal_loss, bce_loss = focal(logits, y), bce(logits, y)
        loss = focal_loss + bce_loss
        if not torch.isfinite(logits).all().item() or not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite logits or loss at step {step + 1}")
        loss.backward()
        if stem.grad is None:
            raise RuntimeError("No gradient reached the first convolution")
        stem.grad[:, SLICE_COUNT:].zero_()
        if not all(torch.isfinite(p.grad).all().item() for p in [stem, *head_parameters]):
            raise RuntimeError(f"Non-finite gradient at step {step + 1}")
        norm = torch.linalg.vector_norm(stem.grad[:, :SLICE_COUNT]).item()
        optimizer.step()

        pos, neg = patches
        row = {
            "step": step + 1, "loss": loss.item(), "focal_tversky": focal_loss.item(),
            "weighted_bce": bce_loss.item(), "t2_grad_l2": norm,
            "positive_exam": pos["exam_id"], "positive_zxy": json.dumps(pos["zxy"]),
            "positive_target_voxels": pos["target_voxels"],
            "negative_exam": neg["exam_id"], "negative_zxy": json.dumps(neg["zxy"]),
        }
        history.append(row)
        print(f"Step {step + 1:02d}/{STEPS}  loss={row['loss']:.6f}  T2 grad L2={norm:.6g}",
              flush=True)

    with torch.inference_mode():
        after = model(probe_x)
        probe_after = (focal(after, probe_y) + bce(after, probe_y)).item()
        no_t2 = probe_x.clone()
        no_t2[:, :SLICE_COUNT].zero_()
        ablation = (after - model(no_t2)).abs().mean().item()
        t2_delta = stem[:, :SLICE_COUNT] - initial_t2
        delta_l2 = torch.linalg.vector_norm(t2_delta).item()
        changed_elements = torch.count_nonzero(t2_delta).item()
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device)
    if (not np.isfinite([probe_after, ablation, delta_l2]).all()
            or delta_l2 <= 0 or ablation <= 0 or not all(row["t2_grad_l2"] > 0 for row in history)):
        raise RuntimeError("The T2 gradient, update, or output contribution check failed")

    adapted_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    changed = [
        name for name, tensor in adapted_state.items() if not torch.equal(tensor, original_state[name])
    ]
    if ("stem.0.weight" not in changed or not any(n.startswith("aux_head.") for n in changed)
            or any(n != "stem.0.weight" and not n.startswith("aux_head.") for n in changed)
            or not torch.equal(adapted_state["stem.0.weight"][:, SLICE_COUNT:],
                               original_state["stem.0.weight"][:, SLICE_COUNT:])):
        raise RuntimeError(f"Unexpected parameter changes: {changed}")

    run_id = start_utc.strftime("t2_smoke_%Y%m%dT%H%M%SZ")
    out = PROJECT / "outputs" / "met_seg" / run_id
    out.mkdir(parents=True)
    checkpoint = out / "metseg_t2_smoke.pth"
    torch.save({
        "state_dict": adapted_state,
        "attention_ratio": None,
        "channel_order": list(MODEL_ORDER),
        "slice_offsets": list(range(-RADIUS, RADIUS + 1)),
        "label_value": 3,
        "run_id": run_id,
        "source_checkpoint_sha256": source_hash,
    }, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    if not torch.equal(saved["state_dict"]["stem.0.weight"], adapted_state["stem.0.weight"]):
        raise RuntimeError("The saved first convolution differs from the trained model")

    with (out / "training_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    report = {
        "status": "passed",
        "run_id": run_id,
        "started_utc": start_utc.isoformat(),
        "model": {
            "name": "Met-Seg HRNet-W32",
            "attention_ratio": None,
            "source_commit": source_commit,
            "source_compatibility_patch_sha256": sha256(ROOT / "hrnet2d_runtime.patch"),
            "source_checkpoint_sha256": source_hash,
            "strict_load_state_tensors": len(original_state),
            "deep_supervision_used_for_smoke": False,
            "updated_state_keys": changed,
            "first_conv_other_15_channels_equal_to_source": True,
        },
        "data": {
            "frozen_split": str(SPLIT.relative_to(PROJECT)),
            "frozen_split_sha256": SPLIT_HASH,
            "partition": "train",
            "exams": records,
            "team_modality_order": TEAM_ORDER,
            "model_modality_order": MODEL_ORDER,
            "slice_offsets": list(range(-RADIUS, RADIUS + 1)),
            "slice_axis": "inferior-superior, increasing toward superior",
            "target": "seg == 3 on native grid; nearest-neighbor to working grid",
            "resampled_spacing_mm": SPACING,
            "normalization": "per-visit, per-modality z-score over nonzero voxels",
            "input_shape": tuple(probe_x.shape),
            "batch_sampling": "one label-3 positive patch centered on a target voxel and "
                              "one label-3 negative patch centered on the T1c support",
            "probe_patches": probe_patches,
        },
        "training": {
            "seed": SEED,
            "steps": len(history),
            "precision": "float32",
            "optimizer": "AdamW",
            "learning_rate": LR,
            "weight_decay": 0,
            "loss": "Met-Seg focal Tversky (alpha=.7, beta=.3, gamma=4/3, smooth=1e-5) "
                    "+ weighted BCE (positive weight=10)",
            "all_step_losses_and_gradients_finite": True,
            "loss_min": min(row["loss"] for row in history),
            "loss_max": max(row["loss"] for row in history),
            "fixed_training_batch_loss_before": probe_before,
            "fixed_training_batch_loss_after": probe_after,
            "t2_stem_initialization": "zeros",
            "t2_stem_updated_elements": changed_elements,
            "t2_stem_total_elements": initial_t2.numel(),
            "t2_stem_update_l2": delta_l2,
            "t2_grad_l2_first_step": history[0]["t2_grad_l2"],
            "t2_grad_l2_min": min(row["t2_grad_l2"] for row in history),
            "fixed_training_batch_mean_abs_logit_delta_without_t2": ablation,
        },
        "runtime": {
            "python": sys.executable,
            "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "through_training_and_probe_seconds": elapsed,
            "peak_gpu_allocated_bytes": peak_bytes,
        },
        "checkpoint": {
            "path": checkpoint.name,
            "sha256": sha256(checkpoint),
            "reloaded_strictly": True,
        },
        "script_sha256": sha256(Path(__file__)),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Fixed training batch: {probe_before:.6f} -> {probe_after:.6f}; "
          f"T2 update L2={delta_l2:.6g}, {changed_elements}/{initial_t2.numel()} weights changed",
          flush=True)
    print(f"Passed. Artifacts: {out}", flush=True)


if __name__ == "__main__":
    main()
