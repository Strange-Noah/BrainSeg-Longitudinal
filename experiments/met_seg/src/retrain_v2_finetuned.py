"""Stage 2 (Met-Seg V2): Fixed symmetric Dice+BCE, 0.70mm spacing, instance-balanced & hard-negative sampling, 2.5D aug, 6 epochs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
TEAM = PROJECT / "BrainTumour-CNNViT-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / ".deps"), str(TEAM)]

import nibabel as nib
from nibabel.orientations import inv_ornt_aff
from nibabel.spaces import vox2out_vox
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn

from ablation_evaluation import TeamEvaluation, validate_report
from finetune_ucsd import (
    ADAPTED_LR, BACKBONE_LR, CLIP_NORM, METRICS, THRESHOLD,
    atomic_json, atomic_weights, configuration, report_progress, saved_prediction, write_csv,
)
from retrain_balanced_loss import SymmetricBatchDiceLoss
from research.evaluate import STRUCTURE, export
from research.geometry import mask_geometry, require_mm, same_grid
from ucsd_bmets_metseg import (
    MANIFEST_HASH, MODEL_ORDER, RADIUS, RAS_TO_LPS, SLICES, SPLIT_HASH, TEAM_ORDER,
    Case, normalize_nonzero, protocol_cases, resample_xyz,
)
from verify_hrnet_w32 import CHECKPOINT, build_hrnet_w32, sha256, verified_checkpoint_sha256

SPACING = (0.70, 0.70, 1.0)
CROP = 224
SEED = 42
EPOCHS = 6
EVAL_EPOCHS = (2, 4, 6)
PATCHES = 32
BATCH_SIZE = 8  # 4 micro-batches/visit (~18-19 GiB VRAM at 224x224); safe on 24 GB 4090
WEIGHT_DECAY = 2e-4
T2_MODALITY = MODEL_ORDER.index("T2")
T1C_MODALITY = MODEL_ORDER.index("T1c")
T2_CHANNELS = slice(T2_MODALITY * SLICES, (T2_MODALITY + 1) * SLICES)
BATCHES_PER_VISIT = PATCHES // BATCH_SIZE


@dataclass
class VolumeV2:
    case: Case
    reference: nib.Nifti1Image
    working_affine: np.ndarray
    images: np.ndarray  # (4, Z, X, Y)
    target: np.ndarray | None
    lesion_coords: list[np.ndarray] | None
    hard_neg_coords: np.ndarray | None
    native_label3_voxels: int | None
    warnings: list[str]


def crop_xy_v2(array, cx, cy, size=CROP):
    half = size // 2
    x0, y0 = int(cx) - half, int(cy) - half
    x1, y1 = x0 + size, y0 + size
    width, height = array.shape[-2:]
    src_x0, src_x1 = max(0, x0), min(width, x1)
    src_y0, src_y1 = max(0, y0), min(height, y1)
    out = np.zeros((*array.shape[:-2], size, size), dtype=array.dtype)
    if src_x0 < src_x1 and src_y0 < src_y1:
        dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
        out[..., dst_x0:dst_x0 + src_x1 - src_x0, dst_y0:dst_y0 + src_y1 - src_y0] = array[
            ..., src_x0:src_x1, src_y0:src_y1
        ]
    return out


def load_volume_v2(case: Case) -> VolumeV2:
    reference = nib.load(case.verified_path("T1c"))
    require_mm(reference, f"{case.exam_id} T1c")
    if len(reference.shape) != 3:
        raise ValueError(f"{case.exam_id}: expected a 3D T1c reference")
    shape, ras_affine = vox2out_vox((reference.shape, reference.affine), SPACING)
    affine = ras_affine @ inv_ornt_aff(RAS_TO_LPS, shape)

    images = np.empty((len(TEAM_ORDER), shape[2], shape[0], shape[1]), dtype=np.float32)
    for name in TEAM_ORDER:
        index = MODEL_ORDER.index(name)
        image = reference if name == "T1c" else nib.load(case.verified_path(name))
        require_mm(image, f"{case.exam_id} {name}")
        if not same_grid(image, reference):
            raise ValueError(f"{case.exam_id} {name}: source grid differs from T1c")
        values = image.get_fdata(dtype=np.float32, caching="unchanged")
        aligned = resample_xyz(values, image.affine, shape, affine, order=1)
        images[index] = np.moveaxis(normalize_nonzero(aligned, f"{case.exam_id} {name}"), -1, 0)
        del values, aligned

    target = None
    lesion_coords = None
    hard_neg_coords = None
    count = None
    warnings = []
    if case.partition == "train":
        label = nib.load(case.verified_path("seg"))
        warnings = mask_geometry(label, reference, case.exam_id)
        raw = label.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isin(raw, [0, 1, 2, 3, 4]).all():
            raise ValueError(f"{case.exam_id}: unexpected source label values")
        count = int((raw == 3).sum())
        working_raw = resample_xyz(raw.astype(np.uint8), reference.affine, shape, affine, order=0)
        working_raw = np.ascontiguousarray(np.moveaxis(working_raw, -1, 0))
        target = working_raw == 3

        # Instance-balanced lesion centers: extract 26-connected ET components.
        lesion_coords = []
        if target.any():
            lbl, n_les = ndimage.label(target, structure=STRUCTURE)
            for lid, reg in enumerate(ndimage.find_objects(lbl), 1):
                if reg is None:
                    continue
                pts = np.argwhere(lbl[reg] == lid)
                pts += np.array([s.start for s in reg])
                lesion_coords.append(pts.astype(np.int16))

        # Hard-negative coordinates: resection cavity (4), non-ET tumor/edema (1,2), bright T1c non-ET.
        t1c = images[T1C_MODALITY]
        hard_mask = (working_raw != 3) & (
            (working_raw == 4) | (working_raw == 1) | (working_raw == 2) | (t1c >= 1.5)
        )
        if hard_mask.any():
            hn = np.argwhere(hard_mask)
            if len(hn) > 20000:
                step = max(1, len(hn) // 20000)
                hn = hn[::step]
            hard_neg_coords = hn.astype(np.int16)

    return VolumeV2(case, reference, affine, images, target, lesion_coords, hard_neg_coords, count, warnings)


def parallel_volumes_v2(cases, workers):
    from collections import deque
    remaining = iter(cases)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(min(workers, len(cases))):
            pending.append(pool.submit(load_volume_v2, next(remaining)))
        while pending:
            vol = pending.popleft().result()
            nxt = next(remaining, None)
            if nxt is not None:
                pending.append(pool.submit(load_volume_v2, nxt))
            yield vol


def augment_patch(slab, gt, rng):
    """Consistent 2.5D spatial + mild intensity augmentation across the 5-slice slab."""
    k = int(rng.integers(0, 4))
    if k:
        slab = np.rot90(slab, k=k, axes=(2, 3))
        gt = np.rot90(gt, k=k, axes=(0, 1))
    if rng.random() < 0.5:
        slab = slab[:, :, ::-1, :]
        gt = gt[::-1, :]
    if rng.random() < 0.5:
        slab = slab[:, :, :, ::-1]
        gt = gt[:, ::-1]
    if rng.random() < 0.7:
        scales = rng.uniform(0.9, 1.1, size=(len(MODEL_ORDER), 1, 1, 1)).astype(np.float32)
        nonzero = slab != 0
        slab = np.where(nonzero, slab * scales, 0.0)
    if rng.random() < 0.5:
        noise = rng.normal(0.0, 0.05, size=slab.shape).astype(np.float32)
        slab = np.where(slab != 0, slab + noise, 0.0)
    return np.ascontiguousarray(slab), np.ascontiguousarray(gt)


def sample_training_patches_v2(volume: VolumeV2, count: int, rng: np.random.Generator):
    images, target = volume.images, volume.target
    depth, width, height = target.shape
    t1c = images[T1C_MODALITY]
    signal_counts = np.count_nonzero(t1c, axis=(1, 2))
    appreciable = signal_counts >= max(1, int(signal_counts.max() / 4))
    neg_slices = np.flatnonzero(appreciable & ~target.any(axis=(1, 2)))
    if not neg_slices.size:
        neg_slices = np.flatnonzero(signal_counts > 0)

    has_pos = bool(volume.lesion_coords)
    has_hn = volume.hard_neg_coords is not None and len(volume.hard_neg_coords) > 0
    n_pos = count // 2 if has_pos else 0
    n_rem = count - n_pos
    n_hn = (n_rem // 2) if has_hn else 0
    n_bg = n_rem - n_hn

    specs = []
    for _ in range(n_pos):
        lesion = volume.lesion_coords[int(rng.integers(len(volume.lesion_coords)))]
        z, cx, cy = lesion[int(rng.integers(len(lesion)))]
        specs.append((int(z), int(cx), int(cy)))
    for _ in range(n_hn):
        z, cx, cy = volume.hard_neg_coords[int(rng.integers(len(volume.hard_neg_coords)))]
        specs.append((int(z), int(cx), int(cy)))
    for _ in range(n_bg):
        z = int(rng.choice(neg_slices))
        xs, ys = np.nonzero(t1c[z])
        if xs.size:
            idx = int(rng.integers(len(xs)))
            cx, cy = int(xs[idx]), int(ys[idx])
        else:
            cx, cy = width // 2, height // 2
        specs.append((z, cx, cy))
    rng.shuffle(specs)

    x = np.empty((count, len(MODEL_ORDER) * SLICES, CROP, CROP), dtype=np.float32)
    y = np.empty((count, 1, CROP, CROP), dtype=np.float32)
    for index, (z, cx, cy) in enumerate(specs):
        cx = int(np.clip(cx + rng.integers(-24, 25), 0, width - 1))
        cy = int(np.clip(cy + rng.integers(-24, 25), 0, height - 1))
        start, stop = z - RADIUS, z + RADIUS + 1
        slab = crop_xy_v2(images[:, max(0, start):min(stop, depth)], cx, cy, CROP)
        if start < 0 or stop > depth:
            slab = np.pad(slab, ((0, 0), (max(0, -start), max(0, stop - depth)), (0, 0), (0, 0)))
        gt = crop_xy_v2(target[z].astype(np.float32), cx, cy, CROP)
        slab_aug, gt_aug = augment_patch(slab, gt, rng)
        x[index] = slab_aug.reshape(-1, CROP, CROP)
        y[index, 0] = gt_aug
    return x, y


@torch.inference_mode()
def predict_original_v2(volume: VolumeV2, model, device, autocast_dtype, threshold, use_tta=False):
    images = torch.from_numpy(volume.images).to(device)
    depth, width, height = images.shape[1:]
    inputs = torch.nn.functional.pad(images, (0, -height % 16, 0, -width % 16, RADIUS, RADIUS))
    windows = inputs.unfold(1, SLICES, 1).permute(1, 0, 4, 2, 3)
    w, h = inputs.shape[-2:]
    batch_size = min(16, max(1, (12 * 176 * 176) // (w * h)))
    result = torch.empty((depth, width, height), dtype=torch.bool, device=device)
    logit_cutoff = float(np.log(threshold / (1.0 - threshold)))
    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        x = windows[start:end].reshape(end - start, -1, w, h).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=autocast_dtype):
            logits = model(x).float()
            if use_tta:
                l1 = torch.flip(model(torch.flip(x, [-1])).float(), [-1])
                l2 = torch.flip(model(torch.flip(x, [-2])).float(), [-2])
                l3 = torch.flip(model(torch.flip(x, [-2, -1])).float(), [-2, -1])
                logits = 0.25 * (logits + l1 + l2 + l3)
        if logits.shape != (end - start, 1, w, h) or not torch.isfinite(logits).all().item():
            raise ValueError(f"{volume.case.exam_id}: invalid logits on slices {start}:{end}")
        result[start:end] = logits[:, 0, :width, :height] >= logit_cutoff

    interim = np.moveaxis(result.cpu().numpy().astype(np.uint8), 0, -1)
    return resample_xyz(interim, volume.working_affine, volume.reference.shape,
                        volume.reference.affine, order=0), depth


def create_model_and_opt(device, total_steps: int, warmup_steps: int):
    source_sha = verified_checkpoint_sha256()
    source = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    source["stem.0.weight"][:, T2_CHANNELS].zero_()
    digest = hashlib.sha256()
    for name, tensor in sorted(source.items()):
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}\n".encode())
        digest.update(tensor.contiguous().numpy().tobytes())

    model = build_hrnet_w32(attention_ratio=None)
    load = model.load_state_dict(source, strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise ValueError("Incomplete initial checkpoint")
    model.deep_supervision = False
    model.to(device, memory_format=torch.channels_last).eval()

    layers = [p for key, p in model.named_parameters() if not key.startswith("deep_supervision_layers.")]
    adapted = [model.stem[0].weight, *model.aux_head.parameters()]
    ids = {id(p) for p in adapted}
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in layers if id(p) not in ids], "lr": BACKBONE_LR},
         {"params": adapted, "lr": ADAPTED_LR}],
        weight_decay=WEIGHT_DECAY, foreach=True,
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.1, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return model, optimizer, scheduler, layers, source_sha, digest.hexdigest()


def build_config(device, source_sha, initial_sha, train, validation):
    cfg = configuration(device)
    cfg["code_sha256"]["retrain_v2_finetuned.py"] = sha256(ROOT / "retrain_v2_finetuned.py")
    cfg["code_sha256"]["retrain_balanced_loss.py"] = sha256(ROOT / "retrain_balanced_loss.py")
    cfg["initialization"] = {
        "file": str(CHECKPOINT.relative_to(PROJECT)),
        "sha256": source_sha,
        "shared_effective_state_sha256": initial_sha,
    }
    cfg["training"].update({
        "loss": "SymmetricBatchDiceLoss(smooth=1.0) + standard BCEWithLogitsLoss (1:1 unweighted)",
        "lr_schedule": "0.5-epoch linear warmup + Cosine decay to 2% LR",
        "epochs": EPOCHS,
        "patches_per_visit": PATCHES,
        "batch_size": BATCH_SIZE,
        "crop_xy": [CROP, CROP],
        "weight_decay": WEIGHT_DECAY,
        "sampler": "50% instance-balanced ET lesions; 25% hard negatives (L4/L1/L2/bright-T1c); 25% brain negatives",
        "augmentation": "random 90deg rotations, H/V flips, per-modality intensity scale [0.9,1.1], Gaussian noise 0.05",
    })
    cfg["preprocessing"].update({
        "working_spacing_mm": list(SPACING),
    })
    cfg["cohorts"] = {
        "train_patients": len({c.patient_id for c in train}), "train_visits": len(train),
        "validation_patients": len({c.patient_id for c in validation}), "validation_visits": len(validation),
    }
    return cfg


def train_epoch(model, optimizer, scheduler, layers, train, device, workers, epoch, start, steps, epochs, out, cfg_sha):
    dice_loss = SymmetricBatchDiceLoss(smooth=1.0)
    bce_loss = nn.BCEWithLogitsLoss()
    order = np.random.default_rng(np.random.SeedSequence([SEED, epoch - 1])).permutation(len(train))
    schedule = [train[i] for i in order]
    begin = len(steps)
    started = perf_counter()
    report_progress(out, "train", start, len(train), started, epoch=epoch, optimizer_steps=len(steps))
    torch.cuda.reset_peak_memory_stats(device)

    for index, volume in enumerate(parallel_volumes_v2(schedule[start:], workers), start):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index, epoch - 1]))
        inputs, target = sample_training_patches_v2(volume, PATCHES, rng)
        for offset in range(0, PATCHES, BATCH_SIZE):
            x = torch.from_numpy(inputs[offset:offset + BATCH_SIZE]).to(device, memory_format=torch.channels_last)
            y = torch.from_numpy(target[offset:offset + BATCH_SIZE]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            logits_f = logits.float()
            d_val = dice_loss(logits_f, y)
            b_val = bce_loss(logits_f, y)
            loss = d_val + b_val
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, visit {index + 1}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(layers, CLIP_NORM, error_if_nonfinite=True, foreach=True)
            optimizer.step()
            scheduler.step()
            steps.append({
                "epoch": epoch,
                "step": len(steps) + 1,
                "exam_id": volume.case.exam_id,
                "patches": len(y),
                "positive_patches": int(np.count_nonzero(target[offset:offset + BATCH_SIZE].any(axis=(1, 2, 3)))),
                "loss": loss.item(),
                "dice_loss": d_val.item(),
                "bce_loss": b_val.item(),
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "grad_l2": grad.item(),
            })
        done = index + 1
        if done % 75 == 0:
            atomic_weights(out / "recovery.pth", {
                "config_sha256": cfg_sha, "epoch": epoch, "completed_visits": done,
                "steps": steps, "epoch_summaries": epochs,
                "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            })
        if done == 1 or done % 15 == 0 or done == len(train):
            report_progress(out, "train", done, len(train), started, epoch=epoch,
                            optimizer_steps=len(steps), loss_last=round(steps[-1]["loss"], 4))

    epoch_steps = steps[begin:]
    epochs.append({
        "epoch": epoch,
        "visits": len(train),
        "updates": len(epoch_steps),
        "mean_loss": float(np.mean([r["loss"] for r in epoch_steps])),
        "mean_dice_loss": float(np.mean([r["dice_loss"] for r in epoch_steps])),
        "mean_bce_loss": float(np.mean([r["bce_loss"] for r in epoch_steps])),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    })
    atomic_weights(out / "recovery.pth", {
        "config_sha256": cfg_sha, "epoch": epoch + 1, "completed_visits": 0,
        "steps": steps, "epoch_summaries": epochs,
        "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    })
    write_csv(out / "training_log.csv", steps)
    atomic_json(out / "training_epochs.json", epochs)


def export_validation_v2(volume, model, root, cfg, cfg_sha, model_sha, epoch, device, use_tta=False):
    case = volume.case
    if volume.target is not None:
        raise ValueError("Validation must use images alone")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mask, slices = predict_original_v2(volume, model, device, torch.bfloat16, THRESHOLD, use_tta=use_tta)
    temp = root / f".{case.exam_id}-{uuid4().hex[:8]}"
    meta = {
        "schema_version": 1, "run_id": root.parents[1].name,
        "patient_id": case.patient_id, "exam_id": case.exam_id,
        "split_sha256": SPLIT_HASH, "manifest_sha256": MANIFEST_HASH,
        "task": "enhancing", "git_sha": cfg["team_commit"],
        "upstream_metseg_commit": cfg["metseg_commit"],
        "config_sha256": cfg_sha, "model_version": model_sha,
        "partition": "validation", "dataset_version": "1",
        "epoch": epoch, "tta4": use_tta,
        "input_sha256": {key: case.sha256_by_input[key] for key in TEAM_ORDER},
        "processing": cfg["preprocessing"], "framework_version": cfg["runtime"],
        "working_lps_affine_mm": volume.working_affine.tolist(),
        "working_axial_slices_predicted": slices, "predicted_positive_voxels": int(mask.sum()),
    }
    export(mask, volume.reference, temp, meta)
    saved = nib.load(temp / "seg.nii.gz")
    require_mm(saved, f"{case.exam_id} output")
    if not same_grid(saved, volume.reference) or saved.get_data_dtype() != np.dtype("uint8"):
        raise ValueError(f"{case.exam_id}: output is not a binary native-T1c mask")
    temp.replace(root / case.exam_id)


def evaluate_epoch_v2(model, validation, out, epoch, cfg, cfg_sha, executor, device, workers, use_tta=False, suffix=""):
    epoch_dir = out / (f"epoch_{epoch:02d}" + suffix)
    epoch_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"epoch_{epoch:02d}" / "checkpoint.pth"
    if not ckpt.is_file():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        atomic_weights(ckpt, {
            "config_sha256": cfg_sha, "epoch": epoch,
            "attention_ratio": None, "positive_raw_label": 3,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        })
    model_sha = sha256(ckpt)
    (epoch_dir / "predictions").mkdir(exist_ok=True)

    check = TeamEvaluation(executor, {"v2": epoch_dir}, validation)
    owners = {c.exam_id: i for i, g in enumerate(check.shards) for c in g}
    remaining = [c for c in validation if not saved_prediction(c, epoch_dir / "predictions", model_sha)]
    by_group = {}
    for c in remaining:
        by_group[owners[c.exam_id]] = by_group.get(owners[c.exam_id], 0) + 1
    for i in range(len(check.shards)):
        if by_group.get(i, 0) == 0:
            check.enqueue(i)

    started = perf_counter()
    done = len(validation) - len(remaining)
    for volume in parallel_volumes_v2(remaining, workers):
        export_validation_v2(volume, model, epoch_dir / "predictions", cfg, cfg_sha, model_sha, epoch, device, use_tta=use_tta)
        done += 1
        idx = owners[volume.case.exam_id]
        by_group[idx] -= 1
        if by_group[idx] == 0:
            check.enqueue(idx)
        if done == 1 or done % 15 == 0 or done == len(validation):
            report_progress(out, f"validation{suffix}", done, len(validation), started, epoch=epoch)
    check.finish(block=False)
    return check, model_sha


def run_smoke_check(train, validation, device):
    sample_train = next(c for c in train if c.exam_id == "<train-exam-3>")
    vol_t = load_volume_v2(sample_train)
    rng = np.random.default_rng(42)
    x, y = sample_training_patches_v2(vol_t, PATCHES, rng)
    assert x.shape == (PATCHES, 20, CROP, CROP) and y.shape == (PATCHES, 1, CROP, CROP)
    assert vol_t.lesion_coords and vol_t.hard_neg_coords is not None

    model, opt, sched, layers, _, _ = create_model_and_opt(device, 100, 10)
    dice = SymmetricBatchDiceLoss(smooth=1.0)
    bce = nn.BCEWithLogitsLoss()
    torch.cuda.reset_peak_memory_stats(device)
    for off in range(0, PATCHES, BATCH_SIZE):
        bx = torch.from_numpy(x[off:off + BATCH_SIZE]).to(device, memory_format=torch.channels_last)
        by = torch.from_numpy(y[off:off + BATCH_SIZE]).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(bx)
        loss = dice(logits.float(), by) + bce(logits.float(), by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layers, CLIP_NORM, error_if_nonfinite=True, foreach=True)
        opt.step()
        sched.step()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    vol_v = load_volume_v2(validation[0])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mask, _ = predict_original_v2(vol_v, model, device, torch.bfloat16, THRESHOLD, use_tta=True)
    assert mask.shape == vol_v.reference.shape
    print(json.dumps({
        "smoke_check": "passed",
        "train_shape": list(vol_t.images.shape),
        "lesions_found": len(vol_t.lesion_coords),
        "hard_neg_candidates": len(vol_t.hard_neg_coords),
        "patch_batch_shape": [BATCH_SIZE, 20, CROP, CROP],
        "peak_vram_gb": round(peak_gb, 2),
        "val_mask_shape": list(mask.shape),
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/met_seg/v2_finetuned_070mm")
    parser.add_argument("--smoke-check", action="store_true")
    parser.add_argument("--load-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cuda", gpu)

    train, validation = protocol_cases()
    if args.smoke_check:
        run_smoke_check(train, validation, device)
        return

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    total_steps = EPOCHS * len(train) * BATCHES_PER_VISIT
    warmup_steps = int(0.5 * len(train) * BATCHES_PER_VISIT)
    model, optimizer, scheduler, layers, source_sha, initial_sha = create_model_and_opt(
        device, total_steps, warmup_steps
    )
    cfg = build_config(device, source_sha, initial_sha, train, validation)
    cfg_path = out / "run_config.json"
    if cfg_path.is_file():
        if json.loads(cfg_path.read_text(encoding="utf-8")) != cfg:
            raise ValueError("Existing directory has different run_config.json")
    else:
        atomic_json(cfg_path, cfg)
    cfg_sha = sha256(cfg_path)

    start_epoch, start_visit, steps, epochs = 1, 0, [], []
    rec_path = out / "recovery.pth"
    if rec_path.is_file():
        rec = torch.load(rec_path, map_location="cpu", weights_only=True)
        if rec["config_sha256"] != cfg_sha:
            raise ValueError("Recovery config mismatch")
        model.load_state_dict(rec["state_dict"], strict=True)
        optimizer.load_state_dict(rec["optimizer"])
        scheduler.load_state_dict(rec["scheduler"])
        start_epoch = rec["epoch"]
        start_visit = rec["completed_visits"]
        steps = rec["steps"]
        epochs = rec["epoch_summaries"]

    checks = {}
    with ThreadPoolExecutor(max_workers=args.eval_workers) as executor:
        for epoch in range(start_epoch, EPOCHS + 1):
            visit = start_visit if epoch == start_epoch else 0
            train_epoch(model, optimizer, scheduler, layers, train, device, args.load_workers,
                        epoch, visit, steps, epochs, out, cfg_sha)
            torch.cuda.empty_cache()
            if epoch in EVAL_EPOCHS:
                checks[epoch], _ = evaluate_epoch_v2(
                    model, validation, out, epoch, cfg, cfg_sha, executor, device, args.load_workers, use_tta=False
                )
        results = []
        for epoch in EVAL_EPOCHS:
            if epoch not in checks:
                epoch_dir = out / f"epoch_{epoch:02d}"
                checks[epoch] = TeamEvaluation(executor, {"v2": epoch_dir}, validation)
            report = checks[epoch].finish()["v2"]
            validate_report(report, validation)
            macro = report["patient_macro"]
            results.append({
                "epoch": epoch,
                "tta4": False,
                **{k: macro[k] for k in METRICS},
                "matched_lesions": sum(v["matched_lesions"] for v in report["visits"]),
                "truth_lesions": sum(v["truth_lesions"] for v in report["visits"]),
                "checkpoint_sha256": sha256(out / f"epoch_{epoch:02d}" / "checkpoint.pth"),
            })

        best = max(results, key=lambda r: r["dice"])
        best_epoch = best["epoch"]
        best_ckpt = torch.load(out / f"epoch_{best_epoch:02d}" / "checkpoint.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        tta_check, _ = evaluate_epoch_v2(
            model, validation, out, best_epoch, cfg, cfg_sha, executor, device, args.load_workers,
            use_tta=True, suffix="_tta4"
        )
        tta_report = tta_check.finish()["v2"]
        validate_report(tta_report, validation)
        tmacro = tta_report["patient_macro"]
        results.append({
            "epoch": best_epoch,
            "tta4": True,
            **{k: tmacro[k] for k in METRICS},
            "matched_lesions": sum(v["matched_lesions"] for v in tta_report["visits"]),
            "truth_lesions": sum(v["truth_lesions"] for v in tta_report["visits"]),
            "checkpoint_sha256": best["checkpoint_sha256"],
        })

    summary = {"status": "complete", "run_id": out.name, "config_sha256": cfg_sha, "results": results}
    atomic_json(out / "summary.json", summary)
    write_csv(out / "comparison.csv", results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
