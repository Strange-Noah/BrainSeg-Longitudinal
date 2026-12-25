"""Anatomy pretraining of Met-Seg HRNet-W32 on FastSurfer pseudo-labels (advisor suggestion, 2026-11-30).

The same network as Met-Seg V2 is trained for a few epochs to segment normal brain anatomy
(25 classes, see anatomy_classes.py), then its weights initialise the unchanged V2 metastasis
recipe (finetune_from_anatomy.py). Only Protocol v1 training patients are used; validation and
test patients are never read.

Data: one visit per training patient, the one FastSurfer was run on (smallest tumour burden).
Preprocessing is identical to V2 (0.70 x 0.70 x 1.0 mm LPS working grid, per-visit nonzero
z-score, 2.5D five-slice input, MODEL_ORDER channel layout). Annotated tumour compartments 1-4,
dilated by --ignore-margin-mm, are excluded from the loss because FastSurfer is unreliable there.

Initialisation: the Met-Seg checkpoint exactly as V2 uses it (T2 stem kernels zeroed), with the
final 1x1 classifier (aux_head.3) replaced by a 25-class one. BatchNorm statistics stay frozen
(model.eval()), as in V2.

A few training patients (--holdout) are kept out of the anatomy training to monitor per-class
Dice; they are still used later in metastasis fine-tuning.

Usage:
    python pretrain_anatomy.py --output DIR [--epochs 15]          # full run
    python pretrain_anatomy.py --dry-run 6 --batch-size 2 --memory-fraction 0.4
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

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
import torch.nn.functional as F

from anatomy_classes import CLASS_NAMES, FASTSURFER_TO_CLASS, IGNORE, NUM_CLASSES, map_fastsurfer
from finetune_ucsd import ADAPTED_LR, CLIP_NORM, atomic_json, atomic_weights, report_progress, write_csv
from research.geometry import mask_geometry, require_mm, same_grid
from retrain_v2_finetuned import CROP, SPACING, T1C_MODALITY, T2_CHANNELS, augment_patch, crop_xy_v2
from ucsd_bmets_metseg import (
    MODEL_ORDER, RADIUS, RAS_TO_LPS, SLICES, TEAM_ORDER, normalize_nonzero, protocol_cases, resample_xyz,
)
from verify_hrnet_w32 import CHECKPOINT, build_hrnet_w32, sha256, verified_checkpoint_sha256

LABELS = PROJECT / "outputs" / "anatomy_labels" / "fastsurfer_v2.6.1"
SEED = 42
HEAD = "aux_head.3."


@dataclass
class AnatomyVolume:
    exam_id: str
    images: np.ndarray       # (4, Z, X, Y) float32, MODEL_ORDER
    target: np.ndarray       # (Z, X, Y) uint8 class, IGNORE inside dilated tumour
    class_coords: dict       # class -> (n, 3) int16 working-grid coordinates (subsampled)
    ignored_fraction: float  # of brain voxels


# ----------------------------------------------------------------------------- data

def anatomy_cases(allow_partial, min_coverage=0.30):
    """Training cases on the FastSurfer visit of each patient, with their verified label file.

    Patients whose labels cover less than `min_coverage` of the brain are dropped (QC 2026-11-30:
    only <train-exam-1>, 12.9%, severe motion artefact; partial-FOV scans such as <train-exam-2> at
    59.7% stay).
    """
    train, _ = protocol_cases()  # verifies the frozen split and manifest hashes
    chosen = json.loads((LABELS / "chosen_visits.json").read_text(encoding="utf-8"))
    with (LABELS / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        done = {r["patient_id"]: r for r in csv.DictReader(stream) if r["status"] == "ok"}
    patients = sorted({c.patient_id for c in train})
    if sorted(chosen) != patients:
        raise ValueError("chosen_visits.json does not cover exactly the training patients")
    missing = [p for p in patients if p not in done]
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} training patients have no FastSurfer labels yet, e.g. {missing[:3]}")
    by_exam = {c.exam_id: c for c in train}
    items = []
    for patient in patients:
        if patient not in done:
            continue
        row = done[patient]
        if row["exam_id"] != chosen[patient]["exam_id"]:
            raise ValueError(f"{patient}: manifest exam differs from chosen visit")
        if float(row["brain_coverage"]) < min_coverage:
            continue
        items.append((by_exam[row["exam_id"]], LABELS / "native" / row["native_file"], row["native_sha256"]))
    return items


def load_anatomy_volume(item, ignore_margin_mm, max_coords=4000, seed=SEED):
    case, label_path, label_sha = item
    if sha256(label_path) != label_sha:
        raise ValueError(f"{case.exam_id}: anatomy label file differs from manifest")
    reference = nib.load(case.verified_path("T1c"))
    require_mm(reference, f"{case.exam_id} T1c")
    shape, ras_affine = vox2out_vox((reference.shape, reference.affine), SPACING)
    affine = ras_affine @ inv_ornt_aff(RAS_TO_LPS, shape)

    # Image preprocessing identical to retrain_v2_finetuned.load_volume_v2.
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

    anatomy = nib.load(label_path)
    if not same_grid(anatomy, reference):
        raise ValueError(f"{case.exam_id}: anatomy labels are not on the native T1c grid")
    brain = np.asanyarray(reference.dataobj) != 0
    classes = map_fastsurfer(np.asanyarray(anatomy.dataobj), brain)

    seg = nib.load(case.verified_path("seg"))
    mask_geometry(seg, reference, case.exam_id)
    raw = np.asanyarray(seg.dataobj)
    if not np.isin(raw, [0, 1, 2, 3, 4]).all():
        raise ValueError(f"{case.exam_id}: unexpected source label values")
    tumour = raw > 0
    if tumour.any() and ignore_margin_mm > 0:
        zooms = np.asarray(reference.header.get_zooms()[:3], dtype=float)
        pad = np.ceil(ignore_margin_mm / zooms).astype(int) + 1
        box = ndimage.find_objects(tumour.astype(np.uint8))[0]
        box = tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, p, n in zip(box, pad, tumour.shape))
        tumour[box] = ndimage.distance_transform_edt(~tumour[box], sampling=zooms) <= ignore_margin_mm
    classes[tumour] = IGNORE
    ignored_fraction = float(np.count_nonzero(tumour & brain) / max(1, brain.sum()))

    working = resample_xyz(classes, reference.affine, shape, affine, order=0)
    target = np.ascontiguousarray(np.moveaxis(working, -1, 0)).astype(np.uint8)

    rng = np.random.default_rng(np.random.SeedSequence([seed, int(case.exam_id[5:9])]))
    flat = target.ravel()
    candidates = np.flatnonzero((flat > 0) & (flat != IGNORE))
    if len(candidates) > 200_000:
        candidates = rng.choice(candidates, 200_000, replace=False)
    values = flat[candidates]
    class_coords = {}
    for cls in np.unique(values):
        picked = candidates[values == cls]
        if len(picked) > max_coords:
            picked = rng.choice(picked, max_coords, replace=False)
        class_coords[int(cls)] = np.stack(np.unravel_index(picked, target.shape), 1).astype(np.int16)
    return AnatomyVolume(case.exam_id, images, target, class_coords, ignored_fraction)


def parallel_volumes(items, workers, margin):
    remaining = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(load_anatomy_volume, item, margin)
                        for item in [next(remaining) for _ in range(min(workers, len(items)))])
        while pending:
            volume = pending.popleft().result()
            following = next(remaining, None)
            if following is not None:
                pending.append(pool.submit(load_anatomy_volume, following, margin))
            yield volume


def sample_patches(volume, count, rng):
    """Half class-balanced centres (uniform over present classes), half random brain voxels."""
    images, target = volume.images, volume.target
    depth, width, height = target.shape
    t1c = images[T1C_MODALITY]
    signal = np.count_nonzero(t1c, axis=(1, 2))
    slices = np.flatnonzero(signal >= max(1, int(signal.max() / 4)))
    classes = sorted(volume.class_coords)
    specs = []
    for index in range(count):
        if index % 2 == 0 and classes:
            coords = volume.class_coords[classes[int(rng.integers(len(classes)))]]
            z, cx, cy = (int(v) for v in coords[int(rng.integers(len(coords)))])
        else:
            z = int(rng.choice(slices))
            xs, ys = np.nonzero(t1c[z])
            pick = int(rng.integers(len(xs)))
            cx, cy = int(xs[pick]), int(ys[pick])
        specs.append((z, cx, cy))
    rng.shuffle(specs)

    x = np.empty((count, len(MODEL_ORDER) * SLICES, CROP, CROP), dtype=np.float32)
    y = np.empty((count, CROP, CROP), dtype=np.int64)
    for index, (z, cx, cy) in enumerate(specs):
        cx = int(np.clip(cx + rng.integers(-24, 25), 0, width - 1))
        cy = int(np.clip(cy + rng.integers(-24, 25), 0, height - 1))
        start, stop = z - RADIUS, z + RADIUS + 1
        slab = crop_xy_v2(images[:, max(0, start):min(stop, depth)], cx, cy, CROP)
        if start < 0 or stop > depth:
            slab = np.pad(slab, ((0, 0), (max(0, -start), max(0, stop - depth)), (0, 0), (0, 0)))
        gt = crop_xy_v2(target[z], cx, cy, CROP)  # zero padding = outside_brain
        slab, gt = augment_patch(slab, gt, rng)
        x[index] = slab.reshape(-1, CROP, CROP)
        y[index] = gt
    return x, y


# ----------------------------------------------------------------------------- model

def initial_metseg_state():
    """Met-Seg checkpoint exactly as V2 starts from it: T2 stem kernels zeroed."""
    source_sha = verified_checkpoint_sha256()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    state["stem.0.weight"][:, T2_CHANNELS].zero_()
    return state, source_sha


def build_anatomy_model(num_classes=NUM_CLASSES, seed=SEED):
    state, source_sha = initial_metseg_state()
    model = build_hrnet_w32(attention_ratio=None)
    load = model.load_state_dict(state, strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise ValueError("Incomplete Met-Seg checkpoint")
    old = model.aux_head[3]
    torch.manual_seed(seed)
    model.aux_head[3] = nn.Conv2d(old.in_channels, num_classes, old.kernel_size,
                                  stride=old.stride, padding=old.padding, bias=old.bias is not None)
    model.deep_supervision = False
    return model, source_sha


def make_optimizer(model, args, total_steps, warmup_steps):
    head = list(model.aux_head[3].parameters())
    adapted = [model.stem[0].weight, *[p for m in list(model.aux_head)[:3] for p in m.parameters()]]
    special = {id(p) for p in head + adapted}
    trained = [p for key, p in model.named_parameters() if not key.startswith("deep_supervision_layers.")]
    backbone = [p for p in trained if id(p) not in special]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr},
         {"params": adapted, "lr": args.adapted_lr},
         {"params": head, "lr": args.head_lr}],
        weight_decay=args.weight_decay, foreach=True,
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.1, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), trained


def anatomy_loss(logits, y, dice_weight):
    """Cross-entropy plus batch soft Dice over foreground classes present in the batch, ignoring IGNORE."""
    ce = F.cross_entropy(logits, y, ignore_index=IGNORE)
    valid = (y != IGNORE).unsqueeze(1)
    probs = logits.softmax(1) * valid
    onehot = F.one_hot(torch.where(y == IGNORE, 0, y), logits.shape[1]).permute(0, 3, 1, 2).float() * valid
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    present[0] = False
    dice = (1 - (2 * inter + 1) / (denom + 1))[present].mean() if present.any() else ce.new_zeros(())
    return ce + dice_weight * dice, ce, dice


@torch.inference_mode()
def predict_classes(volume, model, device, batch_size=4):
    images = torch.from_numpy(volume.images).to(device)
    depth, width, height = images.shape[1:]
    inputs = F.pad(images, (0, -height % 16, 0, -width % 16, RADIUS, RADIUS))
    windows = inputs.unfold(1, SLICES, 1).permute(1, 0, 4, 2, 3)
    w, h = inputs.shape[-2:]
    result = torch.empty((depth, width, height), dtype=torch.uint8, device=device)
    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        x = windows[start:end].reshape(end - start, -1, w, h).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        result[start:end] = logits[:, :, :width, :height].argmax(1).to(torch.uint8)
    return result.cpu().numpy()


def class_dice(prediction, target):
    valid = target != IGNORE
    scores = {}
    for cls in range(1, NUM_CLASSES):
        truth = (target == cls) & valid
        if not truth.any():
            continue
        pred = (prediction == cls) & valid
        scores[CLASS_NAMES[cls]] = 2.0 * np.count_nonzero(pred & truth) / (np.count_nonzero(pred) + truth.sum())
    return scores


def evaluate(model, holdout, device, workers, margin):
    per_volume = []
    for volume in parallel_volumes(holdout, workers, margin):
        per_volume.append(class_dice(predict_classes(volume, model, device), volume.target))
    names = sorted({k for d in per_volume for k in d}, key=CLASS_NAMES.index)
    mean = {k: float(np.mean([d[k] for d in per_volume if k in d])) for k in names}
    return {"mean_foreground_dice": float(np.mean(list(mean.values()))), "per_class": mean}


# ----------------------------------------------------------------------------- run

def split_holdout(items, count):
    order = np.random.default_rng(SEED).permutation(len(items))
    held = sorted(int(i) for i in order[:count])
    return [items[i] for i in range(len(items)) if i not in held], [items[i] for i in held]


def configuration(args, device, source_sha, train, holdout):
    return {
        "purpose": "anatomy pretraining for Met-Seg HRNet-W32 (advisor suggestion 2026-11-30)",
        "anatomy_source": {
            "tool": "FastSurfer v2.6.1 (deepmi/fastsurfer:cu132-v2.6.1), aparc.DKTatlas+aseg.deep.mgz, "
                    "--seg_only --vox_size 1 on T1n, nearest-neighbour to native T1c",
            "manifest_sha256": sha256(LABELS / "manifest.csv"),
            "chosen_visits_sha256": sha256(LABELS / "chosen_visits.json"),
        },
        "classes": list(CLASS_NAMES),
        "fastsurfer_to_class": {str(k): v for k, v in sorted(FASTSURFER_TO_CLASS.items())},
        "min_brain_coverage": args.min_coverage,
        "ignore": f"annotated labels 1-4 dilated by {args.ignore_margin_mm} mm (Euclidean, native grid)",
        "initialization": {"file": str(CHECKPOINT.relative_to(PROJECT)), "sha256": source_sha,
                           "modification": "T2 stem kernels zeroed (as V2); aux_head.3 replaced by "
                                           f"{NUM_CLASSES}-class 1x1 conv, seed {SEED}"},
        "training": {
            "epochs": args.epochs, "patches_per_visit": args.patches, "batch_size": args.batch_size,
            "crop_xy": [CROP, CROP], "loss": f"CE(ignore {IGNORE}) + {args.dice_weight} x batch soft Dice "
                                             "(foreground classes present in batch)",
            "sampler": "50% class-balanced centres (uniform over present classes), 50% random brain voxels; "
                       "jitter <= 24 voxels",
            "augmentation": "as V2: 90deg rotations, H/V flips, intensity scale [0.9,1.1], noise 0.05",
            "optimizer": "AdamW", "weight_decay": args.weight_decay, "backbone_lr": args.backbone_lr,
            "stem_and_aux_head_lr": args.adapted_lr, "new_classifier_lr": args.head_lr,
            "lr_schedule": "0.5-epoch linear warmup + cosine decay to 2%", "gradient_clip_l2": CLIP_NORM,
            "batch_norm_running_stats": "frozen", "mixed_precision": "bfloat16, FP32 loss", "seed": SEED,
            "memory_fraction": args.memory_fraction,
        },
        "preprocessing": {"working_spacing_mm": list(SPACING), "working_orientation": "LPS",
                          "model_modality_order": list(MODEL_ORDER), "normalization": "per-visit nonzero z-score",
                          "slice_offsets": list(range(-RADIUS, RADIUS + 1))},
        "cohort": {"train_exams": [i[0].exam_id for i in train], "holdout_exams": [i[0].exam_id for i in holdout],
                   "partition": "Protocol v1 train only"},
        "code_sha256": {name: sha256(ROOT / name) for name in (
            "pretrain_anatomy.py", "anatomy_classes.py", "retrain_v2_finetuned.py",
            "ucsd_bmets_metseg.py", "verify_hrnet_w32.py")},
        "runtime": {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "numpy": np.__version__, "python": sys.version.split()[0]},
    }


def train_epoch(model, optimizer, scheduler, trained, items, args, device, epoch, start, steps, out, cfg_sha):
    order = np.random.default_rng(np.random.SeedSequence([SEED, epoch - 1])).permutation(len(items))
    schedule = [items[i] for i in order]
    started = perf_counter()
    begin = len(steps)
    for index, volume in enumerate(parallel_volumes(schedule[start:], args.load_workers, args.ignore_margin_mm), start):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index, epoch - 1]))
        inputs, target = sample_patches(volume, args.patches, rng)
        for offset in range(0, args.patches, args.batch_size):
            x = torch.from_numpy(inputs[offset:offset + args.batch_size]).to(device, memory_format=torch.channels_last)
            y = torch.from_numpy(target[offset:offset + args.batch_size]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss, ce, dice = anatomy_loss(logits.float(), y, args.dice_weight)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, visit {index + 1}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trained, CLIP_NORM, error_if_nonfinite=True, foreach=True)
            optimizer.step()
            scheduler.step()
            steps.append({"epoch": epoch, "step": len(steps) + 1, "exam_id": volume.exam_id,
                          "loss": loss.item(), "ce": ce.item(), "dice_loss": dice.item(),
                          "lr_backbone": optimizer.param_groups[0]["lr"], "grad_l2": grad.item()})
        done = index + 1
        if out is not None and (done % 50 == 0 or done == len(items)):
            atomic_weights(out / "recovery.pth", {
                "config_sha256": cfg_sha, "epoch": epoch, "completed_visits": done, "steps": steps,
                "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()})
        if out is not None and (done == 1 or done % 15 == 0 or done == len(items)):
            report_progress(out, "anatomy_train", done, len(items), started, epoch=epoch,
                            optimizer_steps=len(steps), loss_last=round(steps[-1]["loss"], 4))
    return steps[begin:]


def dry_run(args, device):
    items = anatomy_cases(True, args.min_coverage)
    train, holdout = split_holdout(items, min(args.holdout, max(0, len(items) - 2)))
    print(f"labelled training patients available: {len(items)}")
    t0 = perf_counter()
    volume = load_anatomy_volume(train[0], args.ignore_margin_mm)
    load_s = perf_counter() - t0
    counts = np.bincount(volume.target[volume.target != IGNORE], minlength=NUM_CLASSES)
    x, y = sample_patches(volume, args.patches, np.random.default_rng(0))
    assert x.shape == (args.patches, 20, CROP, CROP) and y.shape == (args.patches, CROP, CROP)

    model, source_sha = build_anatomy_model()
    model.to(device, memory_format=torch.channels_last).eval()
    steps_total = max(1, args.dry_run)
    optimizer, scheduler, trained = make_optimizer(model, args, steps_total, 0)
    torch.cuda.reset_peak_memory_stats(device)
    losses = []
    xb = torch.from_numpy(x[:args.batch_size]).to(device, memory_format=torch.channels_last)
    yb = torch.from_numpy(y[:args.batch_size]).to(device)
    for _ in range(steps_total):  # same batch repeatedly: the loss must fall
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        loss, ce, dice = anatomy_loss(logits.float(), yb, args.dice_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, CLIP_NORM, error_if_nonfinite=True, foreach=True)
        optimizer.step()
        scheduler.step()
        losses.append(round(loss.item(), 4))
    train_peak = torch.cuda.max_memory_allocated(device) / 2**30
    prediction = predict_classes(volume, model, device)
    assert prediction.shape == volume.target.shape
    bn_frozen = all(not m.training for m in model.modules())
    print(json.dumps({
        "dry_run": "passed", "exam": volume.exam_id, "volume_load_seconds": round(load_s, 1),
        "working_shape": list(volume.target.shape), "ignored_brain_fraction": round(volume.ignored_fraction, 4),
        "classes_present": int((counts[1:] > 0).sum()), "logits_shape": list(logits.shape),
        "losses": losses, "train_peak_vram_gb": round(train_peak, 2),
        "inference_peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "batchnorm_frozen": bn_frozen, "train_holdout_sizes": [len(train), len(holdout)],
    }, indent=2), flush=True)
    if args.save_dry_run:
        atomic_weights(args.save_dry_run, {"dry_run": True, "classes": list(CLASS_NAMES),
                                           "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "met_seg" / "anatomy_pretrain_v1")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--adapted-lr", type=float, default=ADAPTED_LR)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--ignore-margin-mm", type=float, default=3.0)
    parser.add_argument("--holdout", type=int, default=10)
    parser.add_argument("--min-coverage", type=float, default=0.30, help="drop patients whose labels cover less of the brain")
    parser.add_argument("--load-workers", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, help="cap this process's share of GPU memory")
    parser.add_argument("--dry-run", type=int, metavar="STEPS", help="few steps on one volume, nothing written")
    parser.add_argument("--save-dry-run", type=Path, help="with --dry-run: save the weights (for launcher checks)")
    args = parser.parse_args()
    if args.patches % args.batch_size:
        raise ValueError("--patches must be a multiple of --batch-size")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cuda", gpu)
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    if args.dry_run:
        dry_run(args, device)
        return

    train, holdout = split_holdout(anatomy_cases(False, args.min_coverage), args.holdout)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    per_epoch = len(train) * (args.patches // args.batch_size)
    model, source_sha = build_anatomy_model()
    model.to(device, memory_format=torch.channels_last).eval()
    optimizer, scheduler, trained = make_optimizer(model, args, args.epochs * per_epoch, per_epoch // 2)

    cfg = configuration(args, device, source_sha, train, holdout)
    cfg_path = out / "run_config.json"
    if cfg_path.is_file():
        previous = json.loads(cfg_path.read_text(encoding="utf-8"))
        previous["runtime"], previous["training"]["memory_fraction"] = cfg["runtime"], args.memory_fraction
        if previous != cfg:
            raise ValueError("Existing output directory has a different run_config.json")
    else:
        atomic_json(cfg_path, cfg)
    cfg_sha = sha256(cfg_path)

    start_epoch, start_visit, steps, history = 1, 0, [], []
    if (out / "recovery.pth").is_file():
        rec = torch.load(out / "recovery.pth", map_location="cpu", weights_only=True)
        if rec["config_sha256"] != cfg_sha:
            raise ValueError("Recovery config mismatch")
        model.load_state_dict(rec["state_dict"], strict=True)
        optimizer.load_state_dict(rec["optimizer"])
        scheduler.load_state_dict(rec["scheduler"])
        # A recovery saved at the end of an epoch resumes with zero visits left: holdout check and checkpoint only.
        start_epoch, start_visit, steps = rec["epoch"], rec["completed_visits"], rec["steps"]
    if (out / "epochs.json").is_file():
        history = [h for h in json.loads((out / "epochs.json").read_text(encoding="utf-8")) if h["epoch"] < start_epoch]

    for epoch in range(start_epoch, args.epochs + 1):
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        train_epoch(model, optimizer, scheduler, trained, train, args, device, epoch,
                    start_visit if epoch == start_epoch else 0, steps, out, cfg_sha)
        epoch_steps = [s for s in steps if s["epoch"] == epoch]
        torch.cuda.empty_cache()
        report_progress(out, "anatomy_holdout", 0, len(holdout), perf_counter(), epoch=epoch)
        scores = evaluate(model, holdout, device, args.load_workers, args.ignore_margin_mm)
        checkpoint = out / f"epoch_{epoch:02d}.pth"
        atomic_weights(checkpoint, {"config_sha256": cfg_sha, "epoch": epoch, "classes": list(CLASS_NAMES),
                                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}})
        history.append({
            "epoch": epoch, "updates": len(epoch_steps),
            "mean_loss": float(np.mean([s["loss"] for s in epoch_steps])) if epoch_steps else None,
            "mean_ce": float(np.mean([s["ce"] for s in epoch_steps])) if epoch_steps else None,
            "holdout_mean_foreground_dice": scores["mean_foreground_dice"], "holdout_per_class_dice": scores["per_class"],
            "elapsed_seconds": round(perf_counter() - started, 1),
            "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
            "checkpoint_sha256": sha256(checkpoint),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        atomic_json(out / "epochs.json", history)
        write_csv(out / "training_log.csv", steps)
        print(f"epoch {epoch}: loss {history[-1]['mean_loss']:.4f}, holdout Dice "
              f"{scores['mean_foreground_dice']:.3f}", flush=True)

    final = out / f"epoch_{args.epochs:02d}.pth"
    atomic_json(out / "summary.json", {"status": "complete", "final_checkpoint": final.name,
                                       "final_checkpoint_sha256": sha256(final), "config_sha256": cfg_sha,
                                       "epochs": history})


if __name__ == "__main__":
    main()
