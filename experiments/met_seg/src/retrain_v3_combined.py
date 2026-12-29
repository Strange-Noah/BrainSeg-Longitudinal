"""Met-Seg V3: V2 recipe plus anatomy-pretrained initialisation, 3D shape priors, prior-visit inputs
and vessel/dural hard negatives, combined in one run because of the time budget (2026-11-30).

Everything not listed here is retrain_v2_finetuned.py unchanged (0.70 mm LPS grid, CROP 224,
batch 8, 32 patches/visit, 6 epochs, SymmetricBatchDice + BCE, AdamW, schedule, frozen BN,
validation at epochs 2/4/6 with threshold 0.5, TTA4 on the best epoch, team evaluator).

Input: 8 "modalities" x 5 slices = 40 channels, modality-major:
    0-3  T2, T1c, T1, FLAIR                (MODEL_ORDER, as V2)
    4    TUBE   Hessian vessel measure of the current T1c (hessian_prior.py), x FEATURE_SCALE
    5    BLOB   Hessian blob measure of the current T1c, x FEATURE_SCALE
    6    PRIOR_T1c  previous visit's T1c (same patient grid, same normalisation); zeros on visit 1
    7    PRIOR_ET   previous visit's enhancing mask (label 3); see --prior-mask
The first 20 stem kernels come from the anatomy checkpoint, the 20 new ones start at zero.

Prior-visit mask: training uses the previous visit's annotation, dropped with probability
PRIOR_MASK_DROPOUT (and the whole prior with PRIOR_DROPOUT) so the model also works without it.
Validation default is --prior-mask none (channel zero: fully automatic, comparable with V2);
--prior-gt-eval EPOCH re-scores a saved epoch with the previous visit's reviewed annotation.

Hard negatives (training only): the V2 pool (labels 4/1/2, bright T1c) plus a new pool of bright
T1c voxels (z >= 1) that are tubular (TUBE >= 0.3, vessels) or lie in the 4 mm brain-surface band
outside every FastSurfer label (meninges/dural remnants), both >= 3 mm from annotated ET.
Patch mix per visit with lesions: 50% ET, 18.75% V2 hard negatives, 18.75% vessel/dural, 12.5%
brain negatives.

Usage:
    python retrain_v3_combined.py --anatomy-checkpoint PATH [--output DIR]
    python retrain_v3_combined.py --anatomy-checkpoint PATH --self-test
    python retrain_v3_combined.py --anatomy-checkpoint PATH --prior-gt-eval 6
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

import retrain_v2_finetuned as v2  # noqa: E402  (sets up the remaining import paths)
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from finetune_from_anatomy import binary_state_from_anatomy, state_digest  # noqa: E402
from hessian_prior import SIGMAS_MM, dilate, shape_features, surface_band  # noqa: E402
from research.geometry import mask_geometry, require_mm, same_grid  # noqa: E402
from ucsd_bmets_metseg import MODEL_ORDER, SLICES, normalize_nonzero, resample_xyz  # noqa: E402
from verify_hrnet_w32 import build_hrnet_w32, sha256  # noqa: E402

EXTRA = ("TUBE", "BLOB", "PRIOR_T1c", "PRIOR_ET")
MODALITIES = (*MODEL_ORDER, *EXTRA)
CHANNELS = len(MODALITIES) * SLICES
TUBE, BLOB, PRIOR_IMAGE, PRIOR_MASK = (MODALITIES.index(n) for n in EXTRA)
MR_LIKE = [MODALITIES.index(n) for n in (*MODEL_ORDER, "PRIOR_T1c")]  # get intensity augmentation
FEATURE_SCALE = 3.0
SPACING_ZXY = (v2.SPACING[2], v2.SPACING[0], v2.SPACING[1])
PRIOR_MASK_DROPOUT = 0.5
PRIOR_DROPOUT = 0.1
VESSEL_TUBE_MIN = 0.3
BRIGHT_Z = 1.0
GUARD_MM = 3.0
BAND_MM = 4.0
LABELS = v2.PROJECT / "outputs" / "anatomy_labels" / "fastsurfer_v2.6.1"

STATE = {"prior": {}, "anatomy": {}, "prior_mask": "none", "device": None, "anatomy_ckpt": None, "head": "original"}
ORIGINAL_LOAD = v2.load_volume_v2
ORIGINAL_CONFIG = v2.build_config


# ----------------------------------------------------------------------------- lookups

def build_lookups(train, validation, min_coverage=0.30):
    by_patient = {}
    for case in [*train, *validation]:
        by_patient.setdefault(case.patient_id, []).append(case)
    prior = {}
    for cases in by_patient.values():
        cases = sorted(cases, key=lambda c: c.exam_id)
        for previous, current in zip([None, *cases[:-1]], cases):
            prior[current.exam_id] = previous
    anatomy = {}
    with (LABELS / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] == "ok" and float(row["brain_coverage"]) >= min_coverage:
                anatomy[row["patient_id"]] = (LABELS / "native" / row["native_file"], row["native_sha256"])
    STATE["prior"], STATE["anatomy"] = prior, anatomy


# ----------------------------------------------------------------------------- data

def _working(values, source, volume, order):
    shape = (volume.images.shape[2], volume.images.shape[3], volume.images.shape[1])
    return np.ascontiguousarray(np.moveaxis(resample_xyz(values, source.affine, shape, volume.working_affine, order), -1, 0))


def load_volume_v3(case):
    volume = ORIGINAL_LOAD(case)  # V2 images (4, Z, X, Y), target, ET centres, V2 hard negatives
    device = STATE["device"]
    t1c = volume.images[MODEL_ORDER.index("T1c")]
    extra = np.zeros((len(EXTRA), *t1c.shape), dtype=np.float32)
    tube, blob = shape_features(t1c, SPACING_ZXY, device)
    extra[0], extra[1] = tube * FEATURE_SCALE, blob * FEATURE_SCALE

    previous = STATE["prior"].get(case.exam_id)
    if previous is not None:
        source = nib.load(previous.verified_path("T1c"))
        require_mm(source, f"{previous.exam_id} T1c")
        if not same_grid(source, volume.reference):
            raise ValueError(f"{case.exam_id}: previous visit {previous.exam_id} is not on the patient grid")
        values = source.get_fdata(dtype=np.float32, caching="unchanged")
        shape = (t1c.shape[1], t1c.shape[2], t1c.shape[0])
        aligned = resample_xyz(values, source.affine, shape, volume.working_affine, order=1)
        extra[2] = np.moveaxis(normalize_nonzero(aligned, f"{previous.exam_id} T1c"), -1, 0)
        if case.partition == "train" or STATE["prior_mask"] == "gt":
            seg = nib.load(previous.verified_path("seg"))
            mask_geometry(seg, source, previous.exam_id)
            raw = np.asanyarray(seg.dataobj)
            extra[3] = _working((raw == 3).astype(np.uint8), source, volume, 0)
    volume.images = np.concatenate([volume.images, extra])

    volume.vessel_dural_coords = None
    if volume.target is not None:
        guard = dilate(volume.target, GUARD_MM, SPACING_ZXY, device)
        bright = (t1c >= BRIGHT_Z) & ~guard
        pool = bright & (tube >= VESSEL_TUBE_MIN)
        entry = STATE["anatomy"].get(case.patient_id)
        if entry is not None:
            path, digest = entry
            if sha256(path) != digest:
                raise ValueError(f"{case.patient_id}: anatomy label file differs from manifest")
            labels = nib.load(path)
            if not same_grid(labels, volume.reference):
                raise ValueError(f"{case.exam_id}: anatomy labels are not on the patient grid")
            unlabelled = _working((np.asanyarray(labels.dataobj) == 0).astype(np.uint8), labels, volume, 0) > 0
            pool |= bright & unlabelled & surface_band(t1c != 0, BAND_MM, SPACING_ZXY, device)
        if pool.any():
            coords = np.argwhere(pool)
            if len(coords) > 20000:
                coords = coords[:: max(1, len(coords) // 20000)]
            volume.vessel_dural_coords = coords.astype(np.int16)
    return volume


def augment_v3(slab, gt, rng):
    k = int(rng.integers(0, 4))
    if k:
        slab = np.rot90(slab, k=k, axes=(2, 3))
        gt = np.rot90(gt, k=k, axes=(0, 1))
    if rng.random() < 0.5:
        slab, gt = slab[:, :, ::-1, :], gt[::-1, :]
    if rng.random() < 0.5:
        slab, gt = slab[:, :, :, ::-1], gt[:, ::-1]
    slab = np.array(slab, dtype=np.float32)
    mr = slab[MR_LIKE]
    if rng.random() < 0.7:
        scales = rng.uniform(0.9, 1.1, size=(len(MR_LIKE), 1, 1, 1)).astype(np.float32)
        mr = np.where(mr != 0, mr * scales, 0.0)
    if rng.random() < 0.5:
        noise = rng.normal(0.0, 0.05, size=mr.shape).astype(np.float32)
        mr = np.where(mr != 0, mr + noise, 0.0)
    slab[MR_LIKE] = mr
    if rng.random() < PRIOR_DROPOUT:
        slab[[PRIOR_IMAGE, PRIOR_MASK]] = 0.0
    elif rng.random() < PRIOR_MASK_DROPOUT:
        slab[PRIOR_MASK] = 0.0
    return np.ascontiguousarray(slab), np.ascontiguousarray(gt)


def sample_patches_v3(volume, count, rng):
    images, target = volume.images, volume.target
    depth, width, height = target.shape
    t1c = images[MODEL_ORDER.index("T1c")]
    signal = np.count_nonzero(t1c, axis=(1, 2))
    appreciable = signal >= max(1, int(signal.max() / 4))
    neg_slices = np.flatnonzero(appreciable & ~target.any(axis=(1, 2)))
    if not neg_slices.size:
        neg_slices = np.flatnonzero(signal > 0)

    pools = {"hn": volume.hard_neg_coords, "vd": volume.vessel_dural_coords}
    has = {k: v is not None and len(v) > 0 for k, v in pools.items()}
    n_pos = count // 2 if volume.lesion_coords else 0
    rest = count - n_pos
    n_hn = (rest * 3) // 8 if has["hn"] else 0
    n_vd = (rest * 3) // 8 if has["vd"] else 0
    n_bg = rest - n_hn - n_vd

    specs = []
    for _ in range(n_pos):
        lesion = volume.lesion_coords[int(rng.integers(len(volume.lesion_coords)))]
        specs.append(tuple(int(v) for v in lesion[int(rng.integers(len(lesion)))]))
    for key, n in (("hn", n_hn), ("vd", n_vd)):
        for _ in range(n):
            specs.append(tuple(int(v) for v in pools[key][int(rng.integers(len(pools[key])))]))
    for _ in range(n_bg):
        z = int(rng.choice(neg_slices))
        xs, ys = np.nonzero(t1c[z])
        if xs.size:
            i = int(rng.integers(len(xs)))
            specs.append((z, int(xs[i]), int(ys[i])))
        else:
            specs.append((z, width // 2, height // 2))
    rng.shuffle(specs)

    x = np.empty((count, CHANNELS, v2.CROP, v2.CROP), dtype=np.float32)
    y = np.empty((count, 1, v2.CROP, v2.CROP), dtype=np.float32)
    for index, (z, cx, cy) in enumerate(specs):
        cx = int(np.clip(cx + rng.integers(-24, 25), 0, width - 1))
        cy = int(np.clip(cy + rng.integers(-24, 25), 0, height - 1))
        start, stop = z - v2.RADIUS, z + v2.RADIUS + 1
        slab = v2.crop_xy_v2(images[:, max(0, start):min(stop, depth)], cx, cy, v2.CROP)
        if start < 0 or stop > depth:
            slab = np.pad(slab, ((0, 0), (max(0, -start), max(0, stop - depth)), (0, 0), (0, 0)))
        gt = v2.crop_xy_v2(target[z].astype(np.float32), cx, cy, v2.CROP)
        slab, gt = augment_v3(slab, gt, rng)
        x[index] = slab.reshape(-1, v2.CROP, v2.CROP)
        y[index, 0] = gt
    return x, y


# ----------------------------------------------------------------------------- model

def initial_state():
    state = binary_state_from_anatomy(STATE["anatomy_ckpt"], STATE["head"])
    stem = state["stem.0.weight"]
    expanded = torch.zeros((stem.shape[0], CHANNELS, *stem.shape[2:]), dtype=stem.dtype)
    expanded[:, : stem.shape[1]] = stem
    state["stem.0.weight"] = expanded
    return state


def build_v3_model():
    model = build_hrnet_w32(attention_ratio=None)
    old = model.stem[0]
    model.stem[0] = nn.Conv2d(CHANNELS, old.out_channels, old.kernel_size, stride=old.stride,
                              padding=old.padding, bias=old.bias is not None)
    return model


def create_model_and_opt(device, total_steps, warmup_steps):
    state = initial_state()
    model = build_v3_model()
    load = model.load_state_dict(state, strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise ValueError("Incomplete V3 initial state")
    model.deep_supervision = False
    model.to(device, memory_format=torch.channels_last).eval()
    layers = [p for key, p in model.named_parameters() if not key.startswith("deep_supervision_layers.")]
    adapted = [model.stem[0].weight, *model.aux_head.parameters()]
    ids = {id(p) for p in adapted}
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in layers if id(p) not in ids], "lr": v2.BACKBONE_LR},
         {"params": adapted, "lr": v2.ADAPTED_LR}],
        weight_decay=v2.WEIGHT_DECAY, foreach=True,
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.1, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return model, optimizer, scheduler, layers, sha256(STATE["anatomy_ckpt"]), state_digest(state)


def build_config(device, source_sha, initial_sha, train, validation):
    cfg = ORIGINAL_CONFIG(device, source_sha, initial_sha, train, validation)
    cfg["initialization"] = {
        "anatomy_pretrained_file": str(Path(STATE["anatomy_ckpt"]).resolve()),
        "anatomy_pretrained_sha256": source_sha, "shared_effective_state_sha256": initial_sha,
        "binary_head": STATE["head"], "new_stem_kernels": "20 extra input channels initialised to zero",
    }
    cfg["v3_inputs"] = {
        "modalities": list(MODALITIES), "channels": CHANNELS,
        "shape_prior": f"Hessian tube/blob (hessian_prior.py), sigmas {list(SIGMAS_MM)} mm, max over scales, "
                       f"x{FEATURE_SCALE}, zero outside brain",
        "prior_visit": "immediately preceding exam of the same patient (exam number order); zeros for visit 1",
        "prior_mask_training": f"previous annotation (label 3), dropped p={PRIOR_MASK_DROPOUT}; "
                               f"whole prior dropped p={PRIOR_DROPOUT}",
        "prior_mask_validation": STATE["prior_mask"],
    }
    cfg["training"]["sampler"] = (
        "50% instance-balanced ET; remainder 3/8 V2 hard negatives (L4/L1/L2/bright T1c), 3/8 vessel/dural "
        f"hard negatives (T1c z>={BRIGHT_Z} and TUBE>={VESSEL_TUBE_MIN}, or {BAND_MM} mm surface band outside "
        f"FastSurfer labels; >= {GUARD_MM} mm from ET), 1/4 brain negatives")
    cfg["training"]["augmentation"] += "; intensity augmentation on MR channels only; prior dropout as above"
    for name in ("retrain_v3_combined.py", "hessian_prior.py", "finetune_from_anatomy.py", "pretrain_anatomy.py"):
        cfg["code_sha256"][name] = sha256(ROOT / name)
    return cfg


def install(anatomy_ckpt, head, prior_mask, device):
    STATE.update(anatomy_ckpt=Path(anatomy_ckpt), head=head, prior_mask=prior_mask, device=device)
    v2.load_volume_v2 = load_volume_v3
    v2.sample_training_patches_v2 = sample_patches_v3
    v2.create_model_and_opt = create_model_and_opt
    v2.build_config = build_config


# ----------------------------------------------------------------------------- checks

def self_test(train, validation, device):
    from time import perf_counter
    case = next(c for c in train if c.exam_id == "<train-exam-4>")
    started = perf_counter()
    volume = load_volume_v3(case)
    load_s = perf_counter() - started
    x, y = sample_patches_v3(volume, v2.PATCHES, np.random.default_rng(0))
    assert x.shape == (v2.PATCHES, CHANNELS, v2.CROP, v2.CROP)
    t1c = volume.images[MODEL_ORDER.index("T1c")]
    brain = t1c != 0
    model, optimizer, scheduler, layers, _, _ = create_model_and_opt(device, 10, 1)
    xb = torch.from_numpy(x[:2]).to(device, memory_format=torch.channels_last)
    yb = torch.from_numpy(y[:2]).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(xb)
    loss = v2.SymmetricBatchDiceLoss(smooth=1.0)(logits.float(), yb) + nn.BCEWithLogitsLoss()(logits.float(), yb)
    loss.backward()
    new_grad = model.stem[0].weight.grad[:, 20:].abs().sum().item()
    report = {
        "self_test": "passed", "exam": case.exam_id, "previous": STATE["prior"][case.exam_id].exam_id,
        "load_seconds": round(load_s, 1), "working_shape": list(t1c.shape),
        "tube_brain_p99": round(float(np.percentile(volume.images[TUBE][brain], 99)), 3),
        "blob_brain_p99": round(float(np.percentile(volume.images[BLOB][brain], 99)), 3),
        "prior_t1c_nonzero": bool(volume.images[PRIOR_IMAGE].any()),
        "prior_et_voxels": int(volume.images[PRIOR_MASK].sum()),
        "v2_hard_negatives": 0 if volume.hard_neg_coords is None else len(volume.hard_neg_coords),
        "vessel_dural_negatives": 0 if volume.vessel_dural_coords is None else len(volume.vessel_dural_coords),
        "loss": round(loss.item(), 4), "new_stem_kernels_get_gradient": new_grad > 0,
    }
    if device.type == "cuda":
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    first = next(c for c in validation if STATE["prior"][c.exam_id] is None)
    vol_v = load_volume_v3(first)
    report["validation_first_visit_prior_zero"] = not vol_v.images[[PRIOR_IMAGE, PRIOR_MASK]].any()
    print(json.dumps(report, indent=2), flush=True)


def prior_gt_eval(args, train, validation, device):
    out = args.output.resolve()
    cfg_path = out / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = torch.load(out / f"epoch_{args.prior_gt_eval:02d}" / "checkpoint.pth", map_location="cpu", weights_only=True)
    model = build_v3_model()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.deep_supervision = False
    model.to(device, memory_format=torch.channels_last).eval()
    with ThreadPoolExecutor(max_workers=args.eval_workers) as executor:
        check, _ = v2.evaluate_epoch_v2(model, validation, out, args.prior_gt_eval, cfg, sha256(cfg_path),
                                        executor, device, args.load_workers, use_tta=False, suffix="_priorgt")
        report = check.finish()["v2"]
    v2.validate_report(report, validation)
    print(json.dumps({k: report["patient_macro"][k] for k in v2.METRICS}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anatomy-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=v2.PROJECT / "outputs/met_seg/v3_combined_070mm")
    parser.add_argument("--head", choices=("original", "random"), default="original")
    parser.add_argument("--prior-mask", choices=("none", "gt"), default="none",
                        help="previous-visit mask at validation (training always uses the annotation)")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="with --self-test: run on CPU (GPU busy)")
    parser.add_argument("--prior-gt-eval", type=int, metavar="EPOCH")
    parser.add_argument("--load-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=2)
    args = parser.parse_args()

    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cpu") if args.self_test and args.cpu else torch.device("cuda", gpu)
    install(args.anatomy_checkpoint, args.head, "gt" if args.prior_gt_eval else args.prior_mask, device)
    train, validation = v2.protocol_cases()
    build_lookups(train, validation)
    if args.self_test:
        torch.set_num_threads(4)
        self_test(train, validation, device)
        return
    if args.prior_gt_eval:
        prior_gt_eval(args, train, validation, device)
        return
    sys.argv = [str(ROOT / "retrain_v2_finetuned.py"), "--output", str(args.output),
                "--load-workers", str(args.load_workers), "--eval-workers", str(args.eval_workers)]
    v2.main()


if __name__ == "__main__":
    main()
