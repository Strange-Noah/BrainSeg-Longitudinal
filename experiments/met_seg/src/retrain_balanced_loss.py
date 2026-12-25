"""Controlled retraining of Met-Seg HRNet-W32 with symmetric SoftDice + BCE loss and cosine LR."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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

import numpy as np
import torch
import torch.nn as nn

from ablation_evaluation import TeamEvaluation, validate_report
from finetune_ucsd import (
    ADAPTED_LR, BACKBONE_LR, BATCH_SIZE, CLIP_NORM, METRICS, PATCHES, SEED,
    THRESHOLD, WEIGHT_DECAY, atomic_json, atomic_weights, configuration,
    parallel_volumes, report_progress, saved_prediction, write_csv,
)
from research.evaluate import export
from research.geometry import require_mm, same_grid
from ucsd_bmets_metseg import (
    MANIFEST_HASH, MODEL_ORDER, SLICES, SPLIT_HASH, TEAM_ORDER,
    nib, predict_original, protocol_cases, sample_training_patches,
)
from verify_hrnet_w32 import CHECKPOINT, build_hrnet_w32, sha256, verified_checkpoint_sha256

EPOCHS = 3
EVAL_EPOCHS = (1, 3)
T2_MODALITY = MODEL_ORDER.index("T2")
T2_CHANNELS = slice(T2_MODALITY * SLICES, (T2_MODALITY + 1) * SLICES)
BATCHES_PER_VISIT = PATCHES // BATCH_SIZE
SAVE_EVERY = 75


class SymmetricBatchDiceLoss(nn.Module):
    """Symmetric batch-level soft Dice loss with unit Laplace smoothing for empty-target stability."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)
        intersection = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


def create_model_and_opt(device, total_steps: int):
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    return model, optimizer, scheduler, layers, source_sha, digest.hexdigest()


def build_config(device, source_sha, initial_sha, train, validation):
    cfg = configuration(device)
    cfg["code_sha256"]["retrain_balanced_loss.py"] = sha256(ROOT / "retrain_balanced_loss.py")
    cfg["code_sha256"]["ablation_evaluation.py"] = sha256(ROOT / "ablation_evaluation.py")
    cfg["initialization"] = {
        "file": str(CHECKPOINT.relative_to(PROJECT)),
        "sha256": source_sha,
        "shared_effective_state_sha256": initial_sha,
        "adaptation": "Zero exactly the five input kernels assigned to T2, matching t2_ablation baseline.",
    }
    cfg["training"].update({
        "loss": "SymmetricBatchDiceLoss(smooth=1.0) + standard BCEWithLogitsLoss (1:1 unweighted)",
        "lr_schedule": "CosineAnnealingLR(eta_min=1e-6)",
        "epochs": EPOCHS,
        "steps_per_epoch": len(train) * BATCHES_PER_VISIT,
    })
    cfg["cohorts"] = {
        "train_patients": len({c.patient_id for c in train}),
        "train_visits": len(train),
        "validation_patients": len({c.patient_id for c in validation}),
        "validation_visits": len(validation),
    }
    return cfg


def train_epoch(model, optimizer, scheduler, layers, train, device, workers, epoch, start, steps, epochs, out, cfg_sha):
    dice_loss = SymmetricBatchDiceLoss(smooth=1.0)
    bce_loss = nn.BCEWithLogitsLoss()
    order = np.random.default_rng(np.random.SeedSequence([SEED, epoch - 1])).permutation(len(train))
    schedule = [train[i] for i in order]
    begin = (epoch - 1) * len(train) * BATCHES_PER_VISIT
    started = perf_counter()
    report_progress(out, "train", start, len(train), started, epoch=epoch, optimizer_steps=len(steps))
    torch.cuda.reset_peak_memory_stats(device)

    for index, volume in enumerate(parallel_volumes(schedule[start:], workers), start):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index, epoch - 1]))
        inputs, target = sample_training_patches(volume, PATCHES, rng)
        for batch_index in range(BATCHES_PER_VISIT):
            at = batch_index * BATCH_SIZE
            x = torch.from_numpy(inputs[at:at + BATCH_SIZE]).to(device, memory_format=torch.channels_last)
            y = torch.from_numpy(target[at:at + BATCH_SIZE]).to(device)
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
                "batch_in_visit": batch_index + 1,
                "patches": len(y),
                "positive_patches": int(np.count_nonzero(target[at:at + BATCH_SIZE].any(axis=(1, 2, 3)))),
                "loss": loss.item(),
                "dice_loss": d_val.item(),
                "bce_loss": b_val.item(),
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "grad_l2": grad.item(),
            })
        done = index + 1
        if done % SAVE_EVERY == 0:
            atomic_weights(out / "recovery.pth", {
                "config_sha256": cfg_sha, "epoch": epoch, "completed_visits": done,
                "steps": steps, "epoch_summaries": epochs,
                "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            })
        if done == 1 or done % 10 == 0 or done == len(train):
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


def export_validation(volume, model, root, cfg, cfg_sha, model_sha, epoch, device):
    case = volume.case
    if volume.target is not None:
        raise ValueError("Validation must use images alone")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mask, slices = predict_original(volume, model, device, torch.bfloat16, THRESHOLD)
    temp = root / f".{case.exam_id}-{uuid4().hex[:8]}"
    meta = {
        "schema_version": 1, "run_id": root.parents[1].name,
        "patient_id": case.patient_id, "exam_id": case.exam_id,
        "split_sha256": SPLIT_HASH, "manifest_sha256": MANIFEST_HASH,
        "task": "enhancing", "git_sha": cfg["team_commit"],
        "upstream_metseg_commit": cfg["metseg_commit"],
        "config_sha256": cfg_sha, "model_version": model_sha,
        "partition": "validation", "dataset_version": "1",
        "epoch": epoch, "input_sha256": {key: case.sha256_by_input[key] for key in TEAM_ORDER},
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


def evaluate_epoch(model, validation, out, epoch, cfg, cfg_sha, executor, device, workers):
    epoch_dir = out / f"epoch_{epoch:02d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    ckpt = epoch_dir / "checkpoint.pth"
    (epoch_dir / "predictions").mkdir(exist_ok=True)
    if not ckpt.is_file():
        atomic_weights(ckpt, {
            "config_sha256": cfg_sha, "epoch": epoch,
            "attention_ratio": None, "positive_raw_label": 3,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        })
    model_sha = sha256(ckpt)

    check = TeamEvaluation(executor, {"balanced": epoch_dir}, validation)
    owners = {c.exam_id: i for i, g in enumerate(check.shards) for c in g}
    remaining = []
    for case in validation:
        if not saved_prediction(case, epoch_dir / "predictions", model_sha):
            remaining.append(case)
    by_group = {}
    for c in remaining:
        by_group[owners[c.exam_id]] = by_group.get(owners[c.exam_id], 0) + 1
    for i in range(len(check.shards)):
        if by_group.get(i, 0) == 0:
            check.enqueue(i)

    started = perf_counter()
    done = len(validation) - len(remaining)
    for volume in parallel_volumes(remaining, workers):
        export_validation(volume, model, epoch_dir / "predictions", cfg, cfg_sha, model_sha, epoch, device)
        done += 1
        idx = owners[volume.case.exam_id]
        by_group[idx] -= 1
        if by_group[idx] == 0:
            check.enqueue(idx)
        if done == 1 or done % 15 == 0 or done == len(validation):
            report_progress(out, "validation", done, len(validation), started, epoch=epoch)
    check.finish(block=False)
    return check, model_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--load-workers", type=int, default=6)
    parser.add_argument("--eval-workers", type=int, default=2)
    args = parser.parse_args()

    out = args.output
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = PROJECT / "outputs" / "met_seg" / f"balanced_dice_bce_{stamp}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cuda", gpu)

    train, validation = protocol_cases()
    total_steps = EPOCHS * len(train) * BATCHES_PER_VISIT
    model, optimizer, scheduler, layers, source_sha, initial_sha = create_model_and_opt(device, total_steps)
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
                checks[epoch], _ = evaluate_epoch(model, validation, out, epoch, cfg, cfg_sha,
                                                  executor, device, args.load_workers)
        results = []
        for epoch in EVAL_EPOCHS:
            if epoch not in checks:
                epoch_dir = out / f"epoch_{epoch:02d}"
                checks[epoch] = TeamEvaluation(executor, {"balanced": epoch_dir}, validation)
            report = checks[epoch].finish()["balanced"]
            validate_report(report, validation)
            macro = report["patient_macro"]
            results.append({
                "epoch": epoch,
                **{k: macro[k] for k in METRICS},
                "lesion_sensitivity_defined_scans": sum(v["lesion_sensitivity"] is not None for v in report["visits"]),
                "matched_lesions": sum(v["matched_lesions"] for v in report["visits"]),
                "truth_lesions": sum(v["truth_lesions"] for v in report["visits"]),
                "checkpoint_sha256": sha256(out / f"epoch_{epoch:02d}" / "checkpoint.pth"),
            })
    summary = {"status": "complete", "run_id": out.name, "config_sha256": cfg_sha, "results": results}
    atomic_json(out / "summary.json", summary)
    write_csv(out / "comparison.csv", results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
