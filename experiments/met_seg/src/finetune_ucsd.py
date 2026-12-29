"""Run one Met-Seg fine-tuning epoch and evaluate original-grid validation masks."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ucsd_bmets_metseg import (
    BASELINE, CROP, DATA, MANIFEST_HASH, MODEL_ORDER, PROJECT, RADIUS, ROOT,
    SLICES, SPACING, SPLIT_HASH, TEAM, TEAM_ORDER, load_volume, predict_original,
    protocol_cases, sample_training_patches,
)

import nibabel as nib
import numpy as np
import torch

from research.evaluate import export
from research.evaluate_files import main as team_evaluate_files
from research.geometry import require_mm, same_grid
from verify_hrnet_w32 import build_hrnet_w32, sha256, verified_source_commit

START = PROJECT / "outputs/met_seg/t2_smoke_20261119T052137Z/metseg_t2_smoke.pth"
START_HASH = "2670994c9fcfccba55e76803188ace0874f4154f41ce593d25501ee2e451aa88"
SEED = 42
PATCHES = 16
BATCH_SIZE = 8
BACKBONE_LR = 5e-5
ADAPTED_LR = 2e-4
WEIGHT_DECAY = 1e-4
CLIP_NORM = 5.0
THRESHOLD = 0.5
METRICS = ("dice", "hd95_mm", "lesion_sensitivity", "false_positives", "absolute_volume_error_mm3")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_weights(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parallel_volumes(cases, workers):
    remaining = iter(cases)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(min(workers, len(cases))):
            pending.append(pool.submit(load_volume, next(remaining)))
        while pending:
            volume = pending.popleft().result()
            case = next(remaining, None)
            if case is not None:
                pending.append(pool.submit(load_volume, case))
            yield volume


def report_progress(out, stage, done, total, started, **details):
    seconds = perf_counter() - started
    eta = (total - done) * seconds / done if done else None
    atomic_json(out / "progress.json", {
        "stage": stage, "completed_visits": done, "total_visits": total,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_elapsed_seconds": round(seconds, 2), "eta_seconds": eta, **details,
    })
    print(f"{stage}: {done}/{total} visits | {seconds / 60:.1f} min elapsed"
          + (f" | ~{eta / 60:.1f} min remaining" if eta is not None else ""), flush=True)


def run_epoch(model, cases, out, cfg_sha, device, workers):
    from m_seg.models.losses import FocalTverskyLoss, WeightedBCEWithLogitsLoss

    layers = [p for name, p in model.named_parameters() if not name.startswith("deep_supervision_layers.")]
    adapted = [model.stem[0].weight, *model.aux_head.parameters()]
    adapted_ids = {id(p) for p in adapted}
    backbone = [p for p in layers if id(p) not in adapted_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": BACKBONE_LR}, {"params": adapted, "lr": ADAPTED_LR}],
        weight_decay=WEIGHT_DECAY, foreach=True,
    )
    focal = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=4 / 3, smooth=1e-5,
                            one_hot_encode=False, batch=True)
    bce = WeightedBCEWithLogitsLoss(weight=10.0)

    order = np.random.default_rng(SEED).permutation(len(cases)).tolist()
    train = [cases[index] for index in order]
    state_path = out / "epoch_recovery.pth"
    rows = []
    visit_records = []
    if state_path.is_file():
        recovery = torch.load(state_path, weights_only=True, map_location="cpu")
        if recovery["config_sha256"] != cfg_sha:
            raise ValueError("Recovery state is for another run configuration")
        model.load_state_dict(recovery["state_dict"], strict=True)
        optimizer.load_state_dict(recovery["optimizer"])
        rows = recovery["steps"]
        visit_records = recovery["visits"]
        if [v["exam_id"] for v in visit_records] != [c.exam_id for c in train[:len(visit_records)]]:
            raise ValueError("Recovery state does not match the frozen training order")
        del recovery
    completed = len(visit_records)
    started = perf_counter()
    report_progress(out, "train", completed, len(train), started, updates=len(rows))
    initial_t2 = model.stem[0].weight[:, :SLICES].detach().clone()
    torch.cuda.reset_peak_memory_stats(device)
    for index, volume in enumerate(parallel_volumes(train[completed:], workers), completed):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
        inputs, target = sample_training_patches(volume, PATCHES, rng)
        for offset in range(0, PATCHES, BATCH_SIZE):
            x = torch.from_numpy(inputs[offset:offset + BATCH_SIZE]).to(
                device, memory_format=torch.channels_last,
            )
            y = torch.from_numpy(target[offset:offset + BATCH_SIZE]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            if logits.shape != y.shape:
                raise RuntimeError(f"Unexpected logit shape: {tuple(logits.shape)}")
            tversky, weighted_bce = focal(logits.float(), y), bce(logits.float(), y)
            loss = tversky + weighted_bce
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at visit {index + 1}, batch {offset // BATCH_SIZE + 1}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(layers, CLIP_NORM, error_if_nonfinite=True, foreach=True)
            optimizer.step()
            rows.append({
                "step": len(rows) + 1, "exam_id": volume.case.exam_id, "patches": len(y),
                "positive_patches": int(np.count_nonzero(target[offset:offset + BATCH_SIZE].any(axis=(1, 2, 3)))),
                "loss": loss.item(), "focal_tversky": tversky.item(),
                "weighted_bce": weighted_bce.item(), "pre_clip_grad_l2": grad.item(),
            })
        visit_records.append({
            "exam_id": volume.case.exam_id,
            "native_label3_voxels": volume.native_label3_voxels,
            "working_label3_voxels": int(volume.target.sum()),
            "geometry_warnings": volume.warnings,
        })
        completed = index + 1
        if completed % 50 == 0 or completed == len(train):
            atomic_weights(state_path, {
                "config_sha256": cfg_sha, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(), "steps": rows, "visits": visit_records,
            })
        if completed == 1 or completed % 5 == 0 or completed == len(train):
            report_progress(out, "train", completed, len(train), started,
                            updates=len(rows), loss_last=rows[-1]["loss"])

    if len(rows) != len(train) * (PATCHES // BATCH_SIZE):
        raise RuntimeError("Training did not record one full pass")
    write_csv(out / "training_log.csv", rows)
    summary = {
        "epochs": 1, "patients": len({c.patient_id for c in train}), "visits": len(visit_records),
        "updates": len(rows), "patches": sum(row["patches"] for row in rows),
        "positive_patches": sum(row["positive_patches"] for row in rows),
        "mean_loss": float(np.mean([row["loss"] for row in rows])),
        "first_100_updates_mean_loss": float(np.mean([row["loss"] for row in rows[:100]])),
        "last_100_updates_mean_loss": float(np.mean([row["loss"] for row in rows[-100:]])),
        "loss_min": min(row["loss"] for row in rows),
        "loss_max": max(row["loss"] for row in rows),
        "t2_update_l2_this_session": torch.linalg.vector_norm(
            model.stem[0].weight[:, :SLICES].detach() - initial_t2,
        ).item(),
        "gpu_peak_allocated_bytes_this_session": torch.cuda.max_memory_allocated(device),
        "label3_lost_on_training_resampling": [
            r["exam_id"] for r in visit_records if r["native_label3_voxels"] and not r["working_label3_voxels"]
        ],
        "train_geometry_warnings": {r["exam_id"]: r["geometry_warnings"] for r in visit_records
                                    if r["geometry_warnings"]},
    }
    atomic_json(out / "training_summary.json", summary)
    atomic_weights(out / "metseg_epoch1.pth", {
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "attention_ratio": None, "model_modality_order": list(MODEL_ORDER),
        "slice_offsets": list(range(-RADIUS, RADIUS + 1)), "positive_raw_label": 3,
        "config_sha256": cfg_sha, "epoch": 1,
    })


def saved_prediction(case, root, model_sha):
    folder = root / case.exam_id
    if not folder.exists():
        return None
    record = json.loads((folder / "prediction.json").read_text(encoding="utf-8"))
    if (record["exam_id"] != case.exam_id or record["patient_id"] != case.patient_id
            or record["split_sha256"] != SPLIT_HASH or record["model_version"] != model_sha
            or record["input_sha256"]["T1c"] != case.sha256_by_input["T1c"]
            or record["prediction_sha256"] != sha256(folder / "seg.nii.gz")):
        raise ValueError(f"{case.exam_id}: inconsistent prediction record")
    return record


def run_validation(model, cases, out, cfg, cfg_sha, model_sha, device, workers):
    root = out / "predictions"
    root.mkdir(exist_ok=True)
    records = {case.exam_id: saved_prediction(case, root, model_sha) for case in cases}
    remaining = [case for case in cases if records[case.exam_id] is None]
    start = perf_counter()
    completed = len(cases) - len(remaining)
    report_progress(out, "validation_inference", completed, len(cases), start)
    for volume in parallel_volumes(remaining, workers):
        case = volume.case
        mask, slices = predict_original(volume, model, device, torch.bfloat16, THRESHOLD)
        temp = root / f".{case.exam_id}-{uuid4().hex[:8]}"
        meta = {
            "schema_version": 1, "run_id": out.name,
            "patient_id": case.patient_id, "exam_id": case.exam_id,
            "split_sha256": SPLIT_HASH, "manifest_sha256": MANIFEST_HASH,
            "task": "enhancing", "git_sha": cfg["team_commit"],
            "upstream_metseg_commit": cfg["metseg_commit"], "config_sha256": cfg_sha,
            "model_version": model_sha, "partition": "validation", "dataset_version": "1",
            "input_sha256": {name: case.sha256_by_input[name] for name in TEAM_ORDER},
            "processing": cfg["preprocessing"], "framework_version": cfg["runtime"],
            "working_lps_affine_mm": volume.working_affine.tolist(),
            "working_axial_slices_predicted": slices, "predicted_positive_voxels": int(mask.sum()),
        }
        export(mask, volume.reference, temp, meta)
        saved = nib.load(temp / "seg.nii.gz")
        require_mm(saved, f"{case.exam_id} exported prediction")
        if not same_grid(saved, volume.reference) or saved.get_data_dtype() != np.dtype("uint8"):
            raise RuntimeError(f"{case.exam_id}: export failed original T1c geometry/dtype check")
        temp.replace(root / case.exam_id)
        records[case.exam_id] = saved_prediction(case, root, model_sha)
        completed += 1
        if completed == 1 or completed % 5 == 0 or completed == len(cases):
            report_progress(out, "validation_inference", completed, len(cases), start,
                            predicted_axial_slices=sum(
                                row["working_axial_slices_predicted"] for row in records.values() if row
                            ))
    if completed != len(cases):
        raise RuntimeError("Validation predictions do not cover every frozen visit")
    return records


def evaluate_predictions(cases, out):
    # Truth is first read for validation only after inference/export has finished.
    rows = [{
        "patient_id": c.patient_id, "exam_id": c.exam_id,
        "prediction": out / "predictions" / c.exam_id / "seg.nii.gz",
        "truth": c.verified_path("seg"), "reference": c.paths["T1c"],
    } for c in cases]
    table = out / "evaluation_cases.csv"
    write_csv(table, rows)
    result = out / "team_validation_metrics.json"
    if not result.is_file():
        temporary = out / f".evaluation-{uuid4().hex[:8]}.json"
        argv = sys.argv
        try:
            sys.argv = ["research.evaluate_files", str(table), str(temporary), "--task", "enhancing"]
            team_evaluate_files()
        finally:
            sys.argv = argv
        temporary.replace(result)
    metrics = json.loads(result.read_text(encoding="utf-8"))
    expected = {(c.patient_id, c.exam_id) for c in cases}
    actual = {(v["patient_id"], v["exam_id"]) for v in metrics["visits"]}
    if len(actual) != len(metrics["visits"]) or actual != expected or len(metrics["patients"]) != 45:
        raise ValueError("Team metrics do not cover the frozen validation set exactly")
    return metrics


def configuration(device):
    team_commit = subprocess.check_output(["git", "-C", str(TEAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(TEAM), "status", "--porcelain", "--", "research", "protocol", "cloud/manifest.py"],
        text=True,
    )
    if dirty:
        raise ValueError("Team evaluator or protocol has unmanaged edits")
    return {
        "dataset": "UCSD-BMETS-Longitudinal v1 (TCIA DOI 10.7937/5ejb-9g94)",
        "manifest_sha256": MANIFEST_HASH, "split_sha256": SPLIT_HASH,
        "local_sha256_manifest": str(BASELINE.relative_to(DATA)),
        "local_sha256_manifest_sha256": sha256(BASELINE),
        "team_commit": team_commit, "metseg_commit": verified_source_commit(),
        "compatibility_patch_sha256": sha256(ROOT / "hrnet2d_runtime.patch"),
        "code_sha256": {name: sha256(ROOT / name) for name in
                        ("finetune_ucsd.py", "ucsd_bmets_metseg.py", "train_t2_smoke.py", "verify_hrnet_w32.py")},
        "initialization": {"file": str(START.relative_to(PROJECT)), "sha256": START_HASH},
        "training": {
            "architecture": "Met-Seg HRNet-W32", "attention_ratio": None,
            "loss": "Met-Seg Focal Tversky plus weighted BCE (positive weight 10)",
            "seed": SEED, "epochs": 1, "patches_per_visit": PATCHES,
            "crop_xy": [CROP, CROP],
            "sampler": "half label-3 positive axial patches where possible, remainder signal-containing "
                       "negative slices, random center jitter <= 20 voxels per in-plane axis",
            "optimizer": "AdamW", "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY,
            "adapted_stem_and_head_lr": ADAPTED_LR, "backbone_lr": BACKBONE_LR,
            "gradient_clip_l2": CLIP_NORM, "batch_norm_running_stats": "frozen",
            "deep_supervision": False, "mixed_precision": "bfloat16, FP32 loss and optimizer",
        },
        "preprocessing": {
            "task": "enhancing", "native_raw_positive_label": 3, "team_modality_order": list(TEAM_ORDER),
            "model_modality_order": list(MODEL_ORDER), "slice_offsets": list(range(-RADIUS, RADIUS + 1)),
            "working_orientation": "LPS", "working_spacing_mm": list(SPACING),
            "normalization": "per-visit and modality z-score over nonzero voxels",
            "image_interpolation": "linear in physical space",
            "training_target_interpolation": "nearest in physical space after seg == 3",
            "validation_coverage": "every working axial slice and full XY FOV, with zero padding",
            "probability_threshold": THRESHOLD, "threshold_source": "fixed before validation",
            "postprocessing": "binary nearest-neighbor restoration to native T1c; no component filter",
        },
        "runtime": {
            "gpu": torch.cuda.get_device_name(device), "python": sys.version.split()[0],
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "nibabel": nib.__version__,
            "numpy": np.__version__, "scipy": __import__("scipy").__version__,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to((PROJECT / "outputs" / "met_seg").resolve()):
        parser.error("Choose an output under the project's outputs/met_seg directory")
    if not 1 <= args.workers <= 6:
        parser.error("Use between 1 and 6 worker threads")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    gpu = next((n for n in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(n)), None)
    if gpu is None:
        raise RuntimeError("The local RTX 4090 is not visible to PyTorch")
    device = torch.device("cuda", gpu)
    train, validation = protocol_cases()
    if sha256(START) != START_HASH:
        raise ValueError("The verified T2 smoke checkpoint has changed")
    cfg = configuration(device)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "run_config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError("The selected output contains a different configuration; use a distinct run ID")
    if not config_path.is_file():
        atomic_json(config_path, cfg)
    cfg_sha = sha256(config_path)
    print(f"Run {out.name} on {torch.cuda.get_device_name(device)}; train={len(train)} val={len(validation)}",
          flush=True)

    checkpoint = out / "metseg_epoch1.pth"
    model = build_hrnet_w32(attention_ratio=None)
    model.deep_supervision = False
    if not checkpoint.is_file():
        source = torch.load(START, weights_only=True, map_location="cpu")
        if source["channel_order"] != list(MODEL_ORDER) or source["label_value"] != 3:
            raise ValueError("Unexpected T2 warm-start modality order or target")
        model.load_state_dict(source["state_dict"], strict=True)
        del source
        # Mixed precision handles the VRAM load from optimizing the whole backbone.
        model.to(device, memory_format=torch.channels_last).eval()
        run_epoch(model, train, out, cfg_sha, device, args.workers)
        torch.cuda.empty_cache()

    trained = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if trained["config_sha256"] != cfg_sha or trained["epoch"] != 1:
        raise ValueError("Trained checkpoint is not the expected epoch and config")
    model.load_state_dict(trained["state_dict"], strict=True)
    del trained
    model.to(device, memory_format=torch.channels_last).eval()
    model_sha = sha256(checkpoint)
    print(f"Epoch 1 checkpoint strictly reloaded: {model_sha}", flush=True)
    records = run_validation(model, validation, out, cfg, cfg_sha, model_sha, device, args.workers)
    start = perf_counter()
    report_progress(out, "team_evaluation", 0, len(validation), start)
    metrics = evaluate_predictions(validation, out)
    visits = metrics["visits"]
    undefined = {name: sum(row[name] is None for row in visits) for name in METRICS}
    patient_signed = {}
    for row in visits:
        patient_signed.setdefault(row["patient_id"], []).append(row["signed_volume_error_mm3"])
    final = {
        "status": "complete", "run_id": out.name, "config_sha256": cfg_sha,
        "team_evaluator": f"research.evaluate_files at {cfg['team_commit']}",
        "checkpoint_sha256": model_sha,
        "training": json.loads((out / "training_summary.json").read_text(encoding="utf-8")),
        "validation_patients": len(metrics["patients"]), "validation_visits": len(visits),
        "validation_patient_macro": metrics["patient_macro"],
        "undefined_validation_visits": undefined,
        "defined_validation_visits": {key: len(visits) - n for key, n in undefined.items()},
        "patient_macro_signed_volume_error_mm3": float(np.mean([np.mean(v) for v in patient_signed.values()])),
        "exact_scan_average_false_positives": sum(v["false_positives"] for v in visits) / len(visits),
        "validated_predictions": len(records),
        "working_axial_slices_predicted": sum(row["working_axial_slices_predicted"] for row in records.values()),
        "empty_predicted_masks": sum(row["predicted_positive_voxels"] == 0 for row in records.values()),
        "empty_truth_masks": sum(row["truth_lesions"] == 0 for row in visits),
        "matched_lesions": sum(row["matched_lesions"] for row in visits),
        "truth_lesions": sum(row["truth_lesions"] for row in visits),
        "metrics_sha256": sha256(out / "team_validation_metrics.json"),
    }
    atomic_json(out / "summary.json", final)
    report_progress(out, "complete", len(validation), len(validation), start)
    (out / "epoch_recovery.pth").unlink(missing_ok=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
