"""Run a reproducible single-visit Swin UNETR demo.

This script uses the project dataset loader, trained predictor, original T1c
geometry, and shared evaluator. It evaluates one case in a selected partition;
single-case results are illustrative and are not cohort performance estimates.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.dataset import Dataset as BMETSDataset
from research.evaluate import components, evaluate


def save_nifti(array, reference, path, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    image = nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, header)
    nib.save(image, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"),
                        default="validation")
    parser.add_argument("--exam-id", required=True,
                        help="One visit in the selected partition")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--min-component-mm3", type=float, default=0.5)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.metadata.is_file():
        parser.error(f"Run metadata not found: {args.metadata}")
    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if args.output.exists():
        parser.error(f"Output already exists; choose a new folder: {args.output}")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.min_component_mm3 < 0:
        parser.error("--min-component-mm3 must be nonnegative")

    provenance = json.loads(args.metadata.read_text(encoding="utf-8"))
    config = provenance.get("model_config", {})
    required_config = ("feature_size", "roi")
    if any(key not in config for key in required_config):
        parser.error("Run metadata must include model_config.feature_size and roi")

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    support_cache = args.cache / "derived" / "support" / manifest_sha[:12]
    os.environ["SWIN_CHECKPOINT"] = str(args.checkpoint.resolve())
    os.environ["SWIN_FEATURE_SIZE"] = str(config["feature_size"])
    os.environ["SWIN_ROI_SIZE"] = str(config["roi"])
    os.environ["SWIN_SUPPORT_MASK"] = str(config.get("support_mask", "none"))
    os.environ["SWIN_SUPPORT_CACHE"] = str(support_cache.resolve())

    split_path = Path("protocol/v1/patients.csv")
    dataset = BMETSDataset(
        args.manifest, split_path, args.cache / "raw", args.partition
    )
    matches = [
        (index, visit) for index, visit in enumerate(dataset.visits)
        if visit["exam_id"] == args.exam_id
    ]
    if len(matches) != 1:
        available = ", ".join(visit["exam_id"] for visit in dataset.visits[:10])
        parser.error(
            f"Expected one {args.partition} visit named {args.exam_id}; "
            f"found {len(matches)}. Example IDs in this partition: {available}"
        )

    index, visit = matches[0]
    sample = dataset.load(index, "enhancing")
    reference = sample["reference"]
    truth = np.asarray(sample["target"], dtype=bool)
    predictor_input = {
        "images": sample["images"],
        "reference": reference,
        "visit": sample["visit"],
    }

    predictor = importlib.import_module("experiments.swin_unetr")
    probability = np.asarray(
        predictor.predict_probabilities(predictor_input), dtype=np.float32
    )
    if probability.shape != truth.shape or not np.isfinite(probability).all():
        raise ValueError("Model probability output is invalid or not on T1c grid")
    if probability.min() < 0.0 or probability.max() > 1.0:
        raise ValueError("Model probability output must be in [0, 1]")

    raw_prediction = probability > args.threshold
    component_labels, component_records = components(
        raw_prediction, reference.affine
    )
    keep_ids = [
        int(record["candidate_id"])
        for record in component_records
        if float(record["volume_mm3"]) >= args.min_component_mm3
    ]
    filtered_prediction = np.isin(component_labels, keep_ids)

    raw_metrics = evaluate(raw_prediction, truth, reference.affine)
    filtered_metrics = evaluate(filtered_prediction, truth, reference.affine)

    args.output.mkdir(parents=True)
    t1c_data = reference.get_fdata(dtype=np.float32)
    raw_labels = np.asarray(sample["raw_labels"])
    save_nifti(t1c_data, reference, args.output / "t1c.nii.gz", np.float32)
    save_nifti((raw_labels == 3).astype(np.uint8),
               reference, args.output / "reference_label3.nii.gz", np.uint8)
    save_nifti(probability, reference,
               args.output / "prob_enhancing.nii.gz", np.float32)
    save_nifti(raw_prediction.astype(np.uint8), reference,
               args.output / "prediction_thresholded_raw.nii.gz", np.uint8)
    save_nifti(filtered_prediction.astype(np.uint8), reference,
               args.output / "prediction_thresholded_component_filtered.nii.gz", np.uint8)

    # Make a three-panel axial image: T1c, reference overlay, prediction overlay.
    if truth.any():
        slice_index = int(np.argmax(truth.sum(axis=(0, 1))))
    elif filtered_prediction.any():
        slice_index = int(np.argmax(filtered_prediction.sum(axis=(0, 1))))
    else:
        slice_index = int(t1c_data.shape[2] // 2)
    t1c_slice = t1c_data[:, :, slice_index].T
    finite = np.isfinite(t1c_slice)
    nonzero = t1c_slice[finite & (t1c_slice != 0)]
    if nonzero.size:
        low, high = np.percentile(nonzero, [1, 99])
    else:
        low, high = float(t1c_slice.min()), float(t1c_slice.max())
    gray = np.clip((t1c_slice - low) / max(float(high - low), 1e-6), 0, 1)
    base_rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    ref_slice = truth[:, :, slice_index].T
    pred_slice = filtered_prediction[:, :, slice_index].T
    ref_rgb = base_rgb.copy()
    pred_rgb = base_rgb.copy()
    combined_rgb = base_rgb.copy()
    ref_rgb[ref_slice] = (0, 255, 80)
    pred_rgb[pred_slice] = (255, 60, 60)
    combined_rgb[ref_slice & ~pred_slice] = (0, 255, 80)
    combined_rgb[~ref_slice & pred_slice] = (255, 60, 60)
    combined_rgb[ref_slice & pred_slice] = (255, 230, 0)

    # Crop the black field around the acquired brain and render large labels.
    support = np.abs(t1c_slice) > max(float(np.max(np.abs(t1c_slice))) * 0.015, 1e-6)
    yy, xx = np.where(support)
    if len(xx):
        margin = max(8, int(max(xx.max()-xx.min()+1, yy.max()-yy.min()+1) * 0.08))
        x0=max(0,int(xx.min())-margin); x1=min(base_rgb.shape[1],int(xx.max())+margin+1)
        y0=max(0,int(yy.min())-margin); y1=min(base_rgb.shape[0],int(yy.max())+margin+1)
        base_rgb, ref_rgb, pred_rgb, combined_rgb = [a[y0:y1,x0:x1] for a in
            (base_rgb,ref_rgb,pred_rgb,combined_rgb)]
    panel_images = [Image.fromarray(x, mode="RGB").resize((640,640)) for x in
                    (base_rgb, ref_rgb, pred_rgb, combined_rgb)]
    panel_width, panel_height = 640,640
    title_height=112; pad=24; legend_height=82
    canvas=Image.new("RGB",(panel_width*2+3*pad,(panel_height+title_height)*2+3*pad+legend_height),(248,250,253))
    labels = [
        "T1c input",
        "Reference enhancing tumor",
        "Filtered Swin UNETR prediction",
        "Overlay · reference vs prediction",
    ]
    draw = ImageDraw.Draw(canvas)
    try:
        title_font=ImageFont.truetype("arial.ttf",30)
        metric_font=ImageFont.truetype("arial.ttf",21)
        legend_font=ImageFont.truetype("arial.ttf",22)
    except OSError:
        title_font=metric_font=legend_font=ImageFont.load_default()
    for index, (im, label) in enumerate(zip(panel_images, labels)):
        col = index % 2
        row = index // 2
        x0=pad+col*(panel_width+pad); y0=pad+row*(panel_height+title_height+pad)
        draw.text((x0,y0+4),label,fill=(7,31,74),font=title_font)
        if index==2:
            draw.text((x0,y0+49),f"Filtered · Dice {filtered_metrics['dice']:.3f} · sensitivity {filtered_metrics['lesion_sensitivity']:.3f} · FP {filtered_metrics['false_positives']}",fill=(45,55,70),font=metric_font)
        elif index==3:
            draw.text((x0,y0+49),f"Raw Dice {raw_metrics['dice']:.3f} · filtered Dice {filtered_metrics['dice']:.3f} · HD95 {filtered_metrics['hd95_mm']}",fill=(45,55,70),font=metric_font)
        canvas.paste(im,(x0,y0+title_height))
    ly=canvas.height-legend_height+10
    draw.text((pad,ly),"LEGEND",fill=(7,31,74),font=legend_font)
    items=[((0,200,70),"Reference label 3"),((235,40,40),"Prediction only"),((255,210,0),"Overlap")]
    lx=pad+130
    for color,label in items:
        draw.rectangle((lx,ly,lx+26,ly+26),fill=color)
        draw.text((lx+35,ly+1),label,fill=(30,40,50),font=legend_font)
        lx+=290
    canvas.save(args.output / "demo_comparison.png")

    report = {
        "partition": args.partition,
        "patient_id": visit["patient_id"],
        "exam_id": visit["exam_id"],
        "model_architecture": config.get("architecture", "MONAI SwinUNETR"),
        "checkpoint": str(args.checkpoint.resolve()),
        "threshold": args.threshold,
        "minimum_component_volume_mm3": args.min_component_mm3,
        "raw_threshold_metrics": raw_metrics,
        "threshold_plus_component_filter_metrics": filtered_metrics,
        "slice_index": slice_index,
        "image_panels": [
            "T1c input",
            "Reference label 3 overlay",
            "Filtered model prediction overlay",
            "Combined reference/prediction overlay",
        ],
        "warning": (
            "Single-visit result; illustrative only, not cohort performance. "
            "Do not use this case to tune the model."
        ),
    }
    (args.output / "demo_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    import torch
    device = "cuda: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(json.dumps({
        "completed": True,
        "device": device,
        "patient_id": visit["patient_id"],
        "exam_id": visit["exam_id"],
        "threshold": args.threshold,
        "minimum_component_volume_mm3": args.min_component_mm3,
        "raw_threshold_metrics": raw_metrics,
        "threshold_plus_component_filter_metrics": filtered_metrics,
        "outputs": str(args.output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
