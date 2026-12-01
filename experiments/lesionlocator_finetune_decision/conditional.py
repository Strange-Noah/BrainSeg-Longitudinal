"""Frozen Conditional U-Net inference and matched geometry control."""
from dataclasses import dataclass

import numpy as np

from .reference import CONFIG

PATCH = tuple(CONFIG["unet_patch"])


@dataclass
class PreparedFollowup:
    image: object
    properties: dict


def preprocess_followup(path, plans, calibration, dataset):
    """Only a current MRI path is accepted by the formal inference interface."""
    import torch

    preprocessor = calibration.preprocessor_class(verbose=False)
    data, _, properties = preprocessor.run_case([str(path)], None, plans, calibration, dataset)
    if data.ndim != 4 or data.shape[0] != 1 or not np.isfinite(data).all():
        raise ValueError("Invalid adapted T1c tensor")
    return PreparedFollowup(torch.from_numpy(data.astype(np.float16)), properties)


def official_roi(prompt, patch=PATCH):
    """An empty prompt cannot trigger the upstream random ROI in formal inference."""
    import torch

    if prompt.ndim != 3:
        raise ValueError("Expected a three-dimensional prompt")
    coords = torch.nonzero(prompt)
    if not len(coords):
        return None
    center = coords.float().mean(0).round().int().tolist()
    starts = [max(0, min(c - p // 2, dim - p)) for c, p, dim in zip(center, patch, prompt.shape)]
    return tuple(slice(start, min(start + p, dim)) for start, p, dim in zip(starts, patch, prompt.shape))


def prepare_patch(image, prompt, roi):
    import torch
    from experiments.lesionlocator_benchmark.roi_padding import pad_spatial, spatial_padding

    local = torch.stack((image[0][roi], prompt[roi]))[None]
    widths = spatial_padding(local, PATCH)
    padded = pad_spatial(local, widths) if any(widths) else local
    if tuple(padded.shape) != (1, 2, *PATCH):
        raise ValueError("Frozen U-Net input shape")
    return padded, widths


def prediction_logits(followup, prompt, unet, *, device, roi=None, passthrough=False, mri_null=False):
    import torch
    from experiments.lesionlocator_benchmark.roi_padding import unpad_spatial

    device = torch.device(device)
    prompt = torch.as_tensor(prompt, dtype=torch.float16, device="cpu")
    shape = tuple(followup.image.shape[1:])
    if tuple(prompt.shape) != shape or bool(((prompt != 0) & (prompt != 1)).any()):
        raise ValueError("Expected binary prompt on the same adapted work grid")
    roi = official_roi(prompt) if roi is None else roi
    if roi is None:
        return None, {"status": "empty_work_prompt"}
    image = torch.zeros_like(followup.image) if mri_null else followup.image
    patch, widths = prepare_patch(image, prompt, roi)
    if passthrough:
        local = torch.stack((1 - patch[0, 1], patch[0, 1]))
    else:
        if unet is None or unet.training:
            raise ValueError("Need the official frozen, evaluation-mode U-Net")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            output = unet(patch.to(device))
        if not isinstance(output, torch.Tensor) or tuple(output.shape) != (1, 2, *PATCH):
            raise ValueError("Official U-Net logits shape changed")
        local = output[0].detach().to("cpu")
    if not torch.isfinite(local).all():
        raise FloatingPointError("Nonfinite local logits")
    local = unpad_spatial(local[None], widths)[0] if any(widths) else local
    # Include the upstream outside-ROI [background=1, foreground=0] logits.
    result = torch.zeros((2, *shape), dtype=torch.float32)
    result[0].fill_(1)
    result[(slice(None), *roi)] = local
    info = {"status": "computed", "roi": [[s.start, s.stop] for s in roi],
            "padding": list(widths), "foreground_logit_quantiles": np.percentile(
                local[1].float().numpy(), [0, 25, 50, 75, 100]).tolist()}
    return result, info


def native_logits_export(logits, visit, manager, config, labels, threads=2):
    from lesionlocator.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape

    result = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, manager, config, labels, visit.properties, num_threads_torch=threads)
    if not np.isin(result, [0, 1]).all():
        raise ValueError("Expected binary native export")
    # The upstream reader uses (z,y,x); public scoring uses the NIfTI (x,y,z) contract.
    return result.transpose(2, 1, 0)
