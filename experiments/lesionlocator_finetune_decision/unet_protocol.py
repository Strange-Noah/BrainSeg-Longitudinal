"""Formal and GT-assisted inference explicitly use separate call sites."""
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch
import time

import nibabel as nib
import numpy as np

from experiments.lesionlocator_adaptation.geometry_contract import prepare_tracker
from .conditional import native_logits_export, official_roi, prediction_logits, prepare_patch
from .diagnostics import shift_prompt
from .geometry import world_from_work
from .registration import warp
from .reference import CONFIG


def spatial_map(reference, prepared, plans):
    return world_from_work(reference.affine, prepared.properties, prepared.image.shape[1:],
                           plans.transpose_forward)


def prepare_prompt(mask, reference, prepared, plans, config):
    """Use the official segmentation resampler on a native binary prompt."""
    transposed = mask.transpose(2, 1, 0).transpose(plans.transpose_forward)
    properties = prepared.properties
    crop = transposed[tuple(slice(a, b) for a, b in properties["bbox_used_for_cropping"])]
    if tuple(mask.shape) != tuple(reference.shape):
        raise ValueError("Prompt geometry must be current native T1c")
    spacing = [properties["spacing"][i] for i in plans.transpose_forward]
    returned = np.asarray(config.resampling_fn_seg(
        crop[None].astype(np.uint8), tuple(prepared.image.shape[1:]), spacing, config.spacing))
    if not np.isin(returned, (0, 1)).all():
        raise ValueError("Expected binary official prompt resampling")
    return returned[0]


def checksum(a):
    x = np.ascontiguousarray(a)
    h = sha256(repr((x.shape, x.dtype.str)).encode())
    h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def compare(a, b, affine):
    volume_a, volume_b = int(a.sum()), int(b.sum())
    overlap = int(np.count_nonzero(a & b))
    volume = float(abs(np.linalg.det(affine[:3, :3])))
    centroid = None
    if volume_a and volume_b:
        one, two = [nib.affines.apply_affine(affine, np.argwhere(x).mean(axis=0)) for x in (a, b)]
        centroid = float(np.linalg.norm(one-two))
    return {"prediction_voxels": volume_a, "reference_voxels": volume_b, "intersection": overlap,
            "dice": 2*overlap/(volume_a+volume_b) if volume_a+volume_b else None,
            "volume_mm3": volume_a*volume, "absolute_volume_error_mm3": abs(volume_a-volume_b)*volume,
            "centroid_error_mm": centroid}


def run_one(prep, prompt, model, plans, config, labels, native_shape, output=None,
            *, device, roi=None, passthrough=False, mri_null=False):
    import torch

    first = time.monotonic()
    logits, detail = prediction_logits(prep, prompt, model, device=device, roi=roi,
                                       passthrough=passthrough, mri_null=mri_null)
    finished = time.monotonic()
    if logits is None:
        result = np.zeros(native_shape, dtype=bool)
    else:
        result = native_logits_export(logits, prep, plans, config, labels).astype(bool)
        if result.shape != tuple(native_shape):
            raise ValueError("Native reconstruction dimensions")
        if output is not None:
            origin = tuple(slice(a,b) for a,b in detail["roi"])
            if passthrough:
                local = logits[(slice(None), *origin)].numpy().astype(np.uint8)
            else:
                # Native benchmark forward uses FP16 autocast. Float32 preserves
                # the exact embedded values even if an upstream layer returns FP32.
                local = logits[(slice(None), *origin)].numpy()
            np.savez_compressed(output, roi_logits=local, provided_prompt=np.packbits(
                                prompt[origin].ravel()), work_shape=prompt.shape,
                                roi=detail["roi"], native_mask=np.packbits(result.ravel()),
                                native_shape=result.shape)
    if not hasattr(prep, "fingerprint"):
        prep.fingerprint = checksum(prep.image.numpy())
    return result, {**detail, "work_prompt_sha256": checksum(prompt),
                    "input_mri_sha256": prep.fingerprint, "input_mri_zeroed": mri_null,
                    "native_output_sha256": checksum(result), "patch_and_inference_seconds": finished-first,
                    "native_export_and_compression_seconds": time.monotonic()-finished}


def diagnostics(example, old, target, region, transformed, model, plans, config, labels, out, device):
    """GT-assisted diagnostics run only after the formal inference was evaluated."""
    import torch

    old_ref, old_prep, old_mask = old
    ref, prep, truth = target
    control, r4, r7 = transformed
    oracle = {"U2-control": control,
              "U3": warp(old_mask.astype(np.uint8), old_ref.affine, ref.affine, ref.shape, r4) > 0,
              "U4": warp(old_mask.astype(np.uint8), old_ref.affine, ref.affine, ref.shape, r7) > 0,
              "U5": truth, "U6-Prompt-null": np.zeros_like(truth)}
    grid = spatial_map(ref, prep, plans)
    results = []
    world = np.asarray(example["physical_shift_direction"])
    working = {name: prepare_prompt(mask, ref, prep, plans, config) for name, mask in oracle.items()}
    images = {name: prep for name in working}
    metadata = {}
    for amount in (2, 5, 10):
        name = f"U6-Prompt-shift-{amount}"
        working[name], metadata[name] = shift_prompt(working["U2-control"], grid, amount, world, region)
        images[name] = prep
    working["U6-MRI-null"] = working["U2-control"]
    images["U6-MRI-null"] = prep
    for name, prompt in working.items():
        image = images[name]
        output, info = run_one(image, prompt, model, plans, config, labels, ref.shape,
                               out/f"{name}.npz", device=device, roi=region,
                               mri_null=name == "U6-MRI-null")
        if name in ("U2-control", "U3", "U4", "U5"):
            passed, _ = run_one(image, prompt, model, plans, config, labels, ref.shape,
                                device=device, roi=region, passthrough=True)
            source = compare(oracle[name], truth, ref.affine)
            geometry = compare(passed, truth, ref.affine)
            model_result = compare(output, truth, ref.affine)
            info.update(input=source, passthrough=geometry,
                        raw_gain=model_result["dice"]-source["dice"],
                        controlled_gain=model_result["dice"]-geometry["dice"])
        results.append({"condition":name, **info, "perturbation": metadata.get(name),
                        "target":compare(output, truth, ref.affine)})
    prompt = prepare_prompt(old_mask, old_ref, old_prep, plans, config)
    roi = official_roi(torch.from_numpy(prompt))
    if roi is None:
        results.append({"condition": "U6-Same-scan", "status": "empty_work_prompt"})
    else:
        output, info = run_one(old_prep, prompt, model, plans, config, labels, old_ref.shape,
                               out/"U6-Same-scan.npz", device=device, roi=roi)
        results.append({"condition": "U6-Same-scan", **info, "target": compare(output, old_mask, old_ref.affine)})
    return results


def equivalence(weights, freeze, old_prepared, current, old_prompt, resident, labels, device):
    """One official TrackNet forward, with transient hooks used only for parity."""
    import torch

    predictor = prepare_tracker(weights, freeze, device)
    network = predictor.network.eval().to(device)
    seen = {}
    original_roi, original_z = network.get_patch_around_mask, network.optional_z_translation

    def sample_roi(value, *args, **kw):
        rows = original_roi(value, *args, **kw)
        seen["warp"] = value.detach().cpu()[0, 0]
        seen["roi"] = [int(x) for x in rows[0]]
        return rows

    def sample_z(*args):
        old, new, old_z, new_z = original_z(*args)
        seen["window"] = new_z
        return old, new, old_z, new_z

    def note_unet(module, args, output):
        seen["input"] = args[0].detach().cpu()
        seen["local"] = output.detach().cpu()

    try:
        with ExitStack() as stack, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            stack.enter_context(patch.object(network, "get_patch_around_mask", sample_roi))
            stack.enter_context(patch.object(network, "optional_z_translation", sample_z))
            stack.callback(network.unet.register_forward_hook(note_unet).remove)
            formal = network(old_prepared.image[None].to(device), current.image[None].to(device),
                             torch.from_numpy(old_prompt.astype(np.float16))[None, None].to(device),
                             is_inference=True).detach().cpu()[0]
        if not bool(seen["warp"].any()):
            raise ValueError("Equivalence smoke requires nonempty Warp")
        z0, z1 = seen["window"]
        a,b,c,d,e,f = seen["roi"]
        roi = (slice(a+z0,b+z0), slice(c,d), slice(e,f))
        warp_work = np.zeros(tuple(current.image.shape[1:]), dtype=np.uint8)
        warp_work[z0:z1] = (seen["warp"].numpy() > 0)
        patched, _ = prepare_patch(current.image, torch.from_numpy(warp_work).half(), roi)
        if not torch.equal(patched, seen["input"]):
            raise ValueError("Bypass input differs from official [MRI, prompt] input")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            local = resident(patched.to(device)).cpu()
        if not torch.allclose(local, seen["local"], rtol=1e-3, atol=1e-4):
            raise ValueError("Bypass local logits differ from TrackNet hook")
        actual, detail = prediction_logits(current, warp_work, resident, device=device, roi=roi)
        if not torch.allclose(actual, formal, rtol=1e-3, atol=1e-4):
            raise ValueError("Bypass embedded logits differ from official TrackNet")
        expected_mask = native_logits_export(formal, current, predictor.plans_manager,
                                             predictor.configuration_manager, labels)
        actual_mask = native_logits_export(actual, current, predictor.plans_manager,
                                           predictor.configuration_manager, labels)
        if not np.array_equal(expected_mask, actual_mask):
            raise ValueError("Native parity failed")
        return {"exact_input": True, "native_mask_equal": True, "roi": detail["roi"],
                "max_abs_logit_diff": float((actual-formal).abs().max()), "cuda_forward": True}
    finally:
        del network, predictor
        torch.cuda.empty_cache()
