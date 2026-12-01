"""Run E2 geometry controls from preprocessed MRI geometry and frozen native labels."""
from pathlib import Path
import tempfile

import numpy as np

from research.evaluate import evaluate
from .geometry import reggrid_prompt, work_prompt, world_from_work
from .reference import CONFIG
from experiments.lesionlocator_benchmark.baseline import describe, propagate


def prepare(native, labels, image_path, manager, configuration, data):
    """Current MRI is preprocessed without a target segmentation."""
    from .conditional import preprocess_followup
    image = preprocess_followup(image_path, manager, configuration, data)
    shape = tuple(image.image.shape[1:])
    world = world_from_work(native.affine, image.properties, shape, manager.transpose_forward)
    if labels is None:
        segmentation = None
    else:
        # Apply the same plan resampler to a native historical label map.
        # The official reader starts in z,y,x and then applies transpose_forward.
        old = labels.transpose(2, 1, 0).transpose(manager.transpose_forward)
        cropped = old[tuple(slice(a, b) for a, b in image.properties["bbox_used_for_cropping"])]
        spacing = [image.properties["spacing"][i] for i in manager.transpose_forward]
        segmentation = np.asarray(configuration.resampling_fn_seg(
            cropped[None], shape, spacing, configuration.spacing))[0]
        if not set(np.unique(segmentation)).issubset(set(np.unique(labels)) | {0}):
            raise ValueError("Plan resampler invented a stable identity")
    return image, world, segmentation


def native_grid(labels, visit, manager, configuration, path, target):
    from experiments.lesionlocator_benchmark.geometry import native_array, native_labels
    array = native_labels(labels[None], visit.properties, manager, configuration)
    return native_array(array, manager, visit.properties, path, target)


def run_pair(manager, config, dataset, old, new, old_labels, new_labels, old_path, new_path,
             device="cpu", windows=None):
    import torch
    from lesionlocator.modules.tracknet import TrackNet

    old_visit, old_world, historical_work = prepare(old, old_labels, old_path, manager, config, dataset)
    new_visit, new_world, _ = prepare(new, None, new_path, manager, config, dataset)
    shape = tuple(new_visit.image.shape[1:])
    if windows is None:
        class Grid:
            input_shape = tuple(CONFIG["registration_grid"])
        x, y = old_visit.image[None].to(device), new_visit.image[None].to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            _, _, old_window, new_window = TrackNet.optional_z_translation(
                Grid(), x, y, difference_threshold=CONFIG["z_window"])
        window_source = f"official_{device}_float16"
    else:
        old_window, new_window = windows
        window_source = "archived_adapted_cuda"
    direct = propagate(old_labels, old.affine, new)
    work = work_prompt(historical_work, old_world, new_world, shape)
    registration, phi = reggrid_prompt(historical_work, old_world, new_world, old_window, new_window, shape)
    with tempfile.TemporaryDirectory(prefix="ll-geometry-controls-") as d:
        root = Path(d)
        native = {"L0-Native": direct,
                  "L0-Work": native_grid(work, new_visit, manager, config, root/"work.nii.gz", new),
                  "L0-RegGrid": native_grid(registration, new_visit, manager, config, root/"grid.nii.gz", new)}
    return native, {"window_source": window_source, "old_window": list(old_window),
                    "new_window": list(new_window), "source_index_from_target_index": phi.tolist(),
                    "target_affine": new.affine.tolist()}


def score_arms(arms, new, old, affine, pairs):
    """Compute union and fixed-reference scores from identical native masks."""
    from experiments.lesionlocator_benchmark.baseline import overlap_counts

    n_target = np.bincount(new.ravel())
    historic = {r["instance"]: r for r in describe(old[0], old[1])}
    values = {}
    for name, prediction in arms.items():
        if prediction is None:
            continue
        predictions = describe_with_gaps(prediction, affine)
        native = overlap_counts(prediction, new)
        scores = {}
        for label, matches in pairs.items():
            scores[label] = [
                {"historical": a, "followup": b,
                 "dice": 2* native.get(a, {}).get(b, 0) / (predictions.get(a, {"voxels": 0})["voxels"] + n_target[b])}
                for a, b, *_ in matches]
        values[name] = {"pair": evaluate(prediction > 0, new > 0, affine), "reference": scores,
                        "instances": [{"id": label, "exists": label in predictions,
                                       "historical": item, "propagated": predictions.get(label)}
                                      for label, item in historic.items()]}
    return values


def describe_with_gaps(labels, affine):
    from scipy import ndimage
    from nibabel.affines import apply_affine

    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    result = {}
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        coordinates = np.argwhere(labels[box] == index)
        result[index] = {"voxels": len(coordinates),
                         "volume_mm3": float(voxel_volume * len(coordinates)),
                         "centroid_mm": apply_affine(affine, coordinates.mean(0) + [s.start for s in box]).tolist()}
    return result
