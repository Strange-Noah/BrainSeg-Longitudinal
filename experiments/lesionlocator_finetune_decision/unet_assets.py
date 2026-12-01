"""Strict extraction of the frozen official U-Net without Registration construction."""
from hashlib import file_digest
import json
from pathlib import Path

from .reference import CONFIG

DATASET_SHA = "ffd564559cce4b82338dd224683341528331a7944fb87888c62ff0a97b79f61d"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_unet(folder, device="cpu"):
    import numpy as np
    from numpy._core.multiarray import scalar
    import torch
    from lesionlocator.utilities.get_network_from_plans import get_network_from_plans
    from lesionlocator.utilities.plans_handling.plans_handler import PlansManager

    path = Path(folder)
    plans, data, weights = (path/"plans.json", path/"dataset.json", path/"fold_0"/"checkpoint_final.pth")
    if (digest(plans), digest(data), digest(weights)) != (
            CONFIG["plans_sha256"], DATASET_SHA, CONFIG["checkpoint_sha256"]):
        raise ValueError("Frozen plans, dataset, or fold-0 checkpoint identity differs")
    templates = PlansManager(json.loads(plans.read_text()))
    metadata = json.loads(data.read_text())
    accepted = [scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(accepted):
        checkpoint = torch.load(weights, weights_only=True, mmap=True, map_location="cpu")
    if checkpoint["trainer_name"] != "LesionLocatorTrainerTrack":
        raise ValueError("Unexpected trainer")
    config_name = checkpoint["init_args"]["configuration"]
    if config_name != "3d_fullres":
        raise ValueError("Unexpected tracking configuration")
    config = templates.get_configuration(config_name)
    labels = templates.get_label_manager(metadata)
    norm = templates.plans["foreground_intensity_properties_per_channel"]["0"]
    expected_norm = [norm[name] for name in ("percentile_00_5", "percentile_99_5", "mean", "std")]
    if (list(config.patch_size) != CONFIG["unet_patch"] or list(config.spacing) != CONFIG["work_spacing_mm"]
            or list(config.normalization_schemes) != ["CTNormalization"]
            or expected_norm != CONFIG["normalization"] or labels.num_segmentation_heads != 2):
        raise ValueError("Official checkpoint plans do not match the adapted study freeze")

    model = get_network_from_plans(config.network_arch_class_name,
                                   config.network_arch_init_kwargs,
                                   config.network_arch_init_kwargs_req_import,
                                   2, 2, allow_init=False, deep_supervision=False)
    state = {key.removeprefix("unet."): value
             for key, value in checkpoint["network_weights"].items() if key.startswith("unet.")}
    expected = model.state_dict()
    if state.keys() != expected.keys() or any((tensor.shape, tensor.dtype) != (expected[k].shape, expected[k].dtype)
                                               for k, tensor in state.items()):
        raise ValueError("Conditional U-Net exact checkpoint key, shape or dtype mismatch")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, templates, config, metadata, labels
