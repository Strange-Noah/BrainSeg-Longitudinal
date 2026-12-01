"""Compose voxel-center maps for the no-deformation registration controls."""
import numpy as np

from experiments.lesionlocator_adaptation.geometry_contract import (
    registration_to_work, work_to_native,
)


def affine_from_points(mapping):
    origin = np.asarray(mapping(np.zeros(3)), dtype=np.float64)
    basis = np.stack([np.asarray(mapping(axis)) - origin for axis in np.eye(3)], axis=1)
    matrix = np.eye(4)
    matrix[:3, :3] = basis
    matrix[:3, 3] = origin
    return matrix


def world_from_work(native_affine, properties, shape, transpose):
    bbox = np.asarray(properties["bbox_used_for_cropping"])
    starts = bbox[:, 0]
    crop = properties["shape_after_cropping_and_before_resampling"]
    if tuple(bbox[:, 1] - starts) != tuple(crop):
        raise ValueError("Cropped native shape disagrees with bounding box")
    to_native = affine_from_points(lambda point: work_to_native(point, crop, shape, starts, transpose))
    return np.asarray(native_affine) @ to_native


def window_shape(shape, window):
    first, stop = map(int, window)
    if not 0 <= first < stop <= shape[0]:
        raise ValueError("Invalid Z-window")
    return (stop - first, *shape[1:])


def registration_to_work_matrix(work_shape, window):
    size = window_shape(work_shape, window)
    return affine_from_points(lambda xyz: registration_to_work(xyz, size, window[0]))


def physical_identity(historical, followup):
    """Map target voxel centers to source coordinates in a common physical frame."""
    return np.linalg.solve(historical, followup)


def work_prompt(labels, history_from_work, followup_from_work, followup_shape):
    from scipy.ndimage import affine_transform

    phi = physical_identity(history_from_work, followup_from_work)
    return affine_transform(labels, phi[:3, :3], phi[:3, 3], output_shape=followup_shape,
                            order=0, mode="grid-constant", cval=0, prefilter=False)


def reggrid_prompt(labels, history_from_work, followup_from_work, old_window, new_window, new_shape):
    import torch
    from icon_registration.mermaidlite import compute_warped_image_multiNC
    from torch.nn.functional import interpolate

    # The ICON API sees each registration axis as a unit interval, with both
    # endpoint centers included. The affine maps take actual work Z-window and
    # voxel-center geometry into account before constructing that field.
    g0 = registration_to_work_matrix(labels.shape, old_window)
    g1 = registration_to_work_matrix(new_shape, new_window)
    phi = physical_identity(history_from_work @ g0, followup_from_work @ g1)
    coords = torch.arange(175, dtype=torch.float32)
    axes = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"))
    m = torch.as_tensor(phi[:3], dtype=torch.float32)
    mapped = torch.einsum("ij,jxyz->ixyz", m[:, :3], axes) + m[:, 3, None, None, None]
    field = mapped[None] / 174
    src = torch.as_tensor(labels[old_window[0]:old_window[1]], dtype=torch.float32)[None, None]
    registered = interpolate(src, size=(175,) * 3, mode="nearest-exact")
    warped = compute_warped_image_multiNC(registered, field, [1 / 174] * 3,
                                          spline_order=0, zero_boundary=True)
    restored = interpolate(warped, size=window_shape(new_shape, new_window), mode="nearest-exact")
    result = np.zeros(new_shape, dtype=labels.dtype)
    result[new_window[0]:new_window[1]] = restored[0, 0].numpy().astype(labels.dtype)
    return result, phi
