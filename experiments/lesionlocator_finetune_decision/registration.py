"""Image-only residual rigid registration using the same method globally or locally."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .oracle import transform


@dataclass(frozen=True)
class RigidSearch:
    translation_limit_mm: float
    rotation_limit_deg: float = 15.
    levels_mm: tuple = (4., 2., 1.)
    local_margin_mm: float = 15.
    max_points: int = 60_000
    evaluations_per_level: int = 100


def grid(shape, affine, spacing, bounds, maximum):
    voxel_spacing = np.linalg.norm(affine[:3, :3], axis=0)
    step = np.maximum(1, np.ceil(spacing / voxel_spacing).astype(int))
    lower, upper = bounds.T if bounds is not None else (np.zeros(3, dtype=int), np.asarray(shape))
    while np.prod(np.ceil((upper-lower)/step)) > maximum:
        step[np.argmax((upper-lower)*voxel_spacing/step)] += 1
    axes = np.meshgrid(*(np.arange(l, h, s, dtype=int) for l, h, s in zip(lower, upper, step)),
                       indexing="ij")
    return np.column_stack([a.ravel() for a in axes])


def bounded_roi(shape, affine, bbox, margin):
    # The row norms of the inverse linear affine give a conservative native
    # bounding margin even for a non-orthogonal original image geometry.
    margin_voxels = np.ceil(margin*np.linalg.norm(np.linalg.inv(affine[:3, :3]), axis=1)).astype(int)
    low = np.maximum(bbox[:, 0] - margin_voxels, 0)
    high = np.minimum(bbox[:, 1] + margin_voxels, shape)
    return np.column_stack((low, high))


def fit(history, current, old_affine, new_affine, search, *, historical_lesion=None):
    """Estimate a history-world -> current-world transform without current GT."""
    history, current = np.asarray(history, dtype=np.float32), np.asarray(current, dtype=np.float32)
    if history.ndim != 3 or current.ndim != 3 or not np.isfinite(history).all() or not np.isfinite(current).all():
        raise ValueError("Expected finite 3D MRI")
    local = historical_lesion is not None
    if local:
        center = np.asarray(historical_lesion["centroid_mm"])
        bounds = bounded_roi(history.shape, old_affine, np.asarray(historical_lesion["bbox"]),
                             search.local_margin_mm)
        exclusion = historical_lesion["mask"]
        if exclusion.shape != history.shape:
            raise ValueError("Only an aligned historical exclusion mask may define a local ROI")
    else:
        center = old_affine[:3, :3] @ ((np.array(history.shape)-1)/2) + old_affine[:3, 3]
        bounds = exclusion = None
    if search.translation_limit_mm <= 0:
        raise ValueError("Positive Train-derived search range required")
    value = np.zeros(6, dtype=float)
    limits = [(-search.rotation_limit_deg, search.rotation_limit_deg)]*3 + [
        (-search.translation_limit_mm, search.translation_limit_mm)]*3
    target_inverse = np.linalg.inv(new_affine)
    records = []
    for resolution in search.levels_mm:
        indices = grid(history.shape, old_affine, resolution, bounds, search.max_points)
        old = history[tuple(indices.T)]
        keep = old != 0
        if local:
            keep &= ~exclusion[tuple(indices.T)]
        indices, old = indices[keep], old[keep]
        if len(indices) < 16:
            records.append({"resolution_mm": resolution, "status": "insufficient_historical_anatomy"})
            continue
        position = indices @ old_affine[:3, :3].T + old_affine[:3, 3]

        def loss(params):
            rot = Rotation.from_euler("xyz", params[:3], degrees=True).as_matrix()
            matrix = target_inverse @ transform(rot, params[3:], center)
            where = position @ matrix[:3, :3].T + matrix[:3, 3]
            sample = ndimage.map_coordinates(current, where.T, order=1, mode="constant", cval=0,
                                              prefilter=False)
            inside = sample != 0
            if inside.sum() < 16:
                return 1.
            a, b = old[inside], sample[inside]
            a, b = a-a.mean(), b-b.mean()
            denominator = np.linalg.norm(a)*np.linalg.norm(b)
            correlation = float(np.dot(a, b)/denominator) if denominator > 0 else 0.
            return -correlation * float(inside.mean())

        initial = loss(np.zeros(6))
        score = loss(value)
        candidate = minimize(loss, value, method="Powell", bounds=limits,
                             options={"maxfev": search.evaluations_per_level, "xtol": 0.05,
                                      "ftol": 1e-4})
        if candidate.fun < score and candidate.fun < initial:
            value, score = candidate.x, float(candidate.fun)
        if initial < score:
            value, score = np.zeros(6), initial
        records.append({"resolution_mm": resolution, "status": "measured", "points": len(old),
                        "identity_similarity": -initial, "selected_similarity": -score,
                        "evaluations": int(candidate.nfev)})
    matrix = transform(Rotation.from_euler("xyz", value[:3], degrees=True).as_matrix(), value[3:], center)
    return matrix, {"levels": records, "parameter_values": value.tolist(),
                    "boundary_hit": any(np.isclose(abs(v), high, atol=.05)
                                        for v, (_low, high) in zip(value, limits)),
                    "local": local}


def warp(binary, historical_affine, target_affine, shape, matrix):
    mapping = np.linalg.solve(matrix @ historical_affine, target_affine)
    return ndimage.affine_transform(binary, mapping[:3, :3], mapping[:3, 3], output_shape=tuple(shape),
                                    order=0, mode="constant", cval=0, prefilter=False)
