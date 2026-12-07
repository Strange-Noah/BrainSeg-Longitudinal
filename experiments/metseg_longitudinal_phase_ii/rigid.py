"""Bounded MRI-only residual fit and label-centroid alternative in physical RAS."""
import numpy as np
from scipy import ndimage, optimize
from scipy.spatial.transform import Rotation


def matrix(parameters, center):
    turn = Rotation.from_euler("xyz", parameters[:3], degrees=True).as_matrix()
    result = np.eye(4)
    result[:3, :3] = turn
    result[:3, 3] = center - turn @ center + parameters[3:]
    return result


def warp(data, old_affine, new_affine, shape, forward, *, order):
    pull = np.linalg.solve(forward @ old_affine, new_affine)
    return ndimage.affine_transform(data, pull[:3, :3], pull[:3, 3],
                                    output_shape=shape, order=order, prefilter=False)


def sample_grid(shape, affine, mm, offset=0):
    strides = np.maximum(1, np.rint(mm / np.linalg.norm(affine[:3, :3], axis=0)).astype(int))
    return np.column_stack([axis.ravel() for axis in np.meshgrid(
        *(np.arange(min(offset, step-1), size, step) for size, step in zip(shape, strides)),
        indexing="ij")])


def normalize(image):
    # Fixed sparse lattice estimates the within-MRI intensity scale.
    sample = image[::4, ::4, ::4]
    lo, hi = np.percentile(sample[sample > 0], (5, 95))
    if hi <= lo:
        raise ValueError("Insufficient intensity variation")
    return np.where(image > 0, np.clip((image-lo)/(hi-lo), 0, 1)+1, 0).astype(np.float32)


def fit(history, current, old_affine, new_affine):
    center = old_affine[:3, :3] @ ((np.array(history.shape)-1)/2) + old_affine[:3, 3]
    inverse = np.linalg.inv(new_affine)
    best = np.zeros(6)
    bounds = [(-5., 5.)] * 6
    for mm in (4., 2., 1.):
        index = sample_grid(history.shape, old_affine, mm)
        index = index[::max(1, int(np.ceil(len(index)/120000)))]
        values = history[tuple(index.T)]
        index, values = index[values > 0], values[values > 0]
        if len(values) < 16:
            raise ValueError("Insufficient historical MRI support")

        def loss(p):
            mapping = inverse @ matrix(p, center) @ old_affine
            target = index @ mapping[:3, :3].T + mapping[:3, 3]
            sampled = ndimage.map_coordinates(current, target.T, order=1,
                                               mode="constant", prefilter=False)
            difference = np.abs(values-sampled)
            return float(np.mean(np.where(difference <= .1, .5*difference**2,
                                          .1*(difference-.05))))
        initial = loss(np.zeros(6))
        result = optimize.minimize(loss, best, method="Powell", bounds=bounds,
                                   options={"maxfev": 115, "xtol": .01})
        if result.fun < min(loss(best), initial):
            best = result.x
        elif initial < loss(best):
            best = np.zeros(6)
    return matrix(best, center), best


def fit_landmarks(history, current, *, translation_limit=5., rotation_limit=5.):
    """Rigid least squares using only preselected MRI-anatomy fit centroids."""
    if history.shape != current.shape or len(history) < 3:
        raise ValueError("Need at least three paired fit centroids")
    a, b = history-history.mean(0), current-current.mean(0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError("Collinear fit centroids")
    u, _, vh = np.linalg.svd(a.T @ b)
    corrected = np.diag([1., 1., np.sign(np.linalg.det(vh.T @ u.T))])
    rot = vh.T @ corrected @ u.T
    offset = current.mean(0) - history.mean(0)
    if np.linalg.norm(offset) > translation_limit or np.degrees(Rotation.from_matrix(rot).magnitude()) > rotation_limit:
        raise ValueError("Anatomy transform exceeds frozen rigid limits")
    result = np.eye(4)
    result[:3, :3] = rot
    result[:3, 3] = current.mean(0) - rot @ history.mean(0)
    return result
