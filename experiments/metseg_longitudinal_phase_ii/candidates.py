"""Historical-mask support for the frozen three-dimensional hysteresis controls."""

import numpy as np
from scipy import ndimage


def hysteresis(probability, valid, previous, affine, *, low, high, supported_high, radius_mm):
    probability = np.asarray(probability)
    valid = np.asarray(valid, dtype=bool)
    previous = np.asarray(previous, dtype=bool)
    affine = np.asarray(affine, dtype=float)
    if probability.ndim != 3 or probability.shape != valid.shape or valid.shape != previous.shape:
        raise ValueError("inputs must share a native 3D grid")
    if not np.isfinite(probability[valid]).all() or np.any((probability[valid] < 0) | (probability[valid] > 1)):
        raise ValueError("invalid probabilities in measured support")
    if not 0 <= low <= min(high, supported_high) <= max(high, supported_high) <= 1 or radius_mm < 0:
        raise ValueError("invalid thresholds or radius")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("invalid affine")
    linear = affine[:3, :3]
    inverse = np.linalg.inv(linear)
    limits = np.ceil(radius_mm * np.linalg.norm(inverse, axis=1)).astype(int)
    offsets = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in limits), indexing="ij"), axis=-1)
    footprint = np.linalg.norm(offsets @ linear.T, axis=-1) <= radius_mm + 1e-9
    support = ndimage.binary_dilation(previous, structure=footprint)
    labels, count = ndimage.label(valid & (probability >= low), structure=np.ones((3, 3, 3), dtype=bool))
    indices = np.arange(1, count + 1)
    peaks = ndimage.maximum(probability, labels, indices)
    historical = ndimage.maximum(support, labels, indices).astype(bool)
    keep = np.r_[False, peaks >= np.where(historical, supported_high, high)]
    return keep[labels], labels, peaks, historical


def _matched_components(left, right):
    """Use the shared evaluator's maximum-cardinality, positive-overlap rule."""
    from scipy.optimize import linear_sum_assignment

    overlap = (left > 0) & (right > 0)
    if not overlap.any():
        return set(), set()
    pair_ids = np.unique(np.column_stack((left[overlap], right[overlap])), axis=0)
    left_ids, aa = np.unique(pair_ids[:, 0], return_inverse=True)
    right_ids, bb = np.unique(pair_ids[:, 1], return_inverse=True)
    edges = np.zeros((len(left_ids), len(right_ids)), dtype=np.int8)
    edges[aa, bb] = 1
    ii, jj = linear_sum_assignment(-edges)
    selected = edges[ii, jj] > 0
    return set(left_ids[ii[selected]]), set(right_ids[jj[selected]])


def false_positive_mask(prediction, truth):
    structure = np.ones((3, 3, 3), dtype=bool)
    labels, count = ndimage.label(prediction, structure=structure)
    reference, _ = ndimage.label(truth, structure=structure)
    _, detected = _matched_components(reference, labels)
    return np.isin(labels, list(set(range(1, count + 1)) - detected))


def fusion_events(baseline, proposed, truth, historic_fp=None):
    """Count native target changes and spatially paired false-positive candidates."""
    structure = np.ones((3, 3, 3), dtype=bool)
    reference, _ = ndimage.label(truth, structure=structure)
    base_labels, base_count = ndimage.label(baseline, structure=structure)
    next_labels, next_count = ndimage.label(proposed, structure=structure)
    base_truth, base_tp = _matched_components(reference, base_labels)
    next_truth, next_tp = _matched_components(reference, next_labels)
    base_fp = np.isin(base_labels, list(set(range(1, base_count + 1)) - base_tp))
    next_fp = np.isin(next_labels, list(set(range(1, next_count + 1)) - next_tp))
    paired_base, paired_next = _matched_components(base_labels * base_fp, next_labels * next_fp)
    continued = 0
    if historic_fp is not None:
        old_labels, _ = ndimage.label(historic_fp, structure=structure)
        _, continued_ids = _matched_components(old_labels, next_labels * next_fp)
        continued = len(continued_ids)
    return {
        "tp_recovery": len(next_truth - base_truth),
        "tp_suppression": len(base_truth - next_truth),
        "fp_introduction": next_count - len(next_tp) - len(paired_next),
        "fp_rejection": base_count - len(base_tp) - len(paired_base),
        "historical_fp_continuation": continued if historic_fp is not None else None,
    }
