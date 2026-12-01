"""Physical-coordinate registration oracles for already matched instances."""
import base64
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations, product
import zlib

import numpy as np
from scipy import ndimage, signal
from scipy.spatial.transform import Rotation


@dataclass
class Component:
    mask: np.ndarray
    affine: np.ndarray
    centroid: np.ndarray
    volume: float

    @classmethod
    def native(cls, visit, instance):
        row = visit["instances"][instance - 1]
        extent = np.asarray(row["bbox"])
        dimensions = extent[:, 1] - extent[:, 0]
        packed = np.frombuffer(zlib.decompress(base64.b64decode(row["mask_packbits_zlib_base64"])),
                               dtype=np.uint8)
        mask = np.unpackbits(packed, count=int(np.prod(dimensions))).reshape(tuple(dimensions)).astype(bool)
        if int(mask.sum()) != row["voxels"]:
            raise ValueError("Packed native component voxel discrepancy")
        affine = np.asarray(visit["affine"], dtype=float).copy()
        affine[:3, 3] += affine[:3, :3] @ extent[:, 0]
        return cls(mask, affine, np.asarray(row["centroid_mm"]), row["volume_mm3"])


def transform(rotation=None, displacement=None, center=None, scale=1.):
    matrix = np.eye(4)
    matrix[:3, :3] = scale * (np.eye(3) if rotation is None else rotation)
    displacement = np.zeros(3) if displacement is None else displacement
    center = np.zeros(3) if center is None else center
    matrix[:3, 3] = center + displacement - matrix[:3, :3] @ center
    return matrix


def render(component, lattice, mapping):
    """Rasterize into a padded local box on an unbounded target-anchored lattice."""
    fwd = np.linalg.solve(lattice, mapping @ component.affine)
    bounds = np.array(list(product(*[(-.5, d - .5) for d in component.mask.shape])))
    corners = bounds @ fwd[:3, :3].T + fwd[:3, 3]
    start = np.floor(corners.min(axis=0)).astype(int) - 1
    end = np.ceil(corners.max(axis=0)).astype(int) + 2
    inv = np.linalg.inv(fwd)
    raster = ndimage.affine_transform(component.mask.astype(np.uint8), inv[:3, :3],
                                     inv[:3, :3] @ start + inv[:3, 3],
                                     output_shape=tuple(end - start), order=0,
                                     prefilter=False, mode="grid-constant").astype(bool)
    return raster, start


def overlap(a, b):
    am, ao = a
    bm, bo = b
    begin = np.maximum(ao, bo)
    end = np.minimum(ao + am.shape, bo + bm.shape)
    if np.any(end <= begin):
        return 0
    aslice = tuple(slice(i, j) for i, j in zip(begin - ao, end - ao))
    bslice = tuple(slice(i, j) for i, j in zip(begin - bo, end - bo))
    return int(np.count_nonzero(am[aslice] & bm[bslice]))


def score(component, target, lattice, mapping, target_native_shape=None):
    moved = render(component, lattice, mapping)
    voxels = int(moved[0].sum())
    intersection = overlap(moved, target)
    target_voxels = int(target[0].sum())
    clipped = None
    if target_native_shape is not None:
        a, origin = moved
        begin = np.maximum(origin, 0)
        end = np.minimum(origin + a.shape, target_native_shape)
        inside = (int(a[tuple(slice(i, j) for i, j in zip(begin - origin, end - origin))].sum())
                  if np.all(end > begin) else 0)
        clipped = voxels - inside
    return {"dice": 2 * intersection / (voxels + target_voxels), "voxels": voxels,
            "volume_mm3": voxels * abs(np.linalg.det(lattice[:3, :3])),
            "original_fov_excluded_voxels": clipped,
            "matrix": mapping.tolist()}


def integer_correlations(a, b):
    am, ao = a
    bm, bo = b
    values = np.rint(signal.correlate(bm.astype(np.float64), am.astype(np.float64),
                                     mode="full", method="fft")).astype(np.int64)
    origin = bo - ao - np.asarray(am.shape) + 1
    indices = np.nonzero(values > 0)
    shifts = np.stack(indices, axis=1) + origin
    return shifts, values[indices]


def integer_best(items, linear):
    totals = defaultdict(float)
    for a, b in items:
        count = int(a[0].sum() + b[0].sum())
        positions, overlaps = integer_correlations(a, b)
        for index, intersection in zip(positions, overlaps):
            totals[tuple(index)] += 2 * int(intersection) / count
    if not totals:
        return np.zeros(3)
    high = max(totals.values())
    best = min((u for u, value in totals.items() if abs(value - high) < 1e-12),
               key=lambda u: (round(float(np.linalg.norm(linear @ u)), 12), u))
    return np.asarray(best, dtype=float)


def refine_translation(value, scorer, linear):
    best = scorer(value)
    for step in (.25, .125):
        origin = value
        for delta in product((-1, 0, 1), repeat=3):
            candidate = origin + linear @ (step * np.asarray(delta))
            result = scorer(candidate)
            if result > best:
                value, best = candidate, result
    return value


def cube_rotations():
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            matrix = np.eye(3)[list(order)] * np.asarray(signs)[:, None]
            if np.linalg.det(matrix) > 0:
                yield matrix


def analyze(components, lattice, native_shape, rigid_budget=100):
    """Return paired numerical diagnostics; rigid searches retain every initial candidate."""
    linear = lattice[:3, :3]
    identity = np.eye(4)
    prepared = [(h, render(t, lattice, identity), t) for h, t in components]
    integer = [(render(h, lattice, identity), target) for h, target, _ in prepared]

    def all_score(mapping):
        return np.mean([score(h, target, lattice, mapping)["dice"] for h, target, _ in prepared])

    global_integer = linear @ integer_best(integer, linear)
    global_translation = refine_translation(global_integer, lambda u: all_score(transform(displacement=u)), linear)
    global_center = np.mean([t.centroid for _, _, t in prepared], axis=0)
    rigid_global = transform(displacement=global_translation)
    rigid_global_dice = all_score(rigid_global)
    best_angles = np.zeros(3)
    for values in product((-15, -10, -5, 0, 5, 10, 15), repeat=3):
        angles = np.asarray(values)
        rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        for shift in (global_translation, np.zeros(3)):
            candidate = transform(rotation, shift, global_center)
            result = all_score(candidate)
            if result > rigid_global_dice:
                rigid_global, rigid_global_dice, best_angles = candidate, result, angles
    translation_start = rigid_global[:3, 3] - global_center + rigid_global[:3, :3] @ global_center
    rigid_rotation = rigid_global[:3, :3]
    global_shift = refine_translation(translation_start,
        lambda u: all_score(transform(rigid_rotation, u, global_center)), linear)
    rigid_global = transform(rigid_rotation, global_shift, global_center)

    results = []
    for (h, target, t), item in zip(prepared, integer, strict=True):
        def evaluate(mapping):
            return score(h, target, lattice, mapping, native_shape)

        def dice(mapping):
            return score(h, target, lattice, mapping)["dice"]

        individual_integer = linear @ integer_best([item], linear)
        individual_translation = refine_translation(individual_integer, lambda u: dice(transform(displacement=u)), linear)
        center_shift = t.centroid - h.centroid
        # Like R4, searches score every transform on an unbounded target-anchored lattice.
        no_shift = transform(displacement=np.zeros(3))
        centered = transform(displacement=center_shift)
        translated = transform(displacement=individual_translation)

        def rigid(scale, initial):
            best = max(initial, key=dice)
            best_dice = dice(best)
            tested = len(initial)
            for rotation in cube_rotations():
                if tested >= rigid_budget:
                    break
                candidate = transform(rotation, center_shift, h.centroid, scale)
                result = dice(candidate)
                tested += 1
                if result > best_dice:
                    best, best_dice = candidate, result
            for angular_step in (5., 2., .5):
                origin = best.copy()
                center = origin[:3, :3] @ h.centroid + origin[:3, 3]
                shift = center - h.centroid
                rotation = origin[:3, :3] / scale
                trials = [transform(Rotation.from_rotvec(np.eye(3)[axis] * np.radians(angular_step * sign)).as_matrix()
                                   @ rotation, shift, h.centroid, scale)
                          for axis in range(3) for sign in (-1, 1)]
                trials += [transform(rotation, shift + linear[:, axis] * sign * angular_step / 5,
                                     h.centroid, scale) for axis in range(3) for sign in (-1, 1)]
                for candidate in trials[:max(0, rigid_budget - tested)]:
                    result = dice(candidate)
                    tested += 1
                    if result > best_dice:
                        best, best_dice = candidate, result
            return dict(evaluate(best), candidates=tested, budget_hit=tested >= rigid_budget,
                        convergence="bounded numerical search")

        r5 = rigid(1., [no_shift, centered, translated])
        scale = (t.volume / h.volume) ** (1/3)
        r5_matrix = np.asarray(r5["matrix"])
        r5_shift = r5_matrix[:3, :3] @ h.centroid + r5_matrix[:3, 3] - h.centroid
        r7 = rigid(scale, [transform(r5_matrix[:3, :3], r5_shift, h.centroid, scale),
                            transform(np.eye(3), center_shift, h.centroid, scale)])
        results.append({"diagnostic_grid_identity": evaluate(identity),
            "r1_integer": evaluate(transform(displacement=global_integer)),
            "r1": evaluate(transform(displacement=global_translation)),
            "r2": dict(evaluate(rigid_global), angular_boundary=bool(np.max(np.abs(best_angles)) == 15)),
            "r3": evaluate(centered), "r4_integer": evaluate(transform(displacement=individual_integer)),
            "r4": evaluate(translated), "r5": r5, "r7": dict(r7, scale=scale),
            "r6": 2 * min(h.volume, t.volume) / (h.volume + t.volume),
            "historical_mm3": h.volume, "followup_mm3": t.volume,
            "centroid_displacement_mm": center_shift.tolist()})
    return results
