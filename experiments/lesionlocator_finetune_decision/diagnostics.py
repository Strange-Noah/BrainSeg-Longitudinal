"""Frozen representative diagnostic sampling and physical prompt perturbations."""
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json

import numpy as np
from scipy.ndimage import shift

from .reference import CONFIG


def volume_band(mm3):
    return "lt100" if mm3 < 100 else "100_to_lt1000" if mm3 < 1000 else "ge1000"


def stable_sort(identifier):
    return sha256(f"{CONFIG['seed']}/{identifier}".encode()).hexdigest()


def quartile_edges(values):
    return list(np.quantile(values, [.25, .5, .75])) if values else []


def stratify(rows):
    metrics = ("location_error_mm", "abs_log_volume_ratio", "historical_warp_dice",
               "historical_final_dice", "patient_burden")
    cuts = {name: quartile_edges([r[name] for r in rows if r[name] is not None]) for name in metrics}
    queues = defaultdict(deque)
    for r in sorted(rows, key=lambda r: stable_sort(r["stable_id"])):
        strata = (volume_band(r["current_volume_mm3"]), *(int(np.searchsorted(cuts[k], r[k], side="right"))
                      if r[k] is not None else None for k in metrics))
        queues[strata].append(r)
    ordering = sorted(queues, key=lambda key: stable_sort(json.dumps(key)))
    result = []
    while queues:
        for key in ordering:
            if key in queues:
                result.append(queues[key].popleft())
                if not queues[key]:
                    del queues[key]
    return result, cuts


def freeze_subset(rows):
    if len({row["stable_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate diagnostic candidates")
    by_group = {group: [r for r in rows if r["reference_group"] == group]
                for group in ("strict", "extended_only")}
    target_extended = min(len(by_group["extended_only"]), 16)
    quotas = {"strict": 48-target_extended, "extended_only": target_extended}
    counts = Counter()
    selected, boundaries = [], {}
    for group in ("strict", "extended_only"):
        queue, boundaries[group] = stratify(by_group[group])
        for _ in range(min(len(queue), quotas[group])):
            slot = min(range(len(queue)), key=lambda i: (counts[queue[i]["patient"]], i))
            item = queue.pop(slot)
            counts[item["patient"]] += 1
            selected.append(item)
    order = sorted(selected, key=lambda row: stable_sort(row["stable_id"]))
    directions = np.vstack((np.eye(3), -np.eye(3))).astype(int)
    perturbed = [{**r, "physical_shift_direction": directions[i % 6].tolist()} for i, r in enumerate(order)]
    return {"seed": CONFIG["seed"], "size": len(order), "stratum_edges": boundaries,
            "strict": sum(r["reference_group"] == "strict" for r in order),
            "extended_only": sum(r["reference_group"] == "extended_only" for r in order),
            "diagnostic_only": True, "rows": perturbed}


def shift_prompt(mask, world_from_work, mm, direction, roi):
    if mm not in (2, 5, 10) or sum(abs(v) for v in direction) != 1:
        raise ValueError("Expected a frozen physical-axis perturbation")
    physical = mm * np.asarray(direction)
    displacement = np.linalg.solve(world_from_work[:3, :3], physical)
    output = shift(mask.astype(np.uint8), displacement, order=0, mode="grid-constant",
                   cval=0, prefilter=False)
    return output, {"offset_world_mm": physical.tolist(), "offset_work_voxels": displacement.tolist(),
                    "source_voxels": int(mask.sum()), "work_voxels": int(output.sum()),
                    "inside_fixed_roi_voxels": int(output[roi].sum())}
