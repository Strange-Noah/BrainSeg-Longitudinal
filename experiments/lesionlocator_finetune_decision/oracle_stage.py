"""Run fixed-set registration diagnostics and paired patient bootstrap on cloud CPU."""
import argparse
from hashlib import sha256
import json
import os

import numpy as np

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from .oracle import Component, analyze
from .reference import CONFIG, CONFIG_SHA, prefix, read_private


def s2_design(inventories):
    """Reconstruct the previous S2 rule from unchanged native component counts."""
    eligible = []
    for i, record in enumerate(inventories):
        for j, visit in enumerate(record["visits"][:-1]):
            if visit["instances"]:
                median = np.median([lesion["voxels"] for lesion in visit["instances"]])
                rank = sha256(("novo-s2-v1/" + record["patient"]).encode()).hexdigest()
                eligible.append((median, rank, i, j))
                break
    eligible.sort()
    result = {}
    for stratum in np.array_split(np.arange(len(eligible)), 3):
        for _, _, i, j in sorted((eligible[k] for k in stratum), key=lambda row: row[1])[:4]:
            result[i] = j
    if len(result) != 12:
        raise ValueError("Previously frozen S2 design must identify 12 distinct patients")
    return result


def patient_oracles(record, refs, only_pair, reference_set):
    visits = {row["exam"]: row for row in record["visits"]}
    if len(record["pairs"]) != len(refs):
        raise ValueError("Reference/geometry coverage mismatch")
    for index, (pair, reference) in enumerate(zip(record["pairs"], refs, strict=True)):
        if only_pair is not None and index != only_pair:
            continue
        old, new = visits[pair["historical"]], visits[pair["followup"]]
        if (reference["historical"], reference["followup"]) != (old["exam"], new["exam"]):
            raise ValueError("Reference/geometry pair mismatch")
        IDs = reference["strict"] if reference_set == "strict" else reference["extended_only"]["95"]
        components = [(Component.native(old, a), Component.native(new, b)) for a, b, *_ in IDs]
        found = analyze(components, np.asarray(new["affine"]), new["shape"]) if components else []
        for (a, b, *_), result in zip(IDs, found, strict=True):
            intersection = pair["l0_overlap_voxels"].get(str(a), {}).get(str(b), 0)
            denominator = pair["l0_voxels"][a - 1] + new["instances"][b - 1]["voxels"]
            result["r0"] = 2 * intersection / denominator
            result["historical_instance"] = a
            result["followup_instance"] = b
        yield {"historical": old["exam"], "followup": new["exam"], "results": found,
               "reference_instances": len(IDs), "common_rigid_residual_mm": residual(found)}


def residual(results):
    if len(results) <= 1:
        return None
    displacement = np.asarray([row["centroid_displacement_mm"] for row in results])
    return (displacement - displacement.mean(axis=0)).tolist()


def run(split, first, stop, e0_source, reference_set):
    source = os.environ["NOVO_SOURCE_SHA"]
    inputs = prefix(e0_source)
    output = prefix(source).removesuffix("/E0") + f"/E1/{split}/{reference_set}"
    if split == "train":
        if (first, stop) != (0, 12):
            raise ValueError("Train calibration uses the 12 frozen slots")
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private output bucket")
    if split == "train":
        cohort = [read_private(client, bucket, f"{inputs}/train/patient-{i:03}.json")[0]
                  for i in range(CONFIG["coverage"]["train"][0])]
        slots = s2_design(cohort)
    else:
        slots = {index: None for index in range(first, stop)}
    for i, only_pair in slots.items():
        name = f"{inputs}/{split}/patient-{i:03}.json"
        record, sha = read_private(client, bucket, name)
        if (record["source"], record["config_sha256"]) != (e0_source, CONFIG_SHA):
            raise ValueError("Patient reference provenance mismatch")
        if reference_set == "strict":
            refs = record["pairs"]
        else:
            value, _ = read_private(client, bucket, f"{inputs}/{split}/references-{i:03}.json")
            if value["patient_inventory_sha256"] != sha:
                raise ValueError("Frozen reference has different patient inventory provenance")
            refs = value["references"]
        results = list(patient_oracles(record, refs, only_pair, reference_set))
        payload = {"source_sha": source, "e0_source_sha": e0_source, "config_sha256": CONFIG_SHA,
                   "patient_sha256": sha, "patient": record["patient"], "pairs": results}
        save_once(client, bucket, f"{output}/patient-{i:03}.json", payload)
        print(json.dumps({"patient_index": i, "pairs": len(results), "reference_instances":
                          sum(row["reference_instances"] for row in results), "readback": True}), flush=True)


def summarize(patients):
    """Use patient, rather than lesion or pair, as the bootstrap unit."""
    arms = ("r0", "r1_integer", "r1", "r2", "r3", "r4_integer", "r4", "r5", "r6", "r7")
    paired = [np.asarray([[float(r[a]["dice"] if isinstance(r[a], dict) else r[a]) for a in arms]
                          for pair in p["pairs"] for r in pair["results"]]) for p in patients]
    complete = [row for row in paired if len(row)]
    if not complete:
        return {"patients_with_references": 0, "instances": 0, "estimates": None}
    macro = np.array([row.mean(axis=0) for row in complete])
    pooled = np.concatenate(complete)
    random = np.random.default_rng(CONFIG["seed"])
    draw = random.integers(len(macro), size=(CONFIG["bootstrap_resamples"], len(macro)))
    deltas = {"global": ("r2","r0"), "position": ("r4","r0"), "rotation": ("r5","r4"),
              "scale": ("r7","r5"), "shape_bound_gap": ("r6","r5")}
    return {"patients_with_references": len(complete), "instances": len(pooled), "estimates": {
        arm: {"mean": float(pooled[:, i].mean()), "median": float(np.median(pooled[:, i])),
              "p05_p95": np.percentile(pooled[:, i], [5, 95]).tolist(),
              "patient_macro": float(macro[:, i].mean())} for i, arm in enumerate(arms)}, "paired_gains": {
        name: {"patient_macro": float((macro[:, arms.index(a)] - macro[:, arms.index(b)]).mean()),
               "patient_bootstrap_95": np.percentile((macro[:, arms.index(a)] - macro[:, arms.index(b)])[draw]
                                                     .mean(axis=1), [2.5, 97.5]).tolist()}
        for name, (a,b) in deltas.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("e0_source")
    parser.add_argument("reference_set", choices=("strict", "extended_only"))
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= (12 if args.split == "train" else 45):
        parser.error("Expected a bounded partition range")
    run(args.split, args.first, args.stop, args.e0_source, args.reference_set)
