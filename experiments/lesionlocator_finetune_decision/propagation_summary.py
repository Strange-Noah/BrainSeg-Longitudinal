"""Score the frozen E2 geometric controls and read Train-only numerical evidence."""
from collections import Counter
import json
import os

import numpy as np

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from experiments.lesionlocator_benchmark.final_report import union
from .reference import CONFIG, CONFIG_SHA, read_private
from .resume import E0, geometry_existing, inventory, prior_oracle, read_e0, root, selection


def boot(values):
    if not values:
        return {"patients": 0, "delta": None, "ci95": None}
    x = np.asarray(values)
    random = np.random.default_rng(CONFIG["seed"])
    draws = random.integers(len(x), size=(CONFIG["bootstrap_resamples"], len(x)))
    return {"patients": len(x), "delta": float(x.mean()),
            "ci95": np.percentile(x[draws].mean(axis=1), [2.5, 97.5]).tolist()}


def geometry(client, bucket):
    arms = ("L0-Native", "L0-Work", "L0-RegGrid")
    rows = {arm: [] for arm in arms}
    changes = {name: [] for name in ("work", "grid", "learned_field")}
    instances, pair_counts = Counter(), Counter()
    lineage = []
    for i in range(45):
        result, digest = geometry_existing(client, bucket, i) or (None, None)
        if result is None:
            raise ValueError("E2 geometry aggregation requires every patient receipt")
        lineage.append({"source_sha": result["source_sha"], "sha256": digest})
        grouped = {name: [] for name in changes}
        by_patient = {name: [] for name in arms}
        for pair in result["pairs"]:
            controls = pair["controls"]
            for arm in arms:
                by_patient[arm].append(controls[arm]["metrics" if arm == "L0-Native" else "pair"])
            base = {row["instance_id"]: row["reference_proxy"]["dice"]
                    for row in controls["L0-Native"]["instances"] if "reference_proxy" in row}
            work = {row["historical"]: row["dice"] for row in controls["L0-Work"]["reference"]["strict"]}
            grid = {row["historical"]: row["dice"] for row in controls["L0-RegGrid"]["reference"]["strict"]}
            if base.keys() != work.keys() or base.keys() != grid.keys():
                raise ValueError("E2 identity correspondence")
            for label in sorted(base):
                grouped["work"].append(work[label] - base[label])
                grouped["grid"].append(grid[label] - work[label])
                warp = pair["L1-Warp_instances"][str(label)]
                if "strict" in warp["reference"]:
                    grouped["learned_field"].append(warp["reference"]["strict"] - grid[label])
                else:
                    instances["warp_not_archived"] += 1
            pair_counts[pair["geometry"]["window_source"]] += 1
        for arm in arms:
            rows[arm].append(by_patient[arm])
        for name in changes:
            instances[name] += len(grouped[name])
            if grouped[name]:
                changes[name].append(float(np.mean(grouped[name])))
    if sum(pair_counts.values()) != 114 or instances["work"] != 335:
        raise ValueError("Incomplete geometry pair or Strict reference coverage")
    return {"union": {arm: union(data) for arm, data in rows.items()}, "pairs_by_window_source": pair_counts,
            "strict_references": instances, "patient_macro_deltas": {name: boot(delta) for name, delta in changes.items()}}, lineage


def train(client, bucket):
    groups = {"global": [], "local_best": [], "local_shift": []}
    motions = []
    for index, only in selection(client, bucket, "train", 0, 12).items():
        record, sha = inventory(client, bucket, "train", index)
        item = prior_oracle(client, bucket, "train", "strict", index, record, sha, only)
        if item is None:
            raise ValueError("Missing Train Strict oracle")
        pairs = item[0]["pairs"]
        results = [r for pair in pairs for r in pair["results"]]
        if not results:
            continue
        groups["global"].append(float(np.mean([r["r2"]["dice"] - r["r0"] for r in results])))
        groups["local_best"].append(float(np.mean([max(r["r4"]["dice"], r["r5"]["dice"]) - r["r2"]["dice"]
                                                  for r in results])))
        groups["local_shift"].append(float(np.mean([r["r4"]["dice"] - r["r2"]["dice"] for r in results])))
        for p in pairs:
            if p["common_rigid_residual_mm"] is not None:
                d = np.asarray([r["centroid_displacement_mm"] for r in p["results"]])
                motions.append({"shared_mm": float(np.linalg.norm(d.mean(axis=0))),
                                "residual_rms_mm": float(np.sqrt(np.mean(np.sum((d-d.mean(axis=0))**2, axis=1))))})
    return {"paired": {name: boot(values) for name, values in groups.items()},
            "multi_lesion_pairs": len(motions),
            "shared_displacement_median_mm": float(np.median([r["shared_mm"] for r in motions])) if motions else None,
            "residual_rms_median_mm": float(np.median([r["residual_rms_mm"] for r in motions])) if motions else None}


def main():
    source = os.environ["NOVO_SOURCE_SHA"]
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private outputs bucket")
    _, e0_sha = read_e0(client, bucket)
    e1, e1_sha = read_private(client, bucket, root(source)+"/E1/summary.json")
    if (e1["source_sha"], e1["config_sha256"], e1["e0_summary_sha256"], e1["complete"]) != (source, CONFIG_SHA, e0_sha, True):
        raise ValueError("Invalid E1 completion receipt")
    geo, lineage = geometry(client, bucket)
    evidence = train(client, bucket)
    payload = {"source_sha": source, "config_sha256": CONFIG_SHA, "e0_source_sha": E0,
               "e1_sha256": e1_sha, "geometry_complete": True, "geometry": geo, "train_gate_evidence": evidence}
    save_once(client, bucket, root(source)+"/E2/geometry-summary.json", {**payload, "geometry_receipts": lineage})
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
