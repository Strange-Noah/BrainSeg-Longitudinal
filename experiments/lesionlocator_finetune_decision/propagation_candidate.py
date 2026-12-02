"""Use the existing Train evidence to constrain one image-only candidate."""
from collections import Counter
import json
from pathlib import Path
import os
import tempfile

import nibabel as nib
import numpy as np

from cloud.storage import connect
from experiments.lesionlocator_benchmark import baseline
from experiments.lesionlocator_benchmark.final_report import union
from research.dataset import Dataset
from research.evaluate import evaluate
from research.geometry import mask_geometry
from .propagation_summary import boot
from .reference import CONFIG, CONFIG_SHA, prefix, read_private
from .registration import RigidSearch, fit, warp
from .resume import E0, geometry_existing, inventory, prior_oracle, read_e0, read_optional, root, selection

GAIN = .03
CANDIDATE_SOURCE = 'a4ef3ec8fc6456a1075c5d4abb1ca3870ae03294'


def choose(evidence):
    paired = evidence["paired"]
    global_gain, local_gain = paired["global"]["delta"], paired["local_best"]["delta"]
    common = evidence["shared_displacement_median_mm"]
    residual = evidence["residual_rms_median_mm"]
    shared_supported = common is not None and residual is not None and common >= residual
    if global_gain is not None and global_gain >= GAIN and shared_supported:
        return "global_rigid", "Train global gain and coherent shared displacement"
    if local_gain is not None and local_gain >= GAIN and residual is not None and residual > 0 and not shared_supported:
        return "local_rigid", "Train per-lesion gain and residual displacement exceeding shared displacement"
    return "L0", "Train evidence does not establish either proposed classical residual registration route"


def freeze_candidate(client, bucket, evidence_source):
    prep, prep_sha = read_private(client, bucket, root(evidence_source)+"/E2/geometry-summary.json")
    _, e0_digest = read_e0(client, bucket)
    e1, e1_sha = read_private(client, bucket, root(evidence_source)+"/E1/summary.json")
    if (prep["e1_sha256"], prep["config_sha256"], prep["geometry_complete"], e1["e0_summary_sha256"],
        e1["complete"]) != (e1_sha, CONFIG_SHA, True, e0_digest, True):
        raise ValueError("Missing verified prerequisite for propagation choice")
    name, reason = choose(prep["train_gate_evidence"])
    config = None
    if name != "L0":
        values = []
        # Only Train S2 references determine the residual search radius.
        for index, pair in selection(client, bucket, "train", 0, 12).items():
            patient, digest = inventory(client, bucket, "train", index)
            record = prior_oracle(client, bucket, "train", "strict", index, patient, digest, pair,
                                  source=evidence_source)
            if record is None:
                raise ValueError("Train-only residual bounds require complete E1 calibration")
            for group in record[0]["pairs"]:
                values.extend(np.linalg.norm(item["centroid_displacement_mm"]) for item in group["results"])
                if name == "global_rigid" and group["results"]:
                    # Include the R1 integer candidate in the ellipsoid's bounding cube.
                    values.append(float(np.linalg.norm(np.asarray(group["results"][0]["r1_integer"]["matrix"])[:3, 3])))
        if not values:
            raise ValueError("Empty Train geometric bounds")
        bound = float(max(values)) if name == "global_rigid" else float(np.percentile(values, 95))
        config = RigidSearch(max(bound, min(CONFIG["work_spacing_mm"])))
    source = os.environ["NOVO_SOURCE_SHA"]
    row = {"source_sha": source, "prior_source_sha": evidence_source, "config_sha256": CONFIG_SHA,
           "train_evidence_sha256": prep_sha, "e1_summary_sha256": e1_sha, "candidate": name, "reason": reason,
           "candidate_config": vars(config) if config else None}
    baseline.save_once(client, bucket, root(source)+"/E2/candidate.json", row)
    print(json.dumps(row, allow_nan=False))


def load_visit(ds, record):
    reference = nib.load(ds.fetch(record["source"]["t1c_path"]))
    label = nib.load(ds.fetch(record["source"]["labels_path"]))
    mask_geometry(label, reference, record["exam"])
    return reference, baseline.instances(np.asarray(label.dataobj)), reference.get_fdata(dtype=np.float32)


def score_pair(search, category, old, new, old_visit, new_visit, pair, strict, extended):
    oldref, labels_old, mri_old = old
    newref, labels_new, mri_new = new
    results, reference = [], {"strict": [], "extended_only": []}
    combined = np.zeros(newref.shape, dtype=bool)
    matrix = None
    if category == "global_rigid":
        matrix, diagnostics = fit(mri_old, mri_new, oldref.affine, newref.affine, search)
    for table in old_visit["instances"]:
        identity = table["instance"]
        mask = labels_old == identity
        if category == "local_rigid":
            historical = dict(table, mask=labels_old > 0)
            matrix, diagnostics = fit(mri_old, mri_new, oldref.affine, newref.affine, search,
                                      historical_lesion=historical)
        moved = warp(mask, oldref.affine, newref.affine, newref.shape, matrix)
        combined |= moved
        voxels = int(moved.sum())
        results.append({"instance": identity, "voxels": voxels, "matrix": matrix.tolist(),
                        "image_only_optimization": diagnostics})
        for kind, targets in (("strict", strict), ("extended_only", extended)):
            for a,b,*_ in targets:
                if a != identity:
                    continue
                target = labels_new == b
                n = int(target.sum())
                overlap = int(np.count_nonzero(moved & target))
                l0_n = pair["l0_voxels"][a-1]
                l0_overlap = pair["l0_overlap_voxels"].get(str(a), {}).get(str(b), 0)
                reference[kind].append({"id": [a,b], "candidate_dice": 2*overlap/(voxels+n),
                    "l0_dice": 2*l0_overlap/(l0_n+n), "l0_empty": l0_n == 0, "candidate_empty": voxels == 0,
                    "target_volume_mm3": new_visit["instances"][b-1]["volume_mm3"]})
    return {"historical": old_visit["exam"], "followup": new_visit["exam"], "instances": results,
            "candidate_union": evaluate(combined, labels_new > 0, newref.affine), "reference": reference}


def selected_candidate(client, bucket):
    frozen, digest = read_private(client, bucket, root(CANDIDATE_SOURCE)+"/E2/candidate.json")
    if (frozen["source_sha"], frozen["config_sha256"]) != (CANDIDATE_SOURCE, CONFIG_SHA):
        raise ValueError("Candidate freeze provenance mismatch")
    evidence_source = frozen["prior_source_sha"]
    evidence, checksum = read_private(client, bucket, root(evidence_source)+"/E2/geometry-summary.json")
    if (checksum, evidence["e1_sha256"]) != (frozen["train_evidence_sha256"], frozen["e1_summary_sha256"]):
        raise ValueError("Candidate freeze requires exactly the accepted Train evidence")
    return frozen, digest


def run_candidate(client, bucket, lo, hi):
    source = os.environ["NOVO_SOURCE_SHA"]
    frozen, candidate_sha = selected_candidate(client, bucket)
    name = frozen["candidate"]
    if name == "L0":
        print(json.dumps({"candidate": name, "additional_registration": "not_triggered"}))
        return
    data_reader, data_bucket = connect()
    search = RigidSearch(**frozen["candidate_config"])
    with tempfile.TemporaryDirectory(prefix="decision-propagation-") as directory:
        folder = Path(directory)
        path = folder/"manifest.jsonl"
        data_reader.download_file(data_bucket, baseline.MANIFEST_KEY, str(path))
        data = Dataset(path, baseline.SPLIT, folder/"raw", partition="validation")
        for i in range(lo, hi):
            key = f"{root(source)}/E2/candidate/patient-{i:03}.json"
            old = read_optional(client, bucket, key)
            patient, inv_sha = inventory(client, bucket, "validation", i)
            if old:
                if (old[0]["candidate_sha256"], old[0]["e0_inventory_sha256"]) != (candidate_sha, inv_sha):
                    raise ValueError("Candidate receipt identity")
                continue
            refs, _ = read_private(client, bucket, f"{prefix(E0)}/validation/references-{i:03}.json")
            if refs["patient_inventory_sha256"] != inv_sha:
                raise ValueError("Reference freeze identity")
            roster = patient["visits"]
            previous = load_visit(data, roster[0])
            scored = []
            for j, pair in enumerate(patient["pairs"]):
                current = load_visit(data, roster[j+1])
                ref = refs["references"][j]
                scored.append(score_pair(search, name, previous, current,
                                          roster[j], roster[j+1], pair, ref["strict"], ref["extended_only"]["95"]))
                previous = current
            baseline.save_once(client, bucket, key, {"source_sha": source, "candidate_sha256": candidate_sha,
                                "e0_inventory_sha256": inv_sha, "pairs": scored})
            for obj in data.cache.iterdir():
                obj.unlink()
            print(json.dumps({"patient_slot": i, "pairs": len(scored), "archived": True}), flush=True)


def finalize(client, bucket):
    source = os.environ["NOVO_SOURCE_SHA"]
    frozen, candidate_sha = selected_candidate(client, bucket)
    name = frozen["candidate"]
    evidence = None
    accepted = False
    if name != "L0":
        l0, candidate, differences = [], [], []
        status = Counter()
        for i in range(45):
            candidate_record, _ = read_private(client, bucket, f"{root(source)}/E2/candidate/patient-{i:03}.json")
            baseline_record, _ = geometry_existing(client, bucket, i, extra=frozen["prior_source_sha"])
            if candidate_record["candidate_sha256"] != candidate_sha:
                raise ValueError("Unexpected candidate checksum")
            members = candidate_record["pairs"]
            prior = baseline_record["pairs"]
            if [(r["historical"],r["followup"]) for r in members] != [(r["historical"],r["followup"]) for r in prior]:
                raise ValueError("Invalid candidate pair cohort")
            candidate.append([r["candidate_union"] for r in members])
            l0.append([r["controls"]["L0-Native"]["metrics"] for r in prior])
            proxy = [x for pair in members for x in pair["reference"]["strict"]]
            if proxy:
                differences.append(float(np.mean([r["candidate_dice"]-r["l0_dice"] for r in proxy])))
            status["strict_proxies"] += len(proxy)
            small = [r for r in proxy if r["target_volume_mm3"] < 100]
            status["small_newly_disappeared"] += sum(r["candidate_empty"] and not r["l0_empty"] for r in small)
            status["small_restored"] += sum(r["l0_empty"] and not r["candidate_empty"] for r in small)
        a, b = union(l0), union(candidate)
        effect = boot(differences)
        if (a["pairs"], b["pairs"], status["strict_proxies"]) != (114, 114, 335):
            raise ValueError("Candidate evaluation coverage mismatch")
        accepted = (effect["delta"] >= GAIN and effect["ci95"][0] > 0 and b["sensitivity"] >= a["sensitivity"]-.02
                    and b["fp_per_pair"]-a["fp_per_pair"] <= max(.5,a["fp_per_pair"]*.10)
                    and status["small_newly_disappeared"] <= status["small_restored"])
        evidence = {"validation_l0": a, "validation_candidate": b, "strict_effect": effect, "coverage": status}
    payload = {"method": name if accepted else "L0", "complete": True, "candidate": frozen,
               "candidate_sha256": candidate_sha, "validation": evidence,
               "lower_recall_tolerance": .02, "frozen_source_sha": source, "config_sha256": CONFIG_SHA,
               "selected_candidate": accepted}
    baseline.save_once(client, bucket, root(source)+"/E2/PROPAGATION_FREEZE.json", payload)
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    select = cmds.add_parser("select")
    select.add_argument("evidence_source")
    evaluate_cmd = cmds.add_parser("evaluate")
    evaluate_cmd.add_argument("first", type=int)
    evaluate_cmd.add_argument("stop", type=int)
    cmds.add_parser("freeze")
    cmds.add_parser("verify")
    args = parser.parse_args()
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private outputs bucket")
    if args.mode == "select":
        freeze_candidate(client, bucket, args.evidence_source)
    elif args.mode == "verify":
        accepted, digest = selected_candidate(client, bucket)
        print(json.dumps({"candidate": accepted["candidate"], "sha256": digest}, allow_nan=False))
    elif args.mode == "evaluate":
        if not 0 <= args.first < args.stop <= 45:
            parser.error("Invalid validation range")
        run_candidate(client, bucket, args.first, args.stop)
    else:
        finalize(client, bucket)
