"""Bind E3 to the private P* receipt, frozen diagnostics, and validation assets."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import tempfile
import time

import numpy as np

from cloud.storage import DATASET, verify
from experiments.lesionlocator_benchmark import assets, baseline
from experiments.lesionlocator_benchmark.final_report import BASELINE, CHECKPOINT, GPU, L0_CONFIG, ROOT
from experiments.lesionlocator_benchmark.orchestrate import get_grant, grant_output, has
from research.dataset import Dataset
from .diagnostics import freeze_subset
from .geometry_stage import ADAPTED_INTENSITY, ADAPTED_SOURCE, ASSET_ROOT
from .reference import CONFIG, CONFIG_SHA, prefix, read_private
from .resume import E0, E2_PILOT, geometry_existing, inventory, prior_oracle, read_e0, read_optional, root

GEO_SOURCE = "fd09092babbe0b3e6b83f9e7c7201df317042a7f"
PSTAR_SOURCE = "ccb85caeb932699aaac889385d1c6d88c9fb6c44"


def propagation(client, bucket):
    complete, digest = read_private(client, bucket, f"{root(PSTAR_SOURCE)}/E2/PROPAGATION_FREEZE.json")
    if (complete["complete"], complete["frozen_source_sha"], complete["config_sha256"]) != (True, PSTAR_SOURCE, CONFIG_SHA):
        raise ValueError("E3 requires valid, frozen P*")
    pstar = complete["method"]
    if pstar not in ("L0", "global_rigid", "local_rigid") or (pstar == "L0") == bool(complete["selected_candidate"]):
        raise ValueError("Invalid propagation decision")
    return complete, digest


def archived(client, bucket, index):
    key = f"{ROOT}/adapted/{CONFIG['plans_sha256']}/{ADAPTED_SOURCE}/formal/unit-{index:02}.tar.gz"
    with client.get_object(Bucket=bucket, Key=key+".receipt.json")["Body"] as stream:
        metadata = json.load(stream)
    with tempfile.TemporaryFile() as blob:
        verify(client, bucket, key, metadata["sha256"], blob)
        blob.seek(0)
        with tarfile.open(fileobj=blob, mode="r:gz") as archive:
            report = json.load(archive.extractfile("report.json"))
    if (report["source_sha"],report["index"],report["plans_sha256"]) != (
            ADAPTED_SOURCE,index,CONFIG["plans_sha256"]):
        raise ValueError("Unexpected adapted input")
    return report


def opportunities(client, bucket, index, freeze):
    patient, digest = inventory(client,bucket,"validation",index)
    historical = archived(client,bucket,index)
    e2, _ = geometry_existing(client,bucket,index,extra=GEO_SOURCE)
    if len(historical["pairs"]) != len(patient["pairs"]):
        raise ValueError("History and frozen pair inventory diverge")
    rules, _ = read_private(client,bucket,f"{prefix(E0)}/validation/references-{index:03}.json")
    if rules["patient_inventory_sha256"] != digest:
        raise ValueError("Reference roster checksum mismatch")
    oracles = {
        name: prior_oracle(client,bucket,"validation",name,index,patient,digest,None,source=GEO_SOURCE)[0]["pairs"]
        for name in ("strict", "extended_only")}
    selected = []
    smoke = None
    for j,(position, evidence) in enumerate(zip(patient["pairs"], historical["pairs"], strict=True)):
        old, new = patient["visits"][j:j+2]
        previous, current = (record["instances"] for record in (old,new))
        lookup = {r["id"]: r for r in evidence["L1"]["instances"]}
        run_record = rules["references"][j]
        for kind, accepted in (("strict",run_record["strict"]),("extended_only",run_record["extended_only"]["95"])):
            by_identity = {(r["historical_instance"], r["followup_instance"]):r
                           for r in oracles[kind][j]["results"]}
            for a,b,*_ in accepted:
                r = by_identity[a,b]
                t = current[b-1]
                h = previous[a-1]
                previous_result = lookup.get(a,{})
                comparison = previous_result.get("L0",{}).get("reference_proxy",{}) if previous_result.get("L0") else {}
                loc = comparison.get("centroid_error_mm") if comparison else None
                if loc is None:
                    loc = float(np.linalg.norm(np.subtract(t["centroid_mm"],h["centroid_mm"])))
                def matched(arm):
                    datum = (previous_result.get(arm) or {}).get("reference_proxy")
                    return datum.get("dice") if datum and previous_result[arm]["reference_proxy_id"]==b else None
                selected.append({"stable_id":f"{patient['patient']}/{position['historical']}/{a}/{b}",
                    "patient":patient["patient"],"patient_index":index,"reference_group":kind,
                    "historical":position["historical"],"followup":position["followup"],"historical_id":a,
                    "followup_id":b,"location_error_mm":loc,"current_volume_mm3":t["volume_mm3"],
                    "abs_log_volume_ratio":abs(float(np.log(t["volume_mm3"]/h["volume_mm3"]))),
                    "historical_warp_dice":matched("warp"),"historical_final_dice":matched("final"),
                    "patient_burden":sum(len(v["instances"]) for v in patient["visits"]),
                    "r4":r["r4"]["matrix"], "r7":r["r7"]["matrix"]})
                status = e2["pairs"][j]["L1-Warp_instances"].get(str(a),{}).get("status")
                if smoke is None and kind == "strict" and status == "nonempty":
                    smoke = {"index":index,"pair":[j,j+1],"instance":a}
    return selected, smoke


def frozen_diagnostics(writer, bucket, campaign, freeze, freeze_sha):
    key = f"{campaign}/DIAGNOSTIC_SUBSET_FREEZE.json"
    existing = read_optional(writer,bucket,key)
    if existing is not None:
        state, checksum = existing
        if state["freeze_sha256"] != freeze_sha:
            raise ValueError("Existing diagnostic freeze was bound to a different P*")
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(lambda i: opportunities(writer,bucket,i,freeze), range(45)))
        candidates = [r for group,_ in parts for r in group]
        eligible = next(smoke for _,smoke in parts if smoke is not None)
        state = {**freeze_subset(candidates), "freeze_sha256":freeze_sha, "equivalence_case":eligible}
        baseline.save_once(writer,bucket,key,state)
        state, checksum = read_private(writer,bucket,key)
    per_patient = defaultdict(list)
    for r in state["rows"]:
        per_patient[r["patient_index"]].append(r)
    for index in range(45):
        baseline.save_once(writer,bucket,f"{campaign}/diagnostics/unit-{index:02}.json",
                           {"subset_sha256":checksum,"rows":per_patient[index]})
    return state, checksum


def assemble(work, reader, input_bucket, writer, bucket, campaign, source, freeze, freeze_sha, seconds):
    manifest = work/"canonical.jsonl"
    reader.download_file(input_bucket,baseline.MANIFEST_KEY,str(manifest))
    catalogue = Dataset(manifest,baseline.SPLIT,work/"unused",partition="validation")
    patients = list(baseline.sequences(catalogue.visits).values())
    if (len(patients),len(catalogue.visits),sum(len(q)-1 for q in patients)) != (45,159,114):
        raise ValueError("Unexpected GPU validation volume")
    state, subset_sha = frozen_diagnostics(writer,bucket,campaign,freeze,freeze_sha)
    config_path = Path(__file__).resolve().parents[1]/"lesionlocator_adaptation"/"FREEZE.json"
    adapt = json.loads(config_path.read_text())
    plans = CONFIG["plans_sha256"]
    asset_grants = {n.split("/",1)[1]:get_grant(writer,bucket,f"{assets.PREFIX}/{n}") for n in assets.MEMBERS}
    asset_grants["plans.json"] = get_grant(writer,bucket,f"{ASSET_ROOT}/{ADAPTED_INTENSITY}/combined-{plans}.json")
    for path, digest in (("plans.json", plans),("fold_0/checkpoint_final.pth",CONFIG["checkpoint_sha256"])):
        if asset_grants[path]["sha256"] != digest:
            raise ValueError("Invalid private model asset digest")
    expiry = int(time.time()+24*3600-300)
    by_patient = defaultdict(int)
    for row in state["rows"]:
        by_patient[row["patient_index"]] += 1
    ordered = []
    for i, rows in enumerate(patients):
        received = f"{campaign}/formal/unit-{i:02}.tar.gz"
        if has(writer,bucket,received+".receipt.json"):
            continue
        if has(writer,bucket,received):
            raise ValueError("Existing unreceipted archive needs recovery")
        accepted, _ = inventory(writer,bucket,"validation",i)
        if [r["exam"] for r in accepted["visits"]] != [r["exam_id"] for r in rows]:
            raise ValueError("Freeze and runtime roster disagree")
        visits = [{"exam":r["exam_id"],"image":get_grant(reader,input_bucket,f"{DATASET}/raw/{r['modalities']['t1c']}"),
                   "seg":get_grant(reader,input_bucket,f"{DATASET}/raw/{r['segmentation']}")} for r in rows]
        accepted_prefix = f"{prefix(E0)}/validation"
        job = {"index":i,"visits":visits,"inventory":get_grant(writer,bucket,f"{accepted_prefix}/patient-{i:03}.json"),
               "references":get_grant(writer,bucket,f"{accepted_prefix}/references-{i:03}.json"),
               "diagnostics":get_grant(writer,bucket,f"{campaign}/diagnostics/unit-{i:02}.json"),
               "common":has(writer,bucket,f"{ROOT}/tracking/{GPU}/{CHECKPOINT}/formal/unit-{i:02}.tar.gz.receipt.json"),
               "output":grant_output(writer,bucket,received)}
        if freeze["method"] != "L0":
            job["candidate"] = get_grant(writer,bucket,f"{root(PSTAR_SOURCE)}/E2/candidate/patient-{i:03}.json")
        load = sum(len(v["instances"]) for v in accepted["visits"][:-1]) + 10*by_patient[i]
        ordered.append((load,job))
    smoke = []
    if not has(writer,bucket,f"{campaign}/smoke.tar.gz.receipt.json"):
        idx = state["equivalence_case"]["index"]
        job = next((j for _,j in ordered if j["index"] == idx),None)
        if job is None:
            raise ValueError("Formal output exists before expected equivalence evidence")
        job = dict(job,output=grant_output(writer,bucket,f"{campaign}/smoke.tar.gz"),
                   smoke_pair=state["equivalence_case"]["pair"],
                   smoke_instance=state["equivalence_case"]["instance"])
        smoke = [job]
    ordered.sort(key=lambda record:(not record[1]["common"],-record[0],record[1]["index"]))
    return {"campaign":campaign,"source_sha":source,"config_sha256":CONFIG_SHA,
            "freeze_sha256":freeze_sha,"candidate_sha256":freeze["candidate_sha256"],
            "subset_sha256":subset_sha,"assets":asset_grants,"adaptation":adapt,
            "expires":expiry,"session_seconds":seconds,"formal":[j for _,j in ordered],"smoke":smoke}
